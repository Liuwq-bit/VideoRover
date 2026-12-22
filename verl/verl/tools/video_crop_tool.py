# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import logging
import os
from math import ceil, floor
from typing import Any, Optional
from uuid import uuid4

import ray
import ray.actor
from qwen_vl_utils import fetch_image

from .base_tool import BaseTool
from .image_zoom_in_tool import PoolMode, init_visual_execution_pool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ImageZoomInTool(BaseTool):
    """A tool for zooming in on an image by cropping it based on a bounding box.

    This tool provides a zoom-in functionality by cropping a region from an image,
    with rate limiting and concurrent execution support through Ray.

    Methods:
        get_openai_tool_schema: Return the tool schema in OpenAI format
        create: Create a tool instance for a trajectory
        execute: Execute the zoom-in operation
        calc_reward: Calculate the reward with respect to tool state
        release: Release the tool instance
    """

    MIN_DIMENSION = 28

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        """
        _tool_schema = OpenAIFunctionToolSchema.model_validate({
            "type": "function",
            "function": {
                "name": "image_zoom_in_tool",
                "description": (
                    "Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an "
                    "optional object label."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bbox_2d": {
                            "type": "array",
                            "items":{"type":"number"},
                            "minItems":4,
                            "maxItems":4,
                            "description": (
                                "The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is "
                                "the top-left corner and (x2, y2) is the bottom-right corner."
                            ),
                        },
                        "label": {
                            "type": "string",
                            "description": "The name or label of the object in the specified bounding box (optional).",
                        },
                    },
                    "required": ["bbox_2d"],
                },
            }
        })
        """
        super().__init__(config, tool_schema)
        self._instance_dict = {}

        # Worker and rate limiting configuration
        self.num_workers = config.get("num_workers", 20)
        self.rate_limit = config.get("rate_limit", 50)
        self.timeout = config.get("timeout", 20)

        self.enable_global_rate_limit = config.get("enable_global_rate_limit", True)
        self.execution_pool = init_visual_execution_pool(
            num_workers=self.num_workers,
            enable_global_rate_limit=self.enable_global_rate_limit,
            rate_limit=self.rate_limit,
            mode=PoolMode.ThreadMode,
        )
        logger.info(f"Initialized VideoCropTool with config: {config}")

    def _validate_bbox(self, left: float, top: float, right: float, bottom: float) -> bool:
        """Validate the bounding box dimensions and aspect ratio."""
        try:
            if not (left < right and top < bottom):
                logger.warning(f"Invalid bbox shape: left={left}, top={top}, right={right}, bottom={bottom}")
                return False

            height = bottom - top
            width = right - left

            # Prevent division by zero for zero-sized boxes
            if min(height, width) == 0:
                logger.warning(f"Bbox has zero width or height: left={left}, top={top}, right={right}, bottom={bottom}")
                return False

            if max(height, width) / min(height, width) > 100:
                logger.warning(f"Bbox aspect ratio > 100: left={left}, top={top}, right={right}, bottom={bottom}")
                return False

            return True
        except Exception as e:
            logger.warning(f"Bbox validation error: {e}")
            return False

    def _maybe_resize_bbox(self, bbox_2d: list[float], image_width: int, image_height: int) -> Optional[list[float]]:
        """
        Clamp, validate, and potentially resize a bounding box.

        This function ensures the final bounding box is within image bounds and meets the minimum
        dimension requirements. If the initial box is too small, it attempts to expand it
        from its center. It performs a final check to guarantee the output dimensions are valid.

        Returns:
            A valid bounding box as a list of coordinates, or None if validation fails.
        """
        left, top, right, bottom = bbox_2d

        # 1. Clamp the initial bounding box to the image dimensions.
        left = max(0.0, float(left))
        top = max(0.0, float(top))
        right = min(float(image_width), float(right))
        bottom = min(float(image_height), float(bottom))

        # 2. If clamped bbox is invalid, return immediately.
        if not self._validate_bbox(left, top, right, bottom):
            return None

        current_bbox = [left, top, right, bottom]
        height = bottom - top
        width = right - left

        # 3. If the box is too small, attempt to resize it.
        if height < self.MIN_DIMENSION or width < self.MIN_DIMENSION:
            logger.info(f"Bbox {width}x{height} is smaller than {self.MIN_DIMENSION}, attempting resize.")
            center_x = (left + right) / 2.0
            center_y = (top + bottom) / 2.0

            min_dim = min(height, width)
            if min_dim == 0:  # Safeguard for zero-area boxes
                return None

            # 1. Calculate the target dimensions to make the smallest side MIN_DIMENSION.
            ratio = self.MIN_DIMENSION / min_dim
            target_width = width * ratio
            target_height = height * ratio

            # 2. If the target size is larger than the image, scale it down to fit.
            #    This preserves the aspect ratio while respecting image boundaries.
            if target_width > image_width:
                scale_down = image_width / target_width
                target_width = image_width
                target_height *= scale_down

            if target_height > image_height:
                scale_down = image_height / target_height
                target_height = image_height
                target_width *= scale_down

            # 3. Determine the coordinates for the box centered on the original center.
            new_half_width = target_width / 2.0
            new_half_height = target_height / 2.0
            new_left = center_x - new_half_width
            new_top = center_y - new_half_height

            # 4. Shift the box if it extends beyond the image boundaries to keep its size.
            if new_left < 0:
                new_left = 0
            if new_top < 0:
                new_top = 0
            if new_left + target_width > image_width:
                new_left = image_width - target_width
            if new_top + target_height > image_height:
                new_top = image_height - target_height

            new_right = new_left + target_width
            new_bottom = new_top + target_height

            # Use floor and ceil for final integer coordinates.
            current_bbox = [floor(new_left), floor(new_top), ceil(new_right), ceil(new_bottom)]

        # 4. Final validation on the resulting bounding box (either original or resized).
        final_left, final_top, final_right, final_bottom = current_bbox
        if not self._validate_bbox(final_left, final_top, final_right, final_bottom):
            logger.warning(f"Final bbox is invalid after processing: {current_bbox}")
            return None

        final_height = floor(final_bottom) - floor(final_top)
        final_width = floor(final_right) - floor(final_left)

        if final_height < self.MIN_DIMENSION or final_width < self.MIN_DIMENSION:
            logger.warning(
                f"Final bbox size ({final_width}x{final_height}) are still smaller than minimum ({self.MIN_DIMENSION})."
                f"Original bbox: {bbox_2d}, original image size: {image_width}x{image_height}"
            )
            return None

        return current_bbox

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        """
        Creates a new instance for image zoom-in tool.

        This method initializes a new session for an image, which can then be used
        for operations like zooming. It fetches the image from various sources
        and stores it internally.

        Args:
            instance_id: An optional unique identifier for the instance. If not
                provided, a new UUID will be generated.
            **kwargs: Should contain 'image' key with image data, or 'create_kwargs'
                containing {'image': image_data}. Image can be one of the following:
                - A PIL.Image.Image object.
                - A string containing an HTTP or HTTPS URL.
                - A string containing a local file path.
                - A string containing a file URI (e.g., "file:///path/to/image.jpg").
                - A string containing a base64-encoded image in the format of "data:image/jpeg;base64,..."

        Returns:
            Tuple of (instance_id, ToolResponse)
        """
        if instance_id is None:
            instance_id = str(uuid4())

        # Handle create_kwargs parameter if passed
        create_kwargs = kwargs.get("create_kwargs", {})
        if create_kwargs:
            kwargs.update(create_kwargs)

        # Get image from kwargs
        image = kwargs.get("image")
        if image is None:
            raise ValueError("Missing required 'image' parameter in kwargs")

        img = fetch_image({"image": image})
        self._instance_dict[instance_id] = {
            "image": img,
            "response": "",
            "reward": 0.0,
        }
        return instance_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        bbox_2d = parameters.get("bbox_2d")
        label = parameters.get("label", "")

        if not bbox_2d or len(bbox_2d) != 4:
            return (
                ToolResponse(text="Error: bbox_2d parameter is missing or not a list of 4 numbers."),
                -0.5,
                {"success": False},
            )

        instance_data = self._instance_dict[instance_id]
        image = instance_data["image"]
        image_width, image_height = image.size

        try:
            resized_bbox = self._maybe_resize_bbox(bbox_2d, image_width=image_width, image_height=image_height)

            if resized_bbox is None:
                error_msg = (
                    f"Error: The specified bounding box {bbox_2d} is invalid or results in a crop smaller than "
                    f"the minimum size of {self.MIN_DIMENSION}x{self.MIN_DIMENSION}."
                )
                logger.warning(f"Tool execution failed: {error_msg}")
                return ToolResponse(text=error_msg), -0.5, {"success": False}

            cropped_image = image.crop(resized_bbox)
            logger.info(f"Cropped image size: {cropped_image.size}")
        except Exception as e:
            logger.error(f"Error processing image zoom-in: {e}")
            return ToolResponse(text=f"Error processing image zoom-in: {e}"), -0.5, {"success": False}

        response_text = f"Zoomed in on the image to the region {bbox_2d}."
        if label:
            response_text = f"Zoomed in on the image to the region {bbox_2d} with label {label}."

        return (
            ToolResponse(
                image=[cropped_image],
                text=response_text,
            ),
            0.0,
            {"success": True},
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]


def _get_video_duration_and_fps(video_path: str) -> tuple[float, float]:
    """Get the duration (seconds) and fps of a video file using av.

    Args:
        video_path: Path to the video file.

    Returns:
        Tuple of (duration_in_seconds, fps).
    """
    import av

    with av.open(video_path) as container:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        if video_stream is None:
            raise ValueError(f"No video stream found in {video_path}")

        # av.Fraction -> float
        avg_rate = video_stream.average_rate
        fps = float(avg_rate) if avg_rate else 24.0

        # Try to get duration from stream first, then container
        if video_stream.duration is not None and video_stream.time_base is not None:
            duration = float(video_stream.duration * video_stream.time_base)
        elif container.duration is not None:
            duration = float(container.duration) / 1_000_000.0  # av uses microseconds
        else:
            duration = 0.0

    return duration, fps


def _extract_frames_from_video(
    video_path: str,
    start_time: float,
    end_time: float,
    crop_fps: float,
    max_crop_frames: int,
    max_frame_width: int = 448,
    max_frame_height: int = 448,
) -> list:
    """Extract frames from a video segment as PIL Images.

    Samples frames from the [start_time, end_time) interval. By default, frames
    are sampled at ``crop_fps``.  When the number of frames that would be sampled
    exceeds ``max_crop_frames``, the function switches to uniformly sampling
    exactly ``max_crop_frames`` frames from the interval instead.

    Args:
        video_path: Path to the source video file.
        start_time: Start time in seconds.
        end_time: End time in seconds.
        crop_fps: The sampling frame rate (frames per second).
        max_crop_frames: Maximum number of frames to return.

    Returns:
        A list of PIL.Image.Image objects for the sampled frames.
    """
    import av

    duration = end_time - start_time
    num_frames_at_crop_fps = max(1, int(ceil(duration * crop_fps)))
    target_count = min(num_frames_at_crop_fps, max_crop_frames)

    # Step 1: Collect all candidate timestamps we want to sample (in seconds).
    if target_count == 1:
        target_timestamps = [start_time + duration / 2.0]
    else:
        target_timestamps = [start_time + i * duration / (target_count - 1) for i in range(target_count)]

    # Step 2: Decode frames in the segment and keep the one closest to each target timestamp.
    # We walk through frames once and greedily assign them.
    candidate_frames: list[tuple[float, object]] = []  # (pts_seconds, PIL.Image)

    with av.open(video_path) as container:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        if video_stream is None:
            return []

        # Seek to slightly before start_time so we don't miss the first key-frame.
        # container.seek without stream= uses AV_TIME_BASE (microseconds).
        seek_ts = max(0, int((start_time - 1.0) * 1_000_000))
        container.seek(seek_ts)

        for packet in container.demux(video_stream):
            for frame in packet.decode():
                if frame.pts is None:
                    continue
                frame_time = float(frame.pts * video_stream.time_base)
                # Skip frames before the requested start
                if frame_time < start_time - 1e-6:
                    continue
                # Stop once we've gone past end_time
                if frame_time > end_time + 1e-6:
                    candidate_frames.append((frame_time, frame.to_image()))  # keep for closest-match
                    break
                candidate_frames.append((frame_time, frame.to_image()))
            else:
                # Inner loop finished without break; continue to next packet
                continue
            # Inner loop broke (past end_time or explicit break) — stop outer loop
            break

    if not candidate_frames:
        return []

    # Step 3: For each target timestamp pick the closest candidate frame.
    result = []
    for ts in target_timestamps:
        closest = min(candidate_frames, key=lambda x: abs(x[0] - ts))
        result.append(_resize_frame_to_fit(closest[1], max_frame_width, max_frame_height))

    return result


def _resize_frame_to_fit(image: Any, max_width: int = 448, max_height: int = 448) -> Any:
    """Downscale a PIL image to fit inside the requested bounds.

    The aspect ratio is preserved and images already within the bounds are
    returned unchanged. Frames are never upscaled.
    """
    if max_width <= 0 or max_height <= 0:
        raise ValueError("max_frame_width and max_frame_height must be positive")

    width, height = image.size
    if width <= max_width and height <= max_height:
        return image

    from PIL import Image

    resized = image.copy()
    resampling = getattr(Image, "Resampling", Image)
    resized.thumbnail((max_width, max_height), resample=resampling.LANCZOS)
    return resized


class VideoCropTool(BaseTool):
    """A tool for cropping a video segment based on start and end time.

    This tool provides temporal cropping functionality by extracting frames
    from a source video based on ``start_time`` and ``end_time`` (in seconds).
    Frames are sampled at ``crop_fps``; when the resulting number of frames
    exceeds ``max_crop_frames``, exactly ``max_crop_frames`` frames are
    uniformly sampled from the interval instead.  The extracted frames are
    returned as PIL Images via ``ToolResponse(image=[...])``.

    The input video is a **file path** (local path, ``file://`` URI, or URL).

    Methods:
        get_openai_tool_schema: Return the tool schema in OpenAI format
        create: Create a tool instance for a trajectory
        execute: Execute the temporal crop operation
        calc_reward: Calculate the reward with respect to tool state
        release: Release the tool instance
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        """
        _tool_schema = OpenAIFunctionToolSchema.model_validate({
            "type": "function",
            "function": {
                "name": "video_crop_tool",
                "description": (
                    "Crop a video segment by specifying start and end times (in seconds). "
                    "Returns the cropped video clip for the given time range."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start_time": {
                            "type": "number",
                            "description": (
                                "The start time in seconds of the segment to crop. Must be >= 0."
                            ),
                        },
                        "end_time": {
                            "type": "number",
                            "description": (
                                "The end time in seconds of the segment to crop. "
                                "Must be greater than start_time."
                            ),
                        },
                    },
                    "required": ["start_time", "end_time"],
                },
            }
        })
        """
        super().__init__(config, tool_schema)
        self._instance_dict: dict[str, dict[str, Any]] = {}

        # Worker and rate limiting configuration
        self.num_workers = config.get("num_workers", 20)
        self.rate_limit = config.get("rate_limit", 50)
        self.timeout = config.get("timeout", 30)

        # Frame extraction configuration
        self.crop_fps = config.get("crop_fps", 2.0)  # sampling fps for cropped segment
        self.max_crop_frames = config.get("max_crop_frames", 32)  # max frames to extract
        self.max_frame_width = int(config.get("max_frame_width", 448))
        self.max_frame_height = int(config.get("max_frame_height", 448))

        self.enable_global_rate_limit = config.get("enable_global_rate_limit", True)
        self.execution_pool = init_visual_execution_pool(
            num_workers=self.num_workers,
            enable_global_rate_limit=self.enable_global_rate_limit,
            rate_limit=self.rate_limit,
            mode=PoolMode.ThreadMode,
        )
        logger.info(f"Initialized VideoCropTool with config: {config}")

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    def _resolve_video_path(self, video: str) -> str:
        """Resolve a video reference to a local file path.

        Supports:
        - Plain local paths: ``/data/videos/clip.mp4``
        - ``file://`` URIs: ``file:///data/videos/clip.mp4``

        Args:
            video: Video path or URI.

        Returns:
            Resolved local file path.

        Raises:
            ValueError: If the path does not point to an existing file.
        """
        path = video
        if path.startswith("file://"):
            path = path[len("file://"):]

        if not os.path.isfile(path):
            raise ValueError(f"Video file not found: {path} (original input: {video})")
        return path

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        """
        Creates a new instance for video crop tool.

        This method initializes a new session for a video, storing the video path
        so it can later be cropped temporally.

        Args:
            instance_id: An optional unique identifier for the instance. If not
                provided, a new UUID will be generated.
            **kwargs: Should contain 'video' key with the video path, or
                'create_kwargs' containing ``{'video': video_path}``.
                - video (str): Path to the source video file. Can be a local path
                  or a ``file://`` URI.

        Returns:
            Tuple of (instance_id, ToolResponse)
        """
        if instance_id is None:
            instance_id = str(uuid4())

        # Handle create_kwargs parameter if passed
        create_kwargs = kwargs.get("create_kwargs", {})
        if create_kwargs:
            kwargs.update(create_kwargs)

        # print("+"*50)
        # print(kwargs)
        # print("+"*50)        

        # Get video path from kwargs
        video = kwargs.get("video")
        if video is None:
            raise ValueError("Missing required 'video' parameter in kwargs")

        video_path = self._resolve_video_path(video)

        # Pre-compute video metadata
        try:
            duration, fps = _get_video_duration_and_fps(video_path)
        except Exception as e:
            raise ValueError(f"Failed to read video metadata from {video_path}: {e}") from e

        self._instance_dict[instance_id] = {
            "video_path": video_path,
            "duration": duration,
            "fps": fps,
            "response": "",
            "reward": 0.0,
        }
        logger.info(
            f"Created VideoCropTool instance {instance_id}: "
            f"path={video_path}, duration={duration:.2f}s, fps={fps:.2f}"
        )
        return instance_id, ToolResponse()

    def _validate_time_range(
        self, start_time: float, end_time: float, duration: float
    ) -> tuple[bool, Optional[str]]:
        """Validate the start_time and end_time parameters.

        Returns:
            Tuple of (is_valid, error_message). error_message is None when valid.
        """
        if start_time < 0:
            return False, f"start_time ({start_time}s) must be >= 0."
        if end_time <= start_time:
            return False, f"end_time ({end_time}s) must be greater than start_time ({start_time}s)."
        if duration > 0 and start_time >= duration:
            return False, (
                f"start_time ({start_time}s) is beyond the video duration ({duration:.2f}s)."
            )
        if duration > 0 and end_time >= duration:
            return False, (
                f"end_time ({end_time}s) is beyond the video duration ({duration:.2f}s)."
            )
        return True, None

    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        """Execute the video crop operation.

        Extracts frames from the video segment between ``start_time`` and
        ``end_time`` (in seconds).  Frames are sampled at ``self.crop_fps``;
        when that would exceed ``self.max_crop_frames``, exactly
        ``max_crop_frames`` frames are uniformly sampled instead.
        The frames are returned as PIL Images inside ``ToolResponse(image=[...])``.

        Args:
            instance_id: The instance id previously returned by ``create()``.
            parameters: Dict containing:
                - start_time (float): Start time in seconds.
                - end_time (float): End time in seconds.

        Returns:
            Tuple of (ToolResponse with extracted frame images, reward, metrics dict).
        """
        start_time = parameters.get("start_time")
        end_time = parameters.get("end_time")

        # return (
        #     ToolResponse(text=f"[Debug] Only text tool response."),
        #     -0.5,
        #     {"success": False},
        # )

        instance_data = self._instance_dict[instance_id]
        video_path: str = instance_data["video_path"]
        duration: float = instance_data["duration"]
        fps: float = instance_data["fps"]

        # --- parameter presence check ---
        if start_time is None or end_time is None:
            return (
                ToolResponse(text="Error: Both 'start_time' and 'end_time' parameters are required."),
                -0.5,
                {"success": False},
            )

        try:
            start_time = float(start_time)
            end_time = float(end_time)
        except (TypeError, ValueError) as e:
            return (
                ToolResponse(text=f"Error: start_time and end_time must be numbers. {e}"),
                -0.5,
                {"success": False},
            )

        # start_time = duration + 1
        # end_time = duration + 3

        # print("+"*50)
        # print(f"instance_id: {instance_id}")
        # print(f"start_time: {start_time}")
        # print(f"end_time: {end_time}")
        # print(f"duration: {duration}")
        # print(f"fps: {fps}")
        # print("+"*50)

        # --- validate time range ---
        is_valid, error_msg = self._validate_time_range(start_time, end_time, duration)
        if not is_valid:
            logger.warning(f"VideoCropTool validation failed: {error_msg}")
            return (
                ToolResponse(text=f"Error: {error_msg}"),
                -0.5,
                {"success": False},
            )

        try:
            frames = await asyncio.wait_for(
                self.execution_pool.execute.remote(
                    _extract_frames_from_video,
                    video_path,
                    start_time,
                    end_time,
                    self.crop_fps,
                    self.max_crop_frames,
                    self.max_frame_width,
                    self.max_frame_height,
                ),
                timeout=self.timeout,
            )
            if frames is None:
                frames = []

            cropped_duration = end_time - start_time
            num_frames = len(frames)
            logger.info(
                f"Extracted {num_frames} frames from video: {start_time:.2f}s - {end_time:.2f}s "
                f"({cropped_duration:.2f}s), crop_fps={self.crop_fps}, max_crop_frames={self.max_crop_frames}"
            )

            if num_frames == 0:
                return (
                    ToolResponse(text="Error: No frames could be extracted from the specified time range."),
                    -0.5,
                    {"success": False},
                )
        except asyncio.TimeoutError:
            logger.error(
                f"Video frame extraction timed out after {self.timeout}s: "
                f"{video_path} [{start_time:.2f}s, {end_time:.2f}s]"
            )
            return (
                ToolResponse(
                    text=f"Error: Video frame extraction timed out after {self.timeout}s. "
                    f"Try a shorter time range.",
                ),
                -0.5,
                {"success": False, "timeout": True},
            )
        except Exception as e:
            logger.error(f"Error processing video crop: {e}")
            return (
                ToolResponse(text=f"Error processing video crop: {e}"),
                -0.5,
                {"success": False},
            )

        response_text = (
            f"Cropped video segment from {start_time:.2f}s to {end_time:.2f}s "
            f"(duration: {cropped_duration:.2f}s, extracted {num_frames} frames)."
        )

        return (
            ToolResponse(
                image=frames,
                text=response_text,
            ),
            0.0,
            {
                "success": True,
                "start_time": start_time,
                "end_time": end_time,
                "cropped_duration": cropped_duration,
                "num_frames": num_frames,
            },
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        """Release the tool instance."""
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]


def main():
    """CLI entry point for testing video frame extraction.

    Usage:
        python -m verl.tools.video_crop_tool <video_path> <start_time> <end_time> \
            [--output_dir OUTPUT_DIR] [--crop_fps CROP_FPS] [--max_crop_frames MAX_CROP_FRAMES]

    Examples:
        python -m verl.tools.video_crop_tool /data/video.mp4 1.0 5.0
        python -m verl.tools.video_crop_tool /data/video.mp4 0 10 --crop_fps 4 --max_crop_frames 16 --output_dir ./frames
    """

    video_path = ""
    start_time = 8
    end_time = 20
    output_dir = ""
    crop_fps = 2.0
    max_crop_frames = 16

    # Validate video path
    if not os.path.isfile(video_path):
        print(f"Error: Video file not found: {video_path}")
        return

    # Get video metadata
    duration, fps = _get_video_duration_and_fps(video_path)
    print(f"Video: {video_path}")
    print(f"  Duration: {duration:.2f}s, FPS: {fps:.2f}")
    print(f"  Crop range: {start_time:.2f}s - {end_time:.2f}s")
    print(f"  crop_fps={crop_fps}, max_crop_frames={max_crop_frames}")

    # Extract frames
    frames = _extract_frames_from_video(
        video_path,
        start_time,
        end_time,
        crop_fps=crop_fps,
        max_crop_frames=max_crop_frames,
        max_frame_width=448,
        max_frame_height=448,
    )
    print(f"  Extracted {len(frames)} frames.")

    if not frames:
        print("No frames extracted. Check your time range and video file.")
        return

    # Save frames
    os.makedirs(output_dir, exist_ok=True)
    for i, img in enumerate(frames):
        # Compute approximate timestamp for the filename
        crop_duration = end_time - start_time
        num = len(frames)
        if num <= 1:
            ts = start_time
        else:
            ts = start_time + i * crop_duration / (num - 1)
        filename = f"frame_{i:04d}_t{ts:.3f}s.png"
        save_path = os.path.join(output_dir, filename)
        img.save(save_path)
        print(f"  Saved: {save_path}  (size: {img.size[0]}x{img.size[1]})")

    print(f"\nDone. {len(frames)} frames saved to {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    main()
