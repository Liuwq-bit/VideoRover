# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""Local evaluation arguments and serialization of tool images."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from uuid import uuid4

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.env import load_env_file  # noqa: E402
from utils.tools import _resize_frame_to_fit, run_tool  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = EVAL_DIR / "outputs"


def config_parser() -> argparse.ArgumentParser:
    # Read the selected file before constructing argparse defaults.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--env-file", help="Private config file (default: VIDEOROVER_ENV_FILE or repository .env).")
    args, _ = parser.parse_known_args()
    load_env_file(args.env_file)
    return parser


def _sample_timestamps(
    start_time: float,
    end_time: float,
    crop_fps: float,
    max_frames: int,
) -> list[float]:
    duration = max(0.001, end_time - start_time)
    target_count = max(1, min(int(duration * crop_fps + 0.999), max_frames))
    if target_count == 1:
        return [start_time + duration / 2.0]
    return [start_time + i * duration / (target_count - 1) for i in range(target_count)]


def _extract_frames_with_decord(
    video_path: str,
    start_time: float,
    end_time: float,
    crop_fps: float,
    max_frames: int,
    max_width: int,
    max_height: int,
) -> list[Image.Image]:
    import decord

    reader = decord.VideoReader(video_path)
    frame_count = len(reader)
    native_fps = float(reader.get_avg_fps())
    if frame_count <= 0 or native_fps <= 0:
        raise ValueError("decord returned invalid video metadata")
    timestamps = _sample_timestamps(start_time, end_time, crop_fps, max_frames)
    indices = [max(0, min(frame_count - 1, int(round(timestamp * native_fps)))) for timestamp in timestamps]
    arrays = reader.get_batch(indices).asnumpy()
    return [_resize_frame_to_fit(Image.fromarray(array).convert("RGB"), max_width, max_height) for array in arrays]


def _save_frames(images: list, directory: Path) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    prefix = uuid4().hex
    paths = []
    for index, image in enumerate(images):
        path = directory / f"{prefix}_{index:03}.png"
        image.save(path)
        paths.append(str(path))
    return paths


async def execute_tool_call(call: dict, video: str, question: str, directory: Path) -> tuple[str, list[str], bool]:
    result = await run_tool(
        call["name"], call.get("arguments", {}), video=video, goal=question, crop_extractor=_extract_frames_with_decord
    )
    paths = await asyncio.to_thread(_save_frames, result.images, directory) if result.images else []
    return result.text, paths, result.metrics["success"]
