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
"""verl adapters and Ray scheduling for the shared VideoRover tools."""

from __future__ import annotations

import sys
import threading
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar
from uuid import uuid4

import ray

from .base_tool import BaseTool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.env import load_env_file  # noqa: E402
from utils.tools import execute_visual, run_tool, video_info  # noqa: E402

_VIDEOROVER_POOL_HANDLE = None

T = TypeVar("T")


class PoolMode(Enum):
    ThreadMode = 1


@ray.remote(concurrency_groups={"acquire": 1, "release": 10})
class _VIDEOROVERTokenBucketWorker:
    def __init__(self, rate_limit: int):
        self.rate_limit = rate_limit
        self.current_count = 0
        self._semaphore = threading.Semaphore(rate_limit)

    @ray.method(concurrency_group="acquire")
    def acquire(self):
        self._semaphore.acquire()
        self.current_count += 1

    @ray.method(concurrency_group="release")
    def release(self):
        self._semaphore.release()
        self.current_count -= 1

    def get_current_count(self):
        return self.current_count


class _VIDEOROVERExecutionWorker:
    def __init__(self, enable_global_rate_limit=True, rate_limit=8):
        self.rate_limit_worker = self._init_rate_limit(rate_limit) if enable_global_rate_limit else None

    def _init_rate_limit(self, rate_limit):
        return _VIDEOROVERTokenBucketWorker.options(name="videorover-tool-rate-limiter", get_if_exists=True).remote(
            rate_limit
        )

    def ping(self):
        return True

    def execute(self, fn: Callable[..., T], *args, **kwargs) -> T | None:
        if not self.rate_limit_worker:
            return execute_visual(fn, *args, **kwargs)
        ray.get(self.rate_limit_worker.acquire.remote())
        try:
            return execute_visual(fn, *args, **kwargs)
        finally:
            self.rate_limit_worker.release.remote()


def init_videorover_execution_pool(
    num_workers: int,
    enable_global_rate_limit=True,
    rate_limit=8,
    mode: PoolMode = PoolMode.ThreadMode,
):
    global _VIDEOROVER_POOL_HANDLE
    if mode != PoolMode.ThreadMode:
        raise NotImplementedError("Only thread-mode Ray execution pool is supported.")
    if _VIDEOROVER_POOL_HANDLE is None:
        _VIDEOROVER_POOL_HANDLE = (
            ray.remote(_VIDEOROVERExecutionWorker)
            .options(
                max_concurrency=num_workers,
                name="videorover-visual-pool",
                get_if_exists=True,
            )
            .remote(enable_global_rate_limit=enable_global_rate_limit, rate_limit=rate_limit)
        )
    return _VIDEOROVER_POOL_HANDLE


class _VideoRoverTool(BaseTool):
    """Adapt the shared tool result to verl's response, reward and metrics."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        load_env_file()
        super().__init__(config, tool_schema)

    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        result = await run_tool(self.name, parameters)
        return ToolResponse(text=result.text), 0.0, result.metrics


class TextSearchTool(_VideoRoverTool):
    """Text search registered through the verl tool schema."""


class VisitTool(_VideoRoverTool):
    """Webpage reading registered through the verl tool schema."""


class _VisualTool(_VideoRoverTool):
    failure_reward: float

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instance_dict: dict[str, dict[str, Any]] = {}
        self.execution_pool = init_videorover_execution_pool(
            num_workers=int(config.get("num_workers", 8)),
            enable_global_rate_limit=bool(config.get("enable_global_rate_limit", True)),
            rate_limit=int(config.get("rate_limit", 8)),
        )

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        instance_id = instance_id or str(uuid4())
        kwargs.update(kwargs.get("create_kwargs") or {})
        video = kwargs.get("video")
        if not video and self.name == "crop_video":
            raise ValueError("Missing required 'video' parameter in kwargs")
        path, duration = await video_info(str(video)) if video else ("", None)
        self._instance_dict[instance_id] = {"video": path, "duration": duration, "goal": kwargs.get("goal") or ""}
        return instance_id, ToolResponse()

    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        instance = self._instance_dict.get(instance_id, {})
        if self.name == "crop_video" and not instance:
            return (
                ToolResponse(text="crop_video tool execution failed: tool instance not found."),
                self.failure_reward,
                {"success": False},
            )
        result = await run_tool(
            self.name,
            parameters,
            video=instance.get("video", ""),
            duration=instance.get("duration"),
            goal=instance.get("goal", ""),
            config=self.config,
            run_visual=self.execution_pool.execute.remote,
        )
        reward = 0.0 if result.metrics["success"] else self.failure_reward
        response = (
            ToolResponse(text=result.text, image=result.images) if result.images else ToolResponse(text=result.text)
        )
        return response, reward, result.metrics

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)


class VIDEOROVERCropVideoTool(_VisualTool):
    failure_reward = -0.5


class ImageSearchTool(_VisualTool):
    failure_reward = -0.1
