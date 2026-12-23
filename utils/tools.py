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
"""Shared VideoRover tool execution for RL rollouts and local evaluation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field
from functools import cache
from math import ceil
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests
import yaml

from .env import ROOT, load_env_file

logger = logging.getLogger(__name__)


def _split_env_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in re.split(r"[,;\s]+", value) if item.strip()]


def _cache_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_local_url(url: str) -> bool:
    host = re.sub(r"^https?://", "", url).split("/", 1)[0].split(":", 1)[0]
    return host in {"localhost", "127.0.0.1", "0.0.0.0"} or host.startswith(("10.", "192.168."))


def _format_search_items(items: list[Any], query: str, max_urls: int = 10) -> str:
    rows: list[str] = []
    for idx, item in enumerate(items[:max_urls], 1):
        title = item.get("title", "Untitled") if isinstance(item, dict) else "Untitled"
        url = item.get("link", "") if isinstance(item, dict) else ""
        snippet = (item.get("snippet", "") if isinstance(item, dict) else "").strip()
        date = item.get("date") if isinstance(item, dict) else None
        row = f"{idx}. [{title}]({url})"
        if date:
            row += f"\n   Date published: {date}"
        if snippet:
            row += f"\n   {snippet}"
        rows.append(row)
    if not rows:
        return f"No search results found for '{query}'"
    return f"Search for '{query}' returned {len(rows)} results:\n\n" + "\n\n".join(rows)


def _strip_think_and_codeblock(text: str) -> str:
    cleaned = (text or "").strip()
    think_end = cleaned.rfind("</think>")
    if think_end >= 0:
        cleaned = cleaned[think_end + len("</think>") :].strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:].strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()
    return cleaned


def _extract_urls_from_text(text: str, max_urls: int = 3) -> list[str]:
    urls = re.findall(r"\[[^\]]*?\]\((https?://[^\s\)]+)\)", text or "")
    if not urls:
        urls = re.findall(r"https?://[^\s\)]+", text or "")
    deduped: list[str] = []
    for url in urls:
        if url not in deduped:
            deduped.append(url)
    return deduped[:max_urls]


def _upload_to_oss(image_path: str) -> tuple[str | None, str]:
    try:
        import oss2
    except Exception as exc:
        return None, f"oss2 is not installed or cannot be imported: {exc}"

    access_key_id = os.getenv("OSS_ACCESS_KEY_ID")
    access_key_secret = os.getenv("OSS_ACCESS_KEY_SECRET")
    endpoint = os.getenv("OSS_ENDPOINT")
    bucket_name = os.getenv("OSS_BUCKET_NAME")
    missing = [
        name
        for name, value in {
            "OSS_ACCESS_KEY_ID": access_key_id,
            "OSS_ACCESS_KEY_SECRET": access_key_secret,
            "OSS_ENDPOINT": endpoint,
            "OSS_BUCKET_NAME": bucket_name,
        }.items()
        if not value
    ]
    if missing:
        return None, f"missing environment variables: {', '.join(missing)}"

    try:
        auth = oss2.Auth(access_key_id, access_key_secret)
        oss_proxy = os.getenv("OSS_PROXY", "").strip()
        proxies = {"http": oss_proxy, "https": oss_proxy} if oss_proxy and oss_proxy.lower() != "none" else None
        bucket = oss2.Bucket(auth, endpoint, bucket_name, proxies=proxies)
        object_name = f"videorover_{uuid4().hex}_{os.path.basename(image_path)}"
        with open(image_path, "rb") as f:
            bucket.put_object(object_name, f)
        endpoint_host = endpoint.replace("https://", "").replace("http://", "")
        return f"https://{bucket_name}.{endpoint_host}/{object_name}", ""
    except Exception as exc:
        return None, f"OSS upload exception: {type(exc).__name__}: {exc}"


def _image_search_has_no_results(text: str) -> bool:
    lowered = (text or "").lower()
    no_result_markers = [
        "[imagesearch] no search results",
        "no image search results",
        "no search results",
        "serp_api_key is required",
        "failed to upload image",
        "search failed",
        "search returned http",
    ]
    return any(marker in lowered for marker in no_result_markers)


def _get_video_duration_and_fps(video_path: str) -> tuple[float, float]:
    import av

    with av.open(video_path) as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            raise ValueError(f"No video stream found in {video_path}")
        fps = float(stream.average_rate) if stream.average_rate else 24.0
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = float(container.duration) / 1_000_000.0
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
) -> list[Any]:
    import av

    duration = max(0.001, end_time - start_time)
    frames_at_crop_fps = max(1, int(ceil(duration * crop_fps)))
    target_count = min(frames_at_crop_fps, max_crop_frames)
    if target_count == 1:
        target_timestamps = [start_time + duration / 2.0]
    else:
        target_timestamps = [start_time + i * duration / (target_count - 1) for i in range(target_count)]

    selected_frames: list[Any] = []
    target_index = 0
    previous_frame = None
    previous_time: float | None = None
    with av.open(video_path) as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            return []
        container.seek(max(0, int((start_time - 1.0) * 1_000_000)))
        for packet in container.demux(stream):
            for frame in packet.decode():
                if frame.pts is None:
                    continue
                frame_time = float(frame.pts * stream.time_base)
                if frame_time < start_time - 1e-6:
                    continue

                # Once the current frame reaches a target timestamp, its nearest
                # frame must be either the current frame or the immediately
                # preceding frame. Convert only the selected frame to PIL so a
                # long crop never retains every decoded frame in memory.
                while target_index < target_count and frame_time >= target_timestamps[target_index]:
                    target_time = target_timestamps[target_index]
                    if previous_frame is None or previous_time is None:
                        nearest_frame = frame
                    elif abs(frame_time - target_time) < abs(previous_time - target_time):
                        nearest_frame = frame
                    else:
                        # Match min(candidates, ...) tie-breaking: prefer the
                        # earlier frame when both frames are equally close.
                        nearest_frame = previous_frame
                    selected_frames.append(
                        _resize_frame_to_fit(nearest_frame.to_image(), max_frame_width, max_frame_height)
                    )
                    target_index += 1

                if target_index >= target_count:
                    break

                previous_frame = frame
                previous_time = frame_time
            if target_index >= target_count:
                break

    if target_index == 0 and previous_frame is None:
        return []

    # If decoding ends before the last target timestamp, the final decoded
    # frame is the closest available frame for every remaining target.
    if target_index < target_count and previous_frame is not None:
        final_image = _resize_frame_to_fit(previous_frame.to_image(), max_frame_width, max_frame_height)
        selected_frames.extend([final_image] * (target_count - target_index))

    return selected_frames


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


@cache
def _crop_config() -> dict:
    path = ROOT / "utils/videorover_tool_config.yaml"
    with path.open(encoding="utf-8") as stream:
        return next(
            tool["config"]
            for tool in yaml.safe_load(stream)["tools"]
            if tool["tool_schema"]["function"]["name"] == "crop_video"
        )


def _cache_dir() -> Path:
    load_env_file()
    cache_dir = Path(os.getenv("SEARCH_CACHE_DIR") or ROOT / ".search_cache")
    if not cache_dir.is_absolute():
        cache_dir = Path.cwd() / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _cache_get(namespace: str, key: str) -> str | None:
    path = _cache_dir() / namespace / f"{key}.json"
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(obj, dict):
        if "result" in obj:
            return str(obj["result"])
        if "content" in obj:
            return str(obj["content"])
    return None


def _cache_set(namespace: str, key: str, original_input: str, result: str) -> None:
    path = _cache_dir() / namespace / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"input": original_input, "result": result, "created_at": time.time()}
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _requests_proxies() -> dict[str, str | None] | None:
    load_env_file()
    proxy = os.getenv("TOOL_HTTPS_PROXY")
    if proxy is None:
        return None
    proxy = proxy.strip()
    if not proxy or proxy.lower() == "none":
        return {"http": None, "https": None}
    return {"http": proxy, "https": proxy}


def _proxies_for_url(url: str) -> dict[str, str | None] | None:
    if _is_local_url(url):
        return {"http": None, "https": None}
    return _requests_proxies()


async def _run_blocking(func):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, func)


async def _request_with_retries(send, retries: int = 3):
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            return await _run_blocking(send)
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                await asyncio.sleep(1.0 * (2**attempt))
    raise last_error  # type: ignore[misc]


async def _text_search_impl(query: str | list[str]) -> str:
    load_env_file()
    api_key = os.getenv("SERP_API_KEY")
    if not api_key:
        return (
            f"[Search - API Key Required]\n\n"
            f"To enable web search, set SERP_API_KEY.\n"
            f"Placeholder results for '{query}'."
        )

    queries = [query] if isinstance(query, str) else query
    results: list[str] = []
    for q in queries:
        q = str(q)
        key = _cache_key(q)
        cached = _cache_get("text_search", key)
        if cached:
            results.append(cached)
            continue

        search_url = os.getenv("TEXT_SEARCH_URL", "https://google.serper.dev/search")
        is_serper = "serper.dev" in search_url
        proxies = _requests_proxies()
        if is_serper:
            headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}

            def send():
                return requests.post(
                    search_url,
                    headers=headers,
                    json={"q": q, "hl": "en", "gl": "us"},
                    timeout=60,
                    proxies=proxies,
                )
        else:
            params = {"engine": "google", "q": q, "hl": "en", "gl": "us", "api_key": api_key}

            def send():
                return requests.get(search_url, params=params, timeout=60, proxies=proxies)

        try:
            resp = await _request_with_retries(send)
            if resp.status_code in (401, 402, 403, 429):
                content = f"Search API error {resp.status_code} for '{q}': {resp.text[:200]}"
            elif resp.status_code != 200:
                content = f"Search returned HTTP {resp.status_code} for '{q}'\n{resp.text[:500]}"
            else:
                data = resp.json()
                items = data.get("organic") or data.get("organic_results") or []
                content = _format_search_items(items, q)
        except Exception as exc:
            content = f"Search request failed for '{q}': {exc}"

        _cache_set("text_search", key, q, content)
        results.append(content)

    return "\n=======\n".join(results)


async def _fetch_reader_content(url: str) -> str | None:
    key = _cache_key(url)
    cached = _cache_get("text_visit", key)
    if cached:
        try:
            payload = json.loads(cached)
            if isinstance(payload, dict):
                return str(payload.get("content", ""))
        except json.JSONDecodeError:
            return cached

    load_env_file()
    api_key = os.getenv("JINA_API_KEY", "").strip()
    if not api_key:
        return None

    reader_url = os.getenv("READER_URL", "https://r.jina.ai")
    reader_timeout = 10
    proxies = _requests_proxies()
    headers = {"Authorization": api_key}

    def send():
        return requests.post(reader_url, headers=headers, data={"url": url}, timeout=reader_timeout, proxies=proxies)

    try:
        resp = await asyncio.wait_for(_run_blocking(send), timeout=reader_timeout)
    except (asyncio.TimeoutError, requests.RequestException):
        return None

    if resp.status_code != 200 or not resp.text.strip():
        return None

    cached_payload = json.dumps(
        {"content": resp.text, "description": "", "meta": {"provider": "jina", "url": url}},
        ensure_ascii=False,
    )
    _cache_set("text_visit", key, url, cached_payload)
    return resp.text


async def _summarize_with_extract(content: str, goal: str) -> dict[str, str] | None:
    raw_urls = _split_env_list(os.getenv("EXTRACT_URL"))
    if not raw_urls:
        return None
    url = random.choice(raw_urls)
    if not re.search(r"/v1/chat/completions/?$", url):
        url = f"{url.rstrip('/')}/v1/chat/completions"

    truncated = content[:50000] + "\n[Content truncated]" if len(content) > 50000 else content
    prompt = (
        "Please process the following webpage content and user goal to extract relevant information:\n\n"
        f"## Webpage Content\n{truncated}\n\n"
        f"## User Goal\n{goal or 'N/A'}\n\n"
        "Return a valid JSON object only with keys rational, evidence, summary. "
        "Keep evidence and summary concise and directly relevant."
    )
    payload = {
        "model": os.getenv("EXTRACT_MODEL", "Qwen3-VL-30B-A3B-Instruct"),
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": int(os.getenv("EXTRACT_MAX_TOKENS", "4096")),
        "temperature": 0.1,
    }

    def send():
        return requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=120,
            proxies=_proxies_for_url(url),
        )

    try:
        resp = await _request_with_retries(send)
        if resp.status_code != 200:
            return None
        response_payload = resp.json()
        choices = response_payload.get("choices") if isinstance(response_payload, dict) else None
        raw_content = ""
        if isinstance(choices, list) and choices:
            first = choices[0] or {}
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict):
                    raw_content = str(message.get("content", ""))
                elif first.get("text"):
                    raw_content = str(first.get("text", ""))
        cleaned = _strip_think_and_codeblock(raw_content)
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return {
                "rational": str(parsed.get("rational", "")),
                "evidence": str(parsed.get("evidence", "")),
                "summary": str(parsed.get("summary", "")),
            }
    except Exception:
        return None
    return None


async def _visit_impl(url: str | list[str], goal: str = "") -> str:
    urls = [url] if isinstance(url, str) else list(url)
    urls = [u for u in urls if isinstance(u, str) and u.startswith(("http://", "https://"))][:5]
    if not urls:
        return "[Visit] No valid URL provided"

    async def handle(i: int, target: str) -> str:
        content = await _fetch_reader_content(target)
        if not content:
            return (
                f"[{i}] The useful information in {target} for user goal {goal or 'N/A'} as follows:\n\n"
                "Evidence in page:\nUnable to fetch webpage content.\n\n"
                "Summary:\nUnable to retrieve webpage content. Please check the link or try again later.\n\n"
            )
        summary = await _summarize_with_extract(content, goal)
        if summary:
            evidence = summary.get("evidence") or content[:3000]
            summary_text = summary.get("summary") or ""
        else:
            evidence = content[:3000] + ("..." if len(content) > 3000 else "")
            summary_text = "Summary service unavailable. Returning raw content."
        return (
            f"[{i}] The useful information in {target} for user goal {goal or 'N/A'} as follows:\n\n"
            f"Evidence in page:\n{evidence}\n\n"
            f"Summary:\n{summary_text}\n\n"
        )

    parts = await asyncio.gather(*(handle(i, u) for i, u in enumerate(urls, 1)), return_exceptions=True)
    return "\n\n=======\n\n".join(str(part) for part in parts)


def _extract_frame_at(video_path: str, timestamp: float):
    import av

    path = video_path.removeprefix("file://")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Video file not found: {path}")

    target = max(0.0, float(timestamp))
    candidates: list[tuple[float, Any]] = []
    with av.open(path) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            raise ValueError(f"No video stream found in {path}")
        container.seek(max(0, int((target - 1.0) * 1_000_000)))
        for packet in container.demux(stream):
            for frame in packet.decode():
                if frame.pts is None:
                    continue
                frame_time = float(frame.pts * stream.time_base)
                if frame_time < target - 1.0:
                    continue
                candidates.append((frame_time, frame.to_image()))
                if frame_time >= target + 1.0:
                    break
            if candidates and candidates[-1][0] >= target + 1.0:
                break
    if not candidates:
        raise ValueError(f"Could not extract frame at {timestamp}s from {path}")
    return min(candidates, key=lambda item: abs(item[0] - target))[1]


async def _image_search_impl(video_path: str, timestamp: float, goal: str, run_visual) -> tuple[str, Any | None]:
    load_env_file()
    final_cache_key = _cache_key(f"{video_path}|{float(timestamp):.3f}|{goal}")

    frame_cache_dir = _cache_dir() / "image_search_frames"
    frame_cache_dir.mkdir(parents=True, exist_ok=True)
    frame_path = frame_cache_dir / f"frame_t{float(timestamp):.3f}_{uuid4().hex[:8]}.png"

    try:
        frame = await run_visual(_extract_frame_at, video_path, timestamp)
        if frame is None:
            raise ValueError("frame extraction returned no image")
        await _run_blocking(lambda: frame.save(frame_path))
    except Exception as exc:
        result = f"Error: Could not extract frame at {timestamp}s: {exc}"
        _cache_set("image_search_result", final_cache_key, f"{video_path}|{timestamp}|{goal}", result)
        return result, None

    cached_result = _cache_get("image_search_result", final_cache_key)
    if cached_result:
        return cached_result, frame

    oss_url, upload_error = await _run_blocking(lambda: _upload_to_oss(str(frame_path)))
    if not oss_url:
        result = f"[ImageSearch] Failed to upload image: {frame_path}. {upload_error}"
        _cache_set("image_search_result", final_cache_key, f"{video_path}|{timestamp}|{goal}", result)
        return result, frame

    api_key = os.getenv("SERP_API_KEY")
    if not api_key:
        result = "[ImageSearch] SERP_API_KEY is required for image search."
        _cache_set("image_search_result", final_cache_key, f"{video_path}|{timestamp}|{goal}", result)
        return result, frame

    cached = _cache_get("image_search", _cache_key(oss_url))
    if cached:
        try:
            cached_items = json.loads(cached)
            if isinstance(cached_items, list):
                urls = [item.get("link", "") for item in cached_items if isinstance(item, dict)]
                urls = [item for item in urls if item][:3]
                if urls:
                    return await _visit_impl(urls, goal=goal), frame
        except json.JSONDecodeError:
            pass

    search_url = os.getenv("IMAGE_SEARCH_URL", "https://serpapi.com/search")
    is_serper = "serper.dev" in search_url
    proxies = _requests_proxies()
    if is_serper:
        headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}

        def send():
            return requests.post(search_url, headers=headers, json={"url": oss_url}, timeout=60, proxies=proxies)
    else:
        params = {"engine": "google_lens", "url": oss_url, "api_key": api_key}

        def send():
            return requests.get(search_url, params=params, timeout=60, proxies=proxies)

    try:
        resp = await _request_with_retries(send)
        if resp.status_code != 200:
            result = f"[ImageSearch] Search returned HTTP {resp.status_code}: {resp.text[:300]}"
            _cache_set("image_search_result", final_cache_key, f"{video_path}|{timestamp}|{goal}", result)
            return result, frame
        data = resp.json()
        items = data.get("visual_matches") or data.get("organic") or []
        _cache_set("image_search", _cache_key(oss_url), oss_url, json.dumps(items[:3], ensure_ascii=False))
    except Exception as exc:
        result = f"[ImageSearch] Search failed: {exc}"
        _cache_set("image_search_result", final_cache_key, f"{video_path}|{timestamp}|{goal}", result)
        return result, frame

    urls = [item.get("link", "") for item in items[:3] if isinstance(item, dict) and item.get("link")]
    if not urls:
        result = f"[ImageSearch] No search results for image frame at {timestamp}s."
    else:
        result = await _visit_impl(urls, goal=goal)
    _cache_set("image_search_result", final_cache_key, f"{video_path}|{timestamp}|{goal}", result)
    return result, frame


def _resolve_video_path(video: str) -> str:
    path = str(video or "").removeprefix("file://")
    if not os.path.isfile(path):
        raise ValueError(f"Video file not found: {path} (original input: {video})")
    return path


@dataclass
class ToolResult:
    text: str
    images: list[Any] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=lambda: {"success": True})


def _failure(name: str, reason: str, **metrics) -> ToolResult:
    return ToolResult(f"{name} tool execution failed: {reason}", metrics={"success": False, **metrics})


async def _crop_video(video, duration, args, config, run_visual, crop_extractor) -> ToolResult:
    try:
        start = float(args.get("start_time"))
        end = float(args.get("end_time"))
    except (TypeError, ValueError) as exc:
        return _failure("crop_video", f"start_time and end_time must be numbers. {exc}")
    if start < 0:
        return _failure("crop_video", f"start_time ({start}s) must be >= 0.")
    if duration > 0:
        if start >= duration:
            return _failure("crop_video", f"start_time ({start}s) is beyond the video duration ({duration:.2f}s).")
        end = min(end, duration)
    if end <= start:
        return _failure("crop_video", f"end_time ({end}s) must be greater than start_time ({start}s).")

    cfg = _crop_config() if config is None else config
    timeout = float(cfg.get("timeout", 60))
    try:
        frames = await asyncio.wait_for(
            run_visual(
                crop_extractor,
                video,
                start,
                end,
                float(cfg.get("crop_fps", 2.0)),
                int(cfg.get("max_crop_frames", 32)),
                int(cfg.get("max_frame_width", 448)),
                int(cfg.get("max_frame_height", 448)),
            ),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        return _failure(
            "crop_video",
            f"Video frame extraction timed out after {timeout:.0f}s. Try a shorter time range.",
            timeout=True,
        )
    except Exception as exc:
        return _failure("crop_video", f"Error processing video crop: {exc}")
    if not frames:
        return _failure("crop_video", "No frames could be extracted from the specified time range.")
    return ToolResult(
        f"crop_video tool execution successful: Extracted {len(frames)} frames from {start:.1f}s to {end:.1f}s.",
        frames,
        {
            "success": True,
            "start_time": start,
            "end_time": end,
            "cropped_duration": end - start,
            "num_frames": len(frames),
        },
    )


def execute_visual(fn, *args, **kwargs):
    """Use the same frame extraction failure handling on Ray and local workers."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        logger.warning("Error when executing VIDEOROVER visual processing: %s", exc)
        return None


async def _local_visual(fn, *args):
    return await asyncio.to_thread(execute_visual, fn, *args)


async def run_tool(
    name: str,
    args: dict,
    *,
    video: str = "",
    duration: float | None = None,
    goal: str = "",
    config: dict | None = None,
    run_visual=_local_visual,
    crop_extractor=_extract_frames_from_video,
) -> ToolResult:
    """Execute one call. The caller supplies the visual executor and handles image serialization."""
    if not isinstance(args, dict):
        raise ValueError(f"Tool arguments must be a JSON object, got {type(args).__name__}")
    if name == "text_search":
        query = args.get("query")
        if query is None:
            query = args.get("queries")
        result = await _text_search_impl(query or "")
    elif name == "visit":
        urls = args.get("url", [])
        if isinstance(urls, str):
            urls = [urls]
        if not urls:
            urls = args.get("urls") or _extract_urls_from_text(json.dumps(args, ensure_ascii=False))
        result = await _visit_impl(urls, str(args.get("goal", "")))
    elif name in ("crop_video", "image_search"):
        if name == "image_search" and not video:
            video = str(args.get("video") or "")
            duration = 0.0
        if not video:
            return _failure(name, "missing video path.")
        if duration is None:
            video, duration = await video_info(video)
        if name == "crop_video":
            return await _crop_video(video, duration, args, config, run_visual, crop_extractor)
        try:
            timestamp = float(args.get("timestamp", 0.0))
        except (TypeError, ValueError) as exc:
            return _failure(name, f"timestamp must be a number. {exc}")
        if timestamp < 0:
            return _failure(name, f"timestamp ({timestamp}s) must be >= 0.")
        if duration > 0 and timestamp >= duration:
            return _failure(name, f"timestamp ({timestamp}s) is beyond the video duration ({duration:.2f}s).")
        result, frame = await _image_search_impl(video, timestamp, str(args.get("goal") or goal), run_visual)
        if frame is None:
            return ToolResult(f"image_search tool execution failed:\n{result}", metrics={"success": False})
        if _image_search_has_no_results(result):
            return ToolResult("No image search results.", [frame])
        return ToolResult(f"image_search tool execution successful:\n{result}", [frame])
    else:
        raise ValueError(f"Unknown tool name: {name}")
    return ToolResult(f"{name} tool execution successful:\n{result}")


async def video_info(video: str) -> tuple[str, float]:
    path = _resolve_video_path(video)
    duration, _ = await asyncio.to_thread(_get_video_duration_and_fps, path)
    return path, duration
