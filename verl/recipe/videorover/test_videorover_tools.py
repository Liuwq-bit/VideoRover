#!/usr/bin/env python3
"""Smoke-test VIDEOROVER tools from the current verl_qwen3vl project.

Run from the repository root on the server:

    python recipe/videorover/test_videorover_tools.py --tool all --video /path/to/video.mp4

The script reads `.env` from the current project root and uses `.search_cache`
through the tool implementations.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_env(path: Path) -> None:
    if not path.exists():
        print(f"[ENV] not found: {path}")
        return
    loaded = 0
    with path.open(encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
                loaded += 1
    print(f"[ENV] loaded {loaded} vars from {path}")


def preview(value: Any, limit: int = 2000) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def split_env_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in re.split(r"[,;\s]+", value) if item.strip()]


def normalize_chat_url(url: str) -> str:
    if re.search(r"/v1/chat/completions/?$", url):
        return url
    return f"{url.rstrip('/')}/v1/chat/completions"


def is_local_url(url: str) -> bool:
    host = re.sub(r"^https?://", "", url).split("/", 1)[0].split(":", 1)[0]
    return host in {"localhost", "127.0.0.1", "0.0.0.0"} or host.startswith(("10.", "192.168."))


def proxies_for_url(url: str) -> dict[str, str | None] | None:
    if is_local_url(url):
        return {"http": None, "https": None}
    proxy = os.environ.get("TOOL_HTTPS_PROXY")
    if proxy is None:
        return None
    proxy = proxy.strip()
    if not proxy or proxy.lower() == "none":
        return {"http": None, "https": None}
    return {"http": proxy, "https": proxy}


def judge_proxies_for_url(url: str) -> dict[str, str | None] | None:
    if is_local_url(url):
        return {"http": None, "https": None}
    proxy = os.environ.get("JUDGE_PROXY") or os.environ.get("OSS_PROXY")
    if proxy is None:
        return None
    proxy = proxy.strip()
    if not proxy or proxy.lower() == "none":
        return {"http": None, "https": None}
    return {"http": proxy, "https": proxy}


def strip_think_and_codeblock(text: str) -> str:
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


def extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = strip_think_and_codeblock(text)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


SYSTEM_MESSAGE = """You are an expert answer evaluator with strong analytical capabilities.
Your role is to carefully analyze and compare answers using a systematic evaluation framework.
You should apply critical thinking to determine correctness based on semantic equivalence and factual accuracy,
rather than relying solely on exact textual matching. Always provide clear, detailed reasoning for your judgments."""


def get_judge_prompt(question: str, standard_answer: str, model_answer: str) -> str:
    return f"""You are an expert answer evaluator. Your task is to determine whether a model's answer is correct by comparing it with a standard answer.

Question: {question}

Standard Answer: {standard_answer}

Model Answer: {model_answer}

Evaluation framework:
1. Identify whether the answer is numerical, categorical, descriptive, or a combination.
2. Extract the essential information in both answers, ignoring formatting and non-essential wording.
3. Assess semantic equivalence:
   - For numerical answers, compare value, unit, precision, and representation.
   - For categorical answers, check whether they refer to the same entity or concept.
   - For descriptive answers, check whether the same key information is conveyed.
4. Check completeness. Missing critical information should make the answer incorrect.
5. Check contextual relevance to the question.

Decision principles:
- Prioritize semantic correctness over exact text matching.
- Allow reasonable variations in format, units, spelling, and expression.
- Be strict about factual accuracy and completeness.
- Distinguish related but different entities.

Output valid JSON only:
{{
  "is_correct": true/false,
  "reasoning": "Detailed reasoning in English"
}}
"""


def ensure_ray(args: argparse.Namespace) -> None:
    import ray

    if ray.is_initialized():
        print("[RAY] already initialized")
        return
    if args.ray_address:
        print(f"[RAY] init address={args.ray_address}")
        ray.init(address=args.ray_address, ignore_reinit_error=True)
        return
    try:
        print("[RAY] init address=auto")
        ray.init(address="auto", ignore_reinit_error=True)
    except Exception as exc:
        print(f"[RAY] address=auto failed: {exc}")
        print("[RAY] starting local ray runtime")
        ray.init(ignore_reinit_error=True)


def make_tool_schema(name: str):
    from verl.tools.schemas import OpenAIFunctionToolSchema

    schemas = {
        "crop_video": {
            "type": "function",
            "function": {
                "name": "crop_video",
                "description": "Crop a video segment by specifying start and end times in seconds.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start_time": {"type": "number", "description": "Start time in seconds."},
                        "end_time": {"type": "number", "description": "End time in seconds."},
                    },
                    "required": ["start_time", "end_time"],
                },
            },
        },
        "text_search": {
            "type": "function",
            "function": {
                "name": "text_search",
                "description": "Search the web.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "Search query."}},
                    "required": ["query"],
                },
            },
        },
        "image_search": {
            "type": "function",
            "function": {
                "name": "image_search",
                "description": "Search a frame from the current video.",
                "parameters": {
                    "type": "object",
                    "properties": {"timestamp": {"type": "number", "description": "Timestamp in seconds."}},
                    "required": ["timestamp"],
                },
            },
        },
        "visit": {
            "type": "function",
            "function": {
                "name": "visit",
                "description": "Visit webpages.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "array", "description": "URL or URLs to visit."},
                        "goal": {"type": "string", "description": "Goal for extraction."},
                    },
                    "required": ["url", "goal"],
                },
            },
        },
    }
    return OpenAIFunctionToolSchema.model_validate(schemas[name])


def run_extract_connectivity_test(args: argparse.Namespace) -> bool:
    import requests

    raw_urls = split_env_list(os.environ.get("EXTRACT_URL"))
    if not raw_urls:
        print("[FAILED] EXTRACT_URL is not set")
        return False

    model = args.extract_model or os.environ.get("EXTRACT_MODEL", "Qwen3-VL-30B-A3B-Instruct")
    max_tokens = int(os.environ.get("EXTRACT_MAX_TOKENS", "4096"))
    content = args.extract_content
    goal = args.extract_goal or args.goal
    prompt = (
        "Please process the following webpage content and user goal to extract relevant information:\n\n"
        f"## Webpage Content\n{content}\n\n"
        f"## User Goal\n{goal or 'N/A'}\n\n"
        "Return a valid JSON object only with keys rational, evidence, summary. "
        "Keep evidence and summary concise and directly relevant."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.1,
    }

    print(f"[EXTRACT_MODEL] {model}")
    ok = True
    for raw_url in raw_urls:
        url = normalize_chat_url(raw_url)
        print(f"\n[EXTRACT_URL] {url}")
        start = time.time()
        try:
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=args.timeout,
                proxies=proxies_for_url(url),
            )
        except Exception as exc:
            ok = False
            print(f"[FAILED] request error: {type(exc).__name__}: {exc}")
            continue

        elapsed = time.time() - start
        print(f"[HTTP] status={resp.status_code} elapsed={elapsed:.1f}s")
        if resp.status_code != 200:
            ok = False
            print(f"[FAILED] body:\n{preview(resp.text, limit=args.preview_chars)}")
            continue

        try:
            response_payload = resp.json()
        except Exception as exc:
            ok = False
            print(f"[FAILED] response is not JSON: {type(exc).__name__}: {exc}")
            print(f"[BODY]\n{preview(resp.text, limit=args.preview_chars)}")
            continue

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
        print(f"[RAW_CONTENT]\n{preview(raw_content, limit=args.preview_chars)}")

        cleaned = strip_think_and_codeblock(raw_content)
        try:
            parsed = json.loads(cleaned)
        except Exception as exc:
            ok = False
            print(f"[FAILED] model content is not valid JSON: {type(exc).__name__}: {exc}")
            continue
        missing = [key for key in ("rational", "evidence", "summary") if key not in parsed]
        if not isinstance(parsed, dict) or missing:
            ok = False
            print(f"[FAILED] parsed JSON missing keys: {missing}")
            print(f"[PARSED]\n{preview(parsed, limit=args.preview_chars)}")
            continue
        print(f"[PARSED]\n{preview(parsed, limit=args.preview_chars)}")
        print("[OK] extract model connected and returned valid tool JSON")
    return ok


def run_judge_connectivity_test(args: argparse.Namespace) -> bool:
    import requests

    base_url = os.environ.get("JUDGE_BASE_URL") or os.environ.get("LLM_BASE_URL")
    api_key = os.environ.get("JUDGE_API_KEY") or os.environ.get("LLM_API_KEY")
    if not base_url:
        print("[FAILED] JUDGE_BASE_URL or LLM_BASE_URL is not set")
        return False
    if not api_key:
        print("[FAILED] JUDGE_API_KEY or LLM_API_KEY is not set")
        return False

    url = normalize_chat_url(base_url)
    model = args.judge_model or os.environ.get("JUDGE_MODEL", "/model/DeepSeek-V3")
    max_tokens = int(os.environ.get("JUDGE_MAX_TOKENS", "500"))
    temperature = float(os.environ.get("JUDGE_TEMPERATURE", "0.1"))
    prompt = get_judge_prompt(args.judge_question, args.judge_standard_answer, args.judge_model_answer)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    print(f"[JUDGE_URL] {url}")
    print(f"[JUDGE_MODEL] {model}")
    print(f"[JUDGE_QUESTION] {args.judge_question}")
    print(f"[JUDGE_STANDARD] {args.judge_standard_answer}")
    print(f"[JUDGE_MODEL_ANSWER] {args.judge_model_answer}")
    start = time.time()
    try:
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=args.timeout,
            proxies=judge_proxies_for_url(url),
        )
    except Exception as exc:
        print(f"[FAILED] request error: {type(exc).__name__}: {exc}")
        return False

    elapsed = time.time() - start
    print(f"[HTTP] status={resp.status_code} elapsed={elapsed:.1f}s")
    if resp.status_code != 200:
        print(f"[FAILED] body:\n{preview(resp.text, limit=args.preview_chars)}")
        return False

    try:
        response_payload = resp.json()
    except Exception as exc:
        print(f"[FAILED] response is not JSON: {type(exc).__name__}: {exc}")
        print(f"[BODY]\n{preview(resp.text, limit=args.preview_chars)}")
        return False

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
    print(f"[RAW_CONTENT]\n{preview(raw_content, limit=args.preview_chars)}")

    parsed = extract_json_object(raw_content)
    if parsed is None:
        print("[FAILED] judge model content is not valid JSON")
        return False
    missing = [key for key in ("is_correct", "reasoning") if key not in parsed]
    if missing:
        print(f"[FAILED] parsed JSON missing keys: {missing}")
        print(f"[PARSED]\n{preview(parsed, limit=args.preview_chars)}")
        return False
    if not isinstance(parsed.get("is_correct"), bool):
        print("[FAILED] parsed JSON field is_correct is not boolean")
        print(f"[PARSED]\n{preview(parsed, limit=args.preview_chars)}")
        return False

    print(f"[PARSED]\n{preview(parsed, limit=args.preview_chars)}")
    print("[OK] judge model connected and returned valid reward JSON")
    return True


async def run_one(tool_name: str, args: argparse.Namespace) -> bool:
    print(f"\n=== {tool_name} ===")
    start = time.time()

    if tool_name == "extract":
        return run_extract_connectivity_test(args)
    elif tool_name == "judge":
        return run_judge_connectivity_test(args)
    elif tool_name == "crop_video":
        from verl.tools.videorover import VIDEOROVERCropVideoTool

        if not args.video:
            print("[SKIP] --video is required for crop_video")
            return True
        tool = VIDEOROVERCropVideoTool(
            config={
                "num_workers": args.tool_workers,
                "rate_limit": args.rate_limit,
                "timeout": args.timeout,
                "crop_fps": args.crop_fps,
                "max_crop_frames": args.max_crop_frames,
                "type": "native",
            },
            tool_schema=make_tool_schema("crop_video"),
        )
        instance_id, _ = await tool.create(create_kwargs={"video": args.video})
        response, reward, metrics = await tool.execute(
            instance_id,
            {"start_time": args.start_time, "end_time": args.end_time},
        )
        await tool.release(instance_id)
    elif tool_name == "text_search":
        from verl.tools.videorover import TextSearchTool

        tool = TextSearchTool(config={"type": "native"}, tool_schema=make_tool_schema("text_search"))
        instance_id, _ = await tool.create()
        response, reward, metrics = await tool.execute(instance_id, {"query": args.query})
    elif tool_name == "visit":
        from verl.tools.videorover import VisitTool

        tool = VisitTool(config={"type": "native"}, tool_schema=make_tool_schema("visit"))
        instance_id, _ = await tool.create()
        response, reward, metrics = await tool.execute(instance_id, {"url": args.url, "goal": args.goal})
    elif tool_name == "image_search":
        from verl.tools.videorover import ImageSearchTool

        if not args.video:
            print("[SKIP] --video is required for image_search")
            return True
        tool = ImageSearchTool(
            config={
                "num_workers": args.tool_workers,
                "rate_limit": args.rate_limit,
                "timeout": args.timeout,
                "type": "native",
            },
            tool_schema=make_tool_schema("image_search"),
        )
        instance_id, _ = await tool.create(create_kwargs={"video": args.video, "goal": args.goal})
        response, reward, metrics = await tool.execute(instance_id, {"timestamp": args.timestamp})
        await tool.release(instance_id)
    else:
        raise ValueError(f"Unknown tool: {tool_name}")

    elapsed = time.time() - start
    print(f"[REWARD] {reward}")
    print(f"[METRICS] {preview(metrics, limit=1000)}")
    print(f"[TEXT]\n{preview(response.text or '', limit=args.preview_chars)}")
    if response.image:
        print(f"[IMAGES] {len(response.image)} image(s)")
        first = response.image[0]
        size = getattr(first, "size", None)
        if size:
            print(f"[FIRST_IMAGE_SIZE] {size}")
    print(f"[DONE] {tool_name} elapsed={elapsed:.1f}s")
    return True


async def run_async(args: argparse.Namespace) -> int:
    load_env(Path(args.env_file) if args.env_file else REPO_ROOT / ".env")
    os.environ.setdefault("SEARCH_CACHE_DIR", str(REPO_ROOT / ".search_cache"))
    print(f"[CWD] {Path.cwd()}")
    print(f"[REPO_ROOT] {REPO_ROOT}")
    print(f"[SEARCH_CACHE_DIR] {os.environ.get('SEARCH_CACHE_DIR')}")

    tools = (
        ["extract", "judge", "crop_video", "text_search", "image_search", "visit"]
        if args.tool == "all"
        else [args.tool]
    )
    if any(name in {"crop_video", "image_search"} for name in tools):
        ensure_ray(args)

    ok = True
    for tool_name in tools:
        try:
            ok = await run_one(tool_name, args) and ok
        except Exception as exc:
            ok = False
            print(f"[FAILED] {tool_name}: {type(exc).__name__}: {exc}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-test VIDEOROVER verl tools.")
    parser.add_argument(
        "--tool",
        choices=["all", "extract", "judge", "crop_video", "text_search", "image_search", "visit"],
        default="all",
    )
    parser.add_argument("--env-file", default="", help="Defaults to <repo>/.env.")
    parser.add_argument("--ray-address", default="", help="Ray address. Empty means try auto, then local.")
    parser.add_argument("--video", default="", help="Video path for crop_video/image_search tests.")
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--end-time", type=float, default=5.0)
    parser.add_argument("--timestamp", type=float, default=1.0)
    parser.add_argument("--query", default="OpenAI official website")
    parser.add_argument("--url", nargs="+", default=["https://example.com"])
    parser.add_argument("--goal", default="summarize this page")
    parser.add_argument(
        "--extract-content",
        default="Title: Example Domain\nThis domain is for use in documentation examples without needing permission.",
    )
    parser.add_argument("--extract-goal", default="summarize this page")
    parser.add_argument("--extract-model", default="", help="Defaults to EXTRACT_MODEL.")
    parser.add_argument("--judge-question", default="What color is the sky on a clear day?")
    parser.add_argument("--judge-standard-answer", default="The sky is blue.")
    parser.add_argument("--judge-model-answer", default="Blue.")
    parser.add_argument("--judge-model", default="", help="Defaults to JUDGE_MODEL.")
    parser.add_argument("--crop-fps", type=float, default=2.0)
    parser.add_argument("--max-crop-frames", type=int, default=32)
    parser.add_argument("--tool-workers", type=int, default=4)
    parser.add_argument("--rate-limit", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--preview-chars", type=int, default=3000)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return asyncio.run(run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
