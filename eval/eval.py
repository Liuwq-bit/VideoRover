#!/usr/bin/env python3
"""
Run VideoRover evaluation against a vLLM-deployed multimodal model.

The program executes model-emitted tool calls and records SFT-style trajectories.
The run stops a trajectory when the model repeatedly requests the same tool
with the same arguments beyond the configured limit.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from tqdm import tqdm

from tools_local import EVAL_DIR, OUTPUT_DIR, config_parser, execute_tool_call

SYSTEM_PROMPT = """You are a multimodal deep research assistant for video question answering.

Your job is to construct a rigorous video deepsearch reasoning trajectory. You must analyze the video, ground visual entities carefully, use tools to verify external facts, and answer the user's rewritten question accurately.

Core requirements:
- At the beginning, form an overall plan from the question and visible video content, then call crop_video to locate the key segment. The first assistant turn must contain the plan inside <think>, followed by a crop_video tool call.
- Every <think> must contain concrete reasoning for this exact sample: visible video clues, uncertainty, why the next tool is needed, what sub-goal the tool should verify, or how gathered evidence changes the plan.
- If a visual identity is uncertain, use image_search on a relevant frame before making a firm identity claim.
- image_search is reverse-image/web lookup, not OCR, zoom, caption extraction, or date reading. For on-screen text, production credits, dates, captions, tables, or small text, use crop_video and frame parsing.
- text_search queries must be fine-grained sub-goals using concrete video/OCR/image clues, not copies of the whole question.
- When text_search returns relevant results, call visit on the most relevant source before reasoning to a final external-fact answer.
- If visit fails, is blocked, says the page cannot verify the fact, or contradicts the current hypothesis, do not answer from search snippets. Search again or visit a better source.
- Treat tool outputs as evidence. Do not invent facts, URLs, search results, webpage content, or tool outputs.

Available tools:
1. crop_video
   <tool_call>{"name":"crop_video","arguments":{"start_time":0.0,"end_time":10.0}}</tool_call>
2. image_search
   <tool_call>{"name":"image_search","arguments":{"timestamp":12.3}}</tool_call>
3. text_search
   <tool_call>{"name":"text_search","arguments":{"query":"focused query with concrete clues"}}</tool_call>
4. visit
   Use 1 to 5 explicit URLs selected from search results according to the actual verification need.
   <tool_call>{"name":"visit","arguments":{"url":["https://example.com"],"goal":"specific fact to verify"}}</tool_call>

Output format:
- Each assistant turn must output exactly one of:
  <think>...</think><tool_call>...</tool_call>
  or
  <think>...</think><answer>...</answer>
- Never output a tool call and final answer in the same turn.
"""


TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)(?:</answer>|$)", re.DOTALL)
DEFAULT_VLLM_BASE_URLS = ",".join(f"http://127.0.0.1:{port}/v1" for port in range(8000, 8007))


def split_csv_arg(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def normalize_vllm_base_url(value: str) -> str:
    item = value.strip()
    if not item:
        return ""
    if item.isdigit():
        item = f"127.0.0.1:{item}"
    if not item.startswith(("http://", "https://")):
        item = f"http://{item}"
    if not re.search(r"/v1/?$", item):
        item = f"{item.rstrip('/')}/v1"
    return item.rstrip("/")


def resolve_vllm_base_urls(args: argparse.Namespace) -> list[str]:
    raw_urls = split_csv_arg(
        args.vllm_base_urls
        or args.vllm_base_url
        or os.getenv("VLLM_BASE_URLS")
        or os.getenv("VLLM_BASE_URL")
        or DEFAULT_VLLM_BASE_URLS
    )
    urls = [normalize_vllm_base_url(item) for item in raw_urls]
    urls = [item for item in urls if item]
    if not urls:
        raise ValueError("No vLLM endpoint configured. Set --vllm-base-urls or --vllm-base-url.")
    return urls


def normalize_assistant_content(text: str) -> str:
    content = (text or "").strip()
    if "<tool_call>" in content and "</tool_call>" not in content:
        content += "</tool_call>"
    if "<answer>" in content and "</answer>" not in content:
        content += "</answer>"
    return content


def parse_tool_call(text: str) -> dict[str, Any] | None:
    match = TOOL_CALL_RE.search(text or "")
    if not match:
        return None
    raw = match.group(1).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        obj_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not obj_match:
            return None
        try:
            parsed = json.loads(obj_match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, dict) or "name" not in parsed:
        return None
    parsed.setdefault("arguments", {})
    return parsed


def parse_answer(text: str) -> str | None:
    match = ANSWER_RE.search(text or "")
    if match:
        return match.group(1).strip()
    return None


def request_signature(call: dict) -> str:
    """Ignore formatting differences when detecting consecutive repeated requests."""
    name = call["name"]
    args = call.get("arguments", {})
    if isinstance(args, dict):
        if name == "text_search":
            args = " ".join(str(args.get("query") or args.get("queries") or "").lower().split())
        elif name == "visit":
            urls = args.get("url") or args.get("urls") or []
            if isinstance(urls, str):
                urls = [urls]
            args = sorted(str(url).split("#")[0].rstrip("/") for url in urls) if isinstance(urls, list) else urls
        elif name in ("crop_video", "image_search"):
            keys = ("start_time", "end_time") if name == "crop_video" else ("timestamp",)
            try:
                args = [float(args.get(k, 0)) for k in keys]
            except (TypeError, ValueError):
                pass
    return json.dumps([name, args], sort_keys=True)


def videodr_csv(root: Path) -> Path:
    public = root / "VideoDR.csv"
    legacy = root / "test.csv"
    return legacy if not public.exists() and legacy.is_file() else public


def read_videodr(path: Path) -> list[dict]:
    """Read the headerless public release or the older headered CSV, in annotation order."""
    from itertools import chain, islice

    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if not first:
            raise ValueError(f"Empty VideoDR file: {path}")
        header = [column.strip().lower() for column in first]
        if not {"id", "question", "answer"}.issubset(header):
            header = ["id", "question", "answer", "category", "difficulty"]
            reader = chain([first], reader)
        rows = []
        for index, values in enumerate(islice((row for row in reader if row), 100), 1):
            if len(values) != len(header):
                raise ValueError(f"{path}: unexpected columns in VideoDR record {index}")
            rows.append(dict(zip(header, values)))
        return rows


def dataset_paths(dataset: str, root: Path) -> tuple[Path, Path]:
    """Accept the published layout and the original benchmark annotation filename."""
    if dataset == "videodr":
        for folder in (root / "video", root / "videos", root):
            if (folder / "1.mp4").is_file():
                return videodr_csv(root), folder
        return videodr_csv(root), root / "video"
    annotations = root / "bench_data.jsonl"
    legacy = root / "benchmark_eval_wiki_v11.jsonl"
    if not annotations.exists() and legacy.exists():
        annotations = legacy
    return annotations, root / ("videos" if (root / "videos").is_dir() and not (root / "video").is_dir() else "video")


def load_rows(input_path: str | Path, dataset: str = "videorover-bench") -> list[dict[str, Any]]:
    """Load benchmark rows from JSONL, JSON, or the legacy CSV format."""
    path = Path(input_path).expanduser()
    suffix = path.suffix.lower()
    if dataset == "videodr" and suffix == ".csv":
        rows = read_videodr(path)
    elif suffix in {".jsonl", ".jsonlines"}:
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected a JSON object")
                rows.append(row)
    elif suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(value, list):
            rows = value
        elif isinstance(value, dict) and isinstance(value.get("data"), list):
            rows = value["data"]
        else:
            raise ValueError(f"{path}: expected a JSON list or an object containing a 'data' list")
        if not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"{path}: every JSON row must be an object")
    else:
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    if dataset == "videodr" and suffix != ".csv":
        rows = rows[:100]
    required = {"id", "question", "answer"}
    seen_ids: set[int] = set()
    for index, row in enumerate(rows, 1):
        row_missing = required - set(row)
        if row_missing:
            raise ValueError(f"Input row {index} missing required fields: {sorted(row_missing)}")
        try:
            qid = int(row["id"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Input row {index} has invalid id: {row.get('id')!r}") from exc
        if qid in seen_ids:
            raise ValueError(f"Input contains duplicate id: {qid}")
        seen_ids.add(qid)
        row["id"] = qid
    return rows


def resolve_video_path(row: dict, video_dir: Path | str) -> str:
    video_dir = Path(video_dir).expanduser()
    videos = row.get("videos") or []
    source = row.get("video_path") or (videos if isinstance(videos, str) else videos[0] if videos else "")
    if isinstance(source, dict):
        source = source.get("video", "")
    if source:
        path = Path(source).expanduser()
        for candidate in (video_dir / path.name, path):
            if candidate.is_file():
                return str(candidate.resolve())
    path = video_dir / f"{row['id']}.mp4"
    if not path.is_file():
        raise FileNotFoundError(f"Question {row['id']}: {source or path.name} not found in {video_dir}")
    return str(path.resolve())


def benchmark_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Preserve benchmark stratification, provenance, and evidence metadata."""
    fields = (
        "dataset",
        "entity",
        "source_url",
        "benchmark_id",
        "source_id",
        "duration",
        "duration_minutes",
        "length",
        "length_level",
        "difficulty",
        "topic",
        "subtopic",
        "wiki_url",
        "youtube_url",
        "evidence_url",
        "evidence_urls",
        "timestamps",
    )
    return {field: row[field] for field in fields if field in row}


def select_rows(
    rows: list[dict[str, Any]],
    ids: set[int] | None,
    start_id: int | None,
    end_id: int | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        qid = int(row["id"])
        if ids is not None and qid not in ids:
            continue
        if start_id is not None and qid < start_id:
            continue
        if end_id is not None and qid > end_id:
            continue
        selected.append(row)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)
            except json.JSONDecodeError:
                continue
    deduped: dict[int, dict[str, Any]] = {}
    for item in records:
        try:
            deduped[int(item["id"])] = item
        except Exception:
            continue
    return [deduped[key] for key in sorted(deduped)]


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def tool_messages(text: str, paths: list[str]) -> tuple[dict, dict]:
    # RL wraps tool outputs as a user turn, with all image tokens before the text.
    if len(text) > 8192:
        text = text[:4096] + "...(truncated)..." + text[-4096:]
    content = [{"type": "image", "image": path} for path in paths]
    content.append({"type": "text", "text": text})
    return (
        {"role": "user", "content": content if paths else text},
        {"role": "user", "content": "<image>" * len(paths) + text},
    )


async def get_model_name(client: Any, override: str | None = None) -> str:
    if override:
        return override
    models = await client.models.list()
    if not models.data:
        raise RuntimeError("vLLM server returned no models.")
    return models.data[0].id


async def call_vllm(
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
) -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stop=["</tool_call>", "</answer>", "<|im_end|>"],
    )
    return response.choices[0].message.content or ""


def build_latency_record(
    started_at: str,
    started_perf: float,
    model_calls: list[dict[str, Any]],
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build per-trajectory latency data using a monotonic clock."""
    total_seconds = time.perf_counter() - started_perf
    model_total = sum(float(item["seconds"]) for item in model_calls)
    tool_total = sum(float(item["seconds"]) for item in tool_calls)
    tool_totals: dict[str, float] = {}
    tool_counts: dict[str, int] = {}
    for item in tool_calls:
        name = str(item.get("tool", "unknown"))
        tool_totals[name] = tool_totals.get(name, 0.0) + float(item["seconds"])
        tool_counts[name] = tool_counts.get(name, 0) + 1
    return {
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_seconds": round(total_seconds, 6),
        "model_total_seconds": round(model_total, 6),
        "tool_total_seconds": round(tool_total, 6),
        "other_seconds": round(max(0.0, total_seconds - model_total - tool_total), 6),
        "model_call_count": len(model_calls),
        "tool_call_count": len(tool_calls),
        "tool_counts": tool_counts,
        "tool_totals_seconds": {name: round(seconds, 6) for name, seconds in tool_totals.items()},
        "model_calls": model_calls,
        "tool_calls": tool_calls,
    }


def base_record(row: dict, endpoint: str) -> dict:
    return {
        **benchmark_metadata(row),
        "id": row["id"],
        "category": row.get("category", ""),
        "video_url": row.get("video_url", row.get("youtube_url", "")),
        "question": row["question"],
        "ground_truth": row["answer"],
        "video_path": row["video_path"],
        "endpoint": endpoint,
        "evidence": row.get("evidence", row.get("evidence_url", "")),
        "remarks": row.get("remarks", ""),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


async def evaluate_one(
    row: dict[str, Any],
    args: argparse.Namespace,
    client: Any,
    model: str,
    endpoint: str = "",
) -> dict[str, Any]:
    started_perf = time.perf_counter()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    model_call_timings: list[dict[str, Any]] = []
    tool_call_timings: list[dict[str, Any]] = []
    qid = int(row["id"])
    question = str(row["question"])
    video_path = row["video_path"]
    frame_cache_dir = Path(args.output_dir) / "frames" / str(qid)

    api_messages: list[dict[str, Any]] = [
        {"role": "system", "content": args.system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video_path},
                {"type": "text", "text": "\n" + question},
            ],
        },
    ]
    trajectory: list[dict[str, str]] = [
        {"role": "system", "content": ""},
        {"role": "user", "content": f"<video>\n{question}"},
    ]
    frame_paths: list[Any] = []
    model_answer = ""
    error = ""
    tool_calls = 0
    repeated_tool_requests = 0
    last_tool_request_signature: str | None = None
    consecutive_same_tool_requests = 0
    max_consecutive_same_tool_requests_observed = 0

    for turn in range(args.max_turns):
        model_started = time.perf_counter()
        try:
            raw = await call_vllm(
                client=client,
                model=model,
                messages=api_messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
        except Exception as exc:
            model_call_timings.append(
                {
                    "turn": turn + 1,
                    "seconds": round(time.perf_counter() - model_started, 6),
                    "success": False,
                }
            )
            error = f"vLLM call failed at turn {turn + 1}: {exc}"
            break
        model_call_timings.append(
            {
                "turn": turn + 1,
                "seconds": round(time.perf_counter() - model_started, 6),
                "success": True,
            }
        )

        assistant_content = normalize_assistant_content(raw)
        if not assistant_content:
            error = f"Empty model response at turn {turn + 1}"
            break
        api_messages.append({"role": "assistant", "content": assistant_content})
        trajectory.append({"role": "assistant", "content": assistant_content})

        if "<tool_call>" in assistant_content and "<answer>" in assistant_content:
            error = "A single turn cannot contain both a tool call and an answer."
            break
        answer = parse_answer(assistant_content)
        if answer is not None:
            model_answer = answer
            break

        tool_call = parse_tool_call(assistant_content)
        if tool_call is None:
            if "<tool_call>" in assistant_content:
                error = "Malformed tool call"
            else:
                model_answer = assistant_content
            break

        if turn + 1 >= args.max_turns or tool_calls >= args.max_tool_calls:
            error = "Turn or tool-call limit reached"
            break
        tool_calls += 1
        tool_request_signature = request_signature(tool_call)
        if tool_request_signature == last_tool_request_signature:
            consecutive_same_tool_requests += 1
            repeated_tool_requests += 1
        else:
            last_tool_request_signature = tool_request_signature
            consecutive_same_tool_requests = 1
        max_consecutive_same_tool_requests_observed = max(
            max_consecutive_same_tool_requests_observed,
            consecutive_same_tool_requests,
        )

        if consecutive_same_tool_requests > args.max_consecutive_same_tool_requests:
            error = f"Repeated tool request: {tool_request_signature}"
            break

        tool_started = time.perf_counter()
        tool_raised_exception = False
        try:
            tool_result, new_frame_paths, success = await execute_tool_call(
                tool_call, video_path, question, frame_cache_dir
            )
            # The RL agent terminates invalid trajectories before adding tool output.
            if not success:
                error = tool_result
        except Exception as exc:
            tool_raised_exception = True
            error = f"Error when executing tool: {exc}"
        tool_call_timings.append(
            {
                "call_index": tool_calls,
                "turn": turn + 1,
                "tool": str(tool_call.get("name", "unknown")),
                "seconds": round(time.perf_counter() - tool_started, 6),
                "raised_exception": tool_raised_exception,
            }
        )
        if error:
            break
        if new_frame_paths:
            if str(tool_call.get("name")) == "crop_video":
                frame_paths.append(new_frame_paths)
            else:
                frame_paths.extend(new_frame_paths)
        api_message, saved_message = tool_messages(tool_result, new_frame_paths)
        api_messages.append(api_message)
        trajectory.append(saved_message)

    if not model_answer and not error:
        error = f"No final answer after {args.max_turns} turns"

    return {
        **base_record(row, endpoint),
        "answer": model_answer,
        "model_answer": model_answer,
        "frame_paths": frame_paths,
        "trajectory": trajectory,
        "tool_calls": tool_calls,
        "repeated_tool_requests": repeated_tool_requests,
        "max_consecutive_same_tool_requests": max_consecutive_same_tool_requests_observed,
        "error": error,
        "latency": build_latency_record(started_at, started_perf, model_call_timings, tool_call_timings),
    }


def write_predictions(results: list[dict[str, Any]], path: Path, model_label: str) -> None:
    predictions: dict[str, Any] = {}
    for item in results:
        qid = str(item["id"])
        predictions[qid] = {
            **{key: item.get(key) for key in ("dataset", "category", "length", "difficulty", "duration")},
            "question": item.get("question", ""),
            "ground_truth": item.get("ground_truth", ""),
            "model_name": {
                model_label: {
                    "agentic": {
                        "answer": item.get("model_answer", ""),
                        "trajectory_file": str(path.parent / "trajectories.jsonl"),
                    }
                }
            },
        }
    path.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")


def write_summary_csv(results: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id",
        "dataset",
        "model",
        "benchmark_id",
        "source_id",
        "category",
        "topic",
        "subtopic",
        "length",
        "difficulty",
        "duration",
        "question",
        "ground_truth",
        "model_answer",
        "video_path",
        "endpoint",
        "tool_calls",
        "repeated_tool_requests",
        "max_consecutive_same_tool_requests",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in results:
            writer.writerow({field: item.get(field, "") for field in fields})


async def run_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI

    dataset = args.dataset or (
        "videodr" if args.input_path and Path(args.input_path).suffix.lower() == ".csv" else "videorover-bench"
    )
    default_root = EVAL_DIR / "data"
    if (default_root / dataset).is_dir() or dataset == "videodr":
        default_root /= dataset
    root = Path(args.data_dir or (Path(args.input_path).parent if args.input_path else default_root)).expanduser()
    annotations, video_dir = dataset_paths(dataset, root)
    args.output_dir = (
        Path(args.output_dir or (OUTPUT_DIR / "videodr" if dataset == "videodr" else OUTPUT_DIR))
        .expanduser()
        .resolve()
    )
    traj_path = args.output_dir / "trajectories.jsonl"
    rows = load_rows(args.input_path or annotations, dataset)
    ids = {int(x) for x in split_csv_arg(args.ids)} if args.ids else None
    selected = select_rows(rows, ids, args.start_id, args.end_id, args.limit)
    if not selected:
        raise ValueError("No questions matched the selection.")
    previous = load_jsonl_records(traj_path)
    if previous and not args.resume:
        raise FileExistsError(f"{traj_path} already exists. Use --resume or a new --output-dir.")
    questions = {row["id"]: (row["question"], str(row["answer"])) for row in rows}
    for item in previous:
        if item.get("dataset", dataset) != dataset or questions.get(int(item["id"])) != (
            item["question"],
            str(item["ground_truth"]),
        ):
            raise ValueError("Output contains another benchmark. Choose a separate --output-dir.")
    completed = {int(item["id"]) for item in previous if item.get("model_answer")}
    pending = [row for row in selected if row["id"] not in completed]
    for row in pending:
        row["dataset"] = dataset
        row["video_path"] = resolve_video_path(row, Path(args.video_dir or video_dir).expanduser())
    print(f"{dataset}: {len(selected)} selected, {len(pending)} pending. Output: {args.output_dir}")
    label = args.model_label or (previous[0].get("model") if previous else None)
    if pending:
        required = (
            "SERP_API_KEY",
            "JINA_API_KEY",
            "EXTRACT_URL",
            "OSS_ACCESS_KEY_ID",
            "OSS_ACCESS_KEY_SECRET",
            "OSS_ENDPOINT",
            "OSS_BUCKET_NAME",
        )
        missing = [key for key in required if not os.getenv(key, "").strip()]
        if missing:
            print("[WARN] Incomplete tool configuration: " + ", ".join(missing))
        queue = iter(pending)
        async with AsyncExitStack() as stack:
            progress = stack.enter_context(tqdm(total=len(pending), desc=dataset))
            servers = []
            for url in resolve_vllm_base_urls(args):
                client = await stack.enter_async_context(
                    AsyncOpenAI(base_url=url, api_key=args.api_key, timeout=args.timeout)
                )
                model = await get_model_name(client, args.model)
                label = label or model
                servers.append((url, client, model))

            async def worker(url, client, model):
                for row in queue:
                    try:
                        item = await evaluate_one(row, args, client, model, endpoint=url)
                    except Exception as exc:
                        item = {
                            **base_record(row, url),
                            "model_answer": "",
                            "answer": "",
                            "error": str(exc),
                            "frame_paths": [],
                            "trajectory": [],
                            "tool_calls": 0,
                        }
                    item["model"] = label
                    append_jsonl(traj_path, item)
                    if item.get("error"):
                        tqdm.write(f"[{row['id']}] {item['error']}")
                    progress.update()

            async with asyncio.TaskGroup() as tasks:
                for server in servers:
                    for _ in range(args.requests_per_port):
                        tasks.create_task(worker(*server))

    results = load_jsonl_records(traj_path)
    write_summary_csv(results, args.output_dir / "predictions_summary.csv")
    write_predictions(results, args.output_dir / "predictions.json", label or args.model or "model")
    if not any(item.get("model_answer") for item in results):
        raise RuntimeError("No model answers were generated. Check the inference servers and resume.")
    print(f"Saved {len(results)} questions, {sum(bool(r.get('error')) for r in results)} errors.")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        parents=[config_parser()], description="Evaluate VideoRover with a vLLM multimodal model."
    )
    parser.add_argument(
        "--dataset",
        type=str.lower,
        choices=("videodr", "videorover-bench"),
        help="VideoDR: first 100 CSV rows. VideoRover-Bench: all rows (default).",
    )
    parser.add_argument(
        "--data-dir", help="Benchmark directory with VideoDR.csv or bench_data.jsonl and extracted videos in video/."
    )
    parser.add_argument(
        "--input",
        "--csv",
        dest="input_path",
        help="Override annotation path. CSV implies VideoDR unless --dataset is set.",
    )
    parser.add_argument("--video-dir", help="Override the video directory.")
    parser.add_argument(
        "--output-dir", help="Default: eval/outputs for VideoRover-Bench, eval/outputs/videodr for VideoDR."
    )
    parser.add_argument(
        "--vllm-base-urls",
        default=None,
        help="Comma-separated vLLM OpenAI-compatible base URLs. Ports alone are allowed, e.g. 8000,8001.",
    )
    parser.add_argument("--vllm-base-url", default=None)
    parser.add_argument("--api-key", default=os.getenv("VLLM_API_KEY", "EMPTY"))
    parser.add_argument("--model", default=os.getenv("VLLM_MODEL") or None)
    parser.add_argument("--model-label", default=None)
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--max-tokens", type=int, default=20480)
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument(
        "--requests-per-port",
        "--max-requests-per-port",
        type=int,
        default=int(os.getenv("REQUESTS_PER_PORT", "5")),
        help="Maximum number of concurrently running evaluation tasks assigned to each vLLM endpoint.",
    )
    # The Megatron launch script overrides the YAML turn limit to 25.
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument("--max-tool-calls", type=int, default=25)
    parser.add_argument(
        "--max-consecutive-same-tool-requests",
        type=int,
        default=3,
        help=(
            "Execute and return results for up to this many identical consecutive tool requests; "
            "the next identical request stops the trajectory."
        ),
    )
    parser.add_argument("--ids", default="", help="Comma-separated ids to run.")
    parser.add_argument("--start-id", type=int, default=None)
    parser.add_argument("--end-id", type=int, default=None, help="Last question ID (inclusive).")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    if (
        min(args.max_turns, args.max_consecutive_same_tool_requests, args.requests_per_port) < 1
        or args.max_tool_calls < 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Use positive limits and concurrency. --max-tool-calls may also be zero.")
    return asyncio.run(run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
