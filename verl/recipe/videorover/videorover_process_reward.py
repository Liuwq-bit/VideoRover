# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import io
import concurrent.futures
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

import verl.utils.torch_functional as verl_F
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.dataset.vision_utils import process_video
from verl.utils.model import compute_position_id_with_mask

logger = logging.getLogger(__name__)


SYSTEM_MESSAGE = """You are an expert answer evaluator with strong analytical capabilities.
Your role is to carefully analyze and compare answers using a systematic evaluation framework.
You should apply critical thinking to determine correctness based on semantic equivalence and factual accuracy,
rather than relying solely on exact textual matching. Return only the requested JSON object."""

_ENV_LOADED = False
_JUDGE_CLIENT = None
_JUDGE_CLIENT_KEY: tuple[Any, ...] | None = None
_JUDGE_CLIENT_LOCK = threading.Lock()
_REWARD_JUDGE_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None
_REWARD_JUDGE_EXECUTOR_LOCK = threading.Lock()


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _get_user_question(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            return content.replace("<video>", "", 1).strip()
    return ""


def get_reward_judge_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _REWARD_JUDGE_EXECUTOR
    with _REWARD_JUDGE_EXECUTOR_LOCK:
        if _REWARD_JUDGE_EXECUTOR is None:
            max_workers = int(os.getenv("VIDEOROVER_REWARD_JUDGE_WORKERS", "8"))
            _REWARD_JUDGE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(2, max_workers),
                thread_name_prefix="videorover-reward-judge",
            )
        return _REWARD_JUDGE_EXECUTOR


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _clean_env_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return value.strip()


def load_env_file(path: str | None = None) -> None:
    """Load project .env values without overriding existing environment vars."""
    global _ENV_LOADED
    if _ENV_LOADED and path is None:
        return

    env_paths: list[Path] = []
    if path:
        env_paths.append(Path(path))
    else:
        if os.getenv("VIDEOROVER_ENV_FILE"):
            env_paths.append(Path(os.environ["VIDEOROVER_ENV_FILE"]))
        env_paths.extend([Path.cwd() / ".env", _repo_root() / ".env"])

    seen: set[Path] = set()
    for env_path in env_paths:
        try:
            env_path = env_path.expanduser().resolve()
        except OSError:
            continue
        if env_path in seen or not env_path.exists():
            continue
        seen.add(env_path)
        try:
            with env_path.open(encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    if line.startswith("export "):
                        line = line[len("export ") :].strip()
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = _clean_env_value(value)
                    if key and key not in os.environ:
                        os.environ[key] = value
        except OSError as exc:
            logger.warning("Failed to read env file %s: %s", env_path, exc)

    if path is None:
        _ENV_LOADED = True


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
  "is_correct": true/false
}}
"""


@dataclass(frozen=True)
class JudgeConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = "/model/DeepSeek-V3"
    temperature: float = 0.1
    max_tokens: int = 4096
    timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "JudgeConfig":
        load_env_file()
        return cls(
            base_url=os.getenv("JUDGE_BASE_URL", os.getenv("LLM_BASE_URL", "")),
            api_key=os.getenv("JUDGE_API_KEY", os.getenv("LLM_API_KEY", "")),
            model=os.getenv("JUDGE_MODEL", "/model/DeepSeek-V3"),
            temperature=float(os.getenv("JUDGE_TEMPERATURE", "0.1")),
            max_tokens=int(os.getenv("JUDGE_MAX_TOKENS", "4096")),
            timeout=float(os.getenv("JUDGE_TIMEOUT", "60")),
        )


def create_judge_client(config: JudgeConfig | None = None) -> Any:
    cfg = config or JudgeConfig.from_env()
    if not cfg.api_key:
        raise ValueError("Judge API key is required. Set JUDGE_API_KEY or LLM_API_KEY.")

    from openai import OpenAI
    import httpx

    proxy = os.getenv("JUDGE_PROXY") or os.getenv("OSS_PROXY")
    timeout = httpx.Timeout(
        connect=min(10.0, cfg.timeout),
        read=cfg.timeout,
        write=cfg.timeout,
        pool=cfg.timeout,
    )
    if proxy and proxy.strip() and proxy.strip().lower() != "none":
        http_client = httpx.Client(proxy=proxy.strip(), timeout=timeout)
        return OpenAI(base_url=cfg.base_url or None, api_key=cfg.api_key, http_client=http_client)
    http_client = httpx.Client(timeout=timeout)
    return OpenAI(base_url=cfg.base_url or None, api_key=cfg.api_key, http_client=http_client)


def get_judge_client(config: JudgeConfig | None = None) -> Any:
    global _JUDGE_CLIENT, _JUDGE_CLIENT_KEY
    cfg = config or JudgeConfig.from_env()
    proxy = os.getenv("JUDGE_PROXY") or os.getenv("OSS_PROXY")
    client_key = (cfg.base_url, cfg.api_key, cfg.model, cfg.temperature, cfg.max_tokens, cfg.timeout, proxy)
    with _JUDGE_CLIENT_LOCK:
        if _JUDGE_CLIENT is None or _JUDGE_CLIENT_KEY != client_key:
            _JUDGE_CLIENT = create_judge_client(cfg)
            _JUDGE_CLIENT_KEY = client_key
        return _JUDGE_CLIENT


def _extract_json(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _preview(text: str, limit: int = 240) -> str:
    text = (text or "").replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def judge_answer(
    question: str,
    standard_answer: str,
    model_answer: str,
    client: Any | None = None,
    config: JudgeConfig | None = None,
    question_id: str = "",
) -> bool:
    if not str(model_answer or "").strip():
        return False

    cfg = config or JudgeConfig.from_env()
    prompt = get_judge_prompt(question, standard_answer, model_answer)

    last_exc = None
    for attempt in range(1, 5):
        try:
            client = client or get_judge_client(cfg)
            response = client.chat.completions.create(
                model=cfg.model,
                messages=[
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": prompt},
                ],
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
            )
            text = response.choices[0].message.content or ""
            parsed = _extract_json(text)
            if parsed is not None:
                is_correct = bool(parsed.get("is_correct", False))
                if os.getenv("VIDEOROVER_JUDGE_VERBOSE", "").strip() == "1":
                    logger.info(
                        "Judge result id=%s is_correct=%s",
                        question_id or "N/A",
                        is_correct,
                    )
                return is_correct

            lower = text.lower()
            if re.search(r"\b(false|incorrect)\b", lower):
                return False
            if re.search(r"\b(true|correct)\b", lower):
                return True
            last_exc = ValueError(f"Failed to parse judgment result: {text}")
            logger.warning(
                "Judge parse failed id=%s attempt=%s/4: %s",
                question_id or "N/A",
                attempt,
                _preview(text),
            )
        except Exception as exc:
            last_exc = exc
            logger.warning("Judge request failed id=%s attempt=%s/4: %s", question_id or "N/A", attempt, exc)

    return False


class CustomRLHFDataset(RLHFDataset):
    """VIDEOROVER RL dataset.

    The parquet data already contains the VIDEOROVER system prompt with all tool
    instructions, so this dataset preserves the prompt and only adds the verl
    fields needed by multi-turn rollout.
    """

    def __getitem__(self, item):
        row_dict: dict = self.dataframe[item]
        row_dict[self.prompt_key] = [dict(message) for message in _as_list(row_dict[self.prompt_key])]
        original_messages = [dict(message) for message in row_dict[self.prompt_key]]
        question = _get_user_question(original_messages)

        images = []
        row_dict_images = row_dict.get(self.image_key, None)
        if row_dict_images:
            images = [Image.open(io.BytesIO(image["bytes"])) for image in row_dict_images]

        videos = []
        video_metadatas = []
        videos_kwargs = {}
        row_dict_videos = _as_list(row_dict.get(self.video_key, None))
        if row_dict_videos:
            for video_item in row_dict_videos:
                video_tensor, video_metadata = process_video(
                    video_item,
                    image_patch_size=getattr(self, "image_patch_size", 14),
                    return_video_metadata=True,
                )
                videos.append(video_tensor)
                video_metadatas.append(video_metadata)
            videos_kwargs = {"video_metadata": video_metadatas, "do_sample_frames": False}

        messages = self._build_messages(row_dict)

        if self.processor is not None:
            raw_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            model_inputs = self.processor(
                text=[raw_prompt],
                images=images if images else None,
                videos=videos if videos else None,
                return_tensors="pt",
                videos_kwargs=videos_kwargs if videos_kwargs else {},
            )

            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

            if "second_per_grid_ts" in model_inputs:
                model_inputs.pop("second_per_grid_ts")
        else:
            raw_prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        processor_name = self.processor.__class__.__name__ if self.processor is not None else ""
        if "Qwen3VL" in processor_name:
            from verl.models.transformers.qwen3_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    attention_mask=attention_mask[0],
                )
            ]
        elif "Qwen2VL" in processor_name or "Qwen2_5_VL" in processor_name:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        if "Qwen3VL" in processor_name:
            vllm_prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            raw_prompt_ids = self.tokenizer.encode(vllm_prompt, add_special_tokens=False)
        else:
            raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)

        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "middle":
                left_half = self.max_prompt_length // 2
                right_half = self.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages
        if self.return_full_prompt:
            row_dict["full_prompts"] = raw_prompt

        raw_extra_info = row_dict.get("extra_info", {}) or {}
        index = raw_extra_info.get("index", 0) if isinstance(raw_extra_info, dict) else 0
        tools_kwargs = {}
        if row_dict_videos:
            video_path = row_dict_videos[0].get("video") if isinstance(row_dict_videos[0], dict) else row_dict_videos[0]
            tools_kwargs["crop_video"] = {"create_kwargs": {"video": video_path}}
            tools_kwargs["image_search"] = {"create_kwargs": {"video": video_path, "goal": question}}

        row_dict["index"] = index
        extra_info = dict(raw_extra_info) if isinstance(raw_extra_info, dict) else {}
        reward_model = row_dict.get("reward_model", {}) or {}
        reward_ground_truth = reward_model.get("ground_truth", "") if isinstance(reward_model, dict) else ""
        extra_info.setdefault("index", index)
        extra_info.setdefault("question", question)
        extra_info.setdefault("answer", str(reward_ground_truth))
        row_dict["extra_info"] = extra_info
        row_dict["tools_kwargs"] = tools_kwargs
        row_dict["agent_name"] = "tool_agent"

        return row_dict


_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_ALLOWED_TOOL_NAMES = {"crop_video", "text_search", "image_search", "visit"}
_TERMINAL_SPECIAL_RE = re.compile(r"(?:<\|im_end\|>|<\|endoftext\|>|<\|end\|>|\s)+$")


def _strip_terminal_special_tokens(text: str) -> str:
    return _TERMINAL_SPECIAL_RE.sub("", text or "").strip()


def _extract_answer_and_format(solution_str: str) -> tuple[str, bool]:
    """Extract final answer with the same tolerant fallbacks used by the rollout recipes."""
    solution_str = solution_str or ""
    is_format_error = False

    if solution_str.count("<think>") != solution_str.count("</think>"):
        is_format_error = True
    if solution_str.count("<tool_call>") != solution_str.count("</tool_call>"):
        is_format_error = True

    predict_no_think = solution_str.split("</think>")[-1].strip() if "</think>" in solution_str else solution_str.strip()
    if predict_no_think.count("<answer>") != predict_no_think.count("</answer>"):
        is_format_error = True
    if solution_str.count("<answer>") > 1:
        is_format_error = True

    answer_matches = list(_ANSWER_RE.finditer(predict_no_think))
    if answer_matches:
        answer_match = answer_matches[-1]
        answer_text = answer_match.group(1).strip()
        final_think_start = solution_str.rfind("<think>")
        if final_think_start < 0:
            is_format_error = True
        else:
            final_turn = _strip_terminal_special_tokens(solution_str[final_think_start:])
            if not re.fullmatch(r"<think>.*?</think>\s*<answer>.*?</answer>", final_turn, re.DOTALL):
                is_format_error = True
            if "<tool_call>" in final_turn or "</tool_call>" in final_turn:
                is_format_error = True
    else:
        is_format_error = True
        tool_response_match = re.search(
            r"</tool_response>\s*assistant\s*\n(.*?)$",
            predict_no_think,
            re.DOTALL | re.MULTILINE,
        )
        if tool_response_match:
            answer_text = tool_response_match.group(1).strip()
        elif "</think>" in solution_str:
            remaining_content = re.sub(r"<tool_call>.*?</tool_call>", "", predict_no_think, flags=re.DOTALL)
            remaining_content = re.sub(r"<tool_response>.*?</tool_response>", "", remaining_content, flags=re.DOTALL)
            remaining_content = re.sub(r"\b(user|assistant)\b", "", remaining_content)
            answer_text = remaining_content.strip()
        else:
            answer_text = solution_str.strip()

    if not answer_text:
        is_format_error = True
        answer_text = solution_str.strip()

    return answer_text.strip(), is_format_error


def _count_invalid_tool_calls(solution_str: str) -> int:
    invalid_tool_calls = 0
    for raw_tool_call in _TOOL_CALL_RE.findall(solution_str or ""):
        try:
            parsed = json.loads(raw_tool_call.strip())
            if not isinstance(parsed, dict) or "name" not in parsed or "arguments" not in parsed:
                invalid_tool_calls += 1
                continue

            name = str(parsed.get("name", ""))
            if name not in _ALLOWED_TOOL_NAMES:
                invalid_tool_calls += 1
                continue

            arguments = parsed.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                invalid_tool_calls += 1
        except Exception:
            invalid_tool_calls += 1
    return invalid_tool_calls


@dataclass
class ToolEvent:
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    response: str
    valid: bool
    parse_error: str = ""


@dataclass
class ProcessRewardResult:
    adjustment: float
    reasons: list[str]
    stats: dict[str, Any]


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clean_tool_response_segment(segment: str) -> str:
    text = _strip_terminal_special_tokens(segment or "")
    text = text.strip()
    if "\nuser\n" in text:
        text = text.split("\nuser\n", 1)[1]
    elif text.startswith("user\n"):
        text = text[len("user\n") :]
    elif text.startswith("user\r\n"):
        text = text[len("user\r\n") :]

    if "\nassistant\n" in text:
        text = text.split("\nassistant\n", 1)[0]
    elif "\r\nassistant\r\n" in text:
        text = text.split("\r\nassistant\r\n", 1)[0]
    elif "assistant\n<think>" in text:
        text = text.split("assistant\n<think>", 1)[0]
    return _strip_terminal_special_tokens(text)


def _parse_tool_events(solution_str: str) -> list[ToolEvent]:
    matches = list(_TOOL_CALL_RE.finditer(solution_str or ""))
    events: list[ToolEvent] = []
    for idx, match in enumerate(matches):
        raw_tool_call = match.group(1).strip()
        response_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(solution_str or "")
        response = _clean_tool_response_segment((solution_str or "")[match.end() : response_end])
        try:
            parsed = json.loads(raw_tool_call)
            if not isinstance(parsed, dict):
                raise ValueError("tool call is not a JSON object")
            name = str(parsed.get("name", ""))
            arguments = parsed.get("arguments", {})
            raw_arguments = json.dumps(arguments, ensure_ascii=False) if not isinstance(arguments, str) else arguments
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments are not a JSON object")
            events.append(
                ToolEvent(
                    name=name,
                    arguments=arguments,
                    raw_arguments=raw_arguments,
                    response=response,
                    valid=name in _ALLOWED_TOOL_NAMES,
                )
            )
        except Exception as exc:
            events.append(
                ToolEvent(
                    name="",
                    arguments={},
                    raw_arguments=raw_tool_call,
                    response=response,
                    valid=False,
                    parse_error=f"{type(exc).__name__}: {exc}",
                )
            )
    return events


def _extract_urls(text: str, max_urls: int | None = None) -> list[str]:
    urls = re.findall(r"\[[^\]]*?\]\((https?://[^\s\)]+)\)", text or "")
    urls.extend(re.findall(r"https?://[^\s\)\]\},]+", text or ""))
    deduped: list[str] = []
    for url in urls:
        clean = url.strip().rstrip(".,;")
        if clean and clean not in deduped:
            deduped.append(clean)
    return deduped if max_urls is None else deduped[:max_urls]


def _normalise_url(url: str) -> str:
    return (url or "").strip().rstrip("/").lower()


def _normalise_query(query: Any) -> str:
    return re.sub(r"\s+", " ", str(query or "").strip().lower())


def _normalise_for_match(text: str) -> str:
    lowered = str(text or "").lower()
    lowered = re.sub(r"[^\w\u4e00-\u9fff]+", " ", lowered, flags=re.UNICODE)
    return re.sub(r"\s+", " ", lowered).strip()


def _content_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[\w\u4e00-\u9fff]+", str(text or "").lower(), flags=re.UNICODE)
    stop = {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "in",
        "to",
        "for",
        "with",
        "by",
        "on",
        "at",
        "is",
        "are",
        "was",
        "were",
    }
    return [token for token in tokens if token not in stop and len(token) > 1]


def _contains_reference_evidence(text: str, reference: str) -> bool:
    text_norm = _normalise_for_match(text)
    ref_norm = _normalise_for_match(reference)
    if not text_norm or not ref_norm:
        return False
    if len(ref_norm) >= 2 and ref_norm in text_norm:
        return True

    ref_numbers = re.findall(r"\d+(?:\.\d+)?", reference or "")
    if ref_numbers and any(num in text_norm for num in ref_numbers):
        return True

    parts = [part.strip() for part in re.split(r"[,;/，、]| and ", reference or "") if part.strip()]
    if len(parts) >= 2:
        matched = sum(1 for part in parts if _normalise_for_match(part) in text_norm)
        return matched >= max(2, len(parts) - 1)

    tokens = _content_tokens(reference)
    if not tokens:
        return False
    matched = sum(1 for token in tokens if token in text_norm)
    return matched >= max(1, min(len(tokens), 3))


def _is_no_result_response(event: ToolEvent) -> bool:
    lowered = event.response.lower()
    markers = [
        "no search results",
        "no image search results",
        "no results found",
        "unable to fetch webpage content",
        "unable to retrieve webpage content",
        "no valid url provided",
    ]
    return any(marker in lowered for marker in markers)


def _is_tool_failure(event: ToolEvent) -> bool:
    if not event.valid:
        return True
    lowered = event.response.lower()
    markers = [
        "tool execution failed",
        "request failed",
        "search failed",
        "search returned http",
        "api error",
        "api key required",
        "timed out",
        "failed to upload",
        "could not extract frame",
    ]
    return any(marker in lowered for marker in markers)


def _has_search_results(event: ToolEvent) -> bool:
    if event.name not in {"text_search", "image_search"}:
        return False
    if _is_tool_failure(event) or _is_no_result_response(event):
        return False
    return bool(_extract_urls(event.response, max_urls=1))


def _query_too_close_to_question(query: str, question: str) -> bool:
    query_tokens = set(_content_tokens(query))
    question_tokens = set(_content_tokens(question))
    if len(query_tokens) < 5 or len(question_tokens) < 5:
        return False
    overlap = len(query_tokens & question_tokens) / max(1, min(len(query_tokens), len(question_tokens)))
    return overlap >= 0.8


def _later_visit_urls(events: list[ToolEvent], start_idx: int) -> set[str]:
    urls: set[str] = set()
    for event in events[start_idx + 1 :]:
        if event.name != "visit":
            continue
        raw_urls = event.arguments.get("url", event.arguments.get("urls", []))
        if isinstance(raw_urls, str):
            raw_urls = [raw_urls]
        if isinstance(raw_urls, list):
            urls.update(_normalise_url(str(url)) for url in raw_urls if str(url).strip())
    return urls


def _compute_rule_process_reward(
    solution_str: str,
    question: str,
    reference: str,
    is_correct: bool,
) -> ProcessRewardResult:
    events = _parse_tool_events(solution_str)
    reasons: list[str] = []
    stats: dict[str, Any] = {
        "tool_count": len(events),
        "assistant_turns": (solution_str or "").count("<think>"),
    }
    adjustment = 0.0

    text_queries: list[str] = []
    visit_urls: list[str] = []
    for event in events:
        if event.name == "text_search":
            query = _normalise_query(event.arguments.get("query", event.arguments.get("queries", "")))
            if query:
                text_queries.append(query)
        elif event.name == "visit":
            raw_urls = event.arguments.get("url", event.arguments.get("urls", []))
            if isinstance(raw_urls, str):
                raw_urls = [raw_urls]
            if isinstance(raw_urls, list):
                visit_urls.extend(_normalise_url(str(url)) for url in raw_urls if str(url).strip())

    repeated_queries = len(text_queries) - len(set(text_queries))
    repeated_urls = len(visit_urls) - len(set(visit_urls))
    if repeated_queries:
        adjustment -= 0.20
        reasons.append(f"repeated_text_search={repeated_queries}")
    if repeated_urls:
        adjustment -= 0.20
        reasons.append(f"repeated_visit={repeated_urls}")

    required_tools = {"crop_video", "image_search", "text_search", "visit"}
    used_tools = {event.name for event in events if event.valid}
    missing_tools = sorted(required_tools - used_tools)
    missing_tool_penalty = min(0.20, 0.05 * len(missing_tools))
    if missing_tool_penalty:
        adjustment -= missing_tool_penalty
        reasons.append(f"missing_tools={','.join(missing_tools)}")

    stats.update(
        {
            "repeated_queries": repeated_queries,
            "repeated_urls": repeated_urls,
            "missing_tools": missing_tools,
            "missing_tool_penalty": missing_tool_penalty,
        }
    )
    return ProcessRewardResult(adjustment=_clamp(adjustment, -0.60, 0.0), reasons=reasons, stats=stats)


def get_process_judge_prompt(question: str, standard_answer: str, model_answer: str, tool_trace: str) -> str:
    return f"""You are evaluating the process quality of a video deep-research trajectory.

Question: {question}

Standard answer: {standard_answer}

Model final answer: {model_answer}

Tool trace:
{tool_trace}

Judge whether the tools were used as useful evidence for answering the question.
Focus on:
1. crop_video_useful: true if at least one crop_video call selected useful video evidence.
2. search_evidence_useful: true if at least one image_search or text_search call returned evidence relevant to the final answer.
3. visited_evidence_before_answer: true if at least one text_search result was followed by visit when external facts were needed.
4. final_answer_supported_by_evidence: true if the final answer is supported by visited or searched evidence rather than unsupported guessing.
5. no_redundant_or_off_target_reasoning: true if the trajectory has no repeated, unnecessary, or off-target analysis.

For items 1-3, judge by existence: mark the item true when any single corresponding tool call satisfies it.
Do not require every crop/search/visit-related call in the trajectory to be useful.

Return valid JSON only:
{{
  "crop_video_useful": true,
  "search_evidence_useful": true,
  "visited_evidence_before_answer": true,
  "final_answer_supported_by_evidence": true,
  "no_redundant_or_off_target_reasoning": true
}}
"""


def _build_tool_trace_for_process_judge(events: list[ToolEvent], max_chars: int) -> str:
    rows: list[str] = []
    for idx, event in enumerate(events, 1):
        args = json.dumps(event.arguments, ensure_ascii=False)
        response = _preview(event.response, 1200)
        rows.append(f"[{idx}] tool={event.name or 'INVALID'} args={args}\nresponse={response}")
    trace = "\n\n".join(rows)
    if len(trace) > max_chars:
        trace = trace[:max_chars] + "\n...[truncated for process judge]"
    return trace


def judge_process_quality(
    question: str,
    standard_answer: str,
    model_answer: str,
    events: list[ToolEvent],
    question_id: str = "",
) -> float:
    if not events:
        return 0.0

    cfg = JudgeConfig.from_env()
    max_chars = int(os.getenv("VIDEOROVER_PROCESS_TRACE_MAX_CHARS", "12000"))
    prompt = get_process_judge_prompt(
        question=question,
        standard_answer=standard_answer,
        model_answer=model_answer,
        tool_trace=_build_tool_trace_for_process_judge(events, max_chars=max_chars),
    )

    last_exc = None
    retries = int(os.getenv("VIDEOROVER_PROCESS_JUDGE_RETRIES", "4"))
    for attempt in range(1, retries + 1):
        try:
            client = get_judge_client(cfg)
            response = client.chat.completions.create(
                model=cfg.model,
                messages=[
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": prompt},
                ],
                temperature=cfg.temperature,
                max_tokens=int(os.getenv("VIDEOROVER_PROCESS_JUDGE_MAX_TOKENS", "4096")),
            )
            text = response.choices[0].message.content or ""
            parsed = _extract_json(text)
            if parsed is None:
                last_exc = ValueError(f"Failed to parse process judgment result: {text}")
                logger.warning(
                    "Process judge parse failed id=%s attempt=%s/%s: %s",
                    question_id or "N/A",
                    attempt,
                    retries,
                    _preview(text),
                )
                continue
            criteria = [
                "crop_video_useful",
                "search_evidence_useful",
                "visited_evidence_before_answer",
                "final_answer_supported_by_evidence",
                "no_redundant_or_off_target_reasoning",
            ]
            score = sum(1.0 for key in criteria if bool(parsed.get(key, False))) / len(criteria)
            return _clamp(score, 0.0, 1.0)
        except Exception as exc:
            last_exc = exc
            logger.warning("Process judge request failed id=%s attempt=%s/%s: %s", question_id or "N/A", attempt, retries, exc)
    return 0.0


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    """Compute VIDEOROVER reward with final-answer reward plus process reward."""
    extra_info = extra_info or {}
    reference = str(extra_info.get("answer") or ground_truth or "").strip()
    question = str(extra_info.get("question") or "").strip()
    question_id = str(extra_info.get("id", extra_info.get("index", "")))
    prediction, is_format_error = _extract_answer_and_format(solution_str)

    if not reference:
        logger.warning("Reward skipped id=%s: missing ground truth.", question_id or "N/A")
        return 0.0

    invalid_tool_calls = _count_invalid_tool_calls(solution_str)
    has_format_violation = is_format_error or invalid_tool_calls > 0

    process_result = ProcessRewardResult(0.0, [], {})
    process_judge_adjustment = 0.0
    process_enabled = _env_flag("VIDEOROVER_PROCESS_REWARD_ENABLE", "1")
    process_judge_enabled = process_enabled and _env_flag("VIDEOROVER_PROCESS_JUDGE_ENABLE", "1") and not has_format_violation
    process_events = _parse_tool_events(solution_str) if process_judge_enabled else []

    answer_future = None
    if (
        not has_format_violation
        and process_judge_enabled
        and _env_flag("VIDEOROVER_PARALLEL_JUDGE_ENABLE", "1")
    ):
        executor = get_reward_judge_executor()
        answer_future = executor.submit(
            judge_answer,
            question=question,
            standard_answer=reference,
            model_answer=prediction,
            question_id=question_id,
        )

    if has_format_violation:
        is_correct = False
        accuracy_reward = 0.0
    else:
        if answer_future is not None:
            is_correct = answer_future.result()
        else:
            is_correct = judge_answer(
                question=question,
                standard_answer=reference,
                model_answer=prediction,
                question_id=question_id,
            )
        accuracy_reward = 1.0 if is_correct else 0.0

    format_penalty = 0.0
    if is_format_error:
        format_penalty -= 0.3
    if invalid_tool_calls:
        format_penalty -= min(0.3, 0.1 * invalid_tool_calls)

    if process_enabled and is_correct:
        process_result = _compute_rule_process_reward(
            solution_str=solution_str,
            question=question,
            reference=reference,
            is_correct=is_correct,
        )
        if process_judge_enabled:
            process_score = judge_process_quality(
                question=question,
                standard_answer=reference,
                model_answer=prediction,
                events=process_events or _parse_tool_events(solution_str),
                question_id=question_id,
            )
            process_judge_adjustment = process_score * 0.50

    final_score = accuracy_reward + format_penalty + process_result.adjustment + process_judge_adjustment
    if has_format_violation:
        final_score = min(final_score, 0.0)
    if os.getenv("VIDEOROVER_JUDGE_VERBOSE", "").strip() == "1":
        logger.info(
            "Reward id=%s score=%.3f correct=%s format_error=%s invalid_tool_calls=%s "
            "process_adjust=%.3f process_reasons=%s process_stats=%s process_judge_adjust=%.3f "
            "question=%s reference=%s prediction=%s",
            question_id or "N/A",
            final_score,
            is_correct,
            is_format_error,
            invalid_tool_calls,
            process_result.adjustment,
            ",".join(process_result.reasons),
            process_result.stats,
            process_judge_adjustment,
            _preview(question),
            _preview(reference),
            _preview(prediction),
        )

    max_reward = float(os.getenv("VIDEOROVER_PROCESS_REWARD_MAX", "1.5"))
    min_reward = float(os.getenv("VIDEOROVER_PROCESS_REWARD_MIN", "-0.5"))
    return float(max(min_reward, min(max_reward, final_score)))
