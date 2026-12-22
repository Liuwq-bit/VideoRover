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
rather than relying solely on exact textual matching. Always provide clear, detailed reasoning for your judgments."""

_ENV_LOADED = False
_JUDGE_CLIENT = None
_JUDGE_CLIENT_KEY: tuple[Any, ...] | None = None
_JUDGE_CLIENT_LOCK = threading.Lock()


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
  "is_correct": true/false,
  "reasoning": "Detailed reasoning in English"
}}
"""


@dataclass(frozen=True)
class JudgeConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 500
    timeout: float = 30.0

    @classmethod
    def from_env(cls) -> "JudgeConfig":
        load_env_file()
        return cls(
            base_url=os.getenv("JUDGE_BASE_URL", os.getenv("LLM_BASE_URL", "")),
            api_key=os.getenv("JUDGE_API_KEY", os.getenv("LLM_API_KEY", "")),
            model=os.getenv("JUDGE_MODEL", cls.model),
            temperature=float(os.getenv("JUDGE_TEMPERATURE", "0.1")),
            max_tokens=int(os.getenv("JUDGE_MAX_TOKENS", "500")),
            timeout=float(os.getenv("JUDGE_TIMEOUT", "30")),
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
) -> tuple[bool, str]:
    if not str(model_answer or "").strip():
        return False, "Answer is empty"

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
                reasoning = str(parsed.get("reasoning", ""))
                if os.getenv("VIDEOROVER_JUDGE_VERBOSE", "").strip() == "1":
                    logger.info(
                        "Judge result id=%s is_correct=%s reasoning=%s",
                        question_id or "N/A",
                        is_correct,
                        _preview(reasoning),
                    )
                return is_correct, reasoning

            lower = text.lower()
            if re.search(r"\b(false|incorrect)\b", lower):
                return False, text
            if re.search(r"\b(true|correct)\b", lower):
                return True, text
            return False, f"Failed to parse judgment result: {text}"
        except Exception as exc:
            last_exc = exc
            logger.warning("Judge request failed id=%s attempt=%s/4: %s", question_id or "N/A", attempt, exc)

    return False, f"Judgment process error after retries: {last_exc}"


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


def _extract_answer_and_format(solution_str: str) -> tuple[str, bool, bool]:
    """Extract final answer with the same tolerant fallbacks used by the rollout recipes."""
    solution_str = solution_str or ""
    is_format_error = False
    missing_answer = False

    if solution_str.count("<think>") != solution_str.count("</think>"):
        is_format_error = True
    if solution_str.count("<tool_call>") != solution_str.count("</tool_call>"):
        is_format_error = True

    predict_no_think = solution_str.split("</think>")[-1].strip() if "</think>" in solution_str else solution_str.strip()
    answer_open_count = predict_no_think.count("<answer>")
    answer_close_count = predict_no_think.count("</answer>")
    total_answer_open_count = solution_str.count("<answer>")
    total_answer_close_count = solution_str.count("</answer>")
    if answer_open_count != answer_close_count:
        is_format_error = True
    if total_answer_open_count > 1:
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
        missing_answer = total_answer_open_count == 0 and total_answer_close_count == 0
        if not missing_answer:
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
        if not missing_answer:
            is_format_error = True
        answer_text = solution_str.strip()

    return answer_text.strip(), is_format_error, missing_answer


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


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    """Compute VIDEOROVER reward using the same LLM-as-judge prompt as VideoDR_eval."""
    extra_info = extra_info or {}
    reference = str(extra_info.get("answer") or ground_truth or "").strip()
    question = str(extra_info.get("question") or "").strip()
    question_id = str(extra_info.get("id", extra_info.get("index", "")))
    prediction, is_format_error, missing_answer = _extract_answer_and_format(solution_str)

    if not reference:
        logger.warning("Reward skipped id=%s: missing ground truth.", question_id or "N/A")
        return 0.0

    invalid_tool_calls = _count_invalid_tool_calls(solution_str)
    has_format_violation = is_format_error or invalid_tool_calls > 0

    if has_format_violation:
        is_correct = False
        reasoning = "Skipped judge because the response format or tool call format is invalid."
        final_score = 0.0
    elif missing_answer:
        is_correct = False
        reasoning = "Skipped judge because the response ended without a final <answer>."
        final_score = 0.0
    else:
        is_correct, reasoning = judge_answer(
            question=question,
            standard_answer=reference,
            model_answer=prediction,
            question_id=question_id,
        )
        final_score = 1.0 if is_correct else 0.0

    if os.getenv("VIDEOROVER_JUDGE_VERBOSE", "").strip() == "1":
        logger.info(
            "Reward id=%s score=%.3f correct=%s format_error=%s missing_answer=%s invalid_tool_calls=%s "
            "question=%s reference=%s prediction=%s reasoning=%s",
            question_id or "N/A",
            final_score,
            is_correct,
            is_format_error,
            missing_answer,
            invalid_tool_calls,
            _preview(question),
            _preview(reference),
            _preview(prediction),
            _preview(reasoning),
        )

    return float(final_score)
