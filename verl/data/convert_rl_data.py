"""Convert VideoRover's Hugging Face rl_data.jsonl to the verl training format."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = Path(__file__).resolve().parent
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


def convert_row(row: dict, video_dir: Path | None) -> dict:
    for field in ("question", "answer", "video_path"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"Expected a non-empty string for {field}")

    video = row["video_path"]
    if video_dir is not None:
        video = str(video_dir / Path(video).name)

    return {
        "data_source": "rag_rl_data",
        "prompt": [
            {"content": SYSTEM_PROMPT, "role": "system"},
            {"content": "<video>\n" + row["question"], "role": "user"},
        ],
        "videos": [
            {
                "fps": 1,
                "max_frames": 256,
                "max_pixels": 50176,
                "min_frames": 16,
                "min_pixels": 3136,
                "video": video,
            }
        ],
        "reward_model": {"ground_truth": row["answer"]},
        "extra_info": {"answer": row["answer"], "data_type": "qa"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "rl_data.jsonl")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "rl_train_data.parquet")
    parser.add_argument(
        "--video-dir", type=Path, help="Directory containing the MP4 files. By default, keep the JSONL paths."
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")

    rows = []
    with args.input.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected a JSON object")
                rows.append(convert_row(row, args.video_dir))
            except ValueError as exc:
                parser.error(f"{args.input}:{number}: {exc}")
    if not rows:
        parser.error(f"No records found in {args.input}")

    table = pa.Table.from_pylist(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.output)
    print(f"Wrote {table.num_rows} examples to {args.output}")


if __name__ == "__main__":
    main()
