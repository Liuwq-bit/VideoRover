"""Judge VideoDR and VideoRover-Bench predictions using an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools_local import OUTPUT_DIR, config_parser
from utils.judge_prompt import SYSTEM_MESSAGE, get_judge_prompt

csv.field_size_limit(sys.maxsize)
DATASETS = ("videodr", "videorover-bench")
METADATA = ("category", "length", "difficulty", "duration")
FIELDS = (
    "dataset",
    "question_id",
    "question",
    "standard_answer",
    "model",
    "model_answer",
    *METADATA,
    "judge_model",
    "is_correct",
    "reasoning",
    "status",
)

DEFAULT_JUDGE_BASE_URL = "https://api.openai.com/v1"
DEFAULT_JUDGE_MODEL = "gpt-4o-mini"


@dataclass
class JudgeConfig:
    base_url: str = DEFAULT_JUDGE_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_JUDGE_MODEL
    temperature: float = 0.1
    max_tokens: int = 4096

    @classmethod
    def from_env(cls) -> JudgeConfig:
        return cls(
            base_url=os.getenv("JUDGE_BASE_URL", DEFAULT_JUDGE_BASE_URL),
            api_key=os.getenv("JUDGE_API_KEY", ""),
            model=os.getenv("JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
            temperature=float(os.getenv("JUDGE_TEMPERATURE", "0.1")),
            max_tokens=int(os.getenv("JUDGE_MAX_TOKENS", "4096")),
        )


def create_client(config: JudgeConfig | None = None) -> Any:
    cfg = config or JudgeConfig.from_env()
    if not cfg.api_key:
        raise ValueError("Judge API key is required. Set JUDGE_API_KEY.")
    import httpx
    from openai import OpenAI

    # The judge endpoint is intentionally direct: ignore HTTP(S)_PROXY,
    # ALL_PROXY, JUDGE_PROXY, and every other process proxy variable.
    http_client = httpx.Client(trust_env=False, timeout=120.0)
    return OpenAI(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        http_client=http_client,
    )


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


def load_evaluation_records(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if p.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        with p.open(encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL in {p}: {exc}") from exc
                if isinstance(item, dict):
                    records.append(item)
        return records
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict):
            records = []
            for key, item in data.items():
                if isinstance(item, dict):
                    rec = dict(item)
                    rec.setdefault("question_id", key)
                    records.append(rec)
            return records
        raise ValueError(f"Unsupported JSON structure in {path}")
    if p.suffix.lower() in {".csv", ".tsv"}:
        delimiter = "\t" if p.suffix.lower() == ".tsv" else ","
        with p.open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f, delimiter=delimiter))
    raise ValueError(f"Unsupported input format: {path}")


def record_id(row):
    for key in ("question_id", "id", "sample_id"):
        if row.get(key) is not None and str(row[key]).strip():
            return str(row[key]).strip()
    raise ValueError("Missing question ID")


def input_path(args, filename):
    if args.input:
        return Path(args.input).expanduser()
    if args.output_dir:
        return Path(args.output_dir).expanduser() / filename
    dataset = args.dataset or "videorover-bench"
    return (OUTPUT_DIR / "videodr" if dataset == "videodr" else OUTPUT_DIR) / filename


def add_dataset_options(parser):
    parser.add_argument(
        "--dataset", choices=DATASETS, type=str.lower, help="Defaults to the dataset recorded by inference."
    )
    parser.add_argument("--input", help="Override the input file.")
    parser.add_argument("--output-dir", help="Inference run directory containing predictions and judgments.")


def prepare_rows(rows, args, path):
    """Keep the latest result for each question and model in a single run."""
    labels = {str(row["dataset"]).lower() for row in rows if row.get("dataset")}
    hint = "videodr" if "videodr" in path.parts else "videorover-bench"
    dataset = args.dataset or next(iter(labels), hint)
    if dataset not in DATASETS or labels - {dataset}:
        raise ValueError(f"Expected a single {dataset} run, found {sorted(labels)}")
    latest = {}
    for row in rows:
        qid = record_id(row)
        rec = dict(row, dataset=dataset, question_id=qid, model=row.get("model") or "model")
        latest[(qid, rec["model"])] = rec
    if not latest:
        raise ValueError(f"No matching {dataset} records in {path}")
    return list(latest.values())


def parse_verdict(value):
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "correct"}:
        return True
    if text in {"false", "0", "no", "n", "incorrect"}:
        return False
    raise ValueError("Invalid judge verdict")


def judge_answer(row, client, cfg):
    prompt = get_judge_prompt(row["question"], row["standard_answer"], row["model_answer"])
    response = client.chat.completions.create(
        model=cfg.model,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        messages=[{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": prompt}],
    )
    text = (response.choices[0].message.content or "").strip()
    parsed = _extract_json(text)
    if parsed is None:
        return parse_verdict(text), text
    return parse_verdict(parsed.get("is_correct")), str(parsed.get("reasoning") or "")


def failed(row):
    return row.get("status") == "error" or str(row.get("reasoning", "")).startswith(
        ("Judgment process error:", "Processing error:", "Failed to parse judgment result:")
    )


def write_csv(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def predictions(rows):
    for rec in rows:
        if "model_name" in rec and isinstance(rec["model_name"], dict):
            for name, output in rec["model_name"].items():
                yield dict(rec, model=name, model_answer=output["agentic"]["answer"])
        else:
            if "model_answer" not in rec:
                raise ValueError("Expected predictions with model_answer, not raw annotations.")
            yield rec


def judge_records(records, path, cfg, workers):
    def key(r):
        return (record_id(r), r["model"])

    prior = load_evaluation_records(path) if path.exists() else []
    if any(r.get("dataset") and r["dataset"] != records[0]["dataset"] for r in prior):
        raise ValueError("Output belongs to a different benchmark. Choose another --output-csv.")
    existing = {key(r): r for r in prior if not failed(r)}
    results = {}
    tasks = []
    for rec in records:
        row = {k: rec.get(k, "") for k in FIELDS}
        answer = rec.get("standard_answer", rec.get("ground_truth"))
        row["standard_answer"] = "" if answer is None else str(answer)
        if not row["standard_answer"].strip() or not row["question"]:
            raise ValueError(f"Missing question or ground truth for {record_id(rec)}")
        row["judge_model"] = cfg.model
        prev = existing.get(key(row))
        if not str(row["model_answer"] or "").strip():
            row.update(is_correct=False, reasoning="Answer is empty", status="empty")
        elif prev and all(
            prev.get(k) == row[k] for k in ("question", "standard_answer", "model_answer", "judge_model")
        ):
            row.update(is_correct=parse_verdict(prev["is_correct"]), reasoning=prev["reasoning"], status="ok")
        else:
            tasks.append(row)
            continue
        results[key(row)] = row

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{records[0]['dataset']}: {len(records)} predictions, {len(tasks)} pending")
    if tasks:
        from tqdm import tqdm

        client = create_client(cfg)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(judge_answer, row, client, cfg): row for row in tasks}
                for future in tqdm(as_completed(futures), total=len(tasks), desc="Judge"):
                    row = futures[future]
                    try:
                        correct, reason = future.result()
                        row.update(is_correct=correct, reasoning=reason, status="ok")
                    except Exception as exc:  # noqa: BLE001 - isolate each provider failure for retry.
                        row.update(
                            is_correct="",
                            reasoning=f"{type(exc).__name__} (HTTP {getattr(exc, 'status_code', 'N/A')})",
                            status="error",
                        )
                    results[key(row)] = row
                    write_csv(path, results.values())
        finally:
            client.close()
    ordered = [results[key(r)] for r in records]
    write_csv(path, ordered)
    try:
        import pandas as pd

        pd.DataFrame(ordered).to_excel(path.with_suffix(".xlsx"), index=False)
    except (ImportError, ValueError, OSError) as exc:
        print(f"Optional Excel export skipped: {type(exc).__name__}")
    return ordered


def main():
    parser = argparse.ArgumentParser(parents=[config_parser()], description=__doc__)
    add_dataset_options(parser)
    defaults = JudgeConfig.from_env()
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--base-url", default=defaults.base_url)
    parser.add_argument("--api-key", default=defaults.api_key)
    parser.add_argument("--model", default=defaults.model)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--max-tokens", type=int, default=defaults.max_tokens)
    args = parser.parse_args()
    path = input_path(args, "trajectories.jsonl")
    out_dir = Path(args.output_dir).expanduser() if args.output_dir else path.parent
    dest = args.output_csv or out_dir / (path.stem + "_judge.csv")
    if path.resolve() == dest.resolve() or args.workers < 1:
        parser.error("Use a separate output file and at least one worker.")
    cfg = JudgeConfig(args.base_url, args.api_key, args.model, args.temperature, args.max_tokens)
    rows = prepare_rows(list(predictions(load_evaluation_records(path))), args, path)
    if any(r.get("model_answer") for r in rows) and not cfg.api_key and not dest.exists():
        parser.error("Set JUDGE_API_KEY in the environment or private config file.")
    results = judge_records(rows, dest, cfg, args.workers)
    errors = sum(failed(r) for r in results)
    report = [
        f"Dataset: {results[0]['dataset']}",
        f"Judge: {cfg.model}",
        f"Total questions: {len({r['question_id'] for r in results})}",
        f"Total evaluations: {len(results)}",
    ]
    if errors:
        report.append(f"{errors} judge errors. Rerun to retry before reporting accuracy.")
    else:
        correct = sum(r["is_correct"] for r in results)
        report.extend([f"Correct: {correct}", f"Accuracy(%): {100 * correct / len(results):.2f}"])
        for model in sorted({r["model"] for r in results}):
            group = [r for r in results if r["model"] == model]
            report.append(f"{model}: {sum(r['is_correct'] for r in group)}/{len(group)}")
        wrong = [r for r in results if not r["is_correct"]]
        if wrong:
            report.append("Incorrect Answer Examples (Top 5)")
            for row in wrong[:5]:
                report.append(
                    f"#{row['question_id']} {row['question']}\nReference: {row['standard_answer']}\nPrediction: {row['model_answer']}\nReason: {row['reasoning']}"
                )
    text = "\n".join(report)
    dest.with_name("judge_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text.split("Incorrect Answer Examples")[0].rstrip())
    print(f"Judgments: {dest}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
