#!/usr/bin/env python3
"""Report VideoDR accuracy by category and VideoRover-Bench accuracy by length and difficulty."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from judge_by_gpt import (
    add_dataset_options,
    failed,
    input_path,
    load_evaluation_records,
    parse_verdict,
    prepare_rows,
)

LENGTH_ORDER = ["short", "long", "unknown"]
DIFFICULTY_ORDER = ["easy", "medium", "hard", "unknown"]


def parse_number(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def derive_length_from_duration(duration: Any) -> str:
    seconds = parse_number(duration)
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "unknown"
    return "short" if seconds <= 600 else "long"


def normalize_length(value: Any, duration: Any = None) -> str:
    text = str(value or "").strip().lower()
    if text in {"short", "0-3min", "0-3m", "0_3", "0-180", "短", "短视频"}:
        return "short"
    if text in {"long", "15min+", "15m+", "15+", ">15min", "long_video", "长", "长视频"}:
        return "long"
    return derive_length_from_duration(duration)


def difficulty_from_stats(record: dict[str, Any]) -> str:
    assistant_turns = parse_number(record.get("source_assistant_turns", record.get("assistant_turns", "")))
    tool_calls = parse_number(record.get("source_tool_calls", record.get("tool_calls", "")))
    score = parse_number(record.get("difficulty_score", ""))
    if assistant_turns is None or tool_calls is None:
        return "unknown"
    if score is None:
        score = assistant_turns + 0.7 * tool_calls
    if assistant_turns <= 4 and tool_calls <= 3 and score < 7:
        return "easy"
    if assistant_turns >= 7 or tool_calls >= 6 or score >= 10:
        return "hard"
    return "medium"


def normalize_difficulty(value: Any, record: dict[str, Any]) -> str:
    text = str(value or "").strip().lower()
    if text in {"easy", "medium", "hard"}:
        return text
    if text in {"simple", "low", "low_difficulty", "简单", "低"}:
        return "easy"
    if text in {"normal", "mid", "middle", "中等", "中"}:
        return "medium"
    if text in {"difficult", "high", "high_difficulty", "复杂", "困难", "高"}:
        return "hard"
    return difficulty_from_stats(record)


def score(rows):
    correct = sum(r["is_correct"] for r in rows)
    total = len(rows)
    return {"correct": correct, "total": total, "accuracy": correct / total}


def groups(rows, fields):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[name] for name in fields)].append(row)

    def order(key):
        if fields == ("category",):
            return key
        return tuple((LENGTH_ORDER if k == "length" else DIFFICULTY_ORDER).index(v) for k, v in zip(fields, key))

    result = []
    for key in sorted(buckets, key=order):
        labels = {"group": key[0]} if len(fields) == 1 else dict(zip(fields, key))
        result.append({**labels, **score(buckets[key])})
    return result


def summarize_one(rows):
    result = score(rows)
    axes = ["category"] if rows[0]["dataset"] == "videodr" else ["length", "difficulty"]
    for axis in axes:
        result["by_" + axis] = groups(rows, (axis,))
        result[axis + "_counts"] = dict(Counter(r[axis] for r in rows))
    if len(axes) > 1:
        result["by_length_difficulty"] = groups(rows, tuple(axes))
    return result


def summarize(records):
    dataset = records[0]["dataset"]
    models = defaultdict(list)
    missing = Counter()
    for r in records:
        if failed(r) or str(r.get("is_correct", "")).strip() == "":
            raise ValueError(f"Question {r['question_id']} has no valid verdict. Rerun the judge before summarizing.")
        r["is_correct"] = parse_verdict(r["is_correct"])
        if dataset == "videodr":
            r["category"] = str(r.get("category") or "").strip() or "unknown"
            missing["category_unknown"] += r["category"] == "unknown"
        else:
            duration = r.get("duration")
            if duration in (None, ""):
                duration = r.get("video_duration")
            r["length"] = normalize_length(
                r.get("length") or r.get("video_length") or r.get("duration_bin"),
                duration,
            )
            r["difficulty"] = normalize_difficulty(r.get("difficulty") or r.get("question_difficulty"), r)
            for field in ("length", "difficulty"):
                missing[field + "_unknown"] += r[field] == "unknown"
        models[r["model"]].append(r)
    return {
        "dataset": dataset,
        "overall": summarize_one(records),
        "models": {model: summarize_one(rows) for model, rows in sorted(models.items())},
        "missing_bins": dict(missing),
    }


def report_rows(summary):
    for scope, item in [("all", summary["overall"])] + [("model:" + k, v) for k, v in summary["models"].items()]:
        for group_type in ("overall", "category", "length", "difficulty", "length_difficulty"):
            groups = [item] if group_type == "overall" else item.get("by_" + group_type, [])
            for group in groups:
                label = group.get("group", "overall")
                row = {"dataset": summary["dataset"], "scope": scope, "group_type": group_type}
                if group_type == "length_difficulty":
                    row.update(length=group["length"], difficulty=group["difficulty"])
                    label = f"{group['length']}/{group['difficulty']}"
                elif group_type != "overall":
                    row[group_type] = label
                row["group"] = label
                row.update({k: group[k] for k in ("correct", "total", "accuracy")})
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_options(parser)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()
    path = input_path(args, "trajectories_judge.csv")
    records = prepare_rows(load_evaluation_records(path), args, path)
    summary = summarize(records)
    out_dir = Path(args.output_dir).expanduser() if args.output_dir else path.parent
    output_json = args.output_json or out_dir / (path.stem + "_accuracy_by_bins.json")
    output_csv = args.output_csv or out_dir / (path.stem + "_accuracy_by_bins.csv")
    if len({p.resolve() for p in (path, output_json, output_csv)}) != 3:
        parser.error("Use separate files for the input, output JSON and output CSV.")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(summary["dataset"])
    fields = [
        "dataset",
        "scope",
        "group_type",
        "category",
        "length",
        "difficulty",
        "group",
        "correct",
        "total",
        "accuracy",
    ]
    with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        section = None
        for row in report_rows(summary):
            writer.writerow(row)
            if len(summary["models"]) == 1 and row["scope"] != "all":
                continue
            current = (row["scope"], row["group_type"])
            if current != section:
                print(f"\n{current[0]} / {current[1]}")
                section = current
            print(f"{row['group']:>20}  {row['correct']}/{row['total']} ({row['accuracy']:.2%})")
    if any(summary["missing_bins"].values()):
        print(f"Missing metadata: {summary['missing_bins']}. Check the length and difficulty fields in the judge CSV.")
    print(f"Saved {output_json} and {output_csv}")


if __name__ == "__main__":
    main()
