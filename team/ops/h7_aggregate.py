"""Develop only on dev probe rows; per-checkpoint paired contrasts and t-statistics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAPS = ("reasoning", "math", "IF", "agentic")
TEACHERS = {"large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"}
DEV = {repo.rsplit("/", 1)[-1][:8] for repo in json.loads((ROOT / "data/public_key_dev.json").read_text())}
assert len(DEV) == 7 and not DEV.intersection({"fc7a68f0", "d3b3835d"})


def standardize(values):
    return (values - values.mean()) / max(float(values.std(ddof=0)), 1e-9)


def aggregate(items, signals, path):
    rows = []
    for student, data in items.groupby("model"):
        data = data.copy()
        assert not data.duplicated(["category", "id", "teacher"]).any()
        for category, part in [(cap, data[data.category == cap]) for cap in CAPS] + [("all", data)]:
            part = part.copy()
            peers = part.groupby(["category", "id"], sort=False)
            part = part[peers.teacher.transform("nunique") == len(TEACHERS)].copy()
            if part.empty:
                continue
            for signal in signals:
                centered = part[signal] - part.groupby(["category", "id"])[signal].transform("mean")
                grouped = centered.groupby(part.teacher)
                mean = grouped.mean()
                error = grouped.std() / np.sqrt(grouped.count())
                if signal == "mean_lp":
                    values = standardize(part.groupby("teacher")[signal].mean())
                elif len(part) == len(TEACHERS):
                    values = standardize(mean)
                else:
                    values = standardize(mean / error.fillna(0).clip(lower=1e-6))
                for teacher, value in values.items():
                    rows.append((student, teacher, category, signal + "_z", value))
    result = pd.DataFrame(rows, columns=["student", "teacher", "category", "feature", "value"])
    result = result.pivot(index=["student", "teacher", "category"], columns="feature", values="value").reset_index()
    result.to_parquet(path, index=False)
    print("DEV_COVERAGE", path, sorted(result.student.unique()), len(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("cached", "tokenstats", "gradient"))
    args = parser.parse_args()
    if args.kind == "cached":
        signals = ["mean_lp", "byte_lp", "zlib_lp", "prompt_rank", "prompt_margin"]
        items = pd.read_parquet(ROOT / "outputs/h7/cached_items.parquet", filters=[("model", "in", sorted(DEV))])
    else:
        signals = (["mean_lp", "min_k", "min_k_pp", "pert_margin"] if args.kind == "tokenstats"
                   else ["mean_lp", "head_grad_affinity"])
        completed = []
        for student in sorted(DEV):
            path = ROOT / "outputs/h7/tokenstats" / (student + ".parquet")
            if path.exists():
                frame = pd.read_parquet(path)
                if len(frame) == 64 and set(frame.model) == {student} and set(signals).issubset(frame):
                    completed.append(frame)
                    continue
            print("PRIOR_FALLBACK_INCOMPLETE", student, flush=True)
        if not completed:
            raise RuntimeError("No complete 8-prompt x 8-teacher checkpoint tables")
        items = pd.concat(completed, ignore_index=True)
    items = items[items.teacher.isin(TEACHERS)].dropna(subset=signals)
    aggregate(items, signals, ROOT / f"outputs/h7_iso_{args.kind}_dev.parquet")


if __name__ == "__main__":
    main()
