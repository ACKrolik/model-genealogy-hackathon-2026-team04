#!/usr/bin/env python3
"""Build an offline genealogy prior; Python 3.11+, standard library only.

The server scoring formula is unavailable. Probabilities are posterior means
under an explicit Bernoulli model, optimal for Brier/log loss under that model,
not a claim of optimality for the unknown challenge score. Never submits.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def architecture(metadata):
    config = metadata.get("config", {})
    kind = config.get("model_type", "")
    if kind in ("gemma4", "gemma4_text"):
        return "Gemma4 31B"
    if kind in ("gemma4_unified", "gemma4_unified_text"):
        return "Gemma4 12B"
    if kind == "gpt_oss":
        return "gpt-oss-20b"
    if kind == "apertus1p5_text":
        return "Apertus 1.5 8B"
    return "unknown (weights-only)"


def load_data(data_dir=ROOT / "data"):
    data_dir = Path(data_dir)
    manifest = read_json(data_dir / "challenge.json")
    architectures, keys = {}, {}
    for sid, student in manifest["students"].items():
        name = sid.rsplit("/", 1)[-1]
        architectures[sid] = architecture(read_json(data_dir / "models" / f"{name}.json"))
        if student["split"] != "public":
            continue  # Never inspect private answer keys, even if present locally.
        key = read_json(data_dir / "answer_keys" / f"{name}.json")
        for cap in manifest["capabilities"]:
            for teacher in student["teachers"]:
                y = key["ground_truth"][cap][teacher]
                amount = key["token_ground_truth"][cap][teacher]
                if y not in (0, 1) or not math.isfinite(amount) or amount < 0:
                    raise ValueError(f"Invalid answer key for {sid}")
                if bool(y) != (amount > 0):
                    raise ValueError(f"Presence and amount disagree for {sid}")
        keys[sid] = key
    return manifest, architectures, keys


def fit_predict(manifest, architectures, keys, targets=None, *, method="global",
                alpha=0.5, strength=4.0, amounts=False):
    """Only `keys` supply labels; callers must exclude held-out students.

    Global p=(successes+alpha)/(eligible students+2*alpha).
    Architecture p=(group successes+strength*global p)/(group n+strength).
    Unknown architecture uses the global estimate. Amounts are unconditional
    empirical moments, including zero; group moments use the same mixture.
    """
    if method not in ("global", "architecture"):
        raise ValueError("Unknown prior method")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError("strength must be finite and positive")
    if not keys:
        raise ValueError("At least one public training key is required")
    if not set(keys) <= {s for s, v in manifest["students"].items() if v["split"] == "public"}:
        raise ValueError("Training keys must belong to public students")
    predictions = {}
    for sid in sorted(manifest["students"] if targets is None else targets):
        student = manifest["students"][sid]
        predictions[sid] = {}
        for cap in manifest["capabilities"]:
            predictions[sid][cap] = {}
            for teacher in student["teachers"]:
                eligible = [s for s in keys if teacher in manifest["students"][s]["teachers"]]
                if not eligible:
                    raise ValueError(f"No training data for {teacher}")
                ys = [keys[s]["ground_truth"][cap][teacher] for s in eligible]
                p = (sum(ys) + alpha) / (len(ys) + 2 * alpha)
                xs = [keys[s]["token_ground_truth"][cap][teacher] for s in eligible]
                mean, second = fmean(xs), fmean(x*x for x in xs)
                group = [s for s in eligible if architectures[s] == architectures[sid]]
                if method == "architecture" and not architectures[sid].startswith("unknown") and group:
                    n = len(group)
                    p = (sum(keys[s]["ground_truth"][cap][teacher] for s in group) + strength*p) / (n+strength)
                    gx = [keys[s]["token_ground_truth"][cap][teacher] for s in group]
                    mean = (sum(gx) + strength*mean) / (n+strength)
                    second = (sum(x*x for x in gx) + strength*second) / (n+strength)
                value = {"mean": mean, "variance": max(0.0, second-mean*mean)} if amounts else p
                predictions[sid][cap][teacher] = value
    validate_submission(predictions, manifest, amounts=amounts, targets=targets)
    return predictions


def validate_submission(predictions, manifest, *, amounts=False, targets=None):
    expected = set(manifest["students"] if targets is None else targets)
    if set(predictions) != expected:
        raise ValueError("Student coverage differs from manifest")
    for sid, row in predictions.items():
        if set(row) != set(manifest["capabilities"]):
            raise ValueError(f"Capability coverage differs for {sid}")
        for cells in row.values():
            if set(cells) != set(manifest["students"][sid]["teachers"]):
                raise ValueError(f"Teacher coverage differs for {sid}")
            for value in cells.values():
                if amounts:
                    if set(value) != {"mean", "variance"} or not all(math.isfinite(x) and x >= 0 for x in value.values()):
                        raise ValueError("Invalid amount moments")
                elif not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("Invalid probability")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "submission_prior.json")
    parser.add_argument("--method", choices=("global", "architecture"), default="global")
    parser.add_argument("--alpha", type=float, default=0.5, help="Symmetric Beta pseudocount per outcome")
    parser.add_argument("--strength", type=float, default=4.0, help="Architecture shrinkage pseudo-students")
    parser.add_argument("--amounts", action="store_true", help="Experimental unconditional moments; unknown official scoring")
    args = parser.parse_args()
    manifest, architectures, keys = load_data(args.data_dir)
    output = fit_predict(manifest, architectures, keys, method=args.method,
                         alpha=args.alpha, strength=args.strength, amounts=args.amounts)
    write_json(args.output, output)
    print(f"Wrote {len(output)} students to {args.output}; no network calls")


if __name__ == "__main__":
    main()
