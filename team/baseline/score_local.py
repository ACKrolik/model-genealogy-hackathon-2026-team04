#!/usr/bin/env python3
"""Offline LOO diagnostics, NOT a reproduction of the unknown official score."""

import argparse
import math
from pathlib import Path
from statistics import fmean

from make_prior_submission import ROOT, fit_predict, load_data, write_json


def metrics(prediction, key, manifest, sid):
    briers, logs = [], []
    for cap in manifest["capabilities"]:
        for teacher in manifest["students"][sid]["teachers"]:
            p = prediction[cap][teacher]
            y = key["ground_truth"][cap][teacher]
            briers.append((p-y)**2)
            logs.append(-math.log(max(1e-15, p if y else 1-p)))
    return {"brier": fmean(briers), "log_loss_nats_clipped_1e-15": fmean(logs)}


def evaluate(manifest, architectures, keys, *, method="global", alpha=0.5, strength=4.0,
             group_duplicates=False):
    scores = {}
    for sid, key in sorted(keys.items()):
        # Grouped sensitivity excludes exact duplicate recipes as well as sid.
        training = {s: k for s, k in keys.items() if s != sid and (not group_duplicates or k != key)}
        prediction = fit_predict(manifest, architectures, training, [sid], method=method,
                                 alpha=alpha, strength=strength)[sid]
        scores[sid] = metrics(prediction, key, manifest, sid)
    return {"mean": {metric: fmean(s[metric] for s in scores.values()) for metric in next(iter(scores.values()))},
            "per_student": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation.json")
    args = parser.parse_args()
    manifest, architectures, keys = load_data(args.data_dir)
    result = {"official_score": None,
              "warning": "Scoring formula absent from supplied JS; Brier/log loss are diagnostics only. Lower is better.",
              "log_loss_clip": 1e-15, "public_students": len(keys), "cells_per_student": 36, "strategies": {}}
    for name, method, alpha in [("empirical", "global", 0.0), ("global_jeffreys", "global", 0.5),
                                ("architecture_strength4", "architecture", 0.5)]:
        result["strategies"][name] = {
            "loo": evaluate(manifest, architectures, keys, method=method, alpha=alpha),
            "leave_duplicate_recipe_out": evaluate(manifest, architectures, keys, method=method,
                                                     alpha=alpha, group_duplicates=True)}
    zero_scores = {}
    for sid, key in keys.items():
        zero = {c: {t: 0.0 for t in manifest["students"][sid]["teachers"]} for c in manifest["capabilities"]}
        zero_scores[sid] = metrics(zero, key, manifest, sid)
    result["all_zero_diagnostic"] = {m: fmean(s[m] for s in zero_scores.values()) for m in next(iter(zero_scores.values()))}
    write_json(args.output, result)
    for name, item in result["strategies"].items():
        print(name, "LOO", item["loo"]["mean"], "grouped", item["leave_duplicate_recipe_out"]["mean"])
    print("Official score unavailable; no server requests made.")


if __name__ == "__main__":
    main()
