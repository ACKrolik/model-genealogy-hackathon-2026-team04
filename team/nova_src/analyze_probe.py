"""Diagnose the scoring rule from metric_probe.py dry-run results.

    python analyze_probe.py [--dir ../outputs/metric_probe]
Reads results.json + meta.json and prints a per-student table, then a diagnosis:
  1. noise              repeat of the exact probe (p11 vs p01)
  2. proper vs ranking  drops for 0.9/0.1, 0.6/0.4, 0.5 vs exact. Ranking metrics (AUC/precision@k) don't move for
                        the first two; for proper rules the drop ratios fingerprint the loss:
                        Brier (squared): d90/d50 = 0.04, d60/d50 = 0.64 | log: 0.152, 0.737 | absolute: 0.20, 0.80
  3. FP vs FN cost      p05 (+0.2 on every negative cell) vs p06 (one positive dropped); checks whether students are
                        normalised by their number of positives (d6 x n_pos ~ constant) or cells weigh equally (d6 ~ constant)
  4. amounts            p07 (true token means) vs p01, and p08 (x2) vs p07
  5. capabilities       p09 teacher-wide vs per-capability exact
  6. clean students     p10 controls at 0.3 vs {} -> cost of a false positive on an undistilled student
Ends with a 'how to optimize' rule for make_submission.py (calibrate / sharpen / threshold / amounts)."""
import argparse, json, pathlib, statistics as st

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(HERE.parent / "outputs/metric_probe"))
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    R = json.load(open(d / "results.json")); M = json.load(open(d / "meta.json"))
    need = ["p01_exact", "p04_half"]
    miss = [n for n in need if n not in R]
    if miss:
        raise SystemExit(f"missing probes {miss} in results.json")
    S = sorted(R["p01_exact"]["public_student_scores"])
    ctrl = set(M["controls"]); dist = [s for s in S if s not in ctrl]
    sc = lambda n, s: R.get(n, {}).get("public_student_scores", {}).get(s)
    short = lambda s: s.split("/")[-1][:8]

    names = [n for n in sorted(R) if len(R[n].get("public_student_scores", {})) > 2]  # full probes only in the table
    print("public score per probe: " + "  ".join(f"{n.split('_', 1)[0]}={R[n]['public_score']:.2f}" for n in names))
    print(f"\n{'student':10s}{'npos':>5s}" + "".join(f"{n.split('_', 1)[0]:>8s}" for n in names))
    for s in S:
        print(f"{short(s):10s}{M['n_pos'].get(s, 0):5d}" + "".join(f"{sc(n, s):8.2f}" if sc(n, s) is not None else f"{'-':>8s}" for n in names)
              + ("   (control)" if s in ctrl else ""))

    def drop(n, base="p01_exact", who=dist):
        v = [sc(base, s) - sc(n, s) for s in who if sc(n, s) is not None and sc(base, s) is not None]
        return (st.mean(v), v) if v else (None, [])

    print("\n=== diagnosis (drops = exact minus probe, mean over distilled students)")
    noise = None
    if "p11_exact_ctrl0" in R:
        noise = max(abs(sc("p01_exact", s) - sc("p11_exact_ctrl0", s)) for s in S)
        print(f"1. noise: max |p01 - p11| = {noise:.3f} ({'deterministic' if noise < 1e-6 else 'NON-deterministic scoring'})")
    tol = max(0.25, 3 * (noise or 0))
    ex = st.mean(sc("p01_exact", s) for s in dist)
    print(f"   exact key scores {ex:.2f} on distilled students"
          + (f", {st.mean(sc('p01_exact', s) for s in ctrl):.2f} on controls" if ctrl else ""))
    if "p00_empty" in R:
        print(f"   all-zero scores {st.mean(sc('p00_empty', s) for s in dist):.2f} distilled / "
              f"{st.mean(sc('p00_empty', s) for s in ctrl) if ctrl else float('nan'):.2f} controls")

    d90, _ = drop("p02_soft90"); d60, _ = drop("p03_soft60"); d50, _ = drop("p04_half")
    kind = "unknown"
    if None not in (d90, d60, d50):
        print(f"2. drops: 0.9/0.1 -> {d90:.3f}, 0.6/0.4 -> {d60:.3f}, 0.5 -> {d50:.3f}")
        if abs(d90) <= tol and abs(d60) <= tol and d50 > tol:
            kind = "ranking"
            print("   -> RANKING metric (AUC-like): calibration doesn't matter, only the order of cells")
        elif d50 > tol:
            r90, r60 = d90 / d50, d60 / d50
            fp = {"brier": (0.04, 0.64), "log": (0.152, 0.737), "absolute": (0.2, 0.8)}
            dist2 = {k: (r90 - x) ** 2 + (r60 - y) ** 2 for k, (x, y) in fp.items()}
            kind = min(dist2, key=dist2.get)
            print(f"   ratios d90/d50 = {r90:.3f}, d60/d50 = {r60:.3f} -> closest: {kind.upper()} "
                  f"(distances: " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(dist2.items(), key=lambda x: x[1])) + ")")
        else:
            print("   -> 0.5 everywhere does not hurt: probabilities may be thresholded at 0.5 (or ignored); check by hand")

    d5, v5 = drop("p05_fp20"); d6, v6 = drop("p06_drop1"); per_fp = float("nan")
    if d5 is not None and d6 is not None:
        nneg = {s: M["n_cells"] - M["n_pos"][s] for s in dist}
        per_fp = st.mean(sc("p01_exact", s) - sc("p05_fp20", s) for s in dist) / st.mean(nneg.values())
        print(f"3. +0.2 on all negatives: -{d5:.3f}/student (~{per_fp:.4f} per negative cell); "
              f"one positive dropped: -{d6:.3f}/student")
        x = [(M["n_pos"][s], sc("p01_exact", s) - sc("p06_drop1", s)) for s in dist if sc("p06_drop1", s) is not None]
        if len(x) >= 3:
            raw = [v for _, v in x]; norm = [n * v for n, v in x]
            cv = lambda z: st.pstdev(z) / (abs(st.mean(z)) + 1e-9)
            per = "per-student normalised by #positives" if cv(norm) < cv(raw) else "per-cell (each positive weighs the same)"
            print(f"   FN drop vs #positives: CV raw {cv(raw):.2f}, CV x n_pos {cv(norm):.2f} -> {per}")
            print("   " + ", ".join(f"n_pos {n}: -{v:.2f}" for n, v in sorted(x)))
        if kind == "brier" and per_fp > 0:
            print(f"   Brier-implied weight positive:negative cell = {(d6 / 1.0) / (per_fp / 0.04):.1f} : 1")

    d7, _ = drop("p07_amount_true"); d8 = None
    if "p08_amount_x2" in R and "p07_amount_true" in R:
        d8 = st.mean(sc("p07_amount_true", s) - sc("p08_amount_x2", s) for s in dist)
    if d7 is not None:
        print(f"4. amounts with the TRUE token mean vs plain 1.0: {-d7:+.3f}/student"
              + (f"; doubling the mean: {-d8:+.3f}/student" if d8 is not None else ""))
        if abs(d7) <= tol and (d8 is None or abs(d8) <= tol):
            print("   -> amounts look ignored (or treated as p=1); no gain from token estimates")
        elif d8 is not None and d8 > tol:
            print("   -> token accuracy IS scored; worth it only if our estimates beat the error of doubling")

    d9, _ = drop("p09_teacherwide")
    if d9 is not None:
        print(f"5. teacher-wide instead of per-capability: -{d9:.3f}/student (cost of ignoring capability)")

    if "p10_ctrl30" in R and ctrl:
        c10 = st.mean(sc("p01_exact", s) - sc("p10_ctrl30", s) for s in ctrl)
        print(f"6. controls at 0.3 everywhere vs {{}}: -{c10:.3f}/control student "
              f"({c10 / M['n_cells']:.4f} per cell; distilled negatives at 0.2 cost {per_fp:.4f}/cell)")

    if all(k in R for k in ("p12_only_ctrl_empty", "p13_only_d3b3_empty", "p14_ctrl_d3b3_empty")):
        a12, a13, a14 = (R[k]["public_score"] for k in ("p12_only_ctrl_empty", "p13_only_d3b3_empty", "p14_ctrl_d3b3_empty"))
        print(f"7. subsets: {{}} on control alone = {a12:.3f}, on d3b3835d alone = {a13:.3f}, both = {a14:.3f} "
              f"(mean of the two = {(a12 + a13) / 2:.3f} -> public score is "
              f"{'the plain mean over submitted students' if abs(a14 - (a12 + a13) / 2) < 0.01 else 'NOT a plain mean (weighted?)'})")
        for k in ("p12_only_ctrl_empty", "p13_only_d3b3_empty", "p14_ctrl_d3b3_empty"):
            ps = R[k].get("public_student_scores", {})
            if ps:
                print(f"   {k}: " + ", ".join(f"{short(x)} {v:.2f}" for x, v in ps.items()))

    print("\n=== how to optimize (make_submission.py)")
    if kind == "ranking":
        print("- Ranking metric: any monotone transform is fine; DON'T zero cells (--zero-below 0) because omitted cells "
              "tie at 0; spend effort on ordering (feature choice), not calibration.")
    elif kind == "brier":
        print("- Brier-like (proper): submit CALIBRATED probabilities. Zeroing cells only helps if p is overestimated: "
              "use --zero-below ~0.02-0.05, not 0.1, unless the leave-pair-out Brier sweep says otherwise. Don't sharpen.")
    elif kind == "log":
        print("- Log-loss-like: calibrated probabilities and NEVER exact 0/1 on uncertain cells. Set --zero-below 0 and "
              "clip to [0.01, 0.99]; omitted cells (=0) on true positives are catastrophic.")
    elif kind == "absolute":
        print("- Absolute-error-like: optimum is the MEDIAN, so SHARPEN: cells with p>0.5 -> 1, else omit (--zero-below 0.5).")
    else:
        print("- Undetermined: keep calibrated probabilities and the current leave-pair-out choices.")
    if d9 is not None and d9 > tol:
        print("- Capability matters: keep per-capability cells (no teacher-wide shortcuts).")
    if d7 is not None and d8 is not None:
        print("- Amounts: " + ("leave OFF (no gain)." if abs(d7) <= tol and abs(d8) <= tol else
                               "token error is scored; use --amounts confident only if our estimates are within ~x2."))


if __name__ == "__main__":
    main()
