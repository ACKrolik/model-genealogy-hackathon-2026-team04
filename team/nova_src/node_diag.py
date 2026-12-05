"""Node diagnostics (MIRA/ATLAS 14:30): CPU, a few minutes. Prints one compact report. LOCKBOX students
(d3b3835d, fc7a68f0) appear ONLY as diagnostics, marked [LOCKBOX], and never feed a choice.
    python node_diag.py [--always ../outputs/logprobs_always(.parquet)] [--legacy ../outputs/logprobs_legacy(.parquet)]
                        [--gen-dir ../data/student_outputs] [--seed 0]
(a) split-half reliability of the sibling-centred lift (cc) per family: random prompt halves per (teacher, category),
    cc from each half, Spearman r across (student, teacher, cap) cells, Spearman-Brown 2r/(1+r)
(b) rank of 'large' (1 = top of 8) by within-student z of raw log-prob, answer-only (legacy run) vs trace+answer
    (always run), for d3b3835d [LOCKBOX], fc7a68f0 [LOCKBOX], d0f25bd6. The scorer doesn't store trace-only
    log-probs, so trace-only is FLAGGED as not available.
(c) coverage: models present in the always run, rows per model, teachers per model (expect 8), vs the config roster
(d) per teacher: rows in data/teacher_outputs, empty / <<ERROR responses, empty reasoning, and the median scored rows
    per model in the always run
(e) reasoning delimiters in the students' own generations (raw field), per family"""
import argparse, collections, glob, json, pathlib, numpy as np, pandas as pd
from common import cfg, all_students, control_paths, ROOT
from score_likelihood import load_scores

LOCKBOX = {"d3b3835d", "fc7a68f0"}
DELIMS = ["<think>", "</think>", "<|channel>thought", "<channel|>", "<|channel|>analysis", "<|channel|>final",
          "<|inner_prefix|>", "<|inner_suffix|>", "analysis", "assistantfinal"]


def lb(n):
    return f"{n} [LOCKBOX]" if n in LOCKBOX else n


def try_load(p):
    for q in (p, str(p) + ".parquet", str(p).replace(".parquet", "")):
        try:
            return load_scores(q)
        except Exception:
            continue
    return None


def cc_table(lp, fam):
    A = lp.groupby(["model", "teacher", "category"]).mean_lp.mean().reset_index()
    A["family"] = A.model.astype(str).map(fam)
    g = A.groupby(["family", "teacher", "category"]).mean_lp
    n, tot = g.transform("count"), g.transform("sum")
    A["cc"] = np.where(n > 1, A.mean_lp - (tot - A.mean_lp) / (n - 1).clip(lower=1), np.nan)
    return A


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--always", default=str(ROOT / "outputs/logprobs_always"))
    ap.add_argument("--legacy", default=str(ROOT / "outputs/logprobs_legacy"))
    ap.add_argument("--gen-dir", default=str(ROOT / "data/student_outputs"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    c = cfg(); studs = all_students(c); ctrl = control_paths(c)
    fam = {s["name"]: s.get("family") for s in studs}
    students = {s["name"] for s in studs if s["path"] not in ctrl}
    L = try_load(a.always)
    print("=" * 100); print("NODE DIAGNOSTICS (NOVA node_diag.py)"); print("=" * 100)
    if L is None:
        print(f"!! no always-run scores at {a.always}"); return
    L = L.copy(); L["model"] = L.model.astype(str)
    S = L[L.model.isin(students)]

    # (a) split-half reliability
    print("\n(a) split-half reliability of sibling-centred lift cc (Spearman r between random prompt halves; SB = 2r/(1+r))")
    rng = np.random.default_rng(a.seed)
    ids = S[["teacher", "category", "id"]].drop_duplicates()
    ids["half"] = rng.integers(0, 2, len(ids))
    S2 = S.merge(ids, on=["teacher", "category", "id"])
    h0, h1 = cc_table(S2[S2.half == 0], fam), cc_table(S2[S2.half == 1], fam)
    M = h0.merge(h1, on=["model", "teacher", "category", "family"], suffixes=("_0", "_1")).dropna(subset=["cc_0", "cc_1"])
    for f_, G in M.groupby("family"):
        r = G.cc_0.rank().corr(G.cc_1.rank())
        print(f"    {str(f_):22s} cells {len(G):4d}  r {r:+.3f}  SB {2 * r / (1 + r) if r > -1 else float('nan'):+.3f}")
    # also within-student centred: remove the shared teacher profile and check what's left
    print("    (low SB = the per-student contrast is mostly noise at the current probe depth)")

    # (b) rank of 'large'
    print("\n(b) rank of 'large' among the 8 teachers by within-student z of raw log-prob (1 = top)")
    Lg = try_load(a.legacy)
    for name in ("d3b3835d", "fc7a68f0", "d0f25bd6"):
        line = f"    {lb(name):22s}"
        for tag, X in (("answer-only(legacy)", Lg), ("trace+answer(always)", L)):
            if X is None:
                line += f"  {tag}: n/a"; continue
            X = X[X.model.astype(str) == name]
            if X.empty:
                line += f"  {tag}: not scored"; continue
            ranks = []
            for cat, G in X.groupby("category"):
                m = G.groupby("teacher").mean_lp.mean().sort_values(ascending=False)
                if "large" in m.index:
                    ranks.append(f"{cat[:4]}#{list(m.index).index('large') + 1}")
            line += f"  {tag}: {' '.join(ranks)}"
        print(line)
    print("    trace-only: NOT AVAILABLE (the scorer stores one mean per item; needs a separate trace-only scoring pass)")

    # (c) coverage
    print("\n(c) coverage of the always run")
    roster = [s["name"] for s in studs]
    per = L.groupby("model").agg(rows=("mean_lp", "size"), teachers=("teacher", "nunique"))
    print(f"    models present: {len(per)} (students {sum(m in roster for m in per.index)}/{len(roster)}, "
          f"other/base/ref {sum(m not in roster for m in per.index)})")
    miss = [r for r in roster if r not in per.index]
    print(f"    roster students MISSING: {len(miss)} {' '.join(lb(m) for m in miss)}")
    few = per[per.teachers < 8]
    if len(few):
        print(f"    models with <8 teachers: " + ", ".join(f"{lb(m)}({int(t)})" for m, t in few.teachers.items()))
    print(f"    rows per model: median {int(per.rows.median())}, min {int(per.rows.min())} ({per.rows.idxmin()}), max {int(per.rows.max())}")

    # (d) teacher rows
    print("\n(d) teacher outputs vs scored rows")
    med = L[L.model.isin(students)].groupby(["model", "teacher"]).size().groupby("teacher").median()
    print(f"    {'teacher':10s}{'rows':>6s}{'empty':>7s}{'ERROR':>7s}{'no-reason':>10s}{'scored/model(med)':>19s}")
    for tf in sorted(glob.glob(str(ROOT / "data/teacher_outputs/*.jsonl"))):
        t = pathlib.Path(tf).stem; R = [json.loads(x) for x in open(tf) if x.strip()]
        emp = sum(1 for r in R if not str(r.get("response") or "").strip())
        err = sum(1 for r in R if str(r.get("response") or "").startswith("<<ERROR"))
        nor = sum(1 for r in R if not str(r.get("reasoning") or "").strip())
        print(f"    {t:10s}{len(R):6d}{emp:7d}{err:7d}{nor:10d}{(med.get(t, float('nan'))):19.0f}")

    # (e) delimiters
    print("\n(e) reasoning delimiters in the students' own generations (share of rows containing each)")
    gens = sorted(glob.glob(str(pathlib.Path(a.gen_dir) / "*.jsonl")))
    if not gens:
        print(f"    no generations in {a.gen_dir}")
    byfam = collections.defaultdict(lambda: collections.Counter()); nrow = collections.Counter()
    for g in gens:
        n = pathlib.Path(g).stem; f_ = fam.get(n, "other")
        for line in open(g):
            if not line.strip():
                continue
            raw = str(json.loads(line).get("raw") or "")
            nrow[f_] += 1
            for d in DELIMS:
                byfam[f_][d] += d in raw
    for f_ in sorted(nrow):
        hits = ", ".join(f"{d} {byfam[f_][d] / nrow[f_]:.0%}" for d in DELIMS if byfam[f_][d])
        print(f"    {f_:22s} rows {nrow[f_]:5d}: {hits or 'no known delimiter found'}")
    print("=" * 100)


if __name__ == "__main__":
    main()
