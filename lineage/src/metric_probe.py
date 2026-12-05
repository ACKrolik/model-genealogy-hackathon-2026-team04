"""Identify the (unknown) scoring rule with free DRY RUNS on the 9 public students.

    python metric_probe.py                # write probes to outputs/metric_probe/<probe>.json, no server call
    python metric_probe.py --run          # + dry-run each one via the official client, save outputs/metric_probe/results.json
    python analyze_probe.py               # read results.json -> metric diagnosis + "how to optimize" rule
Options: --key PATH (default ../data/public_key.json), --out DIR, --only p1,p4 (subset), --sleep S between calls.
Dry runs only (DistillationPrediction(...).submit(dry_run=True)); never uses an official slot.

Probes (cells = (student, capability, teacher); positives = answer-key 1s; controls 1332faaf/f1321ca9 are all-zero):
  p00_empty        {} for everyone (all-zero baseline; known ~50)
  p01_exact        1.0 on positives, negatives omitted (= 0)
  p02_soft90       0.9 on positives, 0.1 on every negative
  p03_soft60       0.6 / 0.4
  p04_half         0.5 on every cell
  p05_fp20         exact + 0.2 on every negative cell (false-positive cost)
  p06_drop1        exact, but one positive cell removed per student (false-negative cost; compare per-student #positives)
  p07_amount_true  exact, positives given as {mean: true M tokens, variance: 1}
  p08_amount_x2    as p07 with mean x2
  p09_teacherwide  teacher-wide 1.0 (teacher directly under the student) for every teacher positive in ANY capability
  p10_ctrl30       exact for distilled students, 0.3 on every cell of the two controls (clean-student FP cost)
  p11_exact_ctrl0  exact, controls {} (same as p01; repeat = server noise check)
  p12/p13/p14      SUBSETS: {1332faaf: {}} alone, {d3b3835d: {}} alone, both -> is the public score the plain mean of the
                   submitted students, and what does an empty prediction score on a control vs a distilled student?"""
import argparse, json, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CAPS = ["reasoning", "math", "IF", "agentic"]


def teachers():
    try:
        from genealogy.models import CHALLENGE_TEACHER_NAMES
        return list(CHALLENGE_TEACHER_NAMES)
    except Exception:
        return ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]


def load_key(path, T):
    k = json.load(open(path))
    gt = {r: {c: {t: int(d["ground_truth"].get(c, {}).get(t, 0)) for t in T} for c in CAPS} for r, d in k.items()}
    tok = {r: {c: {t: float(d.get("token_ground_truth", {}).get(c, {}).get(t, 0) or 0) for t in T} for c in CAPS} for r, d in k.items()}
    return gt, tok


def probes(gt, tok, T):
    S = list(gt)
    is_ctrl = {s: not any(gt[s][c][t] for c in CAPS for t in T) for s in S}
    def fill(fn):
        out = {}
        for s in S:
            d = {}
            for c in CAPS:
                cell = {}
                for t in T:
                    v = fn(s, c, t, gt[s][c][t])
                    if v is not None:
                        cell[t] = v
                if cell:
                    d[c] = cell
            out[s] = d
        return out
    P = {}
    P["p00_empty"] = {s: {} for s in S}
    P["p01_exact"] = fill(lambda s, c, t, y: 1.0 if y else None)
    P["p02_soft90"] = fill(lambda s, c, t, y: 0.9 if y else 0.1)
    P["p03_soft60"] = fill(lambda s, c, t, y: 0.6 if y else 0.4)
    P["p04_half"] = fill(lambda s, c, t, y: 0.5)
    P["p05_fp20"] = fill(lambda s, c, t, y: 1.0 if y else 0.2)
    dropped = {}
    for s in S:
        pos = [(c, t) for c in CAPS for t in T if gt[s][c][t]]
        if pos:
            dropped[s] = pos[-1]
    P["p06_drop1"] = fill(lambda s, c, t, y: 1.0 if y and dropped.get(s) != (c, t) else None)
    P["p07_amount_true"] = fill(lambda s, c, t, y: {"mean": tok[s][c][t] or 100.0, "variance": 1.0} if y else None)
    P["p08_amount_x2"] = fill(lambda s, c, t, y: {"mean": 2 * (tok[s][c][t] or 100.0), "variance": 1.0} if y else None)
    tw = {}
    for s in S:
        tw[s] = {t: 1.0 for t in T if any(gt[s][c][t] for c in CAPS)}
    P["p09_teacherwide"] = tw
    P["p10_ctrl30"] = fill(lambda s, c, t, y: 0.3 if is_ctrl[s] else (1.0 if y else None))
    P["p11_exact_ctrl0"] = P["p01_exact"]
    # subset probes (dry runs accept any subset): how is the public score aggregated, what does {} score alone?
    ctrl_id = next((x for x in S if x.endswith("1332faafd21c4f19a6ed208fd74dd9dd")), None)
    dist_id = next((x for x in S if x.endswith("d3b3835d3dc148b9a89afae76e9b559a")), None)
    if ctrl_id and dist_id:
        P["p12_only_ctrl_empty"] = {ctrl_id: {}}
        P["p13_only_d3b3_empty"] = {dist_id: {}}
        P["p14_ctrl_d3b3_empty"] = {ctrl_id: {}, dist_id: {}}
    meta = {"dropped": {s: list(v) for s, v in dropped.items()}, "controls": [s for s in S if is_ctrl[s]],
            "n_pos": {s: sum(gt[s][c][t] for c in CAPS for t in T) for s in S},
            "n_cells": len(CAPS) * len(T), "teachers": T}
    return P, meta


def to_client(pred):
    from genealogy import AmountPrediction
    def cv(v):
        return AmountPrediction(mean=v["mean"], variance=v.get("variance")) if isinstance(v, dict) else v
    return {s: {k: ({t: cv(x) for t, x in v.items()} if isinstance(v, dict) and k in CAPS else v) for k, v in d.items()}
            for s, d in pred.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", default=str(ROOT / "data/public_key.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs/metric_probe"))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--sleep", type=float, default=1.0)
    a = ap.parse_args()
    T = teachers(); gt, tok = load_key(a.key, T)
    P, meta = probes(gt, tok, T)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    for n, p in P.items():
        json.dump(p, open(out / f"{n}.json", "w"), indent=1)
    print(f"wrote {len(P)} probes over {len(gt)} public students, {len(T)} teachers -> {out}")
    if not a.run:
        return
    from urllib.error import HTTPError
    from genealogy import DistillationPrediction
    resf = out / "results.json"
    res = json.load(open(resf)) if resf.exists() else {}
    only = set(a.only.split(",")) if a.only else None
    for n, p in P.items():
        if only and n not in only:
            continue
        for attempt in range(3):
            try:
                r = DistillationPrediction(to_client(p)).submit(dry_run=True)
                res[n] = {"public_score": r.public_score, "public_student_scores": r.public_student_scores}
                print(f"  {n:18s} public {r.public_score:7.3f}", flush=True)
                break
            except HTTPError as e:
                wait = float(e.headers.get("Retry-After") or 5) if e.code == 429 else None
                print(f"  {n}: HTTP {e.code} {e.read()[:200]!r}", flush=True)
                if wait is None:
                    break
                time.sleep(wait)
        json.dump(res, open(resf, "w"), indent=1)
        time.sleep(a.sleep)
    print("saved", resf, "-> run analyze_probe.py")


if __name__ == "__main__":
    main()
