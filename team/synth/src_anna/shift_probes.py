"""Dry-run probe files on the leave-pair-out (LPO) PRIOR beliefs for the 9 public students (controls {}):
  shift_+0.5 / +1.0 / +1.5 / +2.3 : every cell's logit shifted up by the constant (no other change)  [THEORY 13:28]
  tau_0.15 / 0.25 / 0.35 / 0.50   : every cell below tau removed (sparsification, MIRA 13:33)
  amounts_p0.5 / 0.6 / 0.7         : cells with p >= thr given as token amounts (out-of-sample family means)
  raise1_p0.5/0.6/0.7             : cells with p >= thr set to 1.0 (nothing else)
  raise1top_p0.5/0.6/0.7          : only each (student, capability)'s top teacher, if p >= thr, set to 1.0
  base                            : the LPO prior itself (= reference; should match probes_v2 X0 ~66.40)
Writes outputs/shift_probes/*.json. With --run, dry-runs each (free) and prints public scores vs base.
    python shift_probes.py [--run] [--offset FILE]   (--offset: use a file's public cells instead, e.g. #3 in-sample)"""
import argparse, json, math, pathlib
import make_submission as ms
from common import cfg, all_students, control_paths, ROOT

SHIFTS = [0.5, 1.0, 1.5, 2.3]
TAUS = [0.15, 0.25, 0.35, 0.50]
AMOUNT_THRS = [0.5, 0.6, 0.7]


def lg(p):
    p = min(max(p, 1e-4), 1 - 1e-4); return math.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true"); ap.add_argument("--offset")
    ap.add_argument("--twins", default="5ea7dcfd+397bf05a,fc7a68f0+d3b3835d")
    a = ap.parse_args()
    c = cfg(); caps = list(c["categories"]); teachers = ms.teacher_names(c)
    studs = all_students(c); fam = {s["path"]: s.get("family") for s in studs}; ctrl = control_paths(c)
    pub = sorted(s["path"] for s in studs if s["split"] == "public")
    lab = ms.load_labels(c); lab = lab[lab.teacher.isin(teachers)]
    base, tok = {}, {}   # tok[path] = token mean (M) for its confident cells, from the OTHER publics of its family
    if a.offset:
        off = json.load(open(a.offset))
        base = {p: {cap: {t: float(v) for t, v in d.items() if not isinstance(v, dict)} for cap, d in off.get(p, {}).items()
                    if isinstance(d, dict)} for p in pub}
    else:
        n2p = {s["name"]: s["path"] for s in studs}
        twins = [tuple(n2p.get(n, n) for n in pr.split("+")) for pr in a.twins.split(",") if pr]
        for u in ms.holdout_units(sorted(set(lab.path)), twins):
            pri = ms.family_prior(lab, fam, caps, teachers, exclude=set(u))
            other = lab[~lab.path.isin(u) & (lab.label == 1) & (lab.tokens > 0)]
            glob_m = float(other.tokens.mean()) if len(other) else 100.0
            for p in u:
                base[p] = {cap: {t: ms.prior_for(pri, fam.get(p), cap, t) for t in teachers} for cap in caps}
                fm = other[other.path.map(fam) == fam.get(p)]
                tok[p] = float(fm.tokens.mean()) if len(fm) else glob_m
    for p in pub:
        if p in ctrl or p not in base:
            base[p] = {}
    files = {"base": base}
    for sh in SHIFTS:
        files[f"shift_+{sh:g}"] = {p: {cap: {t: round(1 / (1 + math.exp(-(lg(v) + sh))), 4) for t, v in d.items() if v > 0}
                                       for cap, d in cs.items()} for p, cs in base.items()}
    for tau in TAUS:
        files[f"tau_{tau:.2f}"] = {p: {cap: {t: round(v, 4) for t, v in d.items() if v >= tau} for cap, d in cs.items()}
                                   for p, cs in base.items()}
    # OUT-OF-SAMPLE amounts (ATLAS 13:37): cells with p >= thr become {mean: token mean of the OTHER publics in the
    # student's family (global if none), variance (0.5*mean)^2}; an amount counts as p = 1, so this also tests
    # 'raise confident cells to 1'. Other cells unchanged.
    if tok:
        for thr in AMOUNT_THRS:
            files[f"amounts_p{thr:.1f}"] = {p: {cap: {t: ({"mean": round(tok[p], 2), "variance": round((0.5 * tok[p]) ** 2, 1)}
                                                          if v >= thr else round(v, 4)) for t, v in d.items() if v > 0}
                                                for cap, d in cs.items()} for p, cs in base.items()}
    # OUT-OF-SAMPLE raise-to-1 (ATLAS 13:39: amounts add ~0 over p=1, so the lever is raising confident cells):
    #   raise1_p<thr>     : every cell with p >= thr -> 1.0, nothing else
    #   raise1top_p<thr>  : only the TOP teacher per (student, capability), and only if its p >= thr -> 1.0
    for thr in AMOUNT_THRS:
        files[f"raise1_p{thr:.1f}"] = {p: {cap: {t: (1.0 if v >= thr else round(v, 4)) for t, v in d.items() if v > 0}
                                           for cap, d in cs.items()} for p, cs in base.items()}
        rt = {}
        for p, cs in base.items():
            rt[p] = {}
            for cap, d in cs.items():
                top = max(d, key=d.get) if d else None
                rt[p][cap] = {t: (1.0 if (t == top and v >= thr) else round(v, 4)) for t, v in d.items() if v > 0}
        files[f"raise1top_p{thr:.1f}"] = rt
    out = ROOT / "outputs/shift_probes"; out.mkdir(parents=True, exist_ok=True)
    for n, body in files.items():
        body = {p: {cap: d for cap, d in cs.items() if d} for p, cs in body.items()}
        json.dump(body, open(out / f"{n}.json", "w"), indent=1)
    print(f"wrote {len(files)} probe files ({'offset ' + a.offset if a.offset else 'LPO prior'}) -> {out}")
    if not a.run:
        return
    from genealogy import DistillationPrediction
    res = {}
    for n in files:
        body = json.load(open(out / f"{n}.json"))
        r = DistillationPrediction(ms.to_client(body)).submit(dry_run=True)
        res[n] = {"public_score": r.public_score, "public_student_scores": r.public_student_scores}
        print(f"  {n:12s} {r.public_score:7.2f}  ({r.public_score - res['base']['public_score']:+.2f} vs base)", flush=True)
    json.dump(res, open(out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
