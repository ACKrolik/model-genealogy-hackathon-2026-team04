"""Build an UNSUBMITTED candidate: the current official file plus the leads from lift with reasoning (twin search and
cohort split). Only PRIVATE students are edited, so the public dry-run score must stay exactly the official one.
DRY RUN ONLY (dryrun.py is hard-coded to ?dry_run=true). None of these edits can be checked on public labels.

usage: python cohort_candidate.py [--base ../outputs/official/family_prior_twin4664_only.json] [--groups twin,mav,ergo]
Each edit is p_new = w * target + (1 - w) * p_old, w = how much we believe the lead (the scorer is Brier-like, so the
best p is the belief itself).
  twin : 13b7febb (w 0.4) and f1a05bbd (w 0.3) <- truth of fc7a68f0 (large in all four): per-item lift correlation
         0.97 / 0.86, but the team's weight-delta cosine disagrees (0.28 / -0.56), so the weights are low.
         9870ba1a (w 0.3) <- truth of 378bfb1c (lift correlation 0.82, weight-delta cosine 0.991) and
         3ebcc2a7 (w 0.3) <- truth of d0f25bd6 (lift 0.77, weights 0.991). Calibration is weak: known twins have lift
         correlation 0.81 and -0.63, known non-twins 0.68. All four are BELOW the pre-registered twin-copy threshold
         (weight-delta cosine >= 0.999, PREREG Addendum 2), so an official use needs a new addendum first.
  mav  : maverick in IF raised to 0.65 for 3ebcc2a7, 9870ba1a, 5ca812ab (maverick IF lift 0.75-0.88, like the two public
         students that truly have it, 0.89 / 0.93; the rest of the family 0.4-0.58).
  ergo : ergo at 0.3 in reasoning and math for the ten gemma4_unified students whose ergo lift is 0.81-1.09 (the other
         eleven, including both public ones without ergo, are <= 0.62). Counter-evidence: fc7a68f0 has ergo lift 0.91
         and no ergo teacher, so this is a hedge, not a claim."""
import argparse, copy, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT
CAPS = ["reasoning", "math", "IF", "agentic"]
LARGE4 = {c: {"large": 0.9} for c in CAPS}                       # truth of fc7a68f0
T378 = {"reasoning": {"beam": 0.9}, "math": {"beam": 0.9}, "IF": {"inkling": 0.9, "maverick": 0.9}, "agentic": {"inkling": 0.9}}
TD0F = {"reasoning": {"muse": 0.9}, "math": {"large": 0.9}, "IF": {"large": 0.9, "maverick": 0.9}, "agentic": {"large": 0.9}}
TWIN = {"13b7febb": (LARGE4, 0.4), "f1a05bbd": (LARGE4, 0.3), "9870ba1a": (T378, 0.3), "3ebcc2a7": (TD0F, 0.3)}
MAV = ["3ebcc2a7", "9870ba1a", "5ca812ab"]
ERGO = ["7d6c3686", "fcc75b6a", "536a635e", "db5bb7db", "fa705e29", "9c7723b2", "81ae97f2", "c7d39256", "e1242b3c", "5ba3ff6b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "outputs/official/family_prior_twin4664_only.json"))
    ap.add_argument("--groups", default="twin,mav,ergo")
    ap.add_argument("--out", default=str(ROOT / "outputs/submission_liftv2_cohort_hedge_all.json"))
    ap.add_argument("--no-submit", action="store_true")
    a = ap.parse_args()
    P = json.load(open(a.base)); B = copy.deepcopy(P)
    public = set(json.load(open(ROOT / "data/public_key.json")))
    path = lambda n: next(k for k in P if n in k)
    groups = a.groups.split(",")
    edited = []
    if "twin" in groups:
        for n, (target, w) in TWIN.items():
            d = B[path(n)]
            for c in CAPS:
                old = d.get(c, {})
                d[c] = {t: round(w * target[c].get(t, 0.0) + (1 - w) * old.get(t, 0.0), 4) for t in set(old) | set(target[c])}
            edited.append(n)
    if "mav" in groups:
        for n in MAV:
            d = B[path(n)].setdefault("IF", {}); d["maverick"] = max(d.get("maverick", 0.0), 0.65); edited.append(n)
    if "ergo" in groups:
        for n in ERGO:
            for c in ("reasoning", "math"):
                d = B[path(n)].setdefault(c, {}); d["ergo"] = max(d.get("ergo", 0.0), 0.3)
            edited.append(n)
    bad = [n for n in edited if path(n) in public]
    assert not bad, f"refusing to edit public students: {bad}"
    changed = sorted(k.split("/")[-1][:8] for k in P if P[k] != B[k])
    json.dump(B, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(B)} students, {len(changed)} changed (all private): {' '.join(changed)}")
    if not a.no_submit:
        from dryrun import dry_run
        o0 = dry_run(P, tag="liftv2-cand:base"); o1 = dry_run(B, tag="liftv2-cand:" + a.groups)
        print(f"DRY RUN public score: base {o0['public_score']:.3f} -> candidate {o1['public_score']:.3f} (must be equal)")
        assert abs(o0["public_score"] - o1["public_score"]) < 1e-9


if __name__ == "__main__":
    main()
