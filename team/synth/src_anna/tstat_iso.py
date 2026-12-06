"""Per-teacher-NORMALISED in-isolation features (MIRA 14:24, item 7: teachers scored with reasoning traces swing much
more than answer-only ones, e.g. maverick/large3). Everything is computed WITHIN one student from its own per-prompt
log-probs (award-eligible: no other student, no base):
  m(t,c), s(t,c), n(t,c) = mean / SD / count of the student's per-prompt mean log-prob on teacher t's capability-c texts
  tz     = (m(t,c) - mean_t' m(t',c)) / sqrt(s(t,c)^2 / n(t,c) + 1e-4)
           -> each teacher's deviation in units of its OWN standard error, so noisy, high-variance teachers don't dominate
  txcap  = (m(t,c) - m(t, other caps)) / sqrt(se_c^2 + se_other^2)
           -> the own-capability contrast as a t-statistic
  tz (category 'all') pools all of the teacher's probes (teacher-presence evidence)
Writes outputs/tstat_iso.csv [student, teacher, category, tz, txcap]; make_submission.py --isolation picks it up.
    python tstat_iso.py [--scores ../outputs/logprobs_always.parquet]"""
import argparse, numpy as np, pandas as pd
from common import cfg, all_students, ROOT
from score_likelihood import load_scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default=str(ROOT / "outputs/logprobs_always.parquet"))
    ap.add_argument("--out", default=str(ROOT / "outputs/tstat_iso.csv"))
    a = ap.parse_args()
    c = cfg(); names = {s["name"] for s in all_students(c)}
    lp = load_scores(a.scores); lp = lp[lp.model.astype(str).isin(names)]
    g = lp.groupby(["model", "teacher", "category"]).mean_lp.agg(["mean", "std", "count"]).reset_index()
    g["se2"] = g["std"].fillna(0) ** 2 / g["count"].clip(lower=1) + 1e-4
    rows = []
    for (m, cat), G in g.groupby(["model", "category"]):
        mu = G["mean"].mean()
        for r in G.itertuples():
            o = g[(g.model == m) & (g.teacher == r.teacher) & (g.category != cat)]
            if len(o):
                mo = (o["mean"] * o["count"]).sum() / o["count"].sum()
                se_o = (o["std"].fillna(0) ** 2).mean() / max(1, o["count"].sum()) + 1e-4
                tx = (r.mean - mo) / np.sqrt(r.se2 + se_o)
            else:
                tx = 0.0
            rows.append(dict(student=str(m), teacher=r.teacher, category=cat, tz=(r.mean - mu) / np.sqrt(r.se2), txcap=tx))
    a_ = lp.groupby(["model", "teacher"]).mean_lp.agg(["mean", "std", "count"]).reset_index()
    a_["se2"] = a_["std"].fillna(0) ** 2 / a_["count"].clip(lower=1) + 1e-4
    for m, G in a_.groupby("model"):
        mu = G["mean"].mean()
        for r in G.itertuples():
            rows.append(dict(student=str(m), teacher=r.teacher, category="all", tz=(r.mean - mu) / np.sqrt(r.se2), txcap=np.nan))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(rows)} rows, {lp.model.nunique()} students (within-student t-statistics; award-eligible)")


if __name__ == "__main__":
    main()
