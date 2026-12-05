"""Submit via the official starter client (genealogy.DistillationPrediction).
Needs env TEAM_API_KEY and GENEALOGY_SERVER_URL=https://llmgenealogy.com.
  python src/submit.py              # dry run on public students (free, no cooldown)
  python src/submit.py --official   # ONLY after Anna approves: all students, uses a slot
Reads outputs/pred_long.parquet [student(name), teacher, category, p, tokens_mean?, tokens_var?]."""
import sys, uuid, json, pandas as pd
from genealogy import DistillationPrediction, AmountPrediction
from common import cfg, all_students, ROOT

def main():
    c = cfg(); official = "--official" in sys.argv
    studs = all_students(c); path_of = {s["name"]: s["path"] for s in studs}
    keep = {s["name"] for s in studs if official or s["split"] == "public"}
    P = pd.read_parquet(ROOT / "outputs/pred_long.parquet")
    preds = {path_of[n]: {} for n in keep}
    for r in P.itertuples():
        if r.student not in keep or r.p <= 0: continue
        cell = preds[path_of[r.student]].setdefault(r.category, {})
        tm = getattr(r, "tokens_mean", None)
        cell[r.teacher] = AmountPrediction(mean=float(tm), variance=float(getattr(r, "tokens_var", (0.5 * tm) ** 2))) \
            if tm is not None and pd.notna(tm) and tm > 0 else float(min(1, max(0, r.p)))
    json.dump(preds, open(ROOT / f"outputs/last_{'official' if official else 'dry'}.json", "w"),
              default=lambda a: {"mean": a.mean, "variance": a.variance}, indent=1)
    res = DistillationPrediction(preds).submit(dry_run=not official, idempotency_key=str(uuid.uuid4()) if official else None)
    print(res)

if __name__ == "__main__":
    main()
