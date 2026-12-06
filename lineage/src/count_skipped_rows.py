"""Per teacher: rows score_likelihood.py skips (<<ERROR or empty response), for one or more flat teacher dirs."""
import collections, glob, json, sys

for d in sys.argv[1:]:
    print(f"== {d}")
    print(f"{'teacher':9} {'rows':>5} {'ERROR':>6} {'empty':>6} {'usable':>7}  bad by category")
    tot = collections.Counter()
    for f in sorted(glob.glob(f"{d}/*.jsonl")):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        err = [r for r in rows if str(r.get("response", "")).startswith("<<ERROR")]
        empty = [r for r in rows if not str(r.get("response") or "").strip()]
        bad = collections.Counter(r.get("category") for r in err + empty)
        ok = len(rows) - len(err) - len(empty)
        print(f"{f.split('/')[-1][:-6]:9} {len(rows):5} {len(err):6} {len(empty):6} {ok:7}  {dict(bad)}")
        tot.update(rows=len(rows), err=len(err), empty=len(empty), ok=ok)
    print(f"{'TOTAL':9} {tot['rows']:5} {tot['err']:6} {tot['empty']:6} {tot['ok']:7}")
