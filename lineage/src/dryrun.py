"""DRY RUN ONLY scorer for prediction JSONs (never official: the URL is hard-coded with ?dry_run=true).
Usage: python dryrun.py FILE.json [FILE2.json ...]   (env: TEAM_API_KEY, GENEALOGY_SERVER_URL; `set -a; source ~/.genealogy.env`)
Sends only the public students of each file; appends one line per call to ../outputs/sprint/dry_runs.jsonl."""
import json, os, sys, time, pathlib, urllib.request, urllib.error
ROOT = pathlib.Path(__file__).resolve().parents[1]
PUBLIC = set(json.load(open(ROOT / "data/public_key.json")))
LOG = ROOT / "outputs/sprint/dry_runs.jsonl"

def dry_run(body, tag=""):
    body = {s: v for s, v in body.items() if s in PUBLIC}
    url = os.environ["GENEALOGY_SERVER_URL"].rstrip("/") + "/v1/submissions?dry_run=true"
    for attempt in range(4):
        req = urllib.request.Request(url, data=json.dumps(body, allow_nan=False).encode(),
                                     headers={"Content-Type": "application/json", "User-Agent": "team04-sprint/0.1"})
        req.add_unredirected_header("Authorization", "Bearer " + os.environ["TEAM_API_KEY"])
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                res = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(float(e.headers.get("Retry-After", 5)) + 0.5); continue
            raise SystemExit(f"{tag}: HTTP {e.code} {e.read()[:300]!r}")
    else:
        raise SystemExit("rate limited 4 times")
    out = dict(tag=tag, time=time.strftime("%H:%M:%S"), public_score=res.get("public_score"),
               per_student={k.split("/")[-1][:8]: round(v, 2) for k, v in (res.get("public_student_scores") or {}).items()})
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(out) + "\n")
    return out

if __name__ == "__main__":
    for f in sys.argv[1:]:
        o = dry_run(json.load(open(f)), tag=pathlib.Path(f).name)
        print(f"{o['public_score']:.3f}  {o['tag']}  {o['per_student']}")
