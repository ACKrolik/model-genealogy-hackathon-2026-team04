"""What does a wrong or a missing teacher cost? DRY RUNS ONLY (dryrun.py is hard-coded to ?dry_run=true).
Starts from the official family prior and edits one public student at a time.
usage: python hedge_calib.py [PRIOR.json]"""
import copy, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dryrun import dry_run
from common import ROOT
CAPS = ["reasoning", "math", "IF", "agentic"]
P = json.load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "outputs/official/family_prior.json"))
path = lambda n: next(k for k in P if n in k)


def run(tag, student, edit):
    b = copy.deepcopy(P); edit(b[path(student)])
    o = dry_run(b, tag="liftv2-calib:" + tag)
    return o["per_student"][student]


def setp(t, p, caps=CAPS):
    def f(d):
        for c in caps:
            d.setdefault(c, {})
            if p is None: d[c].pop(t, None)
            else: d[c][t] = p
    return f


base = dry_run(P, tag="liftv2-calib:base")["per_student"]
print("prior rows of the edited students:")
for s in ("378bfb1c", "d0f25bd6", "5ea7dcfd", "fc7a68f0"):
    print(" ", s, base[s], json.dumps(P[path(s)]))
T = [("378bfb1c +ergo 0.2 all caps (false teacher)", "378bfb1c", setp("ergo", 0.2)),
     ("378bfb1c +ergo 0.3 all caps (false teacher)", "378bfb1c", setp("ergo", 0.3)),
     ("378bfb1c +ergo 0.5 all caps (false teacher)", "378bfb1c", setp("ergo", 0.5)),
     ("378bfb1c +ergo 0.3 IF only (false teacher)", "378bfb1c", setp("ergo", 0.3, ["IF"])),
     ("378bfb1c maverick removed (true in IF)", "378bfb1c", setp("maverick", None)),
     ("378bfb1c maverick 0.5 all caps (true in IF)", "378bfb1c", setp("maverick", 0.5)),
     ("378bfb1c maverick 0.9 IF only (true in IF)", "378bfb1c", lambda d: (setp("maverick", None)(d), setp("maverick", 0.9, ["IF"])(d))),
     ("5ea7dcfd ergo removed (true in IF)", "5ea7dcfd", setp("ergo", None)),
     ("5ea7dcfd ergo 0.3 all caps (true in IF)", "5ea7dcfd", setp("ergo", 0.3)),
     ("5ea7dcfd ergo 0.6 all caps (true in IF)", "5ea7dcfd", setp("ergo", 0.6)),
     ("fc7a68f0 +ergo 0.3 all caps (false teacher)", "fc7a68f0", setp("ergo", 0.3)),
     ("fc7a68f0 everything removed (all zero)", "fc7a68f0", lambda d: d.clear())]
for tag, s, e in T:
    x = run(tag.split(" (")[0].replace(" ", "_"), s, e)
    print(f"{tag:48s} {base[s]:6.2f} -> {x:6.2f}  ({x - base[s]:+.2f})", flush=True)
