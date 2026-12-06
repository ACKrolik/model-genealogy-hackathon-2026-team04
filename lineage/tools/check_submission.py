"""Pre-flight check for a submission JSON. Run before EVERY official submission. It is offline and never calls the server.
  python check_submission.py outputs/submission_X_official.json [--prev outputs/submission_Y_official.json] [--dry]
Body schema: {repo_id: {cap: {teacher: p | {"mean": M, "variance": V}}}} or {repo_id: {teacher: p}} (= all 4 caps).
Checks (ERROR -> exit 1):
  - every challenge repo id is present (43; with --dry only the public ones are required), and there are no unknown ids
  - teacher codenames are on the official roster (genealogy.models.CHALLENGE_TEACHER_NAMES; llama405 is not)
  - caps in {reasoning, math, IF, agentic}; probabilities are finite and in [0, 1]
  - amounts have exactly {mean, variance}, mean > 0, variance >= 0, both finite
  - controls (1332faaf, f1321ca9) are empty
  - if the starter is importable: genealogy.DistillationPrediction(body) constructs without error (local only, no submit)
WARN: students with no nonzero cells, caps with no teacher, p > 0.95 for several teachers in one cap.
Then it prints a per-student summary (nonzero cells, top teacher per cap) and a diff vs --prev
(default: the newest other submission_*_official.json in the same directory)."""
import argparse, json, math, pathlib, sys

CAPS = ["reasoning", "math", "IF", "agentic"]
CONTROL_PREFIXES = ("1332faaf", "f1321ca9")          # organizer-declared all-zero controls: must be {} (regular track)
REF_CONTROLS = ("de732cc1",)                         # untouched Apertus control identified by us (official #3): WARN if predicted

def roster(config_path):
    """(all repo ids, public repo ids, teacher names, source)"""
    try:
        from genealogy.models import CHALLENGE_PUBLIC_MODELS, CHALLENGE_PRIVATE_MODELS, CHALLENGE_TEACHER_NAMES
        rid = lambda m: getattr(m, "repo_id", None) or (m.get("repo_id") if isinstance(m, dict) else str(m))
        pub = [rid(m) for m in CHALLENGE_PUBLIC_MODELS]; prv = [rid(m) for m in CHALLENGE_PRIVATE_MODELS]
        return pub + prv, pub, [t for t in CHALLENGE_TEACHER_NAMES if t != "llama405"], "genealogy.models"
    except Exception as e:
        import yaml
        c = yaml.safe_load(open(config_path))
        pub = [s["path"] for s in c["students"]["public"]]; prv = [s["path"] for s in c["students"]["private"]]
        ts = [t for t in (c.get("teacher_codenames") or [t["name"] for t in c["teachers"]]) if t != "llama405"]
        return pub + prv, pub, ts, f"{config_path} (genealogy.models unavailable: {type(e).__name__})"

def cells(entry):
    """Normalize a student entry to {cap: {teacher: value}}; a teacher directly under the student applies to all caps."""
    out = {c: {} for c in CAPS}; bad = []
    for k, v in entry.items():
        if k in CAPS and isinstance(v, dict):
            out[k].update(v)
        elif k not in CAPS:
            for c in CAPS: out[c][k] = v
        else:
            bad.append(k)
    return out, bad

def pval(v):
    """Probability-like value used for ranking/diffs (an amount cell counts as p = 1)."""
    return 1.0 if isinstance(v, dict) else float(v)

ISO = False   # --isolation: controls are ordinary students (ISOLATION_PREREG: same procedure for all 43), so no control rules

def check(body, all_ids, pub_ids, teachers, dry):
    errs, warns = [], []
    need = pub_ids if dry else all_ids
    missing = [r for r in need if r not in body]
    if missing: errs.append(f"{len(missing)} required repo ids missing: {[m.split('/')[-1][:8] for m in missing]}")
    unknown = [r for r in body if r not in all_ids]
    if unknown: errs.append(f"unknown repo ids: {unknown}")
    for rid, entry in body.items():
        sid = rid.split("/")[-1][:8]
        if not isinstance(entry, dict): errs.append(f"{sid}: entry is {type(entry).__name__}, not an object"); continue
        cs_, bad = cells(entry)
        for k, v in entry.items():                       # raw values, pre-merge (bugcheck #28)
            for t, x in ((v.items()) if (k in CAPS and isinstance(v, dict)) else [(k, v)]):
                if isinstance(x, dict) and set(x) != {"mean", "variance"} and k in CAPS:
                    errs.append(f"{sid}.{k}.{t}: amount keys {sorted(x)} != ['mean','variance'] (raw)")
                elif not isinstance(x, dict) and (isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1):
                    errs.append(f"{sid}.{k}.{t}: raw value {x!r} invalid (before merge)")
        dup = [t for t in entry if t not in CAPS and any(isinstance(entry.get(c), dict) and t in entry[c] for c in CAPS)]
        if dup: warns.append(f"{sid}: teacher(s) {dup} given both teacher-wide and per-capability; the merge order decides the value")
        for b in bad: errs.append(f"{sid}: cap '{b}' is not an object")
        for k in entry:
            if k not in CAPS and k not in teachers: errs.append(f"{sid}: '{k}' is neither a capability nor a roster teacher")
        if sid.startswith(REF_CONTROLS) and any(_num(v) and pval(v) > 0 for d in cs_.values() for v in d.values()) and not ISO:
            warns.append(f"{sid}: re-predicted, but official #3 identified it as an untouched control ({{}} in #3-#7)")
        if sid.startswith(CONTROL_PREFIXES) and not ISO and any(not _num(v) or pval(v) > 0 for d in cs_.values() for v in d.values()):
            errs.append(f"{sid}: control must be empty, has {sum(len(d) for d in cs_.values())} cells")
        for cap, d in cs_.items():
            for t, v in d.items():
                where = f"{sid}.{cap}.{t}"
                if t not in teachers: errs.append(f"{where}: teacher not on roster {teachers}")
                if isinstance(v, dict):
                    if set(v) != {"mean", "variance"}: errs.append(f"{where}: amount keys {sorted(v)} != ['mean','variance']"); continue
                    m, var = v["mean"], v["variance"]
                    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (m, var)):
                        errs.append(f"{where}: non-finite amount {v}")
                    elif m <= 0 or var < 0: errs.append(f"{where}: need mean>0, variance>=0, got {v}")
                elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    errs.append(f"{where}: probability {v!r} is not a finite number")
                elif not 0 <= v <= 1:
                    errs.append(f"{where}: probability {v} outside [0,1]")
            if sum(pval(v) > 0.95 for v in d.values() if not isinstance(v, dict)) > 2:
                warns.append(f"{sid}.{cap}: >2 teachers with p>0.95")
        nz = sum(pval(v) > 0 for d in cs_.values() for v in d.values() if _num(v))
        if nz == 0 and not sid.startswith(CONTROL_PREFIXES): warns.append(f"{sid}: no nonzero cells (scores as all-zero)")
    return errs, warns

def _num(v):
    return isinstance(v, dict) or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v))

def top(d):
    d = {t: pval(v) for t, v in d.items() if _num(v) and pval(v) > 0}
    if not d: return "-"
    t = max(d, key=d.get); return f"{t}{'(amt)' if d[t] == 1.0 else ''}:{d[t]:.2f}" if d[t] != 1.0 else f"{t}:amt"

def summary(body, all_ids):
    print(f"\n{'student':9s} {'nz':>3s}  " + "  ".join(f"{c:16s}" for c in CAPS))
    for rid in [r for r in all_ids if r in body] + [r for r in body if r not in all_ids]:
        cs_, _ = cells(body[rid]) if isinstance(body[rid], dict) else ({c: {} for c in CAPS}, [])
        nz = sum(1 for d in cs_.values() for v in d.values() if _num(v) and pval(v) > 0)
        print(f"{rid.split('/')[-1][:8]:9s} {nz:3d}  " + "  ".join(f"{top(cs_[c]):16s}" for c in CAPS))

def diff(body, prev, prev_name):
    print(f"\nDIFF vs {prev_name}")
    changed_top = 0; maxd = (0.0, "")
    for rid in sorted(set(body) | set(prev)):
        sid = rid.split("/")[-1][:8]
        if rid not in prev: print(f"  {sid}: new"); continue
        if rid not in body: print(f"  {sid}: REMOVED"); continue
        a, _ = cells(body[rid]); b, _ = cells(prev[rid]); notes = []
        for c in CAPS:
            ta, tb = top(a[c]).split(":")[0], top(b[c]).split(":")[0]
            if ta != tb: notes.append(f"{c}: {tb}->{ta}"); changed_top += 1
            for t in set(a[c]) | set(b[c]):
                va = pval(a[c][t]) if t in a[c] and _num(a[c][t]) else 0.0
                vb = pval(b[c][t]) if t in b[c] and _num(b[c][t]) else 0.0
                if abs(va - vb) > maxd[0]: maxd = (abs(va - vb), f"{sid}.{c}.{t} {vb:.2f}->{va:.2f}")
        if notes: print(f"  {sid}: " + "; ".join(notes))
    print(f"  top-teacher changes: {changed_top}; largest |dp|: {maxd[0]:.2f} ({maxd[1]})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("--prev", default=None)
    ap.add_argument("--dry", action="store_true", help="dry-run body: only public ids required")
    ap.add_argument("--isolation", action="store_true", help="isolation track: controls may be predicted like any student")
    ap.add_argument("--config", default=str(pathlib.Path(__file__).resolve().parents[1] / "config.yaml"))
    a = ap.parse_args()
    global ISO; ISO = a.isolation
    body = json.load(open(a.file), parse_constant=lambda x: float(x))  # NaN/Infinity become floats -> caught below
    all_ids, pub_ids, teachers, src = roster(a.config)
    print(f"{a.file}: {len(body)} students | roster from {src}: {len(all_ids)} ids, teachers {teachers}")
    errs, warns = check(body, all_ids, pub_ids, teachers, a.dry)
    try:
        from genealogy import DistillationPrediction, AmountPrediction
        conv = {s: {c: {t: (AmountPrediction(**v) if isinstance(v, dict) else v) for t, v in d.items()} if isinstance(d, dict) else d
                    for c, d in e.items()} for s, e in body.items()}
        DistillationPrediction(conv)
        print("starter DistillationPrediction(...) constructed OK (local validation only)")
    except ImportError:
        print("(starter not importable: skipped DistillationPrediction check)")
    except Exception as e:
        errs.append(f"starter DistillationPrediction rejected body: {type(e).__name__}: {e}")
    summary(body, all_ids)
    prev = a.prev
    if prev is None:
        p = pathlib.Path(a.file).resolve()
        cands = sorted([q for q in p.parent.glob("submission_*_official.json") if q != p], key=lambda q: q.stat().st_mtime)
        prev = str(cands[-1]) if cands else None
    if prev: diff(body, json.load(open(prev), parse_constant=lambda x: float(x)), prev)
    else: print("\n(no previous submission to diff against)")
    for w in warns: print("WARN ", w)
    for e in errs: print("ERROR", e)
    print(f"\n{'FAIL' if errs else 'PASS'}: {len(errs)} errors, {len(warns)} warnings")
    sys.exit(1 if errs else 0)

if __name__ == "__main__":
    main()
