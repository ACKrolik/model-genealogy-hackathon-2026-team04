"""In-isolation fingerprints of a student's OWN outputs (MIRA innovations 1+2, 15:25). CPU only.
(1) SHARED-MISTAKE fingerprint (plagiarism-style): on prompts where teachers disagree on a DISCRETE outcome, credit teacher t when
    the student's outcome equals t's, weighted by 1/(#teachers giving that outcome). Matching an idiosyncratic or wrong answer that
    only t gave counts most; matching the consensus counts little. Extracted outcomes:
      math      final answer (\\boxed{..}, "answer is ..", '####', else the last number), normalised
      reasoning ARC option index (options parsed from 'Options: a; b; c; d' in the prompt; the option text named last/bold in the answer)
      agentic   called tool name (+ sorted arg keys) from JSON-like {"name": .., "arguments": ..} in the answer
      IF        coarse: length bucket + list/heading/bold style signature (IFEval checkers aren't reimplemented)
    mist(s,t,c) = mean over usable prompts of credit; mist_z = z across teachers within (student, c).
(2) FORMAT fingerprint: ~40 surface features per response (length, reasoning present/length, markdown headers/bold/lists, LaTeX,
    \\boxed, code fences, opener phrase class, closing offer, refusal, emoji, tool-call JSON, ...). A standardised multinomial
    logistic regression is trained on TEACHER responses (pooled and per category; CV grouped by prompt is reported) and applied to
    each student response; fmt_p = mean class probability per (student, category); fmt_z = z across teachers within the student.
Isolation: features use only the student's own outputs + teacher texts. No base, no other students, no labels except in validation.
  python fingerprint.py --teacher-dirs ../data/teacher_outputs [more dirs] --gen-dirs ../outputs/paper_b/gen ../outputs/gen_think
Output: outputs/fingerprint_iso.csv [student, teacher, category, mist, mist_z, mist_n, fmt_p, fmt_z, n_resp, isolation].
Validation: DEV public students only (lockbox d3b3835d, fc7a68f0 and controls excluded): AUC + top-1 vs always-large."""
import argparse, collections, json, math, pathlib, re, sys
import numpy as np, pandas as pd

CAPS = ["reasoning", "math", "IF", "agentic"]
LOCKBOX = {"d3b3835d", "fc7a68f0"}; CONTROLS = {"1332faaf", "f1321ca9", "de732cc1"}
HERE = pathlib.Path(__file__).resolve().parent

def read_jsonl(p):
    out = []
    for l in open(p, errors="replace"):
        l = l.strip()
        if l:
            try: out.append(json.loads(l))
            except Exception: pass
    return out

def cat_of(r):
    c = str(r.get("category") or r.get("cat") or str(r.get("id") or r.get("probe_id") or "").split("-")[0])
    return {"if": "IF", "ifeval": "IF"}.get(c.lower(), c)

def pkey(prompt):
    """normalised prompt text key (ids differ across dirs: 'cfg-reasoning-000' == 'reasoning-000')"""
    return re.sub(r"\s+", " ", str(prompt or "")).strip().lower()[:2000]

HEX8 = re.compile(r"(?<![0-9a-f])([0-9a-f]{8})(?:[0-9a-f]{24})?(?![0-9a-f])")
def student_id(fname_stem, model_field=None):
    """prefer the 8-hex id in the FILENAME (the model field can hold a snapshot path / SHA)"""
    m = HEX8.search(fname_stem.replace("henryac__", ""))
    if m: return m.group(1)
    return str(model_field or fname_stem).rstrip("/").split("/")[-1].replace("henryac__", "")[:8]

def split_raw(t):
    t = str(t or "")
    if "</think>" in t: a, b = t.split("</think>", 1); return a.replace("<think>", ""), b
    m = re.search(r"(.*?)assistant\s*final(.*)$", t, re.S)
    if m: return m.group(1), m.group(2)
    i = t.find("to=functions.")
    if i >= 0: return t[:i], t[i:]          # Harmony commentary tool call: the tool action is the answer
    return "", t

# ------------------------------------------------------------------ loading
def load_teachers(dirs, teachers):
    rows = []; seen = set(); id2keys = collections.defaultdict(set)
    for d in dirs:
        d = pathlib.Path(d)
        for t in teachers:
            f = d / f"{t}.jsonl"
            if not f.exists(): continue
            for r in read_jsonl(f):
                ans = r.get("response") or r.get("answer") or ""
                if str(ans).startswith("<<ERROR"): continue
                rs = r.get("reasoning") or ""
                if not ans and not rs: continue
                k = pkey(r.get("prompt")); rid = r.get("id") or r.get("probe_id")
                if not k or (t, k) in seen: continue          # same prompt under another id/dir: first dir wins
                seen.add((t, k)); id2keys[rid].add(k)
                rows.append(dict(teacher=t, pid=k, raw_id=rid, category=cat_of(r), prompt=r.get("prompt") or "", reasoning=rs, answer=ans))
    coll = {i: ks for i, ks in id2keys.items() if len(ks) > 1}
    if coll: print(f"  WARNING {len(coll)} probe ids map to different prompt texts across dirs (e.g. {next(iter(coll))}); "
                   "student rows without a prompt field are matched only when their id is unambiguous", flush=True)
    T = pd.DataFrame(rows); T.attrs["id2key"] = {i: next(iter(ks)) for i, ks in id2keys.items() if len(ks) == 1}
    return T

def load_students(dirs, id2key=None):
    rows = []; id2key = id2key or {}
    for d in dirs:
        d = pathlib.Path(d)
        if not d.is_dir(): continue
        for f in sorted(d.glob("*.jsonl")):
            for r in read_jsonl(f):
                if str(r.get("cond", "none")) != "none": continue
                s = student_id(f.stem, r.get("model"))
                rs, ans = r.get("reasoning") or "", r.get("answer") or r.get("response") or ""
                if not rs and not r.get("answer") and r.get("raw"): rs, ans = split_raw(r["raw"])
                rid = r.get("probe_id") or r.get("id")
                k = pkey(r["prompt"]) if r.get("prompt") else id2key.get(rid)
                rows.append(dict(student=s, raw_id=rid, pid=k, category=cat_of(r), reasoning=rs, answer=ans, sample=r.get("s", 0)))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ (1) discrete outcomes
NUM = r"-?\d[\d,]*\.?\d*"
def norm_num(x):
    x = x.replace(",", "").strip().rstrip(".")
    try:
        v = float(x); return str(int(v)) if v == int(v) else f"{v:.4g}"
    except Exception: return x.lower()

def outcome(cat, prompt, ans):
    a = str(ans or "")
    if not a.strip(): return None
    if cat == "math":
        m = re.findall(r"\\boxed\{([^{}]*)\}", a) or re.findall(r"####\s*(" + NUM + ")", a) or \
            re.findall(r"answer(?: is|:)\s*\**\$?(" + NUM + ")", a, re.I)
        if m: return norm_num(re.sub(r"[^\d.\-,/a-zA-Z]", "", m[-1]) or m[-1])
        nums = re.findall(NUM, a); return norm_num(nums[-1]) if nums else None
    if cat == "reasoning":
        m = re.search(r"Options:\s*(.*)$", prompt or "", re.S)
        if not m: return None
        opts = [o.strip().rstrip(".").lower() for o in m.group(1).split(";") if o.strip()]
        al = a.lower(); bold = " ".join(re.findall(r"\*\*(.*?)\*\*", al))
        for src in (bold, al[-400:], al):
            hits = [(src.rfind(o), i) for i, o in enumerate(opts) if o and o in src]
            if hits: return f"opt{max(hits)[1]}"
        m = re.search(r"\b(?:answer|option)\s*(?:is)?\s*\(?([A-D])\)?\b", a)
        return f"opt{'ABCD'.index(m.group(1))}" if m else None
    if cat == "agentic":
        names = re.findall(r"to=functions\.([A-Za-z0-9_\-]+)", a) or re.findall(r'"name"\s*:\s*"([^"]+)"', a) or \
                re.findall(r"\b([a-z_][a-z0-9_]{2,})\s*\(", a)
        if not names: return "no_tool"
        keys = sorted(set(re.findall(r'"([a-z_][a-z0-9_]*)"\s*:', a)) - {"name", "arguments", "parameters"})
        return names[0] + "|" + ",".join(keys[:6])
    if cat == "IF":
        w = len(a.split()); b = 0 if w < 50 else 1 if w < 150 else 2 if w < 400 else 3
        sty = ("H" if re.search(r"^#{1,6} ", a, re.M) else "") + ("B" if "**" in a else "") + \
              ("L" if re.search(r"^\s*([-*]|\d+\.) ", a, re.M) else "") + ("J" if a.strip().startswith(("{", "[")) else "")
        return f"w{b}{sty}"
    return None

def mistake_features(T, S, teachers):
    """credit table: (student, teacher, cat) -> (mean credit, n prompts)"""
    T = T.copy(); T["out"] = [outcome(c, p, a) for c, p, a in zip(T.category, T.prompt, T.answer)]
    prompt_of = dict(zip(T.pid, T.prompt))
    by = {}
    for (rid, cat), g in T.groupby(["pid", "category"]):
        outs = {t: o for t, o in zip(g.teacher, g.out) if o is not None}
        if len(outs) >= 3 and len(set(outs.values())) >= 2: by[(rid, cat)] = outs   # teachers disagree
    print(f"  (1) usable disagreement prompts: {collections.Counter(c for _, c in by)}", flush=True)
    acc = collections.defaultdict(lambda: [0.0, 0])
    for r in S.itertuples():
        key = (r.pid, r.category)
        if r.pid is None or key not in by: continue
        o = outcome(r.category, prompt_of.get(r.pid, ""), r.answer)
        if o is None: continue
        outs = by[key]; share = collections.Counter(outs.values())
        for t in teachers:
            if t not in outs: continue
            a = acc[(r.student, t, r.category)]
            a[0] += (1.0 / share[o]) if outs[t] == o else 0.0; a[1] += 1
    return {k: (v[0] / v[1], v[1]) for k, v in acc.items() if v[1]}

# ------------------------------------------------------------------ (2) format features
OPENERS = ["sure", "certainly", "here", "to ", "the ", "let", "i ", "okay", "**", "#", "step", "we ", "first", "to solve", "great", "absolutely", "yes", "no"]
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
def fmt_vec(rs, ans):
    a, r = str(ans or ""), str(rs or "")
    al = a.lower().lstrip(); w = max(1, len(a.split())); lines = a.split("\n")
    f = [math.log1p(len(a)), math.log1p(w), math.log1p(len(r)), float(bool(r.strip())), math.log1p(len(r.split())) - math.log1p(w),
         a.count("\n") / w, sum(1 for l in lines if not l.strip()) / max(1, len(lines)),
         len(re.findall(r"^#{1,6} ", a, re.M)), len(re.findall(r"^#{1,2} ", a, re.M)), a.count("**") / 2 / w * 100, a.count("*") / w * 100,
         len(re.findall(r"^\s*[-*•] ", a, re.M)), len(re.findall(r"^\s*\d+[.)] ", a, re.M)), a.count("|") / w,
         len(re.findall(r"\$[^$]+\$", a)), a.count("\\boxed"), a.count("\\frac") + a.count("\\cdot") + a.count("\\("),
         a.count("```"), float(a.strip().startswith(("{", "["))), float('"name"' in a), float("<tool_call>" in a or "function" in al[:200]),
         float(bool(re.search(r"let me know|feel free|hope this helps|happy to help|any (other )?questions", al))),
         float(bool(re.search(r"i can't|i cannot|i'm sorry|i am sorry|as an ai", al))), len(EMOJI.findall(a)),
         a.count("—") / w * 100, a.count("–") / w * 100, a.count("!") / w * 100, a.count("?") / w * 100, a.count(":") / w * 100,
         float(bool(re.search(r"^\s*(final answer|answer)\s*[:：]", a, re.I | re.M))), float(bool(re.search(r"step \d", al))),
         float(bool(re.search(r"\bin summary\b|\bin conclusion\b|\btherefore\b", al))), np.mean([len(x.split()) for x in re.split(r"[.!?]\s", a) if x.strip()] or [0]),
         float(bool(re.search(r"^>", a, re.M))), float("\\[" in a or "$$" in a), float(a.rstrip().endswith(("?",)))]
    f += [float(al.startswith(o)) for o in OPENERS]
    return f

def format_features(T, S, teachers, cats, folds=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold, cross_val_score
    XT = np.array([fmt_vec(r, a) for r, a in zip(T.reasoning, T.answer)], float)
    med = T.assign(L=T.answer.astype(str).str.len()).groupby("category").L.median().to_dict()
    def strip_inline(cat, rs, a):
        a = str(a or ""); m = med.get(cat, 0)
        if m and len(a) > 3 * m and not str(rs or "").strip():     # inline student: reasoning sits in the answer field
            cut = max((a.rfind(x) for x in ("**Final Answer", "Final Answer", "\n## ", "Answer:", "**Answer")), default=-1)
            return (a[:cut], a[cut:]) if cut > 0 else (a[:-int(3 * m)], a[-int(3 * m):])
        return rs, a
    SA = [strip_inline(c, r, a) for c, r, a in zip(S.category, S.reasoning, S.answer)]
    XS = np.array([fmt_vec(r, a) for r, a in SA], float)
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    out = {}
    for cat in ["all"] + cats:
        mt = np.ones(len(T), bool) if cat == "all" else (T.category == cat).values
        ms = np.ones(len(S), bool) if cat == "all" else (S.category == cat).values
        if mt.sum() < 40 or T.teacher[mt].nunique() < 2 or ms.sum() == 0: continue
        groups = np.asarray(T.pid[mt].astype(str).tolist(), dtype=object)
        yT = np.asarray(T.teacher[mt].astype(str).tolist(), dtype=object)   # plain numpy: pandas string arrays break sklearn CV
        try:
            acc = cross_val_score(mk(), XT[mt], yT, groups=groups, cv=GroupKFold(min(folds, len(set(groups)))))
            print(f"  (2) format classifier [{cat}] held-out teacher accuracy {acc.mean():.3f} (chance {1/T.teacher[mt].nunique():.3f}, n={mt.sum()})", flush=True)
        except Exception as e:
            print(f"  (2) CV skipped for {cat}: {e}")
        m = mk().fit(XT[mt], yT)
        P = m.predict_proba(XS[ms]); cl = list(m.classes_)
        D = pd.DataFrame(P, columns=cl).assign(student=S.student[ms].values)
        for s, g in D.groupby("student"):
            for t in teachers:
                out[(s, t, cat)] = (float(g[t].mean()) if t in cl else 0.0, len(g))
    return out

def zs(x):
    x = np.asarray(x, float); sd = np.nanstd(x)
    return (x - np.nanmean(x)) / sd if sd > 0 else np.zeros_like(x)

def main():
    import yaml
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(HERE.parent))
    ap.add_argument("--teacher-dirs", nargs="+", default=None); ap.add_argument("--gen-dirs", nargs="+", default=None)
    ap.add_argument("--teachers", default="large,beam,inkling,muse,ergo,maverick,large3,nemotron")
    ap.add_argument("--key", default=None, help="dev key (default data/public_key_dev.json, else public_key.json minus lockbox)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(); root = pathlib.Path(a.root).resolve(); teachers = a.teachers.split(",")
    rp = lambda p: pathlib.Path(p) if pathlib.Path(p).is_absolute() else (pathlib.Path.cwd() / p)
    T = load_teachers([rp(d) for d in (a.teacher_dirs or [root / "data/teacher_outputs"])], teachers)
    S = load_students([rp(d) for d in (a.gen_dirs or [root / "outputs/paper_b/gen"])], T.attrs.get("id2key"))
    print(f"  student rows matched to a teacher prompt: {S.pid.notna().mean():.0%}", flush=True)
    print(f"teacher rows {len(T)} ({dict(collections.Counter(T.category))}); student rows {len(S)} for {S.student.nunique()} students", flush=True)
    if T.empty or S.empty: sys.exit("no data")
    cats = [c for c in CAPS if c in set(T.category)]
    M = mistake_features(T, S, teachers); Fm = format_features(T, S, teachers, cats)
    rows = []
    for s in sorted(S.student.unique()):
        for cat in ["all"] + cats:
            mv = [M.get((s, t, cat), (np.nan, 0)) for t in teachers] if cat != "all" else None
            if cat == "all":   # pool mistake credit over categories
                mv = []
                for t in teachers:
                    xs = [M[(s, t, c)] for c in cats if (s, t, c) in M]
                    n = sum(x[1] for x in xs); mv.append((sum(x[0] * x[1] for x in xs) / n if n else np.nan, n))
            fv = [Fm.get((s, t, cat), (np.nan, 0)) for t in teachers]
            mz, fz = zs([x[0] for x in mv]), zs([x[0] for x in fv])
            for i, t in enumerate(teachers):
                rows.append(dict(student=s, teacher=t, category=cat, mist=mv[i][0], mist_z=mz[i], mist_n=mv[i][1],
                                 fmt_p=fv[i][0], fmt_z=fz[i], n_resp=fv[i][1], isolation=True))
    F = pd.DataFrame(rows)
    out = pathlib.Path(a.out) if a.out else root / "outputs/fingerprint_iso.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    F.to_csv(out, index=False); print(f"wrote {out} ({F.student.nunique()} students)")
    validate(root, F, teachers, a.key)

def validate(root, F, teachers, keyp):
    from sklearn.metrics import roc_auc_score
    kp = pathlib.Path(keyp) if keyp else (root / "data/public_key_dev.json" if (root / "data/public_key_dev.json").exists() else root / "data/public_key.json")
    if not kp.exists(): return
    lab = []
    for p, k in json.load(open(kp)).items():
        s = p.split("/")[-1][:8]
        if s in LOCKBOX or s in CONTROLS: continue
        for c, d in k["ground_truth"].items():
            for t in teachers: lab.append(dict(student=s, category=c, teacher=t, y=int(d.get(t, 0))))
    V = pd.DataFrame(lab).merge(F, on=["student", "category", "teacher"])
    if V.empty or V.y.nunique() < 2: print("no dev rows to validate"); return
    print(f"\nDEV VALIDATION ({V.student.nunique()} students, lockbox excluded; {len(V)} cells, {V.y.sum()} pos)")
    for col in ("mist_z", "fmt_z"):
        D = V.dropna(subset=[col])
        if D.y.nunique() == 2: print(f"  AUC {col} = {roc_auc_score(D.y, D[col]):.3f}  (n={len(D)})")
    for cat in CAPS:
        D = V[V.category == cat]
        if D.y.nunique() == 2:
            print(f"   {cat:9s} " + "  ".join(f"{c}={roc_auc_score(D.dropna(subset=[c]).y, D.dropna(subset=[c])[c]):.3f}" for c in ("mist_z", "fmt_z") if D[c].notna().sum() and D.dropna(subset=[c]).y.nunique() == 2))
    for col in ("mist_z", "fmt_z"):
        hit = lg = n = 0
        for _, D in V.dropna(subset=[col]).groupby(["student", "category"]):
            if D.y.sum() == 0: continue
            n += 1; hit += int(D.sort_values(col).y.iloc[-1]); lg += int(D[D.teacher == "large"].y.sum() > 0)
        print(f"  top-1 by {col}: {hit}/{n} vs always-large {lg}/{n}")

if __name__ == "__main__":
    main()
