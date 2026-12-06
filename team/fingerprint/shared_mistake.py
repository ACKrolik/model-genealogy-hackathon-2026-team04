"""Shared-mistake fingerprint (exam-copying detection), ISOLATION-eligible. CPU. ATLAS task 15:27.
On items where >= 3 teachers give an extractable discrete outcome and DISAGREE, a student distilled from T should reproduce T's
specific (especially rare or wrong) answers. Per (student, teacher, capability):
  score  = mean over items of [o_s == o_T] * w - E[.],   w = -log(n_o / n_i) (rare outcome = informative),
           E = p_i(o_T) * w(o_T), the expected credit if the student drew an outcome from the teachers' distribution on that item
  capa   = CAPA-style chance-adjusted agreement (after Goel et al. 2025, 'Great Models Think Alike'):
           (obs - exp) / (1 - exp), obs = mean [o_s == o_T], exp = mean_i sum_o p_i(o)^2
  minor  = the same credit counted only on items where T's answer is NOT the plurality answer (controls for teacher accuracy:
           an accurate student agrees with accurate teachers on consensus items; only shared minority answers indicate copying)
  rate_null / minor_adj = RATE-ONLY comparator (h12): each student's outcomes shuffled across items within a capability
           (keeps its error rate); minor_adj = minor - mean(rate_null); minor_adj_z = its z within (student, cap)
  perm_p = permutation p-value OF minor: shuffle which teacher gave which outcome within each item (n_perm times), recompute score
  score_z = z of score across teachers within (student, capability)
Outcomes (fingerprint.outcome, plus lettered ARC): math = final number / \\boxed (taken from the TAIL, so inline-reasoning answers
work); reasoning = option letter or option index; agentic = tool name + arg keys; IF = coarse length/format signature.
Students may have several samples per item (field s): agreement is averaged over samples.
  python shared_mistake.py --teacher-dirs ../data/orglike/teacher_outputs_tranche1 ../data/teacher_outputs \\
                           --gen-dirs ../outputs/gen_think ../outputs/paper_b/gen [--n-perm 200]
For the same probe id, the first teacher dir that has it wins.
Output: outputs/shared_mistake_iso.csv [student, teacher, category, score, score_z, minor, minor_z, capa, perm_p, n_items, isolation=True]
Prints per-capability item counts, the permutation-null summary and dev validation (lockbox excluded)."""
import argparse, collections, json, math, pathlib, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fingerprint import read_jsonl, cat_of, split_raw, outcome as base_outcome, validate, CAPS, pkey, student_id

def outcome(cat, prompt, ans):
    a = str(ans or "")
    if cat == "reasoning" and re.search(r"(^|\n)\s*\(?[A-E][).:]\s", prompt or ""):      # lettered options
        tail = a[-500:]
        m = re.findall(r"(?:answer|option|choice)\s*(?:is|:)?\s*\**\(?([A-E])\)?\**\b", tail, re.I) or \
            re.findall(r"\*\*\(?([A-E])\)?[).:]?\*\*", tail) or re.findall(r"^\s*\(?([A-E])\)?[).:]?\s*$", tail, re.M)
        if m: return m[-1].upper()
    return base_outcome(cat, prompt, a)

def load_teachers(dirs, teachers):
    rows = {}; id2keys = collections.defaultdict(set)
    for d in dirs:
        d = pathlib.Path(d)
        for t in teachers:
            f = d / f"{t}.jsonl"
            if not f.exists(): continue
            for r in read_jsonl(f):
                rid = r.get("id") or r.get("probe_id"); ans = r.get("response") or r.get("answer") or ""
                k = pkey(r.get("prompt"))
                if not k or str(ans).startswith("<<ERROR") or (t, k) in rows: continue   # same prompt text: first dir wins
                if not ans and r.get("raw"): ans = split_raw(r["raw"])[1]
                rows[(t, k)] = dict(category=cat_of(r), prompt=r.get("prompt") or "", answer=ans); id2keys[rid].add(k)
    coll = [i for i, ks in id2keys.items() if len(ks) > 1]
    if coll: print(f"  WARNING {len(coll)} probe ids map to different prompt texts across dirs (e.g. {coll[0]}); those ids are matched only via a student prompt field")
    return rows, {i: next(iter(ks)) for i, ks in id2keys.items() if len(ks) == 1}

def load_students(dirs, id2key):
    S = collections.defaultdict(list); miss = 0
    for d in dirs:
        d = pathlib.Path(d)
        if not d.is_dir(): print(f"  (skip missing {d})"); continue
        for f in sorted(d.glob("*.jsonl")):
            for r in read_jsonl(f):
                if str(r.get("cond", "none")) != "none": continue
                s = student_id(f.stem, r.get("model"))
                ans = r.get("answer") or r.get("response") or ""
                if not ans and r.get("raw"): ans = split_raw(r["raw"])[1] or r["raw"]
                if not ans: ans = r.get("reasoning") or ""          # inline students: final answer is in the tail
                k = pkey(r["prompt"]) if r.get("prompt") else id2key.get(r.get("probe_id") or r.get("id"))
                if k is None: miss += 1; continue
                S[(s, k)].append(ans)
    if miss: print(f"  {miss} student rows had no unambiguous prompt match (skipped)")
    return S

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--teacher-dirs", nargs="+", required=True); ap.add_argument("--gen-dirs", nargs="+", required=True)
    ap.add_argument("--teachers", default="large,beam,inkling,muse,ergo,maverick,large3,nemotron")
    ap.add_argument("--n-perm", type=int, default=200); ap.add_argument("--min-teachers", type=int, default=3)
    ap.add_argument("--key", default=None); ap.add_argument("--out", default=None); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); root = pathlib.Path(a.root).resolve(); teachers = a.teachers.split(","); rng = np.random.default_rng(a.seed)
    rp = lambda p: pathlib.Path(p) if pathlib.Path(p).is_absolute() else pathlib.Path.cwd() / p
    TR, id2key = load_teachers([rp(d) for d in a.teacher_dirs], teachers); S = load_students([rp(d) for d in a.gen_dirs], id2key)
    items = {}
    for (t, rid), r in TR.items():
        items.setdefault(rid, dict(category=r["category"], prompt=r["prompt"], out={}))["out"][t] = outcome(r["category"], r["prompt"], r["answer"])
    items = {rid: it for rid, it in items.items()
             if len({t: o for t, o in it["out"].items() if o is not None}) >= a.min_teachers
             and len({o for o in it["out"].values() if o is not None}) >= 2}
    for it in items.values(): it["out"] = {t: o for t, o in it["out"].items() if o is not None}
    students = sorted({s for s, _ in S})
    cover = collections.Counter(items[rid]["category"] for rid in items if any((s, rid) in S for s in students))
    print(f"{len(TR)} teacher rows; {len(students)} students; disagreement items with student answers per cap: {dict(cover)}", flush=True)
    if not cover: sys.exit("no overlapping disagreement items (do students and teachers share probe ids?)")
    # per (student, item): student outcome distribution over samples
    SO = {}   # (student, item) -> list of outcomes
    for rid, it in items.items():
        for st in students:
            if (st, rid) in S: SO[(st, rid)] = [outcome(it["category"], it["prompt"], x) for x in S[(st, rid)]]
    def table(perm=False, rate=False):
        acc = collections.defaultdict(lambda: np.zeros(5))   # [credit-E, agree, exp, n, minority credit-E]
        for rid, it in items.items():
            outs = dict(it["out"])
            if perm:
                ts = list(outs); vs = [outs[t] for t in ts]; rng.shuffle(vs); outs = dict(zip(ts, vs))
            cnt = collections.Counter(outs.values()); n = sum(cnt.values())
            p = {o: c / n for o, c in cnt.items()}; w = {o: -math.log(p[o]) for o in p}; pexp = sum(v * v for v in p.values())
            plur = max(cnt.values())
            for s in students:
                so = (RATE.get((s, rid)) if rate else SO.get((s, rid)))
                if not so: continue
                for t, ot in outs.items():
                    agree = np.mean([o == ot for o in so])
                    minor = cnt[ot] < plur   # T's answer is NOT the consensus answer: copying it is the exam-cheating tell
                    v = acc[(s, t, it["category"])]; v += [agree * w[ot] - p[ot] * w[ot], agree, pexp, 1, agree * w[ot] if minor else 0.0]   # UNCENTERED on minority items (bugcheck 16:38: centring by p[ot] favoured accurate teachers)
        return acc
    obs = table()
    perms = [table(perm=True) for _ in range(a.n_perm)]
    # RATE-ONLY comparator (h12): shuffle each student's outcomes across items within a capability, keeping its rate
    def shuffled():
        R = {}
        for st in students:
            for c in CAPS:
                ks = [k for k in items if items[k]["category"] == c and (st, k) in SO]
                vals = [SO[(st, k)] for k in ks]; rng.shuffle(vals); R.update({(st, k): v for k, v in zip(ks, vals)})
        return R
    rnull = []
    for _ in range(max(20, a.n_perm // 5)):
        RATE = shuffled(); rnull.append(table(rate=True))
    rows = []
    for (s, t, c), v in obs.items():
        sc = v[0] / v[3]; ag, ex = v[1] / v[3], v[2] / v[3]
        mn = v[4] / v[3]
        rn = np.mean([rm[(s, t, c)][4] / rm[(s, t, c)][3] for rm in rnull if (s, t, c) in rm and rm[(s, t, c)][3]] or [0.0])
        null = np.array([pm[(s, t, c)][4] / pm[(s, t, c)][3] if (s, t, c) in pm and pm[(s, t, c)][3] else 0.0 for pm in perms])
        rows.append(dict(student=s, teacher=t, category=c, score=sc, minor=mn, rate_null=rn, minor_adj=mn - rn, capa=(ag - ex) / (1 - ex) if ex < 1 else 0.0,
                         perm_p=(1 + (null >= mn).sum()) / (1 + len(null)), n_items=int(v[3])))
    F = pd.DataFrame(rows)
    # pooled 'all' category: item-weighted mean over caps
    G = F.assign(ws=F.score * F.n_items, wm=F.minor * F.n_items, wa=F.minor_adj * F.n_items, wc=F.capa * F.n_items).groupby(["student", "teacher"]).agg(
        ws=("ws", "sum"), wm=("wm", "sum"), wa=("wa", "sum"), wc=("wc", "sum"), n=("n_items", "sum")).reset_index()
    F = pd.concat([F, pd.DataFrame(dict(student=G.student, teacher=G.teacher, category="all", score=G.ws / G.n, minor=G.wm / G.n,
                                        minor_adj=G.wa / G.n, capa=G.wc / G.n, perm_p=np.nan, n_items=G.n))])
    zf = lambda x: (x - x.mean()) / (x.std(ddof=0) or 1)
    F["score_z"] = F.groupby(["student", "category"]).score.transform(zf)
    F["minor_z"] = F.groupby(["student", "category"]).minor.transform(zf)
    F["minor_adj_z"] = F.groupby(["student", "category"]).minor_adj.transform(zf)
    F["isolation"] = True
    out = pathlib.Path(a.out) if a.out else root / "outputs/shared_mistake_iso.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    F.to_csv(out, index=False); print(f"wrote {out} ({F.student.nunique()} students)")
    P = F[F.category != "all"]
    for c, D in P.groupby("category"):
        print(f"  perm null [{c}]: items/student ~{D.n_items.median():.0f}; cells with perm_p<0.05: {(D.perm_p < .05).mean():.1%} (5% expected under null); "
              f"best-teacher per student p<0.05: {(D.groupby('student').perm_p.min() < .05).mean():.0%}")
    print("validation: score_z (all disagreement items) as mist_z, minor_z (non-consensus answers only) as fmt_z column:")
    validate(root, F.rename(columns={"score_z": "mist_z", "minor_z": "fmt_z"}), teachers, a.key)
    print("rate-adjusted (minor - rate-only null) as mist_z:")
    validate(root, F.drop(columns=["score_z"]).rename(columns={"minor_adj_z": "mist_z"}).assign(fmt_z=np.nan), teachers, a.key)

if __name__ == "__main__":
    main()
