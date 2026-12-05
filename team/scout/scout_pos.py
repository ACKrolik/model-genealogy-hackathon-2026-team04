"""Reference-free witness (Method 3): part-of-speech n-gram profiles, in the spirit of SCOUT (arXiv 2609.32749)
and the PoS-template signal of "Who Taught You That?" (arXiv 2502.06659).

1. PoS-tag every teacher response (data/teacher_outputs/<teacher>.jsonl) and every student response
   (data/student_outputs/<name>.jsonl) with spaCy (UPOS tags; newline/whitespace tokens kept as SPACE,
   since formatting is part of a teacher's style).
2. For each (teacher, category), build a 3-5-gram profile. Then drop n-grams that are common to all teachers.
   An n-gram is dropped when every teacher uses it AND its max/min frequency ratio across teachers is
   below --keep-ratio (default 2). Shared-but-skewed n-grams are kept because they still discriminate.
   Rare n-grams (total teacher count < --min-count) are dropped too.
3. Teacher weight  w_t(g) = log f_t(g) - log mean_t' f_t'(g)   (add-alpha smoothed relative frequencies).
   This is how distinctive g is for t relative to the teacher pool.
   Student score   S(s,t,c) = sum_g n_s(g) w_t(g) / sum_g n_s(g)   over kept n-grams in the student's category-c outputs.
4. scout_z = z-score of S across teachers, separately for each (student, category). Category "all" pools the four.
   scout_delta_z: if the student's base/control also has outputs, z-score of (S_student - S_base). This removes the
   family's own style and is usually the better feature when it exists. NaN otherwise.

Output: outputs/scout_features.csv  [student, teacher, category, scout_z, scout_delta_z, scout_raw, n_ngrams]
If data/public_key.json exists, it also prints a top-1 check on the public students (llama405 is ignored).
CPU only. Tag cache: outputs/scout_tags/<who>.jsonl (delete it to re-tag).
Usage: python scout_pos.py [--min-count 3] [--keep-ratio 2] [--alpha 0.5] [--nmin 3] [--nmax 5] [--max-chars 4000]"""
import argparse, json, math, pathlib, sys
from collections import Counter, defaultdict
import numpy as np, pandas as pd
from common import cfg, read_jsonl, write_jsonl, all_students, ROOT

def teacher_roster(c):
    try:
        from genealogy.models import CHALLENGE_TEACHER_NAMES
        return list(CHALLENGE_TEACHER_NAMES)
    except Exception as e:
        names = [t for t in (c.get("teacher_codenames") or [t["name"] for t in c["teachers"]]) if t != "llama405"]
        print(f"WARNING: genealogy.models unavailable ({e}); using config roster minus llama405: {names}", file=sys.stderr)
        return names

def load_nlp():
    import spacy
    try:
        return spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    except OSError:
        sys.exit("spaCy model en_core_web_sm missing. On the node add the wheel to --with (see README).")

def tag_file(nlp, who, path, max_chars):
    """Return list of {id, category, tags} for a jsonl of responses; cached on disk."""
    cache = ROOT / f"outputs/scout_tags/{who}.jsonl"
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return read_jsonl(cache)
    rows = [r for r in read_jsonl(path) if r.get("response") and not r["response"].startswith("<<ERROR")]
    texts = [r["response"][:max_chars] for r in rows]
    out = []
    for r, doc in zip(rows, nlp.pipe(texts, batch_size=64)):
        tags = ["NL" if (t.pos_ == "SPACE" and "\n" in t.text) else t.pos_ for t in doc]
        out.append(dict(id=r["id"], category=r["category"], tags=tags))
    write_jsonl(cache, out)
    return out

def load_paper_b(gdir, include_reasoning=False):
    """outputs/paper_b/gen/<model>.jsonl rows {model, probe_id, category, cond, reasoning, answer}; keep cond=='none'.
    Writes normalized copies to outputs/scout_gen/<short>.jsonl {id, category, response} and returns {short: path}."""
    out = {}
    for f in sorted(pathlib.Path(gdir).glob("*.jsonl")):
        rows = [r for r in read_jsonl(f) if str(r.get("cond", "none")) == "none"]
        if not rows: continue
        short = str(rows[0].get("model", f.stem)).split("/")[-1].replace("henryac__", "")[:8]
        norm = [dict(id=r.get("probe_id") or r.get("id"), category=r.get("category") or str(r.get("probe_id", "")).split("-")[0],
                     response=((r.get("reasoning") or "") + "\n" if include_reasoning else "") + (r.get("answer") or r.get("response") or ""))
                for r in rows]
        p = ROOT / f"outputs/scout_gen/{short}.jsonl"; write_jsonl(p, norm); out[short] = p
    return out

def ngrams(tags, nmin, nmax):
    for n in range(nmin, nmax + 1):
        for i in range(len(tags) - n + 1):
            yield " ".join(tags[i:i + n])

def count(tagged, cat, nmin, nmax):
    cnt = Counter()
    for r in tagged:
        if cat == "all" or r["category"] == cat:
            cnt.update(ngrams(r["tags"], nmin, nmax))
    return cnt

def build_weights(tcounts, min_count, keep_ratio, alpha):
    """tcounts: {teacher: Counter} for one category -> (vocab list, weight matrix [teacher x vocab], #dropped-common)."""
    teachers = list(tcounts)
    total = Counter()
    for c_ in tcounts.values(): total.update(c_)
    vocab = [g for g, n in total.items() if n >= min_count]
    if not vocab: return teachers, [], np.zeros((len(teachers), 0)), 0
    C = np.array([[tcounts[t].get(g, 0) for g in vocab] for t in teachers], dtype=float)
    N = C.sum(1, keepdims=True)
    F = (C + alpha) / (N + alpha * len(vocab))
    in_all = (C > 0).all(0)
    ratio = F.max(0) / F.min(0)
    keep = ~(in_all & (ratio < keep_ratio))
    W = np.log(F) - np.log(F.mean(0, keepdims=True))
    return teachers, [g for g, k in zip(vocab, keep) if k], W[:, keep], int((~keep).sum())

def zscore(v):
    v = np.asarray(v, float); sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=3); ap.add_argument("--keep-ratio", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--nmin", type=int, default=3)
    ap.add_argument("--nmax", type=int, default=5); ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--gen-dir", default=None, help="paper_b-format generations (e.g. ../outputs/paper_b/gen); default data/student_outputs")
    ap.add_argument("--include-reasoning", action="store_true", help="with --gen-dir: tag reasoning+answer (default answer only)")
    ap.add_argument("--isolation", action="store_true", help="checkpoint-in-isolation (Henry 13:52): no base/control delta; "
                    "adds scout_xcap_z (within-student cross-capability contrast); out -> outputs/scout_iso_features.csv")
    a = ap.parse_args()
    c = cfg(); cats = list(c["categories"]) + ["all"]
    roster = teacher_roster(c)
    tdir, sdir = ROOT / "data/teacher_outputs", ROOT / "data/student_outputs"
    teachers = [t for t in roster if (tdir / f"{t}.jsonl").exists()]
    missing = sorted(set(roster) - set(teachers))
    if missing: print(f"WARNING: no teacher outputs for {missing}; they get no scout rows", file=sys.stderr)
    if len(teachers) < 2: sys.exit("need outputs for at least 2 teachers")
    if a.gen_dir:
        sf = load_paper_b(a.gen_dir if pathlib.Path(a.gen_dir).is_absolute() else (pathlib.Path.cwd() / a.gen_dir), a.include_reasoning)
        extra = {f.stem: f for f in sorted(sdir.glob("*.jsonl")) if f.stem not in sf}  # gen_students.py output for models paper_b lacks
        student_files = [sf[k] for k in sorted(sf)] + list(extra.values())
        if extra: print(f"  + {len(extra)} models from {sdir}: {sorted(extra)}", file=sys.stderr)
        print(f"loaded paper_b generations for {len(student_files)} models from {a.gen_dir}", file=sys.stderr)
    else:
        student_files = sorted(sdir.glob("*.jsonl"))
    if not student_files: sys.exit(f"no student outputs in {sdir}; run gen_students.py first")

    nlp = load_nlp()
    T = {t: tag_file(nlp, f"teacher__{t}", tdir / f"{t}.jsonl", a.max_chars) for t in teachers}
    S = {p.stem: tag_file(nlp, f"student__{p.stem}", p, a.max_chars) for p in student_files}

    # base/control of each student (as named in data/student_outputs), if its outputs exist
    base_of = {}
    for s in ([] if a.isolation else all_students(c)):
        b = s.get("base")
        if b:
            bn = b if b in S else b.replace("/", "__")
            if bn in S and bn != s["name"]: base_of[s["name"]] = bn

    raw = {}  # (who, teacher, cat) -> (score, n)
    for cat in cats:
        tl, vocab, W, dropped = build_weights({t: count(T[t], cat, a.nmin, a.nmax) for t in teachers}, a.min_count, a.keep_ratio, a.alpha)
        print(f"[{cat}] kept {len(vocab)} n-grams, dropped {dropped} common-to-all", file=sys.stderr)
        idx = {g: i for i, g in enumerate(vocab)}
        for who, tagged in S.items():
            sc = count(tagged, cat, a.nmin, a.nmax)
            v = np.zeros(len(vocab))
            for g, n in sc.items():
                if g in idx: v[idx[g]] = n
            n = v.sum()
            scores = (W @ v) / n if n > 0 else np.full(len(tl), np.nan)
            for t, x in zip(tl, scores): raw[(who, t, cat)] = (x, int(n))

    rows = []
    for who in S:
        for cat in cats:
            r = np.array([raw[(who, t, cat)][0] for t in teachers]); n = raw[(who, teachers[0], cat)][1]
            z = zscore(r) if n > 0 else np.full(len(teachers), np.nan)
            b = base_of.get(who)
            if b and n > 0 and raw[(b, teachers[0], cat)][1] > 0:
                dz = zscore(r - np.array([raw[(b, t, cat)][0] for t in teachers]))
            else:
                dz = np.full(len(teachers), np.nan)
            xz = np.full(len(teachers), np.nan)
            if a.isolation and cat != "all":
                oth = [np.array([raw[(who, t, o)][0] for t in teachers]) for o in cats if o not in ("all", cat) and raw[(who, teachers[0], o)][1] > 0]
                if oth and n > 0: xz = zscore(r - np.mean(oth, 0))
            rows += [dict(student=who, teacher=t, category=cat, scout_z=z[i], scout_delta_z=dz[i], scout_raw=r[i], n_ngrams=n,
                          **({"scout_xcap_z": xz[i], "isolation": True} if a.isolation else {}))
                     for i, t in enumerate(teachers)]
    df = pd.DataFrame(rows)
    out = ROOT / ("outputs/scout_iso_features.csv" if a.isolation else "outputs/scout_features.csv"); out.parent.mkdir(exist_ok=True); df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows for {len(S)} students x {len(teachers)} teachers x {len(cats)} categories -> {out}")
    public_check(c, df, teachers)

def public_check(c, df, teachers):
    kp = ROOT / c.get("answer_key", "data/public_key.json")
    if not kp.exists(): return
    name_of = {s["path"]: s["name"] for s in all_students(c)}
    key = json.load(open(kp)); hits = tot = 0
    for path, k in key.items():
        st = name_of.get(path, path.split("/")[-1][:8])
        for cat, d in k.get("ground_truth", {}).items():
            pos = {t for t, v in d.items() if v and t in teachers}
            sub = df[(df.student == st) & (df.category == cat)]
            if not pos or sub.empty or sub.scout_z.isna().all(): continue
            col = "scout_delta_z" if sub.scout_delta_z.notna().all() else "scout_z"
            top = sub.sort_values(col, ascending=False).teacher.iloc[0]
            hits += top in pos; tot += 1
            print(f"  {st} {cat:9s} top={top:9s} truth={sorted(pos)} ({col}) {'HIT' if top in pos else ''}")
    if tot: print(f"public top-1: {hits}/{tot} = {hits/tot:.2f} (chance ~{1/len(teachers):.2f})")

if __name__ == "__main__":
    main()
