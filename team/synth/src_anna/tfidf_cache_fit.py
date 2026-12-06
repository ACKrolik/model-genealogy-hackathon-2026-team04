#!/usr/bin/env python3
"""tfidf_witness.py -- cheap, reference-free text witness for which teacher(s) a student was distilled from.

Method (after Sun et al., "Idiosyncrasies in LLMs", ICML 2025):
  1. TF-IDF word uni+bigram + multinomial logistic regression trained to tell the teachers apart
     from their own outputs (data/teacher_outputs/<teacher>.jsonl). C tuned by grouped k-fold CV
     (groups = prompt, so held-out accuracy is on unseen prompts); accuracy reported overall/per category.
  2. Applied to each student's own generations (outputs/paper_b/gen/<model>.jsonl, cond=='none'):
     mean class-probability vector per student, overall ('all') and per category.
  3. The 'attractor' shared by all fine-tunes is removed by subtracting a reference vector:
     leave-self-out mean of same-family siblings (default; global mean of others as fallback), or a
     control's vector (--control). Then z-scored across teachers within student (and student+category).
  4. Writes outputs/tfidf_features.csv: student, teacher, category, tfidf_p, tfidf_c, tfidf_z
     (+ trailing info columns family, n_gen, ref).
  5. Validates against data/public_key.json (AUC + top-1 vs the 'always large' baseline).

CPU only. Node command (from lineage/src):
  CUDA_VISIBLE_DEVICES='' uv run --locked --with pandas,pyarrow,scikit-learn python tfidf_witness.py
"""
import argparse, collections, hashlib, json, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

DEFAULT_TEACHERS = "large,beam,inkling,muse,ergo,maverick,large3,nemotron"
DEFAULT_CONTROLS = "1332faaf,f1321ca9,de732cc1"
CATS = ["reasoning", "math", "IF", "agentic"]
CAT_ALIASES = {"reasoning": "reasoning", "math": "math", "if": "IF", "ifeval": "IF",
               "instruction_following": "IF", "instruction-following": "IF", "agentic": "agentic",
               "agent": "agentic", "tool": "agentic", "tools": "agentic", "tool_use": "agentic"}

# candidate field names for the tolerant student loader, in priority order
TEXT_CANDS = ["response", "answer", "output", "completion", "generation", "gen", "text", "content",
              "final", "final_answer", "prediction", "model_output"]
REASON_CANDS = ["reasoning", "thinking", "reasoning_content", "think", "cot", "thoughts", "analysis"]
COND_CANDS = ["cond", "condition", "prefill", "prefill_cond", "setting", "mode", "variant"]
PROBE_CANDS = ["probe_id", "id", "pid", "probe", "prompt_id", "qid", "item_id", "uid", "idx"]
CAT_CANDS = ["category", "cat", "cap", "capability", "task", "domain"]
NON_TEXT = set(PROBE_CANDS + CAT_CANDS + COND_CANDS + ["model", "student", "model_id", "name", "prompt",
                                                       "messages_in", "system", "teacher"])


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- io helpers
def read_jsonl(p):
    txt = Path(p).read_text(encoding="utf-8", errors="replace")
    s = txt.lstrip()
    if s.startswith("["):
        try:
            return [r for r in json.loads(s) if isinstance(r, dict)], 0
        except Exception:
            pass
    rows, bad = [], 0
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            if isinstance(r, dict):
                rows.append(r)
            else:
                bad += 1
        except Exception:
            bad += 1
    return rows, bad


def to_text(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list):  # chat messages -> assistant contents; list of strings -> joined
        parts = []
        for m in v:
            if isinstance(m, dict):
                if m.get("role") in (None, "assistant"):
                    parts.append(to_text(m.get("content", m.get("text", ""))))
            else:
                parts.append(to_text(m))
        return "\n".join(p for p in parts if p)
    if isinstance(v, dict):
        for k in TEXT_CANDS:
            if k in v:
                return to_text(v[k])
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def split_think(t):
    """Split an inline reasoning trace off a generation: <think>..</think>, gpt-oss harmony channels."""
    if "</think>" in t:
        r, a = t.split("</think>", 1)
        return r.replace("<think>", "").strip(), a.strip()
    if "<|channel|>final<|message|>" in t:
        r, a = t.split("<|channel|>final<|message|>", 1)
        r = re.sub(r"<\|[^|]*\|>", " ", r).replace("analysis", " ", 1)
        return r.strip(), re.sub(r"<\|[^|]*\|>", " ", a).strip()
    m = re.match(r"^\s*analysis(.*?)assistantfinal(.*)$", t, re.S)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", t


def norm_cat(v):
    if v is None:
        return None
    s = str(v).strip()
    return CAT_ALIASES.get(s.lower(), s if s else None)


def cat_from_probe(pid):
    m = re.match(r"^(reasoning|math|if|agentic)[-_:./]", str(pid), re.I)
    return norm_cat(m.group(1)) if m else None


def short_name(stem):
    m = re.search(r"[0-9a-f]{32}", stem)
    if m:
        return m.group(0)[:8]
    m = re.search(r"(?<![0-9a-f])[0-9a-f]{8}(?![0-9a-z])", stem)
    return m.group(0) if m else stem


def prompt_group(prompt, pid):
    p = " ".join(str(prompt or "").split()).lower()
    return hashlib.md5(p.encode()).hexdigest()[:16] if p else f"id:{pid}"


# ----------------------------------------------------------------------------- teachers
def load_teachers(tdirs, teachers, mode):
    """tdirs: list of dirs with <teacher>.jsonl. Rows from different dirs keep distinct ids (prefixed with the dir name);
    CV groups are by prompt text, so the same prompt in two dirs falls in one group. Truncated rows (empty response,
    non-empty reasoning) are KEPT as reasoning text. '<<ERROR' rows are skipped. Exact duplicate texts are dropped."""
    if not isinstance(tdirs, (list, tuple)): tdirs = [tdirs]
    rows, used, id2cat, seen = [], [], {}, set()
    for tdir in tdirs:
        tag = tdir.name
        for t in teachers:
            p = tdir / f"{t}.jsonl"
            if not p.exists():
                log(f"  [warn] {tag}: teacher file missing: {p.name}")
                continue
            rs, bad = read_jsonl(p)
            n_err = n_dup = n_trunc = 0
            for r in rs:
                if r.get("id") is not None and norm_cat(r.get("category")):
                    id2cat[str(r.get("id"))] = norm_cat(r.get("category"))
                resp = to_text(r.get("response"))
                if resp.lstrip().startswith("<<ERROR"):
                    n_err += 1; continue
                reas = to_text(r.get("reasoning"))
                r2, resp = split_think(resp)
                reas = reas or r2
                if not resp.strip():
                    if not reas.strip():
                        n_err += 1; continue
                    n_trunc += 1   # truncated inside the trace: keep the reasoning text
                text = resp if (mode == "response" and resp.strip()) else (reas + "\n\n" + resp).strip()
                key = (t, hashlib.md5(text.encode()).hexdigest())
                if key in seen:
                    n_dup += 1; continue
                seen.add(key)
                pid = r.get("id")
                rows.append(dict(teacher=t, id=f"{tag}:{pid}", category=norm_cat(r.get("category")) or cat_from_probe(pid) or "unknown",
                                 group=prompt_group(r.get("prompt"), f"{tag}:{pid}"), text=text))
            if t not in used: used.append(t)
            log(f"  {tag[:22]:<22} {t:<9} rows={len(rs):5d} skipped(err/empty)={n_err} kept-truncated={n_trunc} dup={n_dup} badlines={bad}")
    used = [t for t in teachers if t in used]
    return pd.DataFrame(rows), used, id2cat


def make_vec(args):
    """char_wb 2-5-gram TF-IDF hstack word 1-2-gram TF-IDF (both sublinear, capped)."""
    from sklearn.pipeline import FeatureUnion
    wkw = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=args.min_df, max_features=args.max_features, dtype=np.float32)
    if args.keep_punct:
        wkw["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
    if args.features == "word":
        return TfidfVectorizer(**wkw)
    ckw = dict(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=args.min_df,
               max_features=args.max_char_features, dtype=np.float32)
    if args.features == "char":
        return TfidfVectorizer(**ckw)
    return FeatureUnion([("char", TfidfVectorizer(**ckw)), ("word", TfidfVectorizer(**wkw))])


def vocab_size(vec):
    if hasattr(vec, "vocabulary_"): return len(vec.vocabulary_)
    return sum(len(v.vocabulary_) for _, v in vec.transformer_list)


CLF_KIND = {"kind": "lr"}


def make_clf(C):
    if CLF_KIND["kind"] == "svm":
        from sklearn.svm import LinearSVC
        from sklearn.calibration import CalibratedClassifierCV
        return CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced"), method="sigmoid", cv=3)
    # lbfgs + >2 classes = multinomial (softmax) LR in all recent sklearn versions
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced")


SIBLING_PAIRS = [("large", "large3"), ("maverick", "muse")]


def cv_teachers(df, teachers, args):
    # Fixed preregistered C=3; this production cache run reports no new CV accuracy.
    if __import__('os').environ.get('OPS_SKIP_CV') == '1':
        log('PRODUCTION FIT: CV omitted; fixed C=3, use r6/tfidf_big.log for prior separate CV diagnostics')
        return 3.0, dict(heldout_acc=None, sibling_confusion=None, skipped=True)
    y = np.asarray(df.teacher.values, dtype=object)
    groups = np.asarray(df.group.values, dtype=object)
    k = min(args.folds, len(set(groups)))
    Cs = [args.C] if args.C else [float(c) for c in args.Cs.split(",")]
    oof = {C: np.empty(len(df), dtype=object) for C in Cs}
    t0 = time.time()
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=k).split(df.text, y, groups)):
        vec = make_vec(args)
        Xtr = vec.fit_transform(df.text.values[tr])
        Xte = vec.transform(df.text.values[te])
        for C in Cs:
            oof[C][te] = make_clf(C).fit(Xtr, y[tr]).predict(Xte)
        log(f"  fold {fold + 1}/{k}: train={len(tr)} test={len(te)} vocab={vocab_size(vec)} ({time.time() - t0:.0f}s)")
    acc = {C: float((oof[C] == y).mean()) for C in Cs}
    best = max(Cs, key=lambda C: (round(acc[C], 4), -abs(np.log10(C))))
    log("  CV accuracy by C: " + "  ".join(f"C={C:g}:{acc[C]:.3f}" for C in Cs))
    pred = oof[best]
    per_cat = {c: float((pred[df.category.values == c] == y[df.category.values == c]).mean())
               for c in sorted(set(df.category))}
    per_t = {t: float((pred[y == t] == t).mean()) for t in teachers}
    log(f"  best C={best:g}  held-out (grouped-by-prompt) teacher accuracy = {acc[best]:.3f}"
        f"  (chance {1 / len(teachers):.3f}, {k}-fold, {len(set(groups))} prompt groups)")
    log("  per category: " + "  ".join(f"{c}={a:.3f}" for c, a in per_cat.items()))
    log("  per teacher recall: " + "  ".join(f"{t}={a:.2f}" for t, a in per_t.items()))
    conf = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred")).reindex(index=teachers, columns=teachers, fill_value=0)
    log("  confusion (rows=true, cols=pred):\n" + "\n".join("    " + l for l in conf.to_string().splitlines()))
    sib = {}
    for a_, b_ in SIBLING_PAIRS:
        if a_ in conf.index and b_ in conf.index:
            na, nb = conf.loc[a_].sum(), conf.loc[b_].sum()
            sib[f"{a_}->{b_}"] = float(conf.at[a_, b_] / na) if na else None
            sib[f"{b_}->{a_}"] = float(conf.at[b_, a_] / nb) if nb else None
    if sib: log("  sibling-pair confusion (share of true row predicted as the sibling): " + "  ".join(f"{k}={v:.2f}" for k, v in sib.items() if v is not None))
    return best, dict(cv_acc_by_C={str(C): a for C, a in acc.items()}, best_C=best, heldout_acc=acc[best],
                      heldout_acc_per_category=per_cat, recall_per_teacher=per_t, folds=k, sibling_confusion=sib)


# ----------------------------------------------------------------------------- students
def detect_fields(rows, args, probe2cat):
    n = len(rows)
    cnt = collections.Counter(k for r in rows[:500] for k in r)
    m = min(n, 500)

    def first(cands, override, need_str=False):
        if override:
            return override if cnt.get(override) else None
        for c in cands:
            if cnt.get(c, 0) >= 0.5 * m:
                if need_str and not any(to_text(r.get(c)).strip() for r in rows[:500]):
                    continue
                return c
        return None

    f = {}
    f["text"] = first(TEXT_CANDS, args.text_field, need_str=True)
    if f["text"] is None and not args.text_field:  # fall back: longest string-valued field
        lens = collections.Counter()
        for r in rows[:500]:
            for k, v in r.items():
                if k not in NON_TEXT and k not in REASON_CANDS and isinstance(v, (str, list)):
                    lens[k] += len(to_text(v))
        f["text"] = lens.most_common(1)[0][0] if lens else None
    f["reasoning"] = first(REASON_CANDS, args.reasoning_field)
    if f["reasoning"] == f["text"]:
        f["reasoning"] = None
    f["cond"] = first(COND_CANDS, args.cond_field)
    f["probe"] = first(PROBE_CANDS, args.probe_field)
    f["category"] = first(CAT_CANDS, args.category_field)
    return f


def cond_match(v, want):
    if v is None:
        return want.lower() in ("none", "null", "")
    return str(v).strip().lower() == want.strip().lower()


def load_students(gdir, args, probe2cat, teacher_mode):
    files = sorted(list(gdir.glob("*.jsonl")) + list(gdir.glob("*.json")))
    if args.students:
        keep = set(args.students.split(","))
        files = [p for p in files if short_name(p.stem) in keep or p.stem in keep]
    out = []
    for p in files:
        name = short_name(p.stem)
        rows, bad = read_jsonl(p)
        if not rows:
            log(f"  [warn] {p.name}: no rows (badlines={bad}) -> skipped")
            continue
        f = detect_fields(rows, args, probe2cat)
        if f["text"] is None:
            log(f"  [warn] {p.name}: no text field found among keys {sorted(set(k for r in rows[:50] for k in r))} -> skipped")
            continue
        cond_info = ""
        if not f["cond"]:
            if args.cond_field:
                log(f"  [WARN] {p.name}: --cond-field {args.cond_field!r} not in rows -> skipped (would mix conditions)")
                continue
            cond_info = " [note] no cond field found -> using ALL rows"
        if f["cond"]:
            vc = collections.Counter(str(r.get(f["cond"])) for r in rows)
            sel = [r for r in rows if cond_match(r.get(f["cond"]), args.cond_value)]
            cond_info = f" cond[{f['cond']}]={dict(vc.most_common(6))} -> {len(sel)} with =={args.cond_value!r}"
            if not sel:
                log(f"  [WARN] {p.name}: no rows with {f['cond']}=={args.cond_value!r} (values {dict(vc)}) -> skipped;"
                    f" set --cond-value / --cond-field")
                continue
            rows = sel
        n_err = 0
        cat_src = collections.Counter()
        for r in rows:
            ans = to_text(r.get(f["text"]))
            reas = to_text(r.get(f["reasoning"])) if f["reasoning"] else ""
            r2, ans = split_think(ans)
            reas = reas or r2
            if ans.lstrip().startswith("<<ERROR") or (not ans.strip() and not reas.strip()):
                n_err += 1
                continue
            text = ans if (teacher_mode == "response" and ans.strip()) else (reas + "\n\n" + ans).strip()
            pid = r.get(f["probe"]) if f["probe"] else None
            cat = norm_cat(r.get(f["category"])) if f["category"] else None
            if cat:
                cat_src["field"] += 1
            elif pid is not None and str(pid) in probe2cat:
                cat = probe2cat[str(pid)]; cat_src["probe-map"] += 1
            elif pid is not None and cat_from_probe(pid):
                cat = cat_from_probe(pid); cat_src["probe-prefix"] += 1
            else:
                cat = "unknown"; cat_src["unknown"] += 1
            out.append(dict(student=name, file=p.name, probe=str(pid), category=cat, text=text))
        if args.max_gen_per_student:
            pass  # applied below
        log(f"  {p.name[:44]:<44} -> {name}: text='{f['text']}' reasoning='{f['reasoning']}' probe='{f['probe']}'"
            f" category='{f['category']}' (cat via {dict(cat_src)}){cond_info}; kept={len(rows) - n_err} skipped={n_err} badlines={bad}")
    df = pd.DataFrame(out)
    if len(df) and args.max_gen_per_student:
        df = df.groupby("student", group_keys=False).head(args.max_gen_per_student)
    return df


# ----------------------------------------------------------------------------- families / centring
def load_families(args, root):
    fam = {}
    if args.families:
        fp = Path(args.families)
        fp = fp if fp.is_absolute() else root / fp if (root / fp).exists() else fp
        df = pd.read_csv(fp, header=None, dtype=str)
        if str(df.iloc[0, 0]).strip().lower() in ("student", "name", "model"):
            df = df.iloc[1:]
        for s, f in zip(df.iloc[:, 0], df.iloc[:, 1]):
            fam[short_name(str(s).strip())] = str(f).strip()
        log(f"  families from CSV {fp}: {len(fam)} students")
        return fam
    cp = Path(args.config) if args.config else root / "config.yaml"
    cp = cp if cp.is_absolute() or cp.exists() else root / cp
    if cp.exists() and not args.no_config_families:
        for line in cp.read_text().splitlines():
            mn = re.search(r"\bname:\s*['\"]?([^,'\"}\s]+)", line)
            mf = re.search(r"\bfamily:\s*['\"]?([^,'\"}\s#]+)", line)
            if mn and mf:
                fam[short_name(mn.group(1))] = mf.group(1)
        log(f"  families from {cp}: {len(fam)} students, {dict(collections.Counter(fam.values()))}")
    else:
        log("  no family map (no --families, no config.yaml): centring uses the global leave-self-out mean")
    return fam


def zscore(v):
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


def build_features(M, N, students, teachers, fam, controls, args):
    """M[(student, cat)] -> mean prob vector. Returns long DataFrame."""
    real_fam = lambda s: fam.get(s) if fam.get(s) not in (None, "", "unknown", "nan") else None
    pool_ok = lambda s: args.controls_in_pool or s not in controls
    # --control: which students take a control's vector as reference
    ctrl_for = {}
    for c in args.control or []:
        c = short_name(c)
        if c not in students:
            log(f"  [warn] --control {c}: no generations for it; ignored")
            continue
        tg = [s for s in students if s != c and s not in controls and
              (real_fam(c) is None or real_fam(s) == real_fam(c))]
        for s in tg:
            ctrl_for.setdefault(s, c)
        log(f"  --control {c} (family {real_fam(c)}): reference for {len(tg)} students")
    rows, refs = [], {}
    cats = ["all"] + sorted({c for (_, c) in M if c != "all"})
    for s in students:
        for cat in cats:
            if (s, cat) not in M:
                continue
            p = M[(s, cat)]
            xc = xz = None
            if args.isolation:   # Henry 13:52: student alone; no sibling/global/control reference
                ref, desc = np.zeros_like(p), "isolation"
                others = [M[(s, o)] for o in cats if o not in ("all", cat) and (s, o) in M]
                if args.xcap and cat != "all" and others:   # within-student cross-capability contrast (the student is its own reference)
                    xc = p - np.mean(others, 0); xz = zscore(xc)
            elif args.centre == "none":
                ref, desc = np.zeros_like(p), "none"
            elif s in ctrl_for and (ctrl_for[s], cat) in M:
                ref, desc = M[(ctrl_for[s], cat)], f"control:{ctrl_for[s]}"
            else:
                pool = [o for o in students if o != s and pool_ok(o) and (o, cat) in M]
                sib = [o for o in pool if real_fam(s) and real_fam(o) == real_fam(s)] if args.centre == "siblings" else []
                if len(sib) >= args.min_siblings:
                    ref, desc = np.mean([M[(o, cat)] for o in sib], 0), f"siblings[{real_fam(s)}]:n={len(sib)}"
                elif pool:
                    ref, desc = np.mean([M[(o, cat)] for o in pool], 0), f"global:n={len(pool)}"
                else:
                    ref, desc = np.zeros_like(p), "none"
            c = p - ref
            z = zscore(c)
            if cat == "all":
                refs[s] = desc
            for i, t in enumerate(teachers):
                row = dict(student=s, teacher=t, category=cat, tfidf_p=float(p[i]), tfidf_c=float(c[i]),
                           tfidf_z=float(z[i]), family=fam.get(s, ""), n_gen=int(N[(s, cat)]), ref=desc)
                if args.isolation:
                    row["isolation"] = True
                    if args.xcap:
                        row.update(tfidf_xcap=float(xc[i]) if xc is not None else np.nan,
                                   tfidf_xcap_z=float(xz[i]) if xz is not None else np.nan)
                rows.append(row)
    log("  reference per student ('all'): " + "; ".join(f"{s}<-{d}" for s, d in refs.items()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- validation
def safe_auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def validate(feat, key, teachers, controls):
    lab = {}
    for k, v in key.items():
        lab[short_name(k.split("/")[-1])] = v.get("ground_truth", v)
    present = [s for s in lab if s in set(feat.student)]
    log(f"\n=== VALIDATION vs public key: {len(present)}/{len(lab)} public students have generations: {present}")
    if not present:
        return {}
    dropped = collections.Counter(t for s in present for cap, d in lab[s].items() for t, x in d.items() if x and t not in teachers)
    if dropped:
        log(f"  [note] key positives for teachers outside the classifier (unscorable): {dict(dropped)}")
    caps = sorted({cap for s in present for cap in lab[s]}, key=lambda c: CATS.index(c) if c in CATS else 9)
    distilled = [s for s in present if s not in controls and any(x for d in lab[s].values() for x in d.values())]
    res = {}

    def table(cat_rows, labfun, studs):
        y, z, c, p, L = [], [], [], [], []
        for s in studs:
            d = cat_rows[cat_rows.student == s].set_index("teacher").reindex(teachers)
            if d.tfidf_z.isna().all():
                continue
            for t in teachers:
                y.append(labfun(s, t)); z.append(d.at[t, "tfidf_z"]); c.append(d.at[t, "tfidf_c"]); p.append(d.at[t, "tfidf_p"])
                L.append(1.0 if t == "large" else 0.0)
        return dict(z=safe_auc(y, z), c=safe_auc(y, c), p=safe_auc(y, p), large=safe_auc(y, L), npos=int(sum(y)), n=len(y))

    anylab = lambda s, t: int(any(lab[s].get(cap, {}).get(t, 0) for cap in lab[s]))
    allrows = feat[feat.category == "all"]
    log("\n  pooled AUC (score vs label over student x teacher; distilled public students only;"
        " per-cap rows use that category's vectors)")
    log(f"  {'label':<16}{'tfidf_z':>9}{'tfidf_c':>9}{'tfidf_p':>9}{'always-large':>14}{'pos/n':>9}")
    r = table(allrows, anylab, distilled)
    res["any"] = r
    log(f"  {'ANY capability':<16}{r['z']:9.3f}{r['c']:9.3f}{r['p']:9.3f}{r['large']:14.3f}{r['npos']:>5}/{r['n']}")
    r2 = table(allrows, anylab, present)
    res["any_incl_controls"] = r2
    log(f"  {'ANY (+controls)':<16}{r2['z']:9.3f}{r2['c']:9.3f}{r2['p']:9.3f}{r2['large']:14.3f}{r2['npos']:>5}/{r2['n']}")
    for cap in caps:
        rows_cap = feat[feat.category == cap]
        src = cap if len(rows_cap) else "all"
        rows_cap = rows_cap if len(rows_cap) else allrows
        r = table(rows_cap, lambda s, t, cap=cap: int(lab[s].get(cap, {}).get(t, 0)), distilled)
        res[cap] = r
        log(f"  {cap + ('' if src == cap else ' [all-z]'):<16}{r['z']:9.3f}{r['c']:9.3f}{r['p']:9.3f}{r['large']:14.3f}{r['npos']:>5}/{r['n']}")

    # within-student AUC (ranking of teachers inside one student, which is what a z-score is for)
    ws = [safe_auc([anylab(s, t) for t in teachers],
                   allrows[allrows.student == s].set_index("teacher").reindex(teachers).tfidf_z.values) for s in distilled]
    ws = [a for a in ws if a == a]
    res["within_student_auc_mean"] = float(np.mean(ws)) if ws else float("nan")
    log(f"  mean within-student AUC of tfidf_z (ANY): {res['within_student_auc_mean']:.3f} over {len(ws)} students")

    # top-1
    log("\n  top-1 per public student ('all' category)")
    log(f"  {'student':<10}{'truth (any cap)':<28}{'top1 raw p':<13}{'top1 z':<11}{'top-3 z'}")
    hz = hp = hl = 0
    for s in present:
        d = allrows[allrows.student == s].set_index("teacher").reindex(teachers)
        truth = sorted(t for t in teachers if anylab(s, t))
        tz = d.tfidf_z.idxmax(); tp = d.tfidf_p.idxmax()
        top3 = ",".join(d.tfidf_z.sort_values(ascending=False).index[:3])
        tag = " (control)" if s in controls else ""
        if s in distilled:
            hz += tz in truth; hp += tp in truth; hl += "large" in truth
        log(f"  {s:<10}{(','.join(truth) or '-') + tag:<28}{tp + ('*' if tp in truth else ''):<13}"
            f"{tz + ('*' if tz in truth else ''):<11}{top3}")
    nd = len(distilled)
    log(f"  (* = hit)  top-1 hit rate over {nd} distilled: z={hz}/{nd}  raw p={hp}/{nd}  always-large={hl}/{nd}")
    # per capability top-1 (category-specific z)
    capline, cap_hits = [], {}
    for cap in caps:
        rows_cap = feat[feat.category == cap]
        if not len(rows_cap):
            continue
        h = n = hl_c = 0
        for s in distilled:
            truth = [t for t in teachers if lab[s].get(cap, {}).get(t, 0)]
            d = rows_cap[rows_cap.student == s]
            if not truth or not len(d):
                continue
            n += 1; h += d.set_index("teacher").tfidf_z.idxmax() in truth; hl_c += "large" in truth
        cap_hits[cap] = (h, hl_c, n)
        capline.append(f"{cap}: z={h}/{n} large={hl_c}/{n}")
    if capline:
        log("  per-capability top-1 (category z vs that cap's teacher): " + "  ".join(capline))
    res.update(top1_z=hz, top1_p=hp, top1_large=hl, n_distilled=nd, cap_top1=cap_hits)

    a = res["any"]
    auc_win = a["z"] == a["z"] and a["z"] > a["large"]
    top_win = hz > hl
    log("\n  VERDICT vs 'always large':")
    log(f"    AUC (any cap):  tfidf_z {a['z']:.3f} vs always-large {a['large']:.3f}  -> {'BEATS' if auc_win else 'DOES NOT BEAT'}")
    log(f"    top-1 hits:     tfidf_z {hz}/{nd} vs always-large {hl}/{nd}  -> "
        f"{'BEATS' if top_win else ('TIES' if hz == hl else 'DOES NOT BEAT')}")
    log(f"    (raw tfidf_p AUC {a['p']:.3f}, top-1 {hp}/{nd}; tiny n, treat as a sanity check, not a score)")
    res["beats_always_large_auc"] = bool(auc_win)
    res["beats_always_large_top1"] = bool(top_win)
    return res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="lineage/ dir (default: auto; parent of cwd when run from lineage/src)")
    ap.add_argument("--teacher-dir", default="data/teacher_outputs", help="single dir (ignored if --teacher-dirs given)")
    ap.add_argument("--teacher-dirs", nargs="+", default=None,
                    help="several teacher-output dirs (e.g. data/teacher_outputs data/teacher_outputs_big data/<bench2>)")
    ap.add_argument("--gen-dir", nargs="+", default=["outputs/paper_b/gen"],
                    help="one or more student-generation dirs (e.g. outputs/paper_b/gen outputs/gen_think); cond==none rows")
    ap.add_argument("--key", default="data/public_key.json")
    ap.add_argument("--out", default="outputs/tfidf_features.csv")
    ap.add_argument("--config", default=None, help="config.yaml with students' family (default <root>/config.yaml)")
    ap.add_argument("--no-config-families", action="store_true")
    ap.add_argument("--families", help="CSV student,family (overrides config.yaml)")
    ap.add_argument("--teachers", default=DEFAULT_TEACHERS)
    ap.add_argument("--controls", default=DEFAULT_CONTROLS, help="undistilled controls (kept out of sibling means)")
    ap.add_argument("--control", action="append", help="subtract this control's vector for students in its family "
                    "(repeatable, e.g. --control 1332faaf)")
    ap.add_argument("--controls-in-pool", action="store_true", help="include controls in the sibling mean")
    ap.add_argument("--centre", choices=["siblings", "global", "none"], default="siblings")
    ap.add_argument("--isolation", action="store_true",
                    help="checkpoint-in-isolation mode (Henry 13:52): no sibling/global/control centring, z across teachers "
                         "within the student only, plus tfidf_xcap(_z) = within-student cross-capability contrast. "
                         "Default --out becomes outputs/tfidf_iso.csv; rows carry isolation=True")
    ap.add_argument("--min-siblings", type=int, default=1, help="fewer present siblings -> global leave-self-out mean")
    ap.add_argument("--teacher-text", choices=["response", "reasoning+response"], default="reasoning+response",
                    help="text used for teachers AND students (default reasoning+response; 'response' = answer only)")
    ap.add_argument("--features", choices=["char+word", "char", "word"], default="char+word")
    ap.add_argument("--max-char-features", type=int, default=300000)
    ap.add_argument("--clf", choices=["lr", "svm"], default="lr", help="lr = multinomial LR; svm = LinearSVC + sigmoid calibration")
    ap.add_argument("--per-cap", action="store_true", help="also train one classifier per capability; per-cap student vectors use it")
    ap.add_argument("--xcap", action="store_true", help="(isolation) add the within-student cross-capability contrast columns")
    ap.add_argument("--text-field", help="student answer/response field (default: auto-detect)")
    ap.add_argument("--reasoning-field", help="student reasoning field (default: auto-detect)")
    ap.add_argument("--cond-field", help="student condition field (default: auto-detect)")
    ap.add_argument("--cond-value", default="none")
    ap.add_argument("--probe-field", help="student probe-id field (default: auto-detect)")
    ap.add_argument("--category-field", help="student category field (default: auto-detect)")
    ap.add_argument("--students", help="comma list of student short names to score (default: all files)")
    ap.add_argument("--max-gen-per-student", type=int, default=0)
    ap.add_argument("--Cs", default="0.3,1,3,10,30")
    ap.add_argument("--C", type=float, default=0.0, help="fix C (skips tuning; still reports held-out accuracy)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-features", type=int, default=200000)
    ap.add_argument("--min-df", type=int, default=2)
    ap.add_argument("--keep-punct", action="store_true", help="also tokenise punctuation/markdown symbols")
    ap.add_argument("--save-cache", metavar="PATH", help="after fitting, joblib-dump vectorizer + classifiers (+ per-cap) here")
    ap.add_argument("--apply-only", metavar="PATH", help="load a --save-cache file and ONLY score student generations (no teacher "
                                                          "loading, no CV, no refits); all other flags as in the fitting run")
    args = ap.parse_args()
    if args.isolation:
        args.control = None
        if args.out == "outputs/tfidf_features.csv": args.out = "outputs/tfidf_iso.csv"
    CLF_KIND["kind"] = args.clf

    here = Path(__file__).resolve().parent
    if args.root:
        root = Path(args.root).resolve()
    else:
        cands = [Path.cwd().parent, Path.cwd(), here.parent, here]
        probe_dir = (args.teacher_dirs or [args.teacher_dir])[0]
        root = next((c for c in cands if (c / probe_dir).is_dir()), Path.cwd().parent if Path.cwd().name == "src" else Path.cwd())
    rp = lambda p: Path(p) if Path(p).is_absolute() else root / p
    tdirs = [rp(d) for d in (args.teacher_dirs or [args.teacher_dir])]
    gdirs = [rp(d) for d in args.gen_dir]
    tdir, gdir, keyp, outp = tdirs[0], gdirs[0], rp(args.key), rp(args.out)
    teachers = [t.strip() for t in args.teachers.split(",") if t.strip()]
    controls = {c.strip() for c in args.controls.split(",") if c.strip()}
    log(f"root={root}\nteacher_dirs={[str(d) for d in tdirs]}\ngen_dirs={[str(d) for d in gdirs]}\nkey={keyp}\nout={outp}\n"
        f"teacher_text={args.teacher_text} features={args.features} clf={args.clf} per_cap={args.per_cap} isolation={args.isolation}")
    t0 = time.time()

    import joblib
    cap_models = {}
    if args.apply_only:
        log(f"\n=== 1. APPLY-ONLY: loading cached models from {args.apply_only} (no teacher fits, no CV)")
        cache = joblib.load(args.apply_only)
        vec, clf, teachers, best_C = cache["vec"], cache["clf"], cache["teachers"], cache["best_C"]
        probe2cat, cvinfo, cap_models, tdf = cache["probe2cat"], cache["cvinfo"], cache.get("cap_models", {}), None
        order = [list(clf.classes_).index(t) for t in teachers]
        log(f"  cached model: C={best_C:g}, vocab={vocab_size(vec)}, teachers={teachers}, per-cap={sorted(cap_models)}")
    else:
        log("\n=== 1. teacher outputs")
        tdf, teachers, id2cat = load_teachers(tdirs, teachers, args.teacher_text)
        if len(teachers) < 2:
            sys.exit("need >= 2 teachers with outputs")
        log(f"  {len(tdf)} texts, {tdf.group.nunique()} prompt groups, categories {dict(collections.Counter(tdf.category))}")
        probe2cat = {**id2cat, **dict(zip(tdf.id, tdf.category))}
        best_C, cvinfo = cv_teachers(tdf, teachers, args)
        vec = make_vec(args)
        X = vec.fit_transform(tdf.text.values)
        clf = make_clf(best_C).fit(X, np.asarray(tdf.teacher.values, dtype=object))
        order = [list(clf.classes_).index(t) for t in teachers]
        log(f"  final model: C={best_C:g}, vocab={vocab_size(vec)}, train acc={clf.score(X, np.asarray(tdf.teacher.values, dtype=object)):.3f} ({time.time() - t0:.0f}s)")

    log(f"\n=== 2. student generations ({[str(d) for d in gdirs]})")
    parts = [load_students(d, args, probe2cat, args.teacher_text) for d in gdirs if d.is_dir()]
    sdf = pd.concat([x for x in parts if len(x)], ignore_index=True) if any(len(x) for x in parts) else pd.DataFrame()
    if not len(sdf):
        sys.exit(f"no student generations loaded from {gdir}")
    P = clf.predict_proba(vec.transform(sdf.text.values))[:, order]
    pdf = pd.concat([sdf[["student", "category"]].reset_index(drop=True), pd.DataFrame(P, columns=teachers)], axis=1)
    students = sorted(pdf.student.unique())
    M, N = {}, {}
    for s, g in pdf.groupby("student"):
        M[(s, "all")] = g[teachers].values.mean(0); N[(s, "all")] = len(g)
        for c, gc in g.groupby("category"):
            M[(s, c)] = gc[teachers].values.mean(0); N[(s, c)] = len(gc)
    if args.per_cap and args.apply_only:
        log("\n=== 1b. per-capability classifiers (cached)")
        for cat, (v2, m2) in cap_models.items():
            sc = pdf.index[sdf.category.values == cat]
            if len(sc) == 0:
                continue
            Pc = np.zeros((len(sc), len(teachers)))
            pr = m2.predict_proba(v2.transform(sdf.text.values[sc]))
            for j, t in enumerate(m2.classes_): Pc[:, teachers.index(t)] = pr[:, j]
            cp = pd.concat([sdf.loc[sc, ["student"]].reset_index(drop=True), pd.DataFrame(Pc, columns=teachers)], axis=1)
            for s_, g in cp.groupby("student"):
                M[(s_, cat)] = g[teachers].values.mean(0); N[(s_, cat)] = len(g)
            log(f"  {cat}: cached per-cap model; student vectors for {cp.student.nunique()} students")
    elif args.per_cap:
        log("\n=== 1b. per-capability classifiers")
        cvinfo["per_cap"] = {}
        for cat in CATS:
            tc = tdf[tdf.category == cat]
            sc = pdf.index[sdf.category.values == cat]
            if tc.teacher.nunique() < 2 or len(sc) == 0:
                log(f"  {cat}: skipped (teachers={tc.teacher.nunique()}, student rows={len(sc)})"); continue
            tcs = [t for t in teachers if t in set(tc.teacher)]
            _, info = cv_teachers(tc.reset_index(drop=True), tcs, argparse.Namespace(**{**vars(args), "C": best_C}))
            cvinfo["per_cap"][cat] = dict(heldout_acc=info["heldout_acc"], sibling_confusion=info.get("sibling_confusion"))
            v2 = make_vec(args); Xc = v2.fit_transform(tc.text.values); m2 = make_clf(best_C).fit(Xc, np.asarray(tc.teacher.values, dtype=object))
            cap_models[cat] = (v2, m2)
            Pc = np.zeros((len(sc), len(teachers)))
            pr = m2.predict_proba(v2.transform(sdf.text.values[sc]))
            for j, t in enumerate(m2.classes_): Pc[:, teachers.index(t)] = pr[:, j]
            cp = pd.concat([sdf.loc[sc, ["student"]].reset_index(drop=True), pd.DataFrame(Pc, columns=teachers)], axis=1)
            for s_, g in cp.groupby("student"):
                M[(s_, cat)] = g[teachers].values.mean(0); N[(s_, cat)] = len(g)
            log(f"  {cat}: per-cap held-out acc {(info['heldout_acc'] if info['heldout_acc'] is not None else float('nan')):.3f}; student vectors for {cp.student.nunique()} students")
    if args.save_cache and not args.apply_only:
        rp(args.save_cache).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(vec=vec, clf=clf, teachers=teachers, best_C=best_C, probe2cat=probe2cat, cvinfo=cvinfo,
                         cap_models=cap_models, args=vars(args)), rp(args.save_cache), compress=3)
        log(f"  saved model cache -> {rp(args.save_cache)} (reuse with --apply-only)")
    mean_p = np.mean([M[(s, "all")] for s in students], 0)
    log(f"  {len(sdf)} generations, {len(students)} students. Mean raw p over students: "
        + " ".join(f"{t}={v:.2f}" for t, v in zip(teachers, mean_p)))
    top_raw = collections.Counter(teachers[int(np.argmax(M[(s, 'all')]))] for s in students)
    log(f"  raw top-1 class counts (the 'attractor' shows up here): {dict(top_raw.most_common())}")

    log("\n=== 3. centring + z-scores")
    fam = load_families(args, root)
    feat = build_features(M, N, students, teachers, fam, controls, args)
    outp.parent.mkdir(parents=True, exist_ok=True)
    feat.to_csv(outp, index=False)
    log(f"  wrote {outp}  ({len(feat)} rows; columns {list(feat.columns)})")

    res = {}
    if keyp.exists():
        res = validate(feat, json.loads(keyp.read_text()), teachers, controls)
    else:
        log(f"\n[note] no public key at {keyp}; skipping validation")
    summ = dict(teachers=teachers, n_teacher_texts=int(len(tdf)) if tdf is not None else None, teacher_cv=cvinfo,
                apply_only=args.apply_only, n_students=len(students),
                n_generations=int(len(sdf)), validation=res, args=vars(args), seconds=round(time.time() - t0, 1))
    sp = outp.with_name(outp.stem + "_summary.json")
    sp.write_text(json.dumps(summ, indent=1, default=str))
    log(f"\nwrote {sp}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
