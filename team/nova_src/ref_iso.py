"""ISOLATION feature L2b_+refnorm: text-difficulty normalisation with ONE fixed public reference LM (pre-registered:
a widely used open general-purpose LM from a lab with no model in the student or teacher rosters, i.e. Qwen; the same
for every student, chosen without looking at any student). Award-eligible per Henry 14:24/14:25.

Input (node operator's bytes audit, 14:33): augmented scores with the ACTUALLY scored (possibly truncated) text:
  outputs/logprobs_always_bytes.parquet (merged) or outputs/logprobs_always_bytes/<model>.parquet
  columns: model, teacher, id, category, n_bytes, total_lp (nats), scored_text_sha256, ...
The reference model's rows are in the same files (model == --ref) or in --ref-file.
Per item: bpb = -total_lp / ln 2 / n_bytes. Student and reference are joined on (teacher, id, scored_text_sha256), so
only IDENTICAL scored texts are compared (truncated texts that differ by tokenizer drop out).
  gap = bpb_ref - bpb_student   (> 0: the student finds T's text easier than a generic LM does)
Mean gap per (student, teacher, capability) and pooled ('all'), z'd across teachers within the student.
    python ref_iso.py --ref Qwen/Qwen2.5-7B-Instruct [--bytes ../outputs/logprobs_always_bytes.parquet] [--ref-file F]"""
import argparse, math, pathlib, numpy as np, pandas as pd
from common import cfg, all_students, ROOT

NEED = ["model", "teacher", "id", "category", "n_bytes", "total_lp", "scored_text_sha256"]


def load(p):
    p = pathlib.Path(p)
    if p.is_dir():
        fs = sorted(p.glob("*.parquet"))
        if not fs:
            raise SystemExit(f"no parquet files in {p}")
        return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    if not p.exists() and p.with_suffix("").is_dir():
        return load(p.with_suffix(""))
    return pd.read_parquet(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="fixed reference (Qwen) OR 'map' to use --ref-map per student")
    ap.add_argument("--ref-map", help="L2c_+familyref: 'student_name=REPO,...' built from each student's OWN config by the "
                                      "pre-registered rule (addendum 5b); students missing from the map use --fallback-ref")
    ap.add_argument("--fallback-ref", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--bytes", default=str(ROOT / "outputs/logprobs_always_bytes.parquet"))
    ap.add_argument("--ref-file", help="reference rows if they are not inside --bytes (same columns)")
    ap.add_argument("--out", default=str(ROOT / "outputs/ref_iso.csv"))
    ap.add_argument("--max-tokens", type=int, default=1300, help="scoring cap; items with n_tok >= cap-1 count as truncated (fallback mode)")
    ap.add_argument("--min-sha-match", type=float, default=0.5,
                    help="if fewer than this share of student items match the reference by scored_text_sha256, use the fallback join")
    a = ap.parse_args()
    c = cfg(); names = {str(s["name"]) for s in all_students(c)}
    X = load(a.bytes); X["model"] = X.model.astype(str)
    miss = [k for k in NEED if k not in X.columns]
    if miss:
        raise SystemExit(f"{a.bytes} lacks columns {miss} (needs the node's bytes-augmented scores)")
    if a.ref == "map":
        # per-student reference: compute one ref_iso table per reference repo and stitch the student rows together
        mp = dict(kv.split("=", 1) for kv in (a.ref_map or "").split(",") if "=" in kv)
        refs = {}
        for st in sorted(names):
            refs.setdefault(mp.get(st, a.fallback_ref), []).append(st)
        import subprocess, sys as _sys, tempfile, os
        parts = []
        for ref, sts in refs.items():
            if X[X.model == ref].empty:
                print(f"  reference {ref} not scored -> its {len(sts)} students use {a.fallback_ref}")
                ref = a.fallback_ref
            tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name
            subprocess.run([_sys.executable, __file__, "--ref", ref, "--bytes", a.bytes, "--out", tmp,
                            "--max-tokens", str(a.max_tokens)], check=True)
            T_ = pd.read_csv(tmp, dtype={"student": str}); parts.append(T_[T_.student.isin(sts)].assign(reference=ref)); os.unlink(tmp)
        T = pd.concat(parts, ignore_index=True).rename(columns={"refgap": "famref_gap", "refgap_z": "famref_gap_z"})
        out = a.out if a.out != str(ROOT / "outputs/ref_iso.csv") else str(ROOT / "outputs/familyref_iso.csv")
        T.to_csv(out, index=False)
        print(f"wrote {out}: per-student FAMILY references (addendum 5b): " + ", ".join(f"{r}: {len(v)}" for r, v in refs.items()))
        return
    R = load(a.ref_file) if a.ref_file else X[X.model == a.ref]
    R = R.copy(); R["model"] = R.model.astype(str)
    if R.empty:
        raise SystemExit(f"no reference rows for {a.ref} (score it with --extra-model and the bytes audit)")
    def bpb(df):
        df = df[(df.n_bytes > 0) & df.total_lp.notna()].copy()
        df["id"] = df["id"].astype(str); df["bpb"] = -df.total_lp / math.log(2) / df.n_bytes
        return df
    R = bpb(R)[["teacher", "id", "scored_text_sha256", "bpb"]].rename(columns={"bpb": "bpb_ref"})
    S0 = bpb(X[X.model.isin(names)])
    n0 = len(S0)
    S = S0.merge(R, on=["teacher", "id", "scored_text_sha256"], how="inner")
    mode = "sha256 (identical scored text)"
    if len(S) < a.min_sha_match * n0:
        # FALLBACK (ATLAS 14:35): hashes include format tokens or truncation differs by tokenizer -> join on (teacher, id),
        # keep items UNTRUNCATED in both models, and use the bytes of the raw reasoning+answer text from the teacher files
        import glob, json
        raw = {}
        for tf in glob.glob(str(ROOT / "data/teacher_outputs/*.jsonl")):
            t = pathlib.Path(tf).stem
            for line in open(tf):
                if line.strip():
                    r = json.loads(line)
                    raw[(t, str(r["id"]))] = len(((r.get("reasoning") or "") + (r.get("response") or "")).encode("utf-8"))
        Rf = (load(a.ref_file) if a.ref_file else X[X.model == a.ref]).copy(); Rf["id"] = Rf["id"].astype(str)
        Sf = X[X.model.isin(names)].copy(); Sf["id"] = Sf["id"].astype(str)
        def untrunc(df):
            if "truncated" in df.columns:
                return df[~df.truncated.astype(bool)]
            if "n_tok" in df.columns:
                return df[df.n_tok < a.max_tokens - 1]
            raise SystemExit("fallback needs a 'truncated' or 'n_tok' column")
        def bpb_raw(df):
            df = df.copy(); df["rb"] = [raw.get((t, i), np.nan) for t, i in zip(df.teacher, df["id"])]
            df["bpb"] = -df.total_lp / math.log(2) / df.rb
            return df[df.bpb.notna()]
        Rf = bpb_raw(untrunc(Rf))[["teacher", "id", "bpb"]].rename(columns={"bpb": "bpb_ref"})
        S = bpb_raw(untrunc(Sf)).merge(Rf, on=["teacher", "id"], how="inner")
        mode = f"FALLBACK (teacher, id) join, untruncated in both (n_tok < {a.max_tokens - 1}), raw R+A bytes"
    print(f"join mode: {mode}")
    S["gap"] = S.bpb_ref - S.bpb
    rows = []
    for (m, t), G in S.groupby(["model", "teacher"]):
        for cat, H in list(G.groupby("category")) + [("all", G)]:
            rows.append(dict(student=m, teacher=t, category=cat, refgap=H.gap.mean(), n_items=len(H)))
    T = pd.DataFrame(rows)
    T["refgap_z"] = T.groupby(["student", "category"]).refgap.transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    T.to_csv(a.out, index=False)
    kept = T[T.category == "all"].groupby("teacher").n_items.median()
    print(f"wrote {a.out}: {T.student.nunique()} students; {len(S)}/{n0} student items matched the reference "
          f"[{mode}]; median matched items per (student, teacher): {kept.to_dict()}")


if __name__ == "__main__":
    main()
