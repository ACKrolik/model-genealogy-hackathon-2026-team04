"""Merge the per-worker parquet files of a sprint run (outputs/sprint/lp/*.parquet) into one logprobs parquet.
Usage: python merge_lp.py [SRC_DIR] [OUT]   (defaults: ../outputs/sprint/lp ../outputs/logprobs.parquet)"""
import glob, sys, pathlib, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
src = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "outputs/sprint/lp")
out = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "outputs/logprobs.parquet")
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(src + "/*.parquet"))], ignore_index=True)
df = df.drop_duplicates(["model", "teacher", "id"], keep="last")
bad = df[~df.mean_lp.between(-50, 0)]
print(f"{len(df)} rows, {df.model.nunique()} models, non-finite/odd mean_lp rows: {len(bad)}")
print(df.groupby("model").size().describe()[["count", "min", "max"]].to_string())
df.to_parquet(out); print("wrote", out)
