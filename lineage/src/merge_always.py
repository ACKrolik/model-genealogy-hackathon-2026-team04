"""Merge the --reasoning always per-worker files into outputs/logprobs_always.parquet (usage: python merge_always.py NAME...)."""
import sys, pathlib, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
names = sys.argv[1:] or ["pub_g0", "pub_g1", "pub_g3", "pub_g3base", "priv_g0", "priv_g1", "priv_g3"]
df = pd.concat([pd.read_parquet(ROOT / f"outputs/lift_v2/{n}.parquet") for n in names], ignore_index=True)
df["model"] = df.model.astype(str)
df = df.drop_duplicates(["model", "teacher", "id"], keep="last")
bad = df[~df.mean_lp.between(-50, 0)]
print(f"{len(df)} rows, {df.model.nunique()} models, odd mean_lp rows: {len(bad)}")
n = df.groupby("model").size(); print("rows per model: min", n.min(), "max", n.max()); print(n[n != n.max()].to_string())
df.to_parquet(ROOT / "outputs/logprobs_always.parquet"); print("wrote outputs/logprobs_always.parquet")
