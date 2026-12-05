# layernorms: weight-space fingerprint of each checkpoint alone (ORION)

Per-tensor squared Frobenius norm `||W||_F^2` (and `rms = sqrt(fro2/numel)`) for every tensor of a checkpoint.
It is streamed from its `*.safetensors` on CPU, one tensor at a time, accumulated in float64. No model class, no GPU,
and no other checkpoint, so the fingerprint is isolation-eligible. Lead: *Who Built This Model?* (arXiv 2608.07786),
which uses per-layer norm profiles as a lineage fingerprint.

## Node commands
```sh
W="uv run --locked --with pyyaml,pandas,pyarrow,safetensors,huggingface_hub"
cd ~/model-genealogy/lineage/src            # so it can use NOVA's common.py / config.yaml for names -> repos
cp ~/path/to/layernorms.py .
# the 3 shared-shard pairs first (~1-3 min per student, disk-bound):
$W python layernorms.py --students d3b3835d 379dbc2a 7713b7e2 bf24beec 9c7723b2 7d6c3686
$W python layernorms.py --compare d3b3835d:379dbc2a 7713b7e2:bf24beec 9c7723b2:7d6c3686
# everyone (split the list across a few shells; one parquet per student, re-runs skip finished students):
$W python layernorms.py --all --local-dir fe289b95=$HOME/wo-models/fe289b95 \
   --local-dir 9a2b75d6=$HOME/wo-models/9a2b75d6 --local-dir fb32c437=$HOME/wo-models/fb32c437
$W python layernorms.py --table     # -> ../outputs/layernorms_profile.csv, ../outputs/layernorms_features.csv
```
- Snapshots are looked up offline in the default HF cache, `/var/cache/genealogy-hackathon/hub`, `~/hf-cache` and
  `~/hf-cache/hub`. The pinned revision is tried first, then whatever snapshot is cached. Local dirs work too.
- `../outputs/layernorms/<student>.parquet` is long format: `student, tensor, layer, module, dtype, numel, shape, fro2, rms`.
  `module` is the tensor name after `layers.N.`, e.g. `self_attn.o_proj.weight` or `mlp.experts.down_proj`.
- Non-float tensors are kept with `fro2 = NaN`, e.g. MXFP4 `*_blocks` / `*_scales` in an un-dequantised gpt-oss
  checkpoint. If a gpt-oss student shows many NaNs, its expert weights are quantised and the expert norms are missing.

## Outputs
- `layernorms_profile.csv`: students × `module@layer`, value = rms. This is the full fingerprint.
- `layernorms_features.csv`: per-student summary features, each from that student alone:
  - `log_rms_all`;
  - per module type, `logrms_mean` and `logrms_slope` (linear trend of log-rms over depth).
- `--compare A:B ...` prints, per pair:
  - the Pearson r of log-norms over shared tensors;
  - the max |log ratio|;
  - how many tensors have bit-identical norms. This is the shared-shard check: identical shards should show up as identical norms.

  **The compare mode compares students, so it's a leaderboard-track diagnostic, not an isolation feature.**

## Laptop test (done, CPU)
Tested on the tiny Llama checkpoints from `../selfref/test_selfref.py`: a random base `ctrl`, a byte copy of it, and
two students distilled from it.

| pair | r(log rms) | max abs(dlog) | identical |
|---|---|---|---|
| ctrl : ctrl_copy | 1.000000 | 0 | 39/39 |
| stuA : ctrl | 0.951 | 2.06 | 0/39 |
| stuA : stuB | 0.996 | 0.30 | 0/39 |

`--table` produced the profile and 21 summary features. **Not tested:** real HF cache layout on the node, or gpt-oss MXFP4 tensors.
