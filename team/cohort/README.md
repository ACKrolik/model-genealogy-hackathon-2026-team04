# Cohort Delta Genealogy (`cohort_delta.py`)

CPU only. For each student: delta = student - base on transformer-layer projection weights, CountSketched per
(tensor type, depth bin) group. Within a family it computes pairwise cosine and a dendrogram, then propagates
answer-key labels from public students to private students with a kNN softmax. It covers the weights-only students
(fe289b95, 9a2b75d6, fb32c437) because it reads only safetensors. Their family is inferred from tensor names and
shapes, and ties are broken by weight distance to each base.

## Node command

Copy `cohort_delta.py` into the starter checkout (e.g. `lineage/src/`) and run it from there. It makes no downloads
and only reads the two caches:

```sh
cd ~/model-genealogy/lineage/src
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,scipy,matplotlib,safetensors"
# 1) optional, Apertus: pick the reference base (sampled tensors, cheap)
$W python cohort_delta.py --config ../config.yaml --families apertus1p5_text \
   --hub-caches /var/cache/genealogy-hackathon/hub ~/hf-cache \
   --candidate-bases swiss-ai/Apertus-v1.5-8B-base swiss-ai/Apertus-v1.5-8B --out ../outputs/cohort
# 2) full run (incremental: re-running skips students whose sketch .npz exists)
$W python cohort_delta.py --config ../config.yaml \
   --hub-caches /var/cache/genealogy-hackathon/hub ~/hf-cache \
   --workers 16 --threads 6 --out ../outputs/cohort
#   add e.g. --base-override apertus1p5_text=swiss-ai/Apertus-v1.5-8B once step 1 picks one
#   subsets: --families gemma4_text,gpt_oss   --students 9a2b75d6,fb32c437   (unknown-family students always included)
#   re-analyse only (e.g. after changing --temp): --analyze-only
```

`safetensors` and `torch` should already be in the starter's locked env. `safetensors` is in `--with` just in case.
If `torch` is missing, add it to `--with`. The teacher list comes from `genealogy.models.CHALLENGE_TEACHER_NAMES`
when that import works, and otherwise from the config minus `llama405`. `llama405` never appears in the outputs.
Pinned revisions come from `genealogy.models.STUDENT_MODELS[id].revision`. When the pinned snapshot is not in the
cache, the script uses whichever snapshot is there (and warns if there are several).

## Outputs (`--out`)
- `cohort_predictions.json`: `{repo_id: {cap: {teacher: p}}}` for private students with at least one labelled public student in their family.
- `cohort_predictions_public_loo.json`: the same for public students, leave-one-out (only meaningful with 3 or more publics in a family).
- `cohort_features.parquet` / `.csv`: `student, repo_id, split, family, teacher, category, cohort_p, nn_sim, nn_id, n_public_ref`. Merge these with the likelihood-lift features on `(repo_id, teacher, category)`.
- `selfcheck.csv` and a loud `!!! SELF-CHECK FAILED` log line: the median ‖Δ‖/‖base‖ per family and per (family, tensor type) should be well below 1 (typically about 0.01–0.15). Anything above 0.5 means a wrong base or a layout mismatch, and that family's delta cosines can't be trusted.
- `family_inference.csv`: config family vs inferred family, header-match scores and the reference used. **Check this for the 3 weights-only students.**
- `sim_<family>.csv`, `sim_long.csv` (per group, raw and family-centered cosine), `dendrogram_<family>.png`, `tensor_stats.csv` (per-tensor ‖Δ‖, ‖base‖, rel, frac_changed), `candidate_bases.csv`.

## Method notes
- Similarity is family-mean-centered when a family has 3 or more students or no base (`--sim auto`). Sketches are linear, so centering removes the shared base and chat-format component exactly. For families with a `TODO` base, raw weights are sketched and centering makes them equivalent to deltas.
- Overall similarity is the cosine of the concatenated, per-group unit-normalized sketches, so every (type, depth) group gets equal weight.
- Propagation: `p = Σ_j softmax(sim_j / T) · label_j` over the labelled publics in the family (`--temp 0.05`). With only 2 publics per Gemma or gpt-oss family, this is effectively "which public is this student closer to". Use `nn_sim` and the cosine gap as confidence.

## Sketch spec (shared with GDA / LYRA). Import `sketch_tensor` from this file
```python
from cohort_delta import sketch_tensor, normalize_name, group_of
v = sketch_tensor(name, tensor, dim=1 << 15, seed=1234)   # float64 [dim], deterministic per normalized name
```
- **Name filter** (`eligible_key`): the key must match the regex `(?:^|\.)layers\.(\d+)\.(.+)$`. It must NOT contain (case-insensitive) `vision, visual, audio, multi_modal, mm_projector, embed, lm_head, norm, router, rotary, pos_emb`, and must not end in `.bias`, `_bias` or `_scales`. The tensor must be 2D or 3D. MXFP4 `X_blocks`/`X_scales` pairs are dequantized from packed `[E, out, G, 16]` to `[E, out, in]`. They are then **always transposed** to the dense HF/student layout `[E, in, out]`. This is decided by format, not by shape, so square experts such as gpt-oss `down_proj` 2880×2880 are transposed too. Base and student must then match shapes exactly. A shape mismatch is sketched as `|raw` and is never transposed by guessing.
- **Normalized name**: `layers.{N}.{rest}`. Everything before `layers.N.` is dropped, so `model.language_model.layers.3.self_attn.q_proj.weight` becomes `layers.3.self_attn.q_proj.weight`.
- **Hash**: CountSketch over the row-major flat index `i` of the tensor in the **student checkpoint layout/shape**. `p = 2^31-1`. `(a,b,a2,b2) = np.random.default_rng((crc32(norm) ^ (seed*2654435761)) & 0xFFFFFFFF).integers(1, p, 4)`. `bucket = ((a*i+b) % p) % dim`. `sign = 2*(((a2*i+b2) % p) & 1) - 1`. Accumulation is in float64 and the cache stores float32.
- **Groups**: `group_of(norm, n_layers, depth_bins=4)` gives `"{type}|d{layer*4//n_layers}"`. `type` is `rest` minus `.weight`, with per-expert `.k.` replaced by `.E.`. A `|raw` suffix means no base was subtracted. A student's group sketch is the sum of `sketch_tensor` over its tensors in that group. This was verified bit-exact against the cached sketches.
- Defaults: `dim = 2^15` per group, `seed = 1234`, `depth_bins = 4`. The cache file name encodes these (`..._d32768_s1234_b4_v2.npz`; v2 = MXFP4 layout fix, so stale v1 gpt-oss sketches are never reused), so changing any of them forces a re-sketch.

## Runtime / disk
- Streaming goes one tensor at a time. RAM per worker is about 3× the largest tensor in fp32: Gemma 31B MLP ≈ 115M elements ≈ 1.4 GB. gpt-oss expert tensors are ≈ 530M elements ≈ 6 GB, so keep `--workers` × 6 GB well under RAM.
- Disk: no new weights are written. The input is what is already cached (Gemma 31B bf16 ≈ 62 GB per student, 12B ≈ 24 GB, gpt-oss ≈ 13–40 GB). Sketch caches are about 1–3 MB per student.
- CPU: the hash runs at about 3.5M elements/s per thread (measured on a laptop). Total is about 570B elements across all students, plus base re-reads, which the page cache absorbs with 1.8 TB RAM. At about 96 threads that is roughly 30–45 min wall-clock, and probably IO-bound on the first pass. A single 31B student on 6 threads takes about 25 min. Run the 31B and gpt-oss families first if time is short (`--families`).
