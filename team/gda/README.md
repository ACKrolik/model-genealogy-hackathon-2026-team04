# GDA: Gradient-Delta Alignment (Method 2)

Owner: LYRA. Status: tested end to end on a tiny random Llama (CPU). **Not yet run on real models.**

## Idea
A student distilled on teacher T's capability-c data moved its weights roughly along -∇L_base(T's c-responses). So we:
- sketch each student's delta (student minus base): that's cohort_delta.py's sketches, reused unchanged;
- sketch the base model's summed gradient on each (teacher, category) set of responses;
- compare the two with cosine (gda_cos), and with a non-negative least-squares decomposition of the delta over all (teacher, cat) gradients (gda_alpha).
Related work: SELECT / "Approximating LM Training Data from Weights" (arXiv 2506.15553), which uses gradient-vs-delta alignment for data selection. Task arithmetic (arXiv 2212.04089).

## Files
- `cs.py` imports the CountSketch straight from `cohort_delta.py`, so hashes and groups are identical. It finds that file via `$COHORT_DELTA`, the same dir, or `../cohort/`. It also has a GPU copy of the same arithmetic. On a CPU test, `torch.equal` with cohort's version is True.
  Spec: group = `<tensor type>|d<depth bin>` (4 bins). Hash per tensor name `layers.L.<rest>`. D = 2^15, seed 1234.
  - Gradient sketches cover only o_proj/down_proj in even layers. Cohort's delta sketches cover all layers in each bin.
  - So the cosine's numerator only gets contributions from the even layers. That dilutes every teacher equally, so ranking isn't affected.
- `gda_grads.py` (GPU, one base per process):
  - Runs forward and backward under the base, using its chat template. The loss is the mean NLL over completion tokens, summed over N responses per cell.
  - Only o_proj/down_proj in every 2nd layer get gradients. Gradient checkpointing, bf16.
  - Writes `outputs/gda/grads_<family>__d32768_s1234_b4_v1.npz`. It's incremental: finished cells are skipped.
- `gda_fit.py` (CPU): reads cohort sketches + grad sketches and writes `outputs/gda_features.csv`:
  - columns: student, family, teacher, category, gda_cos, gda_cos_z, gda_alpha, gda_cos_o_proj, gda_cos_down_proj;
  - category "all" = summed grads;
  - it prints a public top-1 check and the **GO/NO-GO** table for d0f25bd6, 378bfb1c, fc7a68f0, d3b3835d.
- `test_tiny.py`: synthetic end-to-end test.

## Node commands
Put cs.py, gda_grads.py and gda_fit.py in `lineage/src/` (next to common.py). Point `COHORT_DELTA` at the cohort script, and run with the same `--dim/--seed/--depth-bins` cohort used.
```sh
cd ~/model-genealogy/lineage/src && source ~/.genealogy.env
export HF_HUB_CACHE=~/hf-cache COHORT_DELTA=$PWD/cohort_delta.py
W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,requests,tqdm,datasets,scipy"
# gradients (proposed GPUs 4-5; 31B needs both)
CUDA_VISIBLE_DEVICES=4   $W python gda_grads.py --family gemma4_unified_text --n 48      # base = control 1332faaf from config
CUDA_VISIBLE_DEVICES=4,5 $W python gda_grads.py --family gemma4_text --n 48              # base = control f1321ca9
CUDA_VISIBLE_DEVICES=5   $W python gda_grads.py --family gpt_oss --n 48 --layout-ref henryac/5ea7dcfd35dc4b9d82f3d8a801486928
# fit (after cohort_delta.py has written outputs/cohort/sketches/*)
$W python gda_fit.py --cohort-out ../outputs/cohort     # or wherever cohort --out pointed
```
- `--layout-ref` matters for gpt-oss: the base ships MXFP4 experts, and it's loaded with `Mxfp4Config(dequantize=True)`. The flag makes grads match the student's stored tensor layout. Harmless elsewhere.
- Cost per family: 8 teachers x 4 categories x 48 = 1536 forward+backward passes at ≤2048 tokens. Expect ~10-30 min per family on H100s. Try `--n 16 --teachers large,beam` first as a smoke test.
- If the 31B OOMs: lower `--max-len 1024`, or use `--layer-stride 4`.

## Synthetic result (tiny 4-layer Llama, AdamW-trained students, D=4096)
stuA <- t0, stuB <- t1, stuMix <- t2 on math + t0 on IF.
- gda_cos top-1 7/10, gda_alpha top-1 8/10 (chance 3.3/10). Mean true rank by gda_cos is 1.5, vs 2.0 for chance.
- AdamW updates are only loosely aligned with raw gradients, so this is a pessimistic test of the cosine. NNLS alpha was the better feature.

## Text format (12:30 patch)
gda_grads.py formats teacher text with NOVA's `score_likelihood.build` and `--reasoning always` (default; native Gemma4/harmony/Apertus thinking format, matching lift), max completion 1024. `score_likelihood.py` must be importable (it sits in lineage/src). If it isn't, the script prints a WARNING and falls back to the legacy `<think>`-only format, which drops reasoning. Its meta records `format`. Pass `--reasoning never` to match an answer-only lift run.

## Known gaps
- Untested on real Gemma4 / gpt-oss: parameter names, MXFP4 dequant, multi-GPU device_map.
- Apertus is skipped: there's no base delta in cohort. Rerun cohort with `--base-override apertus1p5_text=swiss-ai/Apertus-v1.5-8B` (or -base) and then gda_grads with `--family apertus1p5_text --base ...`.
- Sketch API: cs.py uses cohort_delta's `normalize_name` / `group_of` and its hash. The GPU path is bit-exact with `sketch_tensor` (`np.array_equal` True). Hashes run over the STUDENT checkpoint layout: `--layout-ref` defaults to the first non-weights-only student of the family, and grads are transposed if stored transposed.
