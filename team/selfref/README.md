# selfref: self-derived saturation signal (ORION), isolation-eligible

Every number comes from the student checkpoint alone: no base model, no siblings, no family grouping. The optional
LoRA reference A'_T is trained by us from the student itself, which Henry explicitly allowed at 14:04 ("training your
own lora on student A to get A' and doing some kind of diffing/reference between A and A' is allowed").

**Idea.** A student distilled on teacher T sits near a minimum of T's text distribution. Under the student alone,
T's texts should then show, compared with the other teachers' texts:

| metric | expected for T | what it is |
|---|---|---|
| `loss` | lower | mean token NLL of the teacher's completion (reasoning in native format, then answer); prompt and template tokens masked |
| `gnorm` | smaller | mean per-text gradient norm w.r.t. `o_proj` + `down_proj` in every 4th layer (everything else frozen, grad checkpointing) |
| `ratio` | smaller | gnorm / loss: gradient per unit loss, which removes part of the "this text is just hard" confound |
| `R`, `logR` (v3, on by default; `--no-R` skips) | closer to 1 | ‖Σ_i h_i‖² / Σ_i ‖h_i‖² over the per-text gradients: ≈1 when the student is stationary on T, >1 when T's texts pull consistently. Scale-free. |
| `drop` (`--lora`) | smaller | held-out loss before minus after a fresh 20-step rank-8 LoRA on T's texts |

Features are written per (student, teacher, category), oriented so that higher means more likely distilled:
- `sat_<m>_z`: minus the z-score across teachers within (student, category).
- `sat_<m>_xcap_z`: the same on m(T,c) − mean over the other categories of m(T,c'). Here the student is its own reference.

## Node commands
Copy `selfref.py` into `~/model-genealogy/lineage/src/`. It imports NOVA's `common.py` and `score_likelihood.py`
(`build`, `thinking_style`) from there.

```sh
W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,peft"
cd ~/model-genealogy/lineage/src
# smoke test, 1 public gpt-oss student, one H100 (check: params_with_grad > 0, style=harmony, 'items in 32 cells'):
CUDA_VISIBLE_DEVICES=0 $W python selfref.py --students 5ea7dcfd --n 8
# labelled public students + controls (12B/20B fit one GPU; 31B Gemma needs 2):
CUDA_VISIBLE_DEVICES=0 $W python selfref.py --students 5ea7dcfd 397bf05a d0f25bd6 378bfb1c 1332faaf --lora
CUDA_VISIBLE_DEVICES=1,2 $W python selfref.py --students fc7a68f0 d3b3835d f1321ca9 --lora --max-memory 70GiB
# features + public AUC (CPU): prints AUC per feature x category, a leave-one-out label-prior baseline, within-teacher AUC
$W python selfref.py --features            # -> ../outputs/selfref_features.csv
# everything else: run --all on 2 GPUs (weights-only are skipped), and the 70B weights-only ones separately on 4 GPUs:
CUDA_VISIBLE_DEVICES=0,1 $W python selfref.py --all --lora --max-memory 70GiB
CUDA_VISIBLE_DEVICES=2,3,4,5 $W python selfref.py --students fe289b95 9a2b75d6 fb32c437 --lora --max-memory 70GiB \
   --local-dir fe289b95=$HOME/wo-models/fe289b95 --local-dir 9a2b75d6=$HOME/wo-models/9a2b75d6 --local-dir fb32c437=$HOME/wo-models/fb32c437
```
- Output: one shard per student, `../outputs/selfref/<student>.parquet`. Columns: `student, teacher, category, n_items, n_tok, loss, gnorm, ratio`, plus `loss_pre, loss_post, drop, drop_rel` with `--lora`. Existing shards are skipped (`--redo` recomputes). Failures go to `FAILED.txt` and the run continues.
- Parallel runs: give each GPU group a different `--students` list. They all write to the same dir safely, one file per student.
- Knobs:
  - `--n 16`: texts per (teacher, category).
  - `--every 4`, `--modules o_proj,down_proj`: which gradients are measured. gpt-oss's fused `experts.down_proj` matches too.
  - `--max-tokens 512`: completion length.
  - `--lora-steps 20`, `--lora-rank 8`, `--lora-lr 1e-4`, `--lora-modules q_proj,v_proj,o_proj`: LoRA settings (language model only).
  - `--n-eval 8`: held-out texts for the LoRA.
- Rough cost: about 512 forward+backward passes per student, plus about 700 with `--lora`. Untimed guesses: 12B a few minutes, 31B ~10 min, 70B ~25 min.

## Design safeguards (after a 3-reviewer check, 14:35)
- **Paired:** every teacher is scored on the SAME prompt ids per category, and every completion is cut to exactly
  `--k-fixed 128` (256 starved reasoning/agentic on the node: 159/200 prompt ids dropped) tokens. Ids where any teacher's text is shorter, or too long for `--max-seq`, are dropped for all
  teachers. Prompt difficulty and length can no longer differ by teacher.
- **Gradient checkpointing:** `train()` mode with all dropout set to 0. HF only checkpoints when training, and eval mode would OOM gpt-oss/31B.
- **Fails loudly instead of silently zeroing gnorm:**
  - when `device_map=auto` offloads anything to CPU/disk (give it more GPUs);
  - when any selected tensor gets no gradient.
- **Robustness:**
  - A per-item OOM is skipped and counted (`n_oom`).
  - A LoRA failure keeps the gradient-pass results (drop = NaN).
  - Memory is freed between students.
  - Shards store a config hash, so changing settings recomputes them.
- **Parameter matching:** exact name match on float tensors only (no biases, no MXFP4 uint8). The LoRA is reseeded so every teacher starts from the identical adapter.

## Laptop test (done, CPU, no downloads)
`python test_selfref.py --nova-src ~/genealogy-hq/work/nova/src` builds tiny random Llama models with a WordLevel tokenizer and
four synthetic teachers. It distils `stuA` on t0 and `stuB` on t1, keeps the base as `ctrl`, and runs the full GPU path on CPU
(including `--lora`), then `--features`. Result: **PASSED**. For both students, the true teacher ranks top on all four
`sat_*_z` features. The public AUCs on this toy set are loss 1.00, gnorm 0.94, drop 0.94 and ratio 0.84. The `xcap` versions
are ~0.5 here, correctly, because the toy teachers are distilled across every category.
The toy distillation is strong (150 steps). The real effect will be much weaker, so judge it only on the 7 public students.

**Not tested:** real HF checkpoints (Gemma4 / gpt-oss MoE / Apertus templates and parameter names), multi-GPU
`device_map=auto`, or speed. Check the first log line per student: `params_with_grad` should be non-zero, and `style` should match the family.
