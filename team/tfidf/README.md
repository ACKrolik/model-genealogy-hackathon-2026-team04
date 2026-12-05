# tfidf_witness: reference-free TF-IDF teacher witness

A cheap, CPU-only text witness for which teacher(s) a student was distilled from, following Sun et al.,
"Idiosyncrasies in LLMs" (ICML 2025). A TF-IDF word 1+2-gram multinomial logistic regression learns to
tell the 8 teachers apart. It is then applied to each student's own generations. The fine-tune "attractor"
is removed by centring on siblings, and the result is z-scored across teachers.

## Node command

Copy `tfidf_witness.py` into `~/model-genealogy/lineage/src/`, then:

```bash
cd ~/model-genealogy/lineage/src
CUDA_VISIBLE_DEVICES='' uv run --locked --with pandas,pyarrow,scikit-learn python tfidf_witness.py 2>&1 | tee ../outputs/tfidf_witness.log
```

- Root is found automatically: the parent of the cwd when run from `lineage/src`. Override with `--root`.
- Reads `data/teacher_outputs/<teacher>.jsonl`, `outputs/paper_b/gen/*.jsonl`, `data/public_key.json`, and
  `config.yaml` (for each student's `family`).
- Writes `outputs/tfidf_features.csv` and `outputs/tfidf_features_summary.json` (CV accuracy plus validation numbers).
- Runtime: about 30 s on the synthetic set (1.6k teacher texts). Real data has longer texts, so expect a few minutes.
  To make it faster, use `--C 3` (skips the C grid, still reports held-out accuracy) or `--folds 3`.

## Output: `outputs/tfidf_features.csv`

| column | meaning |
|---|---|
| student | 8-hex short name (taken from the filename) |
| teacher | one of the 8 teachers |
| category | `all`, or the capability (`reasoning`, `math`, `IF`, `agentic`) |
| tfidf_p | mean predicted class probability over the student's generations (cond == none) |
| tfidf_c | tfidf_p minus a reference vector (by default the leave-self-out mean of same-family siblings) |
| tfidf_z | tfidf_c z-scored across the 8 teachers, within (student, category) |
| family, n_gen, ref | info columns: the family, the number of generations, and which reference was subtracted |

## Options that matter

- `--teacher-text response|reasoning+response` (default `response`). The same choice is applied to student text.
- Student field auto-detection prints what it found for each file. You can override it with `--text-field`,
  `--reasoning-field`, `--cond-field`, `--cond-value` (default `none`), `--probe-field` and `--category-field`.
  Defaults are tried in priority order:
  - text: response, answer, output, completion, generation, text, ...
  - reasoning: reasoning, thinking, reasoning_content, ...
  - cond: cond, condition, prefill, ...
  - probe: probe_id, id, pid, ...
  - category: category, cat, cap, ...

  Inline `<think>…</think>` and gpt-oss harmony (`analysis…assistantfinal…`) traces are split off the answer.
  If a file has no category field, the category comes from the teacher outputs' id→category map, or else from the
  probe-id prefix (`math-007`).
- A file with a cond field but no rows matching `--cond-value` is skipped with a `[WARN]` that lists the values
  it does have. So is a file that lacks an explicitly given `--cond-field`.
- Centring:
  - `--centre siblings` (default) subtracts the mean of same-family siblings. Controls are left out of that mean
    unless you pass `--controls-in-pool`.
  - When a student has fewer than `--min-siblings` siblings present, or its family is unknown, the global
    leave-self-out mean of all other students is used instead.
  - `--centre global` and `--centre none` are also available.
  - `--families student,family` CSV overrides `config.yaml`.
  - `--control 1332faaf` (repeatable) subtracts that control's vector for students in the control's family.
    This removes the base-model style but NOT the fine-tune attractor. On the synthetic set it scored worse than
    sibling-centring (6/12 vs 12/12).
- `--teachers` (default: the 8 teachers, without llama405) and `--controls` (default `1332faaf,f1321ca9,de732cc1`).
- Teacher rows whose response starts with `<<ERROR` are skipped. CV folds are grouped by normalised prompt
  text, so identical seed prompts under different ids never straddle folds.

## Synthetic test (local)

```bash
python make_synth.py synth && mkdir -p synth/src && cd synth/src && python ../../tfidf_witness.py
python ../../check_truth.py .. ../outputs/tfidf_features.csv   # check all 12 fine-tunes against the planted truth
```

The synthetic setup:
- 8 teachers with distinct word preferences. large/large3 and muse/maverick share some style words.
- Each fine-tune writes a strong attractor style that is shared by all fine-tunes and looks like `muse`.
- Each family has a base style: gemma12 looks like nemotron, gemma31 looks like large3.
- Each fine-tune has a weak per-capability teacher style, which is the planted truth.
- The student files mix schemas and include `prefill_large` rows that must be filtered out.

Results:
- Teacher classification, held-out by prompt: 0.921 (chance 0.125).
- Raw tfidf_p top-1 is `muse` for 12 of 14 students: the attractor.

| centring | top-1 hit, all 12 fine-tunes | per-cap exact | public AUC (any cap) |
|---|---|---|---|
| none (raw) | 3/12 | 6/48 | 0.654 |
| global mean | 8/12 | 43/48 | 0.919 |
| siblings (default) | **12/12** | **47/48** | **0.927** (always-large 0.597; top-1 7/7 vs 4/7) |

## Caveat for the real data

In the public key, `large` is a teacher for most students. Sibling-centring subtracts whatever all siblings share.
That includes a commonly shared real teacher, so `large` can be under-ranked by tfidf_z. The validation block
prints the `always large` comparison. If z loses to it, use tfidf_p or tfidf_c as a feature alongside a prior
rather than on its own.

## --isolation (LYRA, 14:05): eligible for the "checkpoints in isolation" award
`python tfidf_witness.py --isolation` writes `outputs/tfidf_iso_features.csv`:
- no sibling, global or control centring; `tfidf_z` = z across teachers within the student only;
- `tfidf_xcap(_z)` = within-student cross-capability contrast;
- rows carry `isolation=True`.
Synthetic per-capability AUC: tfidf_z 0.87, **tfidf_xcap_z 0.93**.
In isolation, the fine-tune "attractor" (raw top-1 = muse for every student) isn't removed, so top-1 by z drops to 1/7. Use xcap_z, or the AUC-based features, in the ensemble.

## 14:5x upgrade: big teacher corpus (LYRA)
```bash
cd ~/model-genealogy/lineage/src
CUDA_VISIBLE_DEVICES='' uv run --locked --with pandas,pyarrow,scikit-learn,pyyaml python tfidf_witness.py --isolation --per-cap \
  --teacher-dirs data/teacher_outputs data/teacher_outputs_big data/<bench2_dir> \
  --gen-dir outputs/paper_b/gen outputs/gen_think --C 3 --folds 3 2>&1 | tee ../outputs/tfidf_iso.log
# -> ../outputs/tfidf_iso.csv (+ tfidf_iso_summary.json): student, teacher, category, tfidf_p (mean class prob), tfidf_z (z within student), isolation=True
```
- `--teacher-dirs`: several dirs. Ids are prefixed with the dir name, CV groups are by prompt text, and exact duplicate texts are dropped. **Truncated rows (empty answer, non-empty reasoning) are kept** as reasoning text; `<<ERROR` rows are skipped.
- Text = reasoning + answer by default for teachers AND students (`--teacher-text response` gives answer only).
- Features: char_wb 2-5-gram TF-IDF + word 1-2-gram TF-IDF (`--features char+word|char|word`, `--max-char-features`, `--max-features`).
- Classifier: multinomial LR (default) or `--clf svm` (LinearSVC + sigmoid calibration). `--C` fixes C (skips the grid).
- Held-out accuracy is grouped by prompt (GroupKFold), reported overall and per category, plus the sibling-pair confusion (large↔large3, maverick↔muse).
- `--per-cap`: one extra classifier per capability. A student's per-capability vector comes from that capability's classifier; the "all" vector comes from the pooled one.
- `--isolation`: no centring. `--xcap` adds the cross-capability contrast (off by default; THEORY found it hurts).
- Speed: synthetic 3.2k teacher texts ≈ 2.5 min with 5 folds plus per-cap. For 10-20k texts use `--C 3 --folds 3` (or `--features word` for a fast first pass).
- Synthetic check (2 teacher dirs, 8 truncated rows/teacher kept): held-out acc 0.991 pooled, per-cap 0.984-0.994; pooled public AUC 0.776 vs always-large 0.597.
