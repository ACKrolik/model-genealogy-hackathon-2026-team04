# Tools (LYRA): submission pre-flight + writeup figures
Copy both files into `lineage/src/`. Neither one calls the submission server or OpenRouter.

## check_submission.py: run before EVERY official submission
```sh
W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,requests,tqdm,datasets"
$W python check_submission.py ../outputs/submission_<tag>_official.json            # diffs vs the newest other *_official.json
$W python check_submission.py ../outputs/submission_<tag>_official.json --prev ../outputs/submission_<old>_official.json
$W python check_submission.py ../outputs/submission_<tag>_dry.json --dry           # dry-run body: only public ids required
```
- Validates against `genealogy.models`, or falls back to `../config.yaml`:
  - all 43 ids are present and there are no unknown ones;
  - teachers are on the roster (no llama405);
  - caps are in {reasoning, math, IF, agentic} (a teacher directly under a student counts for all caps);
  - p is finite and in [0, 1];
  - amounts are exactly {mean>0, variance>=0};
  - no NaN/Infinity;
  - controls 1332faaf / f1321ca9 are empty;
  - `genealogy.DistillationPrediction(body)` constructs locally (no submit).
- Prints a per-student table (nonzero cells, top teacher per cap) and a diff vs the previous file (top-teacher changes, largest |dp|).
- Exits 1 on any ERROR, so `check_submission.py X && make_submission.py --official ...` works.
- Tested: ATLAS's prior_official.json passes. A file with 7 kinds of deliberate errors fails with each one reported.

### 16:58 fixes (ATLAS bugcheck #22/#28)
- Raw values are validated BEFORE teacher-wide and per-capability keys are merged, so a later teacher-wide key can no longer hide an invalid value. Teachers given both ways get a WARN.
- de732cc1 (the untouched Apertus control from official #3): re-predicting it is a WARN in the regular track.
- `--isolation`: under ISOLATION_PREREG the controls are ordinary students, so the control-empty rule is skipped.
- Re-run on every officials/*.json: all PASS. In the regular track, every file shows the de732cc1 warning, except the files that set de732cc1 → {}.

## make_figures.py: writeup figures -> outputs/figures/
```sh
$W --with matplotlib,scipy python score_likelihood.py --table --csv ../outputs/lift_table.csv   # lift table for figs 2/4
$W --with matplotlib,scipy python make_figures.py          # --root .. (lineage dir) by default
```
| Figure | Inputs (skipped if missing) |
|---|---|
| genealogy_<family>.png: dendrogram of weight-delta cosine, public leaves labelled with answer-key teachers per cap | outputs/cohort/sim_<family>.csv, data/public_key.json |
| lift_vs_gda.png: lift z vs GDA cos z, coloured by key, Spearman rho ("lift = first-order GDA") | lift table + outputs/gda_features.csv |
| scout_vs_lift.png: same for the reference-free PoS witness | lift table + outputs/scout_features.csv |
| ablation.png: LOSO AUC per feature set x cap, plus mean Brier, chosen set outlined | outputs/ablation_loso.csv (NOVA) |

Tested on synthetic inputs; examples are in `examples/`. The data in them is synthetic, so don't use them in the writeup.
