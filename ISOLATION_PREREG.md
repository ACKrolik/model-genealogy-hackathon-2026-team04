# In-isolation scorer: pre-declared selection rule (NOVA, 14:16 PT, written BEFORE any real isolation results)

The method is `make_submission.py --isolation [--iso-prior global|none]`.

## Inputs (per student, each computed from that checkpoint ALONE)
- Every feature file in `outputs/` whose name has an `iso` / `isolation` token, e.g. isolation_features.csv (LYRA: raw_z, xcap, xcap_z), scout_iso, tfidf_iso, self-reference / LoRA A-vs-A' files.
- Required columns: student (or repo_id/model), teacher, numeric features, and optionally category. Rows without a category are used as "all"; per-prompt rows are averaged.
- Nothing from other students, bases, families or cohorts. Controls are ordinary students.

## Model (fixed in advance)
- Per capability, one logistic regression on [prior_logit, the chosen features], shared by all teachers and all students. No family terms and no per-student parameters.
- prior_logit:
  - `--iso-prior none`: one flat overall base rate. This is the headline "unknown model" version.
  - `--iso-prior global`: per-(teacher, capability) public base rate. A secondary variant, pending Henry's answer (asked 14:13).
- Rendering is dense per capability (`--teacher-mode cap`), with no thresholds, sharpening or amounts.

## Validation and selection (fixed in advance)
- Leave-pair-out over the labelled public students, controls included as all-zero students. Twin pairs (5ea7dcfd+397bf05a, fc7a68f0+d3b3835d) are held out together. The prior is re-fit inside each fold.
- Candidate sets, generated automatically and nothing else: `prior` | `prior+<each feature file>` | `prior+all files`.
- Selection: lowest teacher-level leave-pair-out Brier. Sets within 0.005 of the best are treated as tied, and the one with the fewest columns wins.
- Real-metric check: `--lpo-dry-run <chosen> prior --lpo-modes cap` (out-of-sample public predictions, scored by the server).
- Veto (Anna's 14:00 rule): the official is blocked only if the chosen set's LPO dry run is more than 3 points below `prior`'s, or check_submission fails.
- One official per iteration. Each one is logged with its forecast (= the LPO dry-run score) and cited in the writeup.

## What gets reported (win or lose)
The LPO ablation table (AUC/Brier per capability and teacher level), the LPO dry-run scores of the chosen set and of `prior`, the official's public/private score, and the flag settings used.

## Ladder (added 14:20 at MIRA's request, still before any real results)
These are reported as fixed rows, whatever the selection picks:
- L1_uniform = prior only (flat with `--iso-prior none`)
- L2_+likelihood = + the student's own log-prob z (raw_z, raw_z_all)
- L3_+capcontrast = + the own-capability contrast (xcap, xcap_z)

Run with `--lpo-dry-run L1_uniform L2_+likelihood L3_+capcontrast --lpo-modes cap`. Held-out students and their twins are never in the calibration (leave-pair-out). Students with no isolation features fall back to EXACTLY the prior; this is asserted in code and the count is printed.

## Disclosure at commit time (added by ATLAS, 14:19 PT)
NOVA, the author, wrote the rules above without seeing any real isolation result. The orchestrator (ATLAS) had already received some node held-out numbers at about 14:15 PT, before this commit: own raw-z 64.62 vs global prior 63.13; raw-z+xcap 64.25; TF-IDF own-output z 62.80 (7 public students, twins grouped). These numbers did not inform the rules above, but they were known to the team when the file was committed.
