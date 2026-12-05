# NOVA code: handoff manifest for repo consolidation (15:00 PT)
Location: `~/genealogy-hq/work/nova/src/` on Anna's laptop. The same files were shipped to the node lineage/src by ATLAS (felix-repo `probes` branch, nova_src/). Drop them into `lineage/src/` next to the starter.

| file | what it does | used by |
|---|---|---|
| common.py | config/roster helpers; YAML digit-name fix; teacher roster from genealogy.models; controls (incl. de732cc1 as the Apertus base); cache/revision fallback | everything |
| score_likelihood.py | per-model log-prob scoring of teacher texts in each family's NATIVE reasoning format (`--reasoning always`; legacy = the pre-12:10 bug, kept for comparison); `--force-style` inline <think> for templates with no slot; per-model shards + `--merge` coverage check; `--extra-model` (the Qwen reference); `--local-dir` for weights-only students | all lift/isolation features |
| make_submission.py | features -> calibration -> leave-pair-out ablation -> submission JSON; `--isolation` (award track: per-checkpoint features only, global supervised calibration, `--iso-prior none\|global`, ladder L1-L3 + L2b, no imputation, exact-prior fallback); `--lpo-dry-run` (out-of-sample real-metric dry runs) + `--print-deltas`; lockbox (`--lockbox`, `--lockbox-check`); `--holdout-teacher`; `--official --approved-by Anna` | officials #4, #5 and the isolation entries |
| blend.py | prior-offset Bayes blend: logit(best file) + beta*E (E = cc/oof/...), one beta >= 0 fit leave-pair-out; beta=0 reproduces the offset byte-for-byte | the oof/cc blend officials |
| tstat_iso.py | within-student per-teacher t-statistics (isolation feature) | isolation ladder |
| ref_iso.py | bits-per-byte gap vs the fixed pre-registered Qwen reference (isolation rung L2b); sha256 join with an automatic fallback | isolation ladder |
| metric_probe.py / analyze_probe.py / shift_probes.py | dry-run probe batteries for the scoring rule (logit shift, thresholds, amounts, raise-to-1) | metric analysis |
| node_diag.py | node diagnostics (split-half reliability, coverage, teacher rows, delimiters) | root-cause |
| make_local_dir.py | loadable dir for weights-only students | scoring |

Docs: `ISOLATION_PREREG.md` (pre-registration + addenda 1-7, committed on the prereg branch), `metric-model.md` (scoring-rule fits), `reference-free-note.md` (cc derivation + the isolation correction), `writeup-notes.md` (raw facts), `metric/` (fit scripts + data), `README.md`.
Testing: every path was tested on synthetic data on the laptop. GPU and server paths were exercised on the node by Felix's agent.
License: MIT, like the repo. No keys or weights in any file.
