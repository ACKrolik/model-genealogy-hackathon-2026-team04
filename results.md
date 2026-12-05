# Results log

One row per scored run. Times PT. Dry runs score public students only (free); official runs give public + private.
Machine-readable dry-run log: `lineage/outputs/sprint/dry_runs.jsonl` (ignored). Official payloads + results: `lineage/outputs/official/`.

| Time (PT) | Kind | Prediction file | Public | Private | Method / notes | Who |
|---|---|---|---|---|---|---|
| ~11:15 | dry | starter `example.py` | 49.76 | | self-identification, one student only | Felix |
| 12:00 | dry (LOO) | best LOO: `loo:pooled_tmax_jeff` | 65.49 | | leave-one-out on public, so honest estimate | team |
| 12:01 | dry (in-sample) | `submission_sprint_lift_all.json` | 87.85 | | in-sample on public, optimistic | team |
| 12:03 | **official** | `family_prior.json` | 81.50 | **69.92** | family prior + gpt-oss twin evidence | team |
| 12:42 | dry (leave-pair-out) | `lift_v2/oof_prior_w1_floor0_zb0.1.json` | 66.87 | | family prior, each lineage predicted without itself (twins held out together): honest estimate | Felix (lift v2) |
| 12:42 | dry (leave-pair-out) | `lift_v2/oof_lift_w0.5_floor0_zb0.1.json` | 66.48 | | lift with teacher reasoning scored (`--reasoning always`), half lift half prior: best lift variant, does not beat the prior | Felix (lift v2) |
| 12:45 | dry (in-sample) | `submission_liftv2_prior_all.json` | 81.71 | | family prior as rebuilt by make_submission, in-sample on public | Felix (lift v2) |
| 12:45 | dry (in-sample) | `submission_liftv2_lift_all.json` | 87.47 | | lift with reasoning scored, fitted on the same public students, optimistic | Felix (lift v2) |
| 12:45 | dry (in-sample) | `submission_liftv2_lift_cc_all.json` | 88.27 | | same, lift centred per teacher over the cohort, optimistic | Felix (lift v2) |
| 12:45 | dry (in-sample) | `submission_liftv2_lift_resid_all.json` | 88.08 | | same, lift residual after family mean, optimistic | Felix (lift v2) |
| 12:54 | dry | `submission_liftv2_cohort_hedge_all.json` | 81.50 | | official #2 file (`family_prior_twin4664_only.json`) plus hedges on 15 private students from lift twin/cohort leads; public unchanged by construction; NOT submitted; outside the PREREG twin rule (cos < 0.999) | Felix (lift v2) |
| 12:57 | dry | `submission_liftv2_cohort_hedge_on_ctrl_de73_all.json` | 81.50 | | same 15 private hedges on top of `official/twin4664_ctrl_de73.json`; public unchanged by construction; NOT submitted | Felix (lift v2) |
