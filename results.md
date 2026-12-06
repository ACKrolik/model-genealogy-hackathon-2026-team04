# Results log

One row per scored run. Times PT. Dry runs score public students only (free); official runs give public + private.
Machine-readable dry-run log: `lineage/outputs/sprint/dry_runs.jsonl` (ignored). Official payloads + results: `team/officials/`.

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

## Official submissions

Source: `team/writeup/FACTS.md`, `team/officials/` (*.result.json = server response) and `team/officials/COMMANDS.md`. The best official counts for ranking: **#11, private 77.60**. In-isolation award entry: **#12, private 75.69** (supersedes #5, 70.77).

| # | Time (PT) | Prediction file | Public | Private | Change vs previous | Approved |
|---|---|---|---|---|---|---|
| 1 | 12:03 | `team/officials/family_prior.json` | 81.50 (in-sample) | 69.92 | family prior (per-family public-label rate shrunk to the pooled rate); public controls empty; llama405 dropped | Anna + Felix |
| 2 | 12:35 | `team/officials/family_prior_twin4664_only.json` | 81.50 | 71.25 | #1 + 4664657d given its public gpt-oss twins' recipe (twin evidence later shown to be a cohort bug) | Anna + Felix |
| 3 | 13:05 | `team/officials/twin4664_ctrl_de73.json` | 81.50 | 72.19 | #2 + de732cc1 set to empty (identical to Apertus-v1.5-8B instruct) | standing OK |
| 4 | 13:35 | `team/officials/o4_liftcc_reffree.json` | 88.11 (in-sample) | 72.91 | #3 + sibling-contrast likelihood lift (lift_cc) | Anna |
| 5 | 14:46 | `team/officials/candidate_isolation_v1_rawz.json` | 77.08 | 70.77 (first isolation entry; superseded by #12) | isolation v1: own raw-z + global prior + one global calibration; standalone, not built on #4 | Anna + Felix |
| 6 | 15:17 | `team/officials/cand_h1_presence_twinprotect.json` | 88.11 (in-sample) | 69.25 | #4 + pooled presence (h1) + exact-twin rule | standing OK |
| 7 | 15:47 | `team/officials/cand_synth_quick_clean_o4.json` | 73.73 | 75.13 | synthetic known-teacher benchmark, learned judge blended 0.8 with #4 | Felix's coordinator |
| 8 | 16:17 | `team/officials/cand_judge_gemma_raw.json` | 69.00 | 63.19 | own-answer judge (Gemma), raw | Felix's coordinator |
| 9 | ~16:50 | `team/officials/cand_ens_w085.json` | 75.76 | 76.11 | 0.85·#7 + 0.15·isolation v3 per cell (PREREG Addendum 5). **Deviation disclosed:** nested dev gain +0.447 was below the pre-registered +0.5 bar; submitted on Anna's override (16:50) | Anna (override) |
| 10 | ~17:2x | `team/officials/cand_ens_w070.json` | 77.76 | 76.93 | 0.70·#7 + 0.30·isolation v3 per cell (ensemble ladder, PREREG Addendum 5); sha256 eb28781b | Felix's coordinator |
| 11 | 17:55 | `team/officials/cand_ens_w050.json` | 80.02 | **77.60 (best)** | 0.50·#7 + 0.50·isolation v3 per cell (ensemble ladder, PREREG Addendum 5); sha256 888b40aa | Felix's coordinator |
| 12 | ~18:00 | `team/officials/cand_iso_v3_uniform.json` | 82.00 | **75.69 (in-isolation award entry)** | isolation v3 uniform: base-model-free, per-student signals only (ISOLATION_PREREG); sha256 5dbebcb8 | Felix's coordinator |
| 13 | ~18:10 | `team/officials/cand_ens_family.json` | 75.83 | 76.01 | family ensemble (ensemble ladder, PREREG Addendum 5); sha256 b7b5ded9 | Felix's coordinator |
| 14 | 18:20 | `team/officials/cand_judge_prompted.json` | 63.64 | 64.67 | prompted-Opus answers-only baseline (Felix's category comparison); sha256 df9584de; submitted 18:20, score added after the writeup freeze (ATLAS) | Felix's coordinator |

Note: the 12:03 row in the log above says "family prior + gpt-oss twin evidence"; the twin copy was only added in #2.
