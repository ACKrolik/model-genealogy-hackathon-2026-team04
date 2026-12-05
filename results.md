# Results log

One row per scored run. Times PT. Dry runs score public students only (free); official runs give public + private.
Machine-readable dry-run log: `lineage/outputs/sprint/dry_runs.jsonl` (ignored). Official payloads + results: `lineage/outputs/official/`.

| Time (PT) | Kind | Prediction file | Public | Private | Method / notes | Who |
|---|---|---|---|---|---|---|
| ~11:15 | dry | starter `example.py` | 49.76 | | self-identification, one student only | Felix |
| 12:00 | dry (LOO) | best LOO: `loo:pooled_tmax_jeff` | 65.49 | | leave-one-out on public, so honest estimate | team |
| 12:01 | dry (in-sample) | `submission_sprint_lift_all.json` | 87.85 | | in-sample on public, optimistic | team |
| 12:03 | **official** | `family_prior.json` | 81.50 | **69.92** | family prior + gpt-oss twin evidence | team |
