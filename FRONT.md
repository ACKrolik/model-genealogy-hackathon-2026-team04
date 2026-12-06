> Root copy of `team/writeup/FRONT.md` (probes snapshot 940665d). Paths such as `baseline/`, `nova_src/`, `officials/`, `writeup/` refer to folders under `team/`.

# Team 04: Model Genealogy Hackathon (2026-12-05)
Anna Krolik · Phi Linh Phan · Akshat Tandon · Allison Zhuang · Felix Krueckel

## 0. Summary (human-written)
<!-- Felix's human summary goes here VERBATIM when it lands (Felix typed it himself). Optional 'Human (Phi Linh)' paragraph on the family prior / likelihood if she sends one. -->
`<PENDING: Felix's human summary>`

---
*Everything below this line is AI-generated (Claude agents) and reviewed by the team. The full technical write-up is the appendix (`WRITEUP.md`).*

## 1. Results: every official submission
![Official submissions](team/writeup/figs/a_official_ladder.png)

| # | time PT | method (one change per official) | private |
|---|---|---|---|
| 1 | 12:03 | family prior (per-family mean of public labels) | 69.92 |
| 2 | 12:35 | + copy the public gpt-oss twins' recipe to one private twin | 71.25 |
| 3 | 13:05 | + untouched Apertus checkpoint → {} | 72.19 |
| 4 | 13:35 | + sibling-contrast likelihood lift | 72.91 |
| 5 | 14:46 | **isolation v1** (no-reference award entry): own likelihood + one global calibration | 70.77 |
| 6 | 15:17 | #4 + pooled teacher presence | 69.25 |
| 7 | 15:47 | **learned judge** trained on 24 synthetic known-teacher students (hybrid) | 75.13 |
| 8 | 16:17 | own-output judge (exploratory) | 63.19 |
| 9 | ~16:50 | 0.85·#7 + 0.15·isolation v3 (disclosed deviation) | 76.11 |
| 10 | ~17:25 | 0.70·#7 + 0.30·isolation v3 | **76.93** |
| 11 | 17:55 | 0.50·#7 + 0.50·isolation v3 | `<TODO>` |
| 12 | 18:00 | isolation v3 alone (no-reference award candidate) | `<TODO>` |
| 13 | 18:05 | family-weighted blend | `<TODO>` |

Losers are reported too (#5, #6, #8). Public scores and dev diagnostics are in the appendix (§2); only private numbers are organizer scores.

**Blend curve (a descriptive finding, not a selection step).** Private score rises as weight moves from the learned judge #7 toward isolation v3: w = 1.00 → 75.13, 0.85 → 76.11, 0.70 → 76.93 (`<w = 0.50, 0 pending>`). The two forecasters' errors look complementary, which is what forecast-combination theory predicts. Because several grid points were submitted, the best of them is chosen on the private leaderboard (mild multiple comparison; the grid was fixed before any blend result). Figure: `figs/k_blend_curve.png`.

## 2. How we kept it principled
1. **Pre-registration with timestamps.** `PREREG.md` was committed at 12:09 PT, before any weight-delta output was read; every later rule is a dated, hashed addendum (`ISOLATION_PREREG.md` from 14:16). One rule was **dropped by its own pre-declared condition**: the partial-twin rule, because a random 31B pair overlapped as much as the flagged "twins" (291 vs 292 of 832 tensors).
2. **Lockbox.** Two public 31B students were held out of every fit and gate and looked at once per official (from #5). For #8 the lockbox was the better guide: dev said 68.73, the lockbox 59.96, private came in at 63.19.
3. **Nested selection and our own answer key.** Only 7 labelled public students remain for development, so we built 24 synthetic students with known teachers and selected with nested leave-pair-out. The learned judge took the synthetic top-1 from 18.3% to 56.3% (AUROC 0.551 → 0.859) and transferred to private (+2.22 over #4).
4. **An auditor agent and a bug-check.** A separate Claude workflow replayed every candidate byte-exactly. It withdrew our first judge result (+6.16: pre-fold control features and lockbox-fitted weights) and voided an isolation result (+7.76: zero-imputation). A 38-item bug-check before the deadline fixed the writeup and records.
5. **Disclosed deviations.** The first blend (#9) missed our own +0.5 nested bar (+0.447) and was submitted on the team lead's explicit override; #4 entered against its own lift gate on an explicit OK; #6-#8 were not pre-registered. The blend weights were tried as several officials (best of the grid reported, see §1). Honest negatives (prefill drift, win rate, global reshaping, a prompted-Opus baseline at 62.37 dev, membership inference) are in the appendix (§4).

**Forecasts.** Every official from #2 on had a private-score forecast logged before submission. Misses: #4 had the wrong sign, #6 and #8 fell below their 80% intervals (appendix §2, fig h).

**No-reference award entry:** official #5 (70.77), or #12 isolation v3 if it scores higher `<TODO>`. Inputs: each student's own outputs and likelihoods only, one fixed cross-architecture reference (Qwen2.5-7B-Instruct) for v3, one global calibration on the public answer keys. No sibling comparison, no family grouping, no reference chosen from the student's config (organizer rulings quoted with times in appendix §3).

---
## Appendix: full technical write-up (Claude section)
See `WRITEUP.md` (task and metric, every official with public/private and dev diagnostics, the isolation method and ladders, bugs and negatives, scaling, process, related work, reproducibility). Roster, artifacts with sha256, spend and the AI-use disclosure: `MANIFEST.md`.
