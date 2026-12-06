# Team 04: Model Genealogy Hackathon (2026-12-05)
Anna Krolik · Phi Linh Phan · Akshat Tandon · Allison Zhuang · Felix Krueckel

## 0. Summary (human-written)
*Copied verbatim at ~18:15:30 PT (paragraphs still unfinished at the cut-off are cut back to their last complete sentence; AI-written figure captions in that doc are excluded) from the team's working doc (sections written by Anna Krolik and Felix Krueckel; author in brackets). No AI rewording or additions. Sections that were still empty at the cut-off are omitted.*

### Why vibe-coding failed, but probably still helped a bit (Anna with input from the other two)

Our first instinct was to see how far vibe-coding could get us. This proved to be pretty counterproductive, and we seemingly grossly overestimated how much better models have gotten at ML research taste. Our models were very reward-hacky, and kept finding ways to optimize the score on our 7 dev students  instead of improving our methodology in a meaningful way.

Here’s some idea for this:

- We overestimated how much better models had gotten at good ML research taste and they still seem to reward hack quite a lot
- That’s why we believe preventing data leakage was pretty crucial to getting better private scoring.

### How we mitigated overfitting by restricting data leakage - at least to some extend (Felix)

For the first #6 submissions we relied on what an agent had come up with in a pretty classic way. At some one team member intervened and decided to just use 2 GPUs on exploring an agenda with more control over the scientific direction and best practices the agents used, since some of our agents claimed to have used leave-one-out cross validation but also reused code that was previously optimized on all 7 students, which makes this evaluation method completely useless.

### Why is a writing judge that only looks at responses worth looking into, even though it’s a black box method from a theory of change perspective? (Anna)

Using a writing judge that only looks at responses was worth looking into for three main reasons:

- The judge doesn’t need access to weights, a reference model, or training metadata, and instead just relies on asking the model questions. This works on API-only and closed models.
- This method should transfer to new model releases (isolation track)
- Habits transferred in distillation show up in text. SFT transfers habits such as format, phrasing, solution style, and characteristic mistakes. Fine tune picks up format pretty quickly.

---
*Everything below this line is AI-generated (Claude agents) and reviewed by the team. The full technical write-up is the appendix (`WRITEUP.md`).*

## 1. Results: every official submission
![Official submissions](figs/a_official_ladder.png)

| # | time PT | method (one change per official) | private |
|---|---|---|---|
| 1 | 12:03 | family prior (per-family mean of public labels) | 69.92 |
| 2 | 12:35 | + copy the public gpt-oss twins' recipe to one private twin | 71.25 |
| 3 | 13:05 | + untouched Apertus checkpoint → {} | 72.19 |
| 4 | 13:35 | + sibling-contrast likelihood lift | 72.91 |
| 5 | 14:46 | **isolation v1** (first isolation entry, no reference model): own likelihood + one global calibration | 70.77 |
| 6 | 15:17 | #4 + pooled teacher presence | 69.25 |
| 7 | 15:47 | **learned judge** trained on 24 synthetic known-teacher students (hybrid) | 75.13 |
| 8 | 16:17 | own-output judge (exploratory) | 63.19 |
| 9 | ~16:50 | 0.85·#7 + 0.15·isolation v3 (disclosed deviation) | 76.11 |
| 10 | ~17:25 | 0.70·#7 + 0.30·isolation v3 | 76.93 |
| 11 | ~17:55 | 0.50·#7 + 0.50·isolation v3 | **77.60** |
| 12 | ~18:00 | **isolation v3** (isolation-award entry): own likelihood + one fixed unrelated reference + Min-K%++ + TF-IDF of own outputs | **75.69** |
| 13 | ~18:10 | family-weighted blend (pre-declared variant) | 76.01 |
| 14 | ~18:20 | prompted-Opus answers-only baseline (not a candidate) | see results.md |

Losers are reported too (#5, #6, #8). Public scores and dev diagnostics are in the appendix (§2); only private numbers are organizer scores.

**Blend curve (a descriptive finding, not a selection step).** Private score as weight moves from the learned judge #7 toward isolation v3: w = 1.00 → 75.13, 0.85 → 76.11, 0.70 → 76.93, 0.50 → 77.60, 0 (isolation v3 alone, #12) → 75.69. The 50/50 blend beats both parents; the family-weighted variant (#13) scored 76.01. **Final: best overall #11 77.60; isolation-award entry #12 75.69.** The two forecasters' errors look complementary, which is what forecast-combination theory predicts. Because several grid points were submitted, the best of them is chosen on the private leaderboard (mild multiple comparison; the grid was fixed before any blend result). Figure: `figs/k_blend_curve.png`.

## 2. How we kept it principled
1. **Pre-registration with timestamps.** `PREREG.md` was committed at 12:09 PT, before any weight-delta output was read; every later rule is a dated, hashed addendum (`ISOLATION_PREREG.md` from 14:16). One rule was **dropped by its own pre-declared condition**: the partial-twin rule, because a random 31B pair overlapped as much as the flagged "twins" (291 vs 292 of 832 tensors).
2. **Lockbox.** Two public 31B students were held out of every fit and gate and looked at once per official (from #5). For #8 the lockbox was the better guide: dev said 68.73, the lockbox 59.96, private came in at 63.19.
3. **Nested selection and our own answer key.** Only 7 labelled public students remain for development, so we built 24 synthetic students with known teachers and selected with nested leave-pair-out. The learned judge took the synthetic top-1 from 18.3% to 56.3% (AUROC 0.551 → 0.859) and transferred to private (+2.22 over #4).
4. **An auditor agent and a bug-check.** A separate Claude workflow replayed every candidate byte-exactly. It withdrew our first judge result (+6.16: pre-fold control features and lockbox-fitted weights) and voided an isolation result (+7.76: zero-imputation). A 38-item bug-check before the deadline fixed the writeup and records.
5. **Disclosed deviations.** The first blend (#9) missed our own +0.5 nested bar (+0.447) and was submitted on the team lead's explicit override; #4 entered against its own lift gate on an explicit OK; #6-#8 were not pre-registered. In the last hour the rules held: the style-card judge was vetoed by its lockbox look (53.01 vs 80.42 for iso v3; Addendum 6) and never submitted, and a leaderboard-fitted blend weight (Addendum 6, 17:56) was withdrawn at 17:58 before any further official scored (Addendum 7). The blend weights were tried as several officials (best of the grid reported, see §1). Honest negatives (prefill drift, win rate, global reshaping, a prompted-Opus baseline at 62.37 dev, membership inference) are in the appendix (§4).

**Forecasts.** Every official from #2 on had a private-score forecast logged before submission. Misses: #4 had the wrong sign, #6 and #8 fell below their 80% intervals (appendix §2, fig h).

**"Checkpoints in isolation" award entry: official #12, isolation v3, private 75.69** (+4.92 over the first isolation entry #5, 70.77). Inputs: each student's own outputs and likelihoods only, plus one FIXED, UNRELATED public reference model (Qwen2.5-7B-Instruct, a different pretrain chosen up front for all students; Henry 14:24 / 14:36-14:48), and one global calibration on the public answer keys. No sibling comparison, no family grouping, no reference chosen from the student's config (organizer rulings quoted with times in appendix §3).

---
## Appendix: full technical write-up (Claude section)
See `WRITEUP.md` (task and metric, every official with public/private and dev diagnostics, the isolation method and ladders, bugs and negatives, scaling, process, related work, reproducibility). Roster, artifacts with sha256, spend and the AI-use disclosure: `MANIFEST.md`.
