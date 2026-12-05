#!/usr/bin/env python3
"""Regenerate ANALYSIS.md from cached public keys, metadata and diagnostics."""

import itertools
import math
from collections import Counter
from statistics import fmean, pstdev, pvariance

from make_prior_submission import ROOT, load_data, read_json


def phi(xs, ys):
    mx, my = fmean(xs), fmean(ys)
    denominator = math.sqrt(mx*(1-mx)*my*(1-my))
    return sum((x-mx)*(y-my) for x, y in zip(xs, ys))/len(xs)/denominator if denominator else None


def main():
    manifest, arch, keys = load_data()
    caps = manifest["capabilities"]
    teachers = next(iter(manifest["students"].values()))["teachers"]
    evaluation = read_json(ROOT / "evaluation.json")
    rows = []

    def line(text=""):
        rows.append(text)

    def table(headers, values):
        line("| " + " | ".join(headers) + " |")
        line("| " + " | ".join("---" for _ in headers) + " |")
        for row in values:
            line("| " + " | ".join(map(str, row)) + " |")
        line()

    line("# Public-key prior baseline")
    line()
    line("AI-assisted: prepared by Codex for Felix Krueckel; not yet reviewed by Felix.")
    line()
    line("## Result and limits")
    line()
    line("`submission_prior.json` is a complete probability-only request body for 43 students "
         "(9 public, 34 private), four capabilities and nine teachers: 1,548 explicit cells. "
         "It uses pooled Jeffreys-smoothed base rates. Nothing was submitted, including dry runs. "
         "The only challenge-server request was GET /v1/challenge. The deadline is "
         "2026-12-05 18:30 America/Los_Angeles (2026-12-06 02:30 UTC).")
    line()
    line("**The exact scoring rule is not in the supplied dashboard bundle.** Consequently, "
         "official-score optimality, the amount scoring rule, and an official local score cannot "
         "be established from the permitted evidence. All numeric losses below are explicitly "
         "diagnostics, not official scores or estimates on the challenge's 0–100 scale.")
    line()
    line("## Sources and reproducibility")
    line()
    line("The cached [manifest](https://llmgenealogy.com/v1/challenge) determines student IDs, "
         "splits, teachers and capabilities. All nine keys were fetched from "
         "`https://huggingface.co/henryac/<id>/resolve/main/answer_key.json`, as requested. "
         "All 43 architecture records use `https://huggingface.co/api/models/henryac/<id>`. "
         "Only public keys were downloaded. No model weights or private keys were accessed. "
         "`data/provenance.json` records exact URLs, SHA-256 hashes and a snapshot timestamp; "
         "the API metadata includes each current `sha`. These are main-branch key snapshots, "
         "not claims that keys exist at the starter's pinned weight revisions.")
    line()
    line("```sh\npython3.11 make_prior_submission.py\npython3.11 score_local.py\npython3.11 analyze_public.py\npython3.11 -m unittest -v test_prior.py\n```")
    line()
    line("All scripts use only the Python standard library and work offline with this cache. "
         "The generator defaults to paths relative to its own file, so it also works from another directory.")
    line()
    line("Verification for this delivery: all five `unittest` checks passed under CPython "
         "3.11.18, including cache hashes, all 1,548 cells in each artifact, known posterior "
         "means and token moments, architecture fallback, held-out-label isolation, and "
         "duplicate-recipe exclusion. The diagnostic evaluator and report generator also ran "
         "successfully under 3.11.18. The ordinary `python3` on this Mac is 3.15.2; a temporary "
         "3.11 interpreter was used for the compatibility check.")
    line()
    line("## What the dashboard actually says")
    line()
    line("The complete local `function rt()` guide is preserved verbatim in "
         "`data/dashboard_guide_excerpt.txt`, with bundle hash and character offsets. Relevant exact text:")
    line()
    for quote in [
        "For an official entry, include every student ID from the",
        "Put a teacher ID directly under the student to use the same probability for all four capabilities. A capability-specific forecast overrides that default. Use a number from 0 to 1 for a teacher-wide guess. Token estimates go under a capability and use a mean in millions of tokens and optional variance in millions squared.",
        "Use only the teacher IDs allowed for that student. Omitted cells default to zero. An all-zero submission scores 50 on each challenge split.",
        " and include at least one public student. The preview scores the public students you included without using a submission slot. Compare previews using the same students. Official entries return both overall scores.",
    ]:
        line("> " + quote)
        line()
    line("The first and last quotes are literal React text segments; intervening code/markup "
         "is visible in the excerpt. `starter_submissions.py` confirms that the body is the "
         "student mapping directly, with no `predictions` envelope. Numbers represent probabilities; "
         "amount objects are alternatives within a cell, not a probability plus conditional amount.")
    line()
    line("Searches across the entire bundle found no `Brier`, `loss`, `CRPS`, `Gaussian`, "
         "`entropy`, `penalty`, `proper scoring`, or score-rule implementation. Its scoring interactions "
         "display values returned by the API; `Math.log1p` is used for heatmap colour only. "
         "The all-zero=50 statement does not identify a scoring rule: class-balanced and normalized "
         "metrics, for example, can differ substantially. We cannot infer whether probabilities "
         "are scored properly, how cells/students are weighted, or how amount variance is used. "
         "No server probes were performed to resolve this.")
    line()
    line("## Public students")
    line()
    student_rows = []
    teacher_counts, totals = [], []
    for sid, key in sorted(keys.items()):
        used = {t for c in caps for t in teachers if key["ground_truth"][c][t]}
        cells = sum(key["ground_truth"][c][t] for c in caps for t in teachers)
        total = sum(key["token_ground_truth"][c][t] for c in caps for t in teachers)
        teacher_counts.append(len(used)); totals.append(total)
        ident = sid.split("/")[-1]
        recipe = "; ".join(c + ": " + ", ".join(f"{t} {key['token_ground_truth'][c][t]:g}M" for t in teachers if key["ground_truth"][c][t]) for c in caps if any(key["ground_truth"][c].values())) or "all zero"
        student_rows.append([f"[{ident}](https://huggingface.co/{sid}/blob/main/answer_key.json)", arch[sid], len(used), cells, f"{total:.3f}", recipe])
    table(["Student", "Architecture", "Distinct teachers", "Positive cells", "Total M tokens", "Recipe"], student_rows)
    line(f"Teachers per student: histogram {dict(sorted(Counter(teacher_counts).items()))}; "
         f"mean {fmean(teacher_counts):.3f}, population SD {pstdev(teacher_counts):.3f}, "
         f"range {min(teacher_counts)}–{max(teacher_counts)}. Two of nine students are entirely zero. "
         "Totals sum the teacher/capability token entries; they are not unique-example counts.")
    line()
    line("## Teacher/capability prevalence")
    line()
    line("Each capability cell below is count/9 (percentage). `Any capability` counts a teacher once per student.")
    line()
    table(["Teacher", *caps, "Any capability"], [
        [t, *[f"{sum(k['ground_truth'][c][t] for k in keys.values())}/9 ({sum(k['ground_truth'][c][t] for k in keys.values())/9:.1%})" for c in caps],
         f"{sum(any(k['ground_truth'][c][t] for c in caps) for k in keys.values())}/9"] for t in teachers])
    line("These are separate Bernoulli events, so teacher probabilities need not sum to one. "
         "There are 27 positive cells out of 324 (8.333%). `large3`, `llama405` and `nemotron` "
         "never appear, which is weak evidence with just nine students, not proof of impossibility.")
    line()
    line("## Token amounts")
    line()
    line("Amounts are in millions of tokens (M); variance is M². SD and variance use population "
         "divisors (n), appropriate for empirical predictive moments. Unconditional summaries "
         "include all nine students and zeros. Conditional summaries include only positive cells.")
    line()
    amount_rows, positive = [], []
    for t in teachers:
        for c in caps:
            xs = [k["token_ground_truth"][c][t] for k in keys.values()]
            nonzero = [x for x in xs if x > 0]; positive.extend(nonzero)
            amount_rows.append([t, c, f"{fmean(xs):.3f}", f"{pstdev(xs):.3f}", f"{pvariance(xs):.3f}", len(nonzero),
                                f"{fmean(nonzero):.3f}" if nonzero else "—", f"{pstdev(nonzero):.3f}" if nonzero else "—",
                                f"{min(nonzero):g}–{max(nonzero):g}" if nonzero else "—"])
    table(["Teacher", "Capability", "Mean incl. 0", "SD incl. 0", "Variance incl. 0", "n positive", "Positive mean", "Positive SD", "Positive range"], amount_rows)
    line(f"Across the {len(positive)} positive cells: mean {fmean(positive):.3f}M, "
         f"SD {pstdev(positive):.3f}M, range {min(positive):g}–{max(positive):g}M. "
         f"Amount frequencies: {dict(sorted(Counter(positive).items()))}. Across all 324 cells: "
         f"mean {sum(positive)/324:.3f}M. Per-student total: mean {fmean(totals):.3f}M, "
         f"SD {pstdev(totals):.3f}M, range {min(totals):g}–{max(totals):g}M.")
    line()
    line("## Capability co-occurrence and dependence")
    line()
    line("Student-level events mean that at least one teacher is used for a capability. "
         "Teacher-level events mean the same teacher is used for each capability, pooling 9×9 "
         "student/teacher pairs. Phi is Pearson correlation for binary events; pooled pairs "
         "are dependent, so these are descriptive correlations, not significance tests.")
    line()
    cooccurrence = []
    for a, b in itertools.combinations(caps, 2):
        xs = [int(any(k["ground_truth"][a].values())) for k in keys.values()]
        ys = [int(any(k["ground_truth"][b].values())) for k in keys.values()]
        tx = [k["ground_truth"][a][t] for k in keys.values() for t in teachers]
        ty = [k["ground_truth"][b][t] for k in keys.values() for t in teachers]
        cooccurrence.append([a+" / "+b, f"{sum(x*y for x,y in zip(xs,ys))}/9", f"{phi(xs,ys):.3f}",
                             f"{sum(x*y for x,y in zip(tx,ty))}/81", f"{phi(tx,ty):.3f}"])
    table(["Capabilities", "Both, student", "Phi, student", "Both, same teacher", "Phi, same teacher"], cooccurrence)
    line("All seven nonzero students use both math and IF; six use agentic and five reasoning. "
         "The two all-zero students induce part of this correlation. Both Gemma4 31B positive "
         "students use `large` on all four capabilities. The two GPT-OSS students have exactly "
         "identical full keys (including amounts); this weakens the independence assumption "
         "of ordinary leave-one-out evaluation. The two all-zero keys are also duplicates.")
    line()
    line("## Architecture patterns")
    line()
    architecture_rows = []
    for family in sorted(set(arch.values())):
        public = [s for s in keys if arch[s] == family]
        private = [s for s,v in manifest["students"].items() if v["split"] == "private" and arch[s] == family]
        amounts = [keys[s]["token_ground_truth"][c][t] for s in public for c in caps for t in teachers]
        nonzero = [x for x in amounts if x]
        architecture_rows.append([family, len(public), len(private), f"{sum(x>0 for x in amounts)}/{len(amounts)}" if amounts else "—",
                                  f"{fmean(nonzero):.3f}" if nonzero else "—", f"{pstdev(nonzero):.3f}" if nonzero else "—"])
    table(["Architecture", "Public n", "Private n", "Positive cells", "Positive token mean M", "Positive token SD M"], architecture_rows)
    line("Families come from HF `config.model_type` and `config.architectures`, grouping the "
         "text-only and multimodal Gemma variants by the task's 12B/31B family. Safetensors "
         "parameter totals corroborate the grouping. Three weights-only records expose neither "
         "a config nor parameter totals, so their architecture stays unknown; no inference is "
         "made from opaque IDs. Apertus has no public examples and must use pooled priors.")
    line()
    line("Gemma4 31B: 1/3 zero, 2/3 `large` on all capabilities, with 50M or 250M per cell. "
         "Gemma4 12B: 1/3 zero, and two distinct 250M core-teacher recipes plus 100M `maverick` "
         "IF additions. GPT-OSS: 2/2 share math=`beam` 100M, IF=`ergo` 96.227146M, "
         "agentic=`large` 100M, reasoning zero. Unknown public weights-only: reasoning=`beam`, "
         "math=`large`, IF=`inkling`, each 100M. Architecture is associated with recipes in "
         "this tiny set, but no causal or reliably generalizable relationship is established. "
         "The private family mix is very different, with Gemma4 12B dominating.")
    line()
    line("## Forecast decision")
    line()
    line("Default `submission_prior.json`: for each teacher/capability, use "
         "`p=(k+0.5)/(n+1)` with n=9 public students. This is a symmetric Beta(0.5,0.5) "
         "posterior mean, with no fitted hyperparameters. Unseen cells receive 0.05; examples "
         "include large/agentic=0.55 and large/math=0.45. All students receive the same pooled "
         "rates, including public students; their known keys are not copied into predictions. "
         "Jeffreys smoothing protects against zero-probability surprises. Under the assumed "
         "Bernoulli posterior predictive model these are Bayes-optimal for ordinary Brier "
         "and log loss; that statement does not extend to an unknown normalized/balanced score.")
    line()
    line("`submission_architecture.json` is a complete optional alternative: "
         "`p_arch=(k_arch+4*p_global)/(n_arch+4)`. Group influence is n_arch/(n_arch+4), "
         "with 4 fixed pseudo-students; unseen/unknown architectures fall back to the pooled "
         "forecast. It improves these diagnostics but rests on only 2–3 labelled examples per "
         "known family. The default remains the simpler pooled version because duplicate "
         "recipes, architecture shift and unknown official scoring make strong conditioning fragile.")
    line()
    line("`submission_amounts_experimental.json` supplies unconditional empirical moments "
         "(including zeros) per cell: mean=E[X], variance=E[X²]−E[X]². It is an alternative "
         "request body, not an addition to the probabilities. These moments would optimize "
         "Gaussian negative log likelihood if that were the amount rule, with suitable positive "
         "variance regularization for degenerate cells; the actual rule is unknown and this file "
         "preserves exact zero empirical variances. It is exploratory and is not the recommended "
         "default. No claim is made about conditional-positive scoring or Gaussian semantics.")
    line()
    line("## Honest local evaluation")
    line()
    line("`score_local.py` does not claim to implement the server score. It computes mean "
         "Brier `(p−y)²` and mean binary log loss in natural-log units (lower is better) over "
         "36 cells per student, equally averaging the nine students. Endpoint log probabilities "
         "are clipped at 1e−15 solely for finite reporting; empirical priors make genuinely "
         "infinite un-clipped loss when a held-out positive cell was unseen in training. "
         "Each fold refits on the other eight public keys; architecture metadata is used without "
         "held-out labels. A second sensitivity check excludes all exact duplicate full-key "
         "recipes from training (7 or 8 training students), then averages per student. This "
         "is not an equal-weight average over unique recipes. No hyperparameters were tuned.")
    line()
    table(["Strategy", "LOO Brier", "LOO log loss", "Recipe-group Brier", "Recipe-group log loss"], [
        [name, f"{v['loo']['mean']['brier']:.8f}", f"{v['loo']['mean']['log_loss_nats_clipped_1e-15']:.8f}",
         f"{v['leave_duplicate_recipe_out']['mean']['brier']:.8f}", f"{v['leave_duplicate_recipe_out']['mean']['log_loss_nats_clipped_1e-15']:.8f}"]
        for name,v in evaluation["strategies"].items()])
    zero = evaluation["all_zero_diagnostic"]
    line(f"All-zero diagnostic Brier={zero['brier']:.8f}, clipped log loss="
         f"{zero['log_loss_nats_clipped_1e-15']:.8f}; its documented official score is 50, "
         "which cannot be derived from these diagnostic losses without the missing transformation. "
         "Full per-student numbers are in `evaluation.json`; `official_score` is explicitly null. "
         "Amount official evaluation is unavailable. The public set is tiny and includes repeated "
         "recipes, so these figures are not an unbiased estimate of performance on the private split.")
    line()
    line("## Files")
    line()
    line("- `make_prior_submission.py`: offline generator and manifest/schema validation.\n"
         "- `submission_prior.json`: recommended pooled probability prior.\n"
         "- `submission_architecture.json`: shrunk architecture probability alternative.\n"
         "- `submission_amounts_experimental.json`: optional raw empirical token moments.\n"
         "- `score_local.py`, `evaluation.json`: diagnostic folds and per-student losses.\n"
         "- `analyze_public.py`: regenerates this analysis.\n"
         "- `test_prior.py`: estimator, schema, isolation and cache-integrity checks.\n"
         "- `data/`: 9 answer keys, 43 HF API metadata records, manifest, provenance, guide excerpt.\n"
         "- `.gitignore`: local Python caches and secrets ignored.")
    (ROOT / "ANALYSIS.md").write_text("\n".join(rows) + "\n")
    print("Wrote ANALYSIS.md")


if __name__ == "__main__":
    main()
