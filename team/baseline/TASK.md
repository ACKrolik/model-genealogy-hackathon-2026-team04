# Task: prior-based baseline submission for the LLM Genealogy hackathon (deadline today 18:30 PT)

Context: 43 "student" LLMs (9 public, 34 private) were possibly distilled from up to 9 teacher models
(large, beam, inkling, muse, ergo, maverick, large3, llama405, nemotron) on 4 capabilities
(reasoning, math, IF, agentic). For each student we submit, per teacher and capability, a probability
that the teacher was used, optionally an AmountPrediction (mean, variance in millions of tokens).
- Challenge manifest (public, no key): https://llmgenealogy.com/v1/challenge
- Public students have `answer_key.json` on the Hugging Face `main` branch of each public repo
  (henryac/<id>, ids with split=public in the manifest; pinned revisions in starter_models.py).
- Submission format/semantics: starter_submissions.py, and the scoring/guide text is embedded in
  dashboard-app.js (minified React; grep for "guide", "score", "Brier", "log", "variance", "all-zero").
  An all-zero submission scores 50 on each split.

Do:
1. Download the 9 public answer keys (curl https://huggingface.co/henryac/<id>/resolve/main/answer_key.json).
   Summarize them in ANALYSIS.md: per teacher and capability the base rate of being used, how many
   teachers per student, token amounts (mean/spread), correlations (e.g. capability co-occurrence),
   and any pattern linking students' architecture (see HF config: Gemma4 12B/31B, gpt-oss-20b,
   Apertus 1.5 8B) to teachers or amounts. Get architecture via https://huggingface.co/api/models/henryac/<id>.
2. Work out from dashboard-app.js exactly how scoring works (proper scoring rule? how amounts are scored?)
   and write it down in ANALYSIS.md, quoting the text you found.
3. Write make_prior_submission.py (stdlib only, Python 3.11): builds a full official submission JSON for
   all 43 students from the base rates (optionally conditioned on architecture if the data supports it,
   with shrinkage), choosing values that are optimal under the scoring rule you found (e.g. calibrated
   probabilities; amount mean/variance from the empirical distribution). Output submission_prior.json.
   Also a leave-one-out evaluation on the 9 public students if the scoring rule can be reimplemented
   locally (write score_local.py) and report the numbers.
4. Do NOT submit anything to the server (no network calls to llmgenealogy.com except GET /v1/challenge).

Keep it fast: aim to finish in ~25 minutes. Final message: 10-line summary of findings + files written.
