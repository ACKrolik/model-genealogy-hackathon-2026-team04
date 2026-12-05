# Team and method

Team members: Anna Krolik, Felix Krueckel, Phan Linh, Akshat Tandon, Allison Zhuang

## Idea
Reference-based distillation detection (following Rawat et al., arXiv 2607.09692). A student distilled from teacher T assigns
higher likelihood to T's outputs than its pre-distillation reference checkpoint does. For each student S, teacher T and capability c we compute

    lift(S,T,c) = mean log p_S(T's response | prompt) - mean log p_ref(S)(T's response | prompt)

over probe prompts in category c (reasoning, math, IF, agentic). The reference is the untouched base checkpoint of S's family:
the public all-zero Gemma4 controls for the Gemma4 families, gpt-oss-20b, and Apertus 1.5 8B.
We standardize lift across teachers for each student, add prefill style-shift features (the talk's method), and fit a logistic model per cell on the 9 public answer keys, validated by leaving one student out.
Token amounts are regressed from the size of the lift using the public token_ground_truth values (50/96/100/250M).

## Reproduce
- Code commit and exact command: see RUN_ON_NODE.md
- Model IDs and commit revisions: pinned in genealogy/models.py (synced into config.yaml)
- Probe data: GSM8K test, IFEval, ARC-Challenge, xLAM function-calling (first 50 of each); teacher outputs via OpenRouter at temperature 0
- Random seeds: greedy decoding
- Hardware, runtime, cost: team node (H100s); OpenRouter about $X

## Results and limitations
(fill in: public AUC for lift alone vs. the ensemble, per-capability AUC, dry-run scores)
