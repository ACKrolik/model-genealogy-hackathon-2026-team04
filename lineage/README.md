# Model Genealogy: distillation attribution

Predict, for each student model, which candidate teacher models it was distilled from, and which capability each teacher contributed (reasoning, instruction following, agentic, math). Optionally estimate how many tokens were distilled.

## Core idea
Every teacher is open-weight, and we have each student's weights, so we can score exact log-probabilities.
For each student S, teacher T and prompt category c:

    lift(S, T, c) = mean_logprob_S(T's outputs on c) - mean_logprob_base(S)(T's outputs on c)

A distilled student finds its teacher's text unusually likely compared with its own base model. Subtracting the base model removes what the student already learned in pretraining.

## Pipeline
    pip install -r requirements.txt
    # 1. fill in config.yaml (students, teachers, bases, answer-key path)
    python src/inventory.py            # -> outputs/inventory.csv (arch, tokenizer, template, guessed base)
    python src/probes.py               # -> data/probes.jsonl (N per category)
    python src/gen_teachers.py         # -> data/teacher_outputs/<teacher>.jsonl (vLLM or OpenRouter)
    python src/score_lift.py           # -> outputs/logprobs.parquet (per model x teacher x prompt)
    python src/prefill.py              # optional -> outputs/prefill.parquet
    python src/fit.py                  # eval on public key, writes outputs/submission.*

Everything is cached, so you can re-run any step on its own.

See MANIFEST.md for the submission manifest the participant agreement requires.
