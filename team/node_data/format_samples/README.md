# Tokenizer and scorer format samples

Exported read-only from the node at 2026-12-05 22:56 UTC for Anna's format audit. No labels, secrets or weights.

Five students: d0f25bd6 (Gemma4 12B), 5ea7dcfd (gpt-oss), 62760775 (Apertus), 9a2b75d6 (weights-only Llama70B), 13b7febb (private Gemma4 31B, replacing the lockbox example).

Each folder contains three original cond=none generation rows, tokenizer_config.json, chat_template.jinja, and decoded prefix/completion from one identical large teacher row, cap1300, mode always. rendered.json includes the literal native style, automatic force-style resolution, and explicit force-style think rendering. Scorer: lineage/src_anna/score_likelihood_latest.py (Anna's latest force-style interface).

The paper_b source generations DO NOT contain a raw field. They are preserved verbatim; raw strings cannot be recovered exactly from answer/reasoning. No synthetic raw text was invented. Fresh gen_think.py outputs preserve raw and are queued separately.

Native/automatic: Gemma4=gemma4/gemma4, gpt-oss=harmony/harmony, Apertus=apertus/apertus, Llama=none/think.
