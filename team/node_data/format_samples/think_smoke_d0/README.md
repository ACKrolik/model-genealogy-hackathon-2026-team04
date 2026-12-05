# Reasoning-on GPU smoke: d0f25bd6

Actual run 2026-12-05 23:00–23:03 UTC. gen_think.py a53b858, Gemma4 native enable_thinking=True, greedy, four prompts (one/capability), max_tokens2048, skip_special_tokens=False. Exact raw retained.

Corrected result: 0/4 outputs contain a native thought channel, 0/4 truncated, 0/4 empty answers. All four terminate normally and supply ordinary inline answers. This is descriptive coverage, no dev score claim.

The original script printed 100% traces and 100% empty answers because split(raw, style) unconditionally assigned all unseparated raw text to reasoning. That number is INVALID. The corrected file assigns native unmarked text to answer, and trace_present=False; raw is unchanged. Native explicit but unclosed thought channels should still be treated as reasoning.
