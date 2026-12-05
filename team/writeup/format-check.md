# Format check: how we SCORE teacher text vs how students EMIT (LYRA, 15:25)
Source: felix-repo/node_data/format_samples (scorer = score_likelihood_latest.py, mode always, 1 'large' row; 3 paper_b cond=none generations per student, with text truncated at 300/700 chars in the export).

| Family (sample) | We score as | Student emits (paper_b) | Verdict |
|---|---|---|---|
| Gemma4 31B (13b7febb) | system `<\|think\|>` turn → `<\|turn>model\n<\|channel>thought\n` + R + `<channel\|>` + A | reasoning present in all 3 samples (rlen 342-548 tokens) + separate answer | **MATCH** |
| gpt-oss (5ea7dcfd) | harmony: analysis `<\|message\|>` R `<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>` A; "Reasoning: medium" system | analysis + final in all 3 (rlen 191-262) | **MATCH** |
| Apertus (62760775) | `Deliberation: enabled`; `<\|inner_prefix\|>` R `<\|inner_suffix\|>` A | reasoning in all 3; **2/3 never reach an answer** (ntok 500 = the gen cap, noans=True) | format **MATCH**; the generation cap truncates (gen_think uses 2048) |
| **Gemma4 12B (d0f25bd6)** | same thought-channel format as 31B | **rlen 0 in all 3**: no thought channel at all. The reasoning is written inline in the answer as Llama-style "## Step 1: …" | **LIKELY MISMATCH**: we put teacher reasoning in a channel this student never uses. Need the paper_b gen config: was enable_thinking on? If it was on and the student still skipped the channel, the 12B students were trained with reasoning inline |
| **Llama-70B weights-only (9a2b75d6)** | template has no think slot; auto mode wraps the teacher R in literal `<think>\n … \n</think>\n\n` | rlen 0: it writes its reasoning as plain text straight after the assistant header, with no `<think>` tags ("The user is asking … Need answer … Need think …") | **MISMATCH**: the tag tokens and boundary are scored but never emitted. Score R + "\n\n" + A inline, with no tags |

## What would hurt 'large'
- The reasoning-style evidence points TO large: 13b7febb sample 2 ("We need answer MCQ. Need think carefully. User asks: …"), 62760775 sample 0 ("We need answer multiple choice. Need think carefully. User asks: …") and 9a2b75d6 ("Need answer … Need think") all echo the large teacher's reasoning style ("We need answer MCQ. Need reason. User asks: …").
- So large's signal lives in the **reasoning text**. Any format that scores that reasoning in a slot the student doesn't use (12B thought channel, Llama `<think>` tags) dilutes exactly large's signal.
- Also note the paper_b gens are **sampled** (s = 0..2 per prompt, different outputs), not greedy.

## Recommendation (isolation-eligible, decided from the student's OWN output)
- Rule: score teacher text in the format the student itself emits.
  1. Generate a few answers.
  2. If the student uses its native reasoning slot (rlen > 0), score teacher R in that slot.
  3. Otherwise score R + "\n\n" + A inline after the plain generation prompt (thinking off, no tags).
- Test on DEV students only: Gemma-12B d0f25bd6/378bfb1c, and fe289b95 for Llama. Compare the true-teacher rank and AUC under native vs inline.
