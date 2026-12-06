> **CORRECTION 13:55 (Henry 13:52, $500 "checkpoints in isolation" award):** only signals computed from each checkpoint ALONE qualify; "your reference model has to be derived from the student of interest", and grouping students into families by metadata does not qualify. So the sibling contrast `cc` (and `oof`, cohort, family priors) does NOT qualify for that award, even though it needs no BASE model. In the writeup, call cc "base-free (sibling-referenced)", not "reference-free". The qualifying path is `make_submission.py --isolation` (below).
>
> **`--isolation` mode:** per student, only its OWN mean log-prob on each teacher's text (z'd across teachers within the student) and the same divided by the text's zlib bits/char (Carlini et al. 2021 zlib ratio; a property of the text, not of any model), plus ONE global prior from the public labels (Henry: allowed, but it costs generalizability). No families, no siblings, no base, no cohort, no de732cc1 control call (that used a reference checkpoint), no fallback file. Only the two labelled public controls are {}.

# Reference-free sibling contrast: NOVA, 13:0x PT

Raw material for the writeup (Anna writes the final text).

## Claim
The family-centred contrast (`cc`) needs no base or reference model. It uses only the student models' own log-probs on the teachers' texts.

Let A_X(t, c) be the mean per-token log-prob that model X assigns to teacher t's text in capability c. With a base B:

    lift_S(t,c) = A_S(t,c) - A_B(t,c)
    cc_S(t,c)   = lift_S(t,c) - mean_{j in siblings(S)} lift_j(t,c)
                = A_S(t,c) - mean_j A_j(t,c)        (A_B(t,c) cancels: it is the same for every sibling)

So `cc` is a contrast between students fine-tuned from the same base: "which teacher's text does THIS student find more likely than its siblings do?" Everything every sibling learned (the chat format, generic instruction tuning, a teacher they all share) cancels out.

## Implementation
- `make_submission.py --reference-free`: drops every row whose model is a base, reference model or control before any feature is built, so those rows are never read. Features are then computed from the RAW student log-probs A_S.
  - `cc` = z of (A_S - leave-self-out sibling mean) across teachers within (student, capability)
  - `rk` = the teacher's percentile rank by cc within (student, capability)
  - `z` = raw student log-prob, z'd across teachers (a reference-free "plain likelihood" baseline; NOT the same as base-subtracted lift)
  - `res` = OLS residual of the student's raw log-prob vector on its siblings' mean vector (reference-free, but NOT numerically equal to the base-subtracted `res`)
- `--verify-reference-free` prints the numerical identity check. Synthetic data, 37-38 students x 8 teachers, including a student missing one teacher:

      cc   max |base - reference-free| = 1.8e-14  IDENTICAL
      rk   max |base - reference-free| = 0         IDENTICAL
      res  differs (expected)   z  differs (expected)

- Scoring still needs the teacher texts and the students. Nothing else is needed: no base checkpoint and no organizer-provided reference. The family prior is computed from the public answer key, not from a model.

## Limits (say these in the writeup)
1. It needs siblings: at least 2 scored non-control students per family. Every family here qualifies: Gemma4 12B has 21 non-control students, Gemma4 31B 7, gpt-oss 5, Apertus 5. A student with no scored sibling falls back to its raw log-probs, and this is logged.
2. It can't see a teacher shared by EVERY sibling in a family, because that teacher's signal cancels along with the base. Example: if all gpt-oss students learned agentic from `large` (both public gpt-oss students did), cc carries no evidence for it. The family prior covers this case; it's a feature in every set.
3. The contrast is relative. A student scores high for teacher t only compared with its siblings, so in a family where most students used t, a student that also used t looks average. Again the prior supplies the base rate.
4. The 31B public pair (fc7a68f0, d3b3835d) is held out together in validation, but the private 31B students' contrasts include them as siblings, and each of the two is a sibling of the other. With few siblings, the contrast is noisy.
5. The weights-only students (fe289b95, 9a2b75d6, fb32c437) need a loader (`--local-dir`) before they can be contrasted. Until then they get the official fallback predictions.

## Why this matters for judging
Henry (12:46): "not using a reference model would be a big plus". The node's first real result also points the same way: plain lift vs the base found the true top-1 teacher in only 2 of 24 cells, while the sibling contrast got 8 of 8 differing cells right. So the reference-free contrast is the stronger signal, not a weaker workaround.
