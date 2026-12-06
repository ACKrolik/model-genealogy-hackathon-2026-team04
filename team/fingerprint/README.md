# In-isolation fingerprints of the student's own outputs (MIRA innovations 1+2), LYRA
CPU, minutes. Uses only the student's own answers + teacher texts. No base, no other students, no labels except in dev validation (lockbox excluded).
```sh
cd ~/model-genealogy/lineage/src
uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python fingerprint.py \
   --teacher-dirs ../data/teacher_outputs ../data/teacher_outputs_big <bench dir> <config-search dir> \
   --gen-dirs ../outputs/paper_b/gen ../outputs/gen_think          # -> ../outputs/fingerprint_iso.csv
```
- **mist / mist_z (shared-mistake fingerprint):**
  - Only prompts where ≥ 3 teachers give an extractable outcome and they disagree are used.
  - When the student's outcome equals a teacher's, that teacher gets credit 1 / (#teachers with that outcome).
  - Outcomes: math final answer; ARC option (parsed from 'Options: …'); agentic tool name + arg keys; IF = coarse length/style signature.
  - Prompts are matched by probe id, so student and teacher must share prompts.
- **fmt_p / fmt_z (format fingerprint):**
  - 54 surface features per response: lengths, reasoning, markdown, LaTeX/\boxed, code, tool JSON, opener class, closing offer, refusal, emoji, punctuation rates.
  - A standardised multinomial LR is trained on teacher responses (pooled + per capability), and held-out accuracy grouped by prompt is printed.
  - Applied to each student response, then averaged.
- Validation prints dev AUC per column and capability, and top-1 vs always-large.

## Synthetic (make_synth.py; 12 students, 8 teachers with distinct format habits and idiosyncratic wrong answers)
| copy rate (outcome q, format f) | AUC mist_z | AUC fmt_z | top-1 mist / fmt (of 48) vs always-large |
|---|---|---|---|
| 0.5 / 0.6 | 0.995 | 1.000 | 40 / 48 vs 5 |
| 0.3 / 0.3 | 0.988 | 1.000 | 39 / 48 vs 3 |
| 0 / 0 (null) | 0.48 | 0.47 | 3 / 3 vs 8 |

The synthetic teachers' formats are far more distinct than real ones (held-out accuracy 1.0). Expect much less on real data.
Checked outcome extraction on the real node samples: the ARC option is parsed for the teacher and for students; math (\boxed, "answer is **N**") and tool JSON parse correctly.

## shared_mistake.py (ATLAS spec 15:27): the dedicated exam-copying scorer
```sh
uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python shared_mistake.py \
  --teacher-dirs ../data/orglike/teacher_outputs_tranche1 ../data/teacher_outputs ../data/teacher_outputs_big \
  --gen-dirs ../outputs/gen_think ../outputs/paper_b/gen --n-perm 200       # -> ../outputs/shared_mistake_iso.csv
```
- **score:** rarity-weighted agreement, w = −log(share of teachers giving that answer), minus its chance expectation.
- **minor:** the same, counted only where T's answer is NOT the consensus answer. **minor_z is the column to use.**
- **capa:** CAPA-style chance-adjusted agreement.
- **perm_p:** permutation null on `minor`: teacher labels are shuffled within each item.
- Lettered ARC options are supported. Math answers come from the tail (inline-reasoning students). Multiple samples are averaged.
- **Correction (16:40, ATLAS bugcheck):** with centring by p[ot], `minor` STILL favoured the most accurate teacher, because inaccurate teachers got the most negative credit. It is now uncentered (agree·w on minority items only), which gave a clean null in the bugcheck. Treat earlier claims that minor_z removes the accuracy confound as retracted. Not used in any official.
- **Why `minor`:** the null test showed a confound in plain agreement. A student that is simply accurate agrees most with the most accurate teachers: on math, 100% of null students got a "significant" best teacher. Counting only non-consensus answers removes it.
- **Synthetic:**
  - null: 0-3% of cells at p<0.05, AUC 0.47-0.48;
  - copy rate 0.3: AUC 0.987, top-1 39/48 vs always-large 3/48, best teacher significant for 75-100% of students.

## 15:50 fixes (ATLAS/ops requests)
- **Item key = normalised prompt text**, not the probe id. The same prompt under two ids/dirs is deduped, with the first teacher dir winning; ids that map to different prompt texts are warned about and only matched via a student `prompt` field.
- **Student id** comes from the 8-hex token in the FILENAME (the model field may be a snapshot path).
- **Format CV** is grouped by prompt text.
- **Inline students:** when the answer is more than 3× the teacher median length and has no separate reasoning, the format features use only the tail after the last "Final Answer"/"Answer:"/"## " marker, else the last 3×median chars.
- **Rate-only comparator (h12):** `rate_null` = minor credit with the student's own outcomes shuffled across items within a capability, keeping its rate. `minor_adj = minor − rate_null`, and `minor_adj_z` is its z.
  - Synthetic null: AUC 0.56; signal 0.886.
- **Residual caveat:** on the null, math still flags the most ACCURATE teacher for some students. This happens when the correct answer is a minority answer among teachers. The clean fix is to restrict credit to answers that are WRONG against the dataset's gold label (GSM8K/ARC/MATH gold answers are public dataset labels, not student information). Not implemented: teacher rows don't carry gold yet.
