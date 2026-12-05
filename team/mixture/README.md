# Base-free sibling mixture (PREREG Addendum 3), LYRA
Reference-free: no base model is used anywhere. Pre-declared in PREREG.md Addendum 3 (13:13 PT) before this code existed.

## Node command (CPU, seconds)
```sh
cd ~/model-genealogy/lineage/src
W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn"
$W python mixture.py            # defaults: --lp ../outputs/logprobs_always.parquet --cohort ../outputs/cohort --exclude de732cc1
```
- Output: `../outputs/mixture_features.csv` [student, family, unit, teacher, category, x, z_sib, p_mix, n_units, method]. NOVA can join it as a feature on (student, teacher, category).
- It prints per-family validation, the PRIMARY Gemma-12B line, and **GATE: GO/NO-GO** (p_mix Brier < leave-out family-prior Brier, with zero-below 0.1).
- Twin collapse needs `outputs/cohort/sim_<family>.csv`. Without it, a warning is printed and no units are collapsed.

## Method
For each family and capability, take the student x teacher matrix of mean log-probs and double-centre it:
- subtracting the student's row mean removes its generic fine-tune level;
- subtracting the teacher's column mean removes how likely the teacher's text is in general.

Then z-score across siblings and fit a 2-Gaussian mixture per teacher (shared variance; Beta(1,3) prior on the weight; high-mean component ≥ null component). p_mix is the posterior of the high component. Families with fewer than 6 units (Apertus 4, gpt-oss 5) use sigmoid(2(z−1.5)) instead of EM.

## Synthetic tests (`make_synth.py <root> <delta>`)
| planted effect δ (noise sd 0.05/prompt) | primary AUC mix / prior | primary Brier mix / prior | gate |
|---|---|---|---|
| 0.15 | 1.000 / 0.741 | 0.015 / 0.173 | GO |
| 0.03 | 0.707 / 0.741 | 0.132 / 0.173 | GO |
| 0 (null) | 0.435 / 0.741 | 0.201 / 0.173 | NO-GO |

Twin collapse checked: a planted twin of d0f25bd6 was merged into one unit.

**Caveat:** the leave-out prior for Gemma-12B is weak, because only one 12B public remains when the other is held out (Brier 0.173). So the gate is lenient: at δ=0.03 it says GO even though the mixture's AUC is below the prior's. Also report the secondary all-family line, and consider p_mix as an ensemble feature rather than a replacement.
