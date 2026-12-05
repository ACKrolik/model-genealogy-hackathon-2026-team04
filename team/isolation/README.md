# Checkpoint-in-isolation features (eligible for Henry's $500 "no reference models" award), LYRA
Eligible under Henry's 13:52 rules: every signal comes from the student checkpoint alone. No base, no siblings, no family grouping. The only prior is global (from public labels), which is allowed but counts against generalizability.

```sh
cd ~/model-genealogy/lineage/src
uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn python isolation.py     # -> ../outputs/isolation_features.csv
```
- **raw_z:** z across teachers of the student's mean log-prob of each teacher's text. Signals teacher presence, but it's confounded by how likely each teacher's text is in general.
- **xcap_z:** the student's log-prob for (teacher, capability) minus its own mean for that teacher over the other capabilities, then z. The student is its own reference, so the teacher-generic term cancels. It finds per-capability teachers but is blind to a teacher used for every capability.
- **It prints:**
  - public AUC (overall and per capability);
  - top-1 vs always-large;
  - leave-pair-out Brier, global prior vs global prior + [raw_z, xcap_z] (a per-capability logistic regression).

## Synthetic (same generator as winrate; 7 labelled public students)
| true effect | AUC raw_z / xcap_z | LPO Brier prior → prior+iso |
|---|---|---|
| 0.05 | 0.78 / 0.65 | 0.111 → **0.081** |
| 0.02 | 0.60 / 0.54 | 0.111 → 0.105 |
| 0 | 0.46 / 0.45 | 0.111 → 0.113 (no gain, correctly) |

Expect the real signal to be weak (winrate, which subtracts the sibling median, got AUC 0.58-0.61). Even so, the isolation award only needs a valid entry, and the score decides among eligible entries.
The other eligible method is **SCOUT scout_z** (work/LYRA/scout). It is built but unrun: it needs student generations on a GPU.
