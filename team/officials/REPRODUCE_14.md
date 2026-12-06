AI-assisted: prepared by Codex for Felix Krueckel; not yet reviewed by Felix.

# Queued prompted-Opus comparison baseline

As of18:13, this is **queued for18:20:12, not yet an official result**. The coordinator/ATLAS own the later result update. Candidate SHA256: `df9584de5062ac3869fd2f80427c001f16fb8d1a2cbf3cbd8127d01ce4d4b9f0`.

Offline byte-exact replay, no API calls or labels:

```sh
python3 officials/reproduce_14.py /tmp/prompted.json
```

The retained input contains36 cached already-shrunk probability dictionaries,7 fixed synthetic-prior fallbacks and the43 starter paths. It contains no student/teacher text, rationales, labels or credentials. The script asserts the exact archived SHA256. This is a cached-probability reconstruction; the original node producer is retained as `node_ops/b1_node_results.py`, not claimed as a newly recovered historical command.

The frozen method is `anthropic/claude-opus-5.5`, V4 permuted/pairwise prompting, same-probe references,k4,four labelled synthetic demonstrations, three full forecasts plus pairwise pass. Model/prompt/shrinkage selection used synthetic development only; inference reads one target checkpoint's K1 answers on40 prompts. Probabilities were shrunk .25 toward the fixed synthetic incidence prior. Missing model forecasts use that same prior. Two public controls serialize as`{}`.

The original archived dev comparison reports62.3748 vs global prior63.1317 on all seven ordinary dev students; no new score was requested by ops. This is a descriptive comparison baseline, not a promoted dev winner. Latest validator passes0errors with1 inherited warning: de732cc1 is predicted although the earlier regular entry treated it as a control. That is deliberate own-output coverage, not a new override. The older baseline report's PASS0/0 used an earlier checker.
