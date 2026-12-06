# team/synth: node-only code behind officials #7, #8, #9 and isolation v3

Scripts only (no outputs or data), copied from the scoring node at the 17:0x PT repo sync. The layout mirrors the node's
`~/model-genealogy/lineage/`: `outputs/synth/*.py` -> `lineage/outputs/synth/`, `src_anna/` -> `lineage/src_anna/`,
`hyp/h12/` -> `lineage/hyp/h12/`. To replay, copy these folders back into `lineage/` and follow
`team/officials/REPRODUCE_07.md`, `REPRODUCE_08.md` and `REPRODUCE_09.md`. They also need the archived `outputs/`
data, which is not published.

sha256 of the #7 entry points (they match REPRODUCE_07):
61ecdd6ff2c0a4295631e10a2f70c4bcd9c93363ffe017e342c0356e674010f1  outputs/synth/build_candidate_clean.py
578a43dc92b644c921ab6117a54517807008546b4d9906975bb70f65f95b497e  outputs/synth/evaluate_transfer_clean.py
