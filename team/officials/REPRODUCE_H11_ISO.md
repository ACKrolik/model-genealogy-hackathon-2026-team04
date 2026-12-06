AI-assisted: prepared by Codex for Felix Krueckel; not yet reviewed by Felix.

# Frozen h11 K1 isolation candidate (build only)

`cand_h11_style_iso.json`, SHA256 `5925b007a252faba09c206223ba6d93cf68fcda15a2906cf1e4cc0ae086f64b8`, packages the already evaluated global-prior style-card method, not the older regular-track `cand_h11_style.json`.

Node commands from `lineage/` (API key is already stored privately; never commit it):

```sh
python src_anna/ops_h11_missing_infer.py
uv run --locked --offline --with pyyaml,pandas,pyarrow,scikit-learn python src_anna/ops_h11_build_iso.py
uv run --locked --offline --with pyyaml python tools/check_submission_ops_latest.py outputs/official/cand_h11_style_iso.json --isolation --prev outputs/official/o4_liftcc_reffree.json
```

The first command fills only the three previously missing checkpoint caches (120 texts, K1). It uses the original `hyp/h11/judge.py` with fixed teacher cards, model `gpt-6.1-sol`, system prompt, excerpt rules, recorded reasoning and repair policy. The original 40-checkpoint cache is `students_all_frozen_dev.json`, SHA256 `07c54cf1ad341f8b493a7ceb1a6cc3e1bc1740d10c478302df1a55f46bb1548f`. The latest `students_all.json` has 55 row-serialization differences and failed the digest guard; it was not substituted for frozen dev. All 43 checkpoints have 40 cached posterior rows (10 per capability), including the three weights-only checkpoints. No missing-checkpoint fallback is used.

The builder takes each checkpoint's own per-capability mean teacher probability, clips at .002, logs, and standardizes across the eight teachers within that checkpoint/capability. It applies the archived global public-dev incidence prior and inner-selected per-capability logit overlay: reasoning `(floor=0,beta=1)`, math `(0,2)`, IF `(.03,.5)`, agentic `(0,0)`. No #4 values, family, sibling, cohort or reference-model features enter. The two required public controls serialize as `{}` after uniform prediction; ordinary controls were scored in the historical dev evaluation.

Historical held-out nested dev LOO: **68.2969497568 vs 63.1306648576**, all seven students, twins grouped. The builder replays all six outer prediction dictionaries and inner/full-fit choices exactly, without scoring calls. Full dev digest is `879e9afcb59f5a246b93aad5932564c429b925e641322fe499c50563aa5dcfe4`. Earlier exploratory method-family selection is not validated by this nesting. The calibration objective was cell Brier; teacher-max Brier improves but pooled cell Brier worsens. Mandatory production control overrides are not part of this score.

Frozen synthetic raw-feature diagnostics (24 students, 22 recipe groups, four fixed probes/capability): capability-cell AUC .7239, teacher-presence AUC .5948, top1 32/71. This is not a matched calibrated-candidate evaluation. Ops made no lockbox or official call. Referee/official actions remain the coordinator's responsibility.

Cached posterior inputs (no raw generations), manifests and original dev predictions are archived in `writeup/data/h11_iso/`. Exact source is in `node_ops/h11*`. The builder refuses to overwrite the candidate. Original raw generations and fixed cards remain on the node; their hashes are retained for provenance. Independent audit is archived separately when complete.

Independent audit is complete: [AUDIT_h11_iso.md](AUDIT_h11_iso.md), scoped CONFIRMED. Candidate changes 665 probability cells across 41 checkpoints versus official #4; exact diff retained beside the candidate. Validation PASS: zero errors, zero warnings. No referee look was performed by ops.

Final outcome: **NOT SUBMITTED; lockbox-vetoed.** The coordinator reported a single lockbox referee score of53.01 (rounded) and withdrew the candidate. The file remained frozen. No official call was made and no probability changed after that readout. See `cand_h11_style_iso.status.json`.
