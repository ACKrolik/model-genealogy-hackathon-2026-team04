# Exact commands for each official submission (team/officials/COMMANDS.md)
All commands run from `lineage/src` on the team node, with `W="uv run --locked --with pyyaml,pandas,pyarrow,scikit-learn,scipy,requests,tqdm,datasets"` and secrets from `~/.genealogy.env`.

Every official was validated first: `$W python ../tools/check_submission.py <file>` must print PASS, then it was submitted with the official client (`--official --approved-by Anna` in make_submission.py, or the starter's `DistillationPrediction(...).submit(dry_run=False)`).

Times are PT on 2026-12-05. **Status:**
- #7–#13 have their build commands/source retained.
- #2, #3, #5 and #6 have byte-exact offline reconstructions.
- #1 and #4: the original flags were not recovered.

| # | time | file in team/officials/ (sha256/8) | private | exact command | owner |
|---|---|---|---|---|---|
| 1 | 12:03 | family_prior.json (af33a121) | 69.92 | Built by `team/baseline/make_prior_submission.py` (Felix's Codex agent). **Original flags NOT recovered.** | Felix (Codex agent) |
| 2 | 12:35 | family_prior_twin4664_only.json (f7b165ab) | 71.25 | #1 with 4664657d set to the public gpt-oss twin recipe at p=0.9 (3 cells raised, 29 removed). Byte-exact offline RECONSTRUCTION (not the verbatim historical command): `python reproduce_node_edits.py` asserts sha f7b165ab. See [REPRODUCE_NODE_EDITS.md](REPRODUCE_NODE_EDITS.md) | Felix's node agent |
| 3 | 13:05 | twin4664_ctrl_de73.json (8ce4f438) | 72.19 | #2 with de732cc1 → {}. Byte-exact offline RECONSTRUCTION (not the verbatim historical command): `python reproduce_node_edits.py` asserts sha 8ce4f438. See [REPRODUCE_NODE_EDITS.md](REPRODUCE_NODE_EDITS.md) | Felix's node agent |
| 4 | 13:35 | o4_liftcc_reffree.json (c31fc7ac) | 72.91 | **Original flags NOT recovered.** Equivalent with NOVA's code (NOT the verbatim producer): `make_submission.py --reference-free --feature-set lift_cc --zero-below 0 …`. result.json restored | ops (node) |
| 5 | 14:46 | candidate_isolation_v1_rawz.json (a5a49cd7) | 70.77 | Byte-exact offline RECONSTRUCTION (not the verbatim historical command): `python reproduce_node_edits.py` asserts sha a5a49cd7. See [REPRODUCE_NODE_EDITS.md](REPRODUCE_NODE_EDITS.md). Method equivalent with NOVA's code: `make_submission.py --isolation --iso-prior global --feature-set lift` | ops (node) |
| 6 | 15:17 | cand_h1_presence_twinprotect.json (67830a35) | 69.25 | #4 + pooled presence (h1) + exact-twin rule. Byte-exact offline RECONSTRUCTION (not the verbatim historical command): `python reproduce_node_edits.py` asserts sha 67830a35. See [REPRODUCE_NODE_EDITS.md](REPRODUCE_NODE_EDITS.md) | Felix |
| 7 | 15:47 | cand_synth_quick_clean_o4.json (80608403) | 75.130215 | From node `lineage/`: `PYTHONPATH="$PWD/src_anna:$PWD/src" uv run --offline --locked --with pyyaml,pandas,pyarrow,scikit-learn python -u outputs/synth/build_candidate_clean.py --tag quick` (no `--fixed25`). Full build note: [REPRODUCE_07.md](REPRODUCE_07.md). Script sha256 61ecdd6f…10f1. Depends on `evaluate_transfer_clean.py` (sha256 578a43dc…497e), the quick roster with base-disabled features, #4 `o4_liftcc_reffree.json` and `exact_dev_only.json`. **These scripts must be committed for #7 to be reproducible** | Felix |
| 8 | 16:17 | cand_judge_gemma_raw.json (23cd35c3) | 63.19 | Byte-exact replay: `python reproduce_08.py <out.json>` (sha256 c199ceff…; checked with `cmp`), with core `tiny_judge.py` (sha256 7c1f74eb…). The original file was a copy of `outputs/j2/tiny/gemma_raw_n24_43.json`. Build note: [REPRODUCE_08.md](REPRODUCE_08.md) | Felix |
| 9 | ~16:50 | cand_ens_w085.json (27971dea) | 76.11 | ENS_w = 0.85·#7 + 0.15·iso v3 per cell, with #7's overrides (PREREG Addendum 5). Verbatim build command + staging path: [REPRODUCE_09.md](REPRODUCE_09.md); producer `node_ops/ensemble.py` (sha256 f285b984…). **Disclosed deviation:** nested dev +0.447 < the +0.5 bar; Anna's override (prereg c9019e7) | node |
| 10 | ~17:20 | cand_ens_w070.json (eb28781b) | **76.927897 (best through #10)** | Same exact pre-declared ladder build command as #9: [REPRODUCE_09.md](REPRODUCE_09.md); stage `outputs/ensemble/ens_w0.70.json` as `cand_ens_w070.json`. 0.70 × #7 + 0.30 × iso v3, same six protected #7 rows. No refit after #9. | coordinator (submission), ops (build) |
| 11 | 17:55 | cand_ens_w050.json (888b40aa) | **77.598372 (best through #11)** | Same exact pre-declared ladder build command as #9: [REPRODUCE_09.md](REPRODUCE_09.md); stage `outputs/ensemble/ens_w0.50.json` as `cand_ens_w050.json`. 0.50 × #7 + 0.50 × iso v3, same six protected #7 rows; no refit after earlier officials. | coordinator (submission), ops (build) |
| 12 | 18:00 | cand_iso_v3_uniform.json (5dbebcb8) | **75.686499 (isolation)** | Frozen r8-selected V3/floor0, uniform full-roster builder `node_ops/ops_build_iso_v3_uniform.py` (`uv run --locked --offline --with pyyaml,pandas,pyarrow,scikit-learn python src_anna/ops_build_iso_v3_uniform.py` from node `lineage/`); own likelihood + fixed unrelated Qwen gap + MinK++ + TF-IDF. All40 text checkpoints complete,3 weights-only global-prior fallback,2 public-control overrides. [Independent audit](AUDIT_iso_v3.md); cached inputs under `node_ops/iso_v3_inputs/`, frozen nested outputs under `node_ops/r8/`. | coordinator (submission), ops (build) |
| 13 | 18:10 | cand_ens_family.json (b7b5ded9) | 76.007107 | Same exact pre-declared ladder command as #9: [REPRODUCE_09.md](REPRODUCE_09.md); stage `outputs/ensemble/ens_family.json` as `cand_ens_family.json`. Family weights .50 for Gemma31/Apertus/unknown and .85 for Gemma12/GPT-OSS; same six protected #7 rows. Frozen before any blend private score. | coordinator (submission), ops (build) |

The `.result.json` next to each file holds the server response: public, private and key.

**File check (LYRA, 16:45, felix-repo probes ca17b60+):** the JSONs for #1-#8 are present, and their sha256s match results.md. Every `.result.json` is present, including #4's (restored at probes e4cec54).
Not officials: the h11 style isolation candidate (lockbox-vetoed) and the o5_maverick files below. The isolation v3 input to the blend ladder became official #12 at18:00.

The `o5_maverick_if_p{5,7,9}.json` files in that folder are **candidates that were never submitted**. Move them to `team/candidates/`, or mark them as candidates.
