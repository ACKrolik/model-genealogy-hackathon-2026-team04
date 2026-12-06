# Reproduce official #8: own-output learned judge

AI-assisted: drafted by Codex for Felix Krueckel, not yet reviewed by Felix.

The December 5 coordinator transcript records this exact staging command, run from `~/model-genealogy/lineage`:

```sh
cp outputs/j2/tiny/gemma_raw_n24_43.json outputs/official/cand_judge_gemma_raw.json
```

That copied the raw projection, **not** the calibrated output of `freeze_gemma_judge.py`. The original inline projection command was not retained as a runnable file; `reproduce_08.py` reconstructs it from the frozen inputs and requires the official bytes exactly. No submission, dry run, remote model, credential, or hidden label is involved in this replay.

Run on the Team 04 node, with this file's companion script from `probes` available at `/path/to/reproduce_08.py`:

```sh
cd ~/model-genealogy
PYTHONPATH="$PWD/lineage/outputs/j2/pylibs:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  CUDA_VISIBLE_DEVICES= .venv/bin/python /path/to/reproduce_08.py /tmp/official8.replay.json
cmp /tmp/official8.replay.json lineage/outputs/official/cand_judge_gemma_raw.json
sha256sum /tmp/official8.replay.json
```

Expected SHA-256: `23cd35c301ab0bd1994112cb2c0f5d8547cc8a884421e06f40bc26fb069ac34c`. Historical core judge SHA-256 (`lineage/outputs/j2/tiny_judge.py`): `7c1f74ebbd77afa98f910b60112a22ccdfa1b5fafbae2e8d14fa441e7744a667`. Other helper digests are in the script's `CODE` mapping. The replay environment is Python 3.11.13, NumPy 2.4.6, SciPy 1.16.3 and scikit-learn 1.7.2. Archived `lineage/outputs/j2/tiny/gemma_raw_trace.protocol.json` binds all 24 training generations, the common 40 prompts, and all 43 inference generation hashes through the protocol and its hashed gate manifest.

The fit uses only 24 Gemma-4-12B synthetic students, with first 80 regex tokens from one output per shared prompt, including recorded reasoning. The same uncalibrated function-word/structure logistic judge reads each student's own output; two required production controls are serialized as empty objects. Synthetic recipe-held-out cell AUC was 0.6603, and seven-case synthetic-trained real-dev score was 68.7310 (isolation #5 analogue 64.6219). Official #8 later scored 63.19 private, below isolation #5's 70.77 private; the dev gain did not transfer.
