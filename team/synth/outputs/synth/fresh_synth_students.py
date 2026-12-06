#!/usr/bin/env python3
"""Generate synthetic-student responses on j1's detector-only first 200 prompts."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import ROOT, hf_load, read_jsonl
sys.path.insert(0, str(ROOT / "paper_b"))
from gen import HfBackend
from pb_common import gen_prompt, split_output

import run_students as synth

FAMILY = "gemma4_unified_text"


def generate(model, tok, name, probes, destination, batch):
    target = destination / f"{name}.jsonl"
    if target.exists() and sum(1 for _ in target.open()) == len(probes):
        return target
    torch.manual_seed(5100)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tokens = [tok(gen_prompt(tok, FAMILY, r["prompt"]), add_special_tokens=False)["input_ids"] for r in probes]
    samples = HfBackend.generate(SimpleNamespace(model=model.eval(), tok=tok, batch=batch), tokens, 1, 1300)
    destination.mkdir(parents=True, exist_ok=True)
    staging = target.with_suffix(".tmp")
    with staging.open("w") as f:
        for p, sample in zip(probes, samples, strict=True):
            ids, raw = sample[0]
            reasoning, answer = split_output(FAMILY, raw)
            row = dict(model=name, cond="none", s=0, id=p["id"], category=p["category"], prompt=p["prompt"],
                       ntok=len(ids), reasoning=reasoning, answer=answer or "", raw=raw)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    staging.replace(target)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indices", nargs="+", type=int)
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/fresh/prompts_tranche1.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/fresh_gen")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    probes = read_jsonl(a.prompts)
    assert len(probes) == 200 and len({r["id"] for r in probes}) == 200
    tok = hf_load(AutoTokenizer, synth.BASE, None, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(Path.home() / "pb-shadow/1332faaf", dtype=torch.bfloat16,
                                                 trust_remote_code=True, local_files_only=True).to("cuda")
    model.requires_grad_(False)
    _, adapters = synth.attach(model, True)
    expected = synth.tensor_state(adapters)
    for index in a.indices:
        name, _, seed, _ = synth.recipe(index)
        checkpoint = synth.OUT / f"students/{name}/adapter.safetensors"
        with torch.no_grad():
            for module in adapters.values(): module.reset_adapter()
        if index:
            if not checkpoint.exists(): raise FileNotFoundError(checkpoint)
            saved = load_file(checkpoint)
            assert saved.keys() == expected.keys()
            with torch.no_grad():
                for key, param in expected.items(): param.copy_(saved[key])
            del saved
        print("START", name, flush=True)
        print("DONE", generate(model, tok, name, probes, a.out, a.batch), flush=True)


if __name__ == "__main__":
    main()
