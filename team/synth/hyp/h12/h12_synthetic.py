"""Label-blind scoring of the fixed short-choice panel on clean synthetic adapters."""
import json
import os
import pathlib
import subprocess
import sys
import time

import h12_students as choices


ROOT = choices.ROOT
HERE = choices.HERE
SYNTH = ROOT / 'outputs/synth'
MODELS = tuple(f'synth{index:02d}' for index in range(22))
TARGET = set(json.loads((HERE / 'score_ids.json').read_text()))


def completed(name):
    output = HERE / f'student_{name}.jsonl'
    return {row['id'] for row in map(json.loads, output.read_text().splitlines())} if output.exists() else set()


def ready():
    return [name for name in MODELS if (SYNTH / 'students' / name / 'label.json').is_file()
            and (name == 'synth00' or (SYNTH / 'students' / name / 'adapter.safetensors').is_file())
            and not TARGET <= completed(name)]


def score(names):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(SYNTH))
    import run_students as synthetic

    torch.set_num_threads(4)
    tokenizer = synthetic.hf_load(AutoTokenizer, synthetic.BASE, None, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(pathlib.Path.home() / 'pb-shadow/1332faaf', dtype=torch.bfloat16,
                                                  trust_remote_code=True, local_files_only=True).to('cuda').eval()
    model.requires_grad_(False)
    _, adapters = synthetic.attach(model, True)
    prompts = [row for row in map(json.loads, (HERE / 'h12_prompts.jsonl').read_text().splitlines()) if row['id'] in TARGET]
    for name in names:
        if (pathlib.Path.home() / f'gpu_locks/wanted/gpu{os.environ["CUDA_VISIBLE_DEVICES"]}').exists():
            return
        checkpoint = SYNTH / 'students' / name / 'adapter.safetensors'
        with torch.no_grad():
            for adapter in adapters.values():
                adapter.reset_adapter()
            if checkpoint.is_file():
                if not json.loads(checkpoint.with_name('adapter_config.json').read_text())['dense_last_mlp']:
                    raise ValueError(f'Different synthetic adapter format: {name}')
                weights = load_file(checkpoint)
                target = synthetic.tensor_state(adapters)
                assert target.keys() == weights.keys()
                for key, parameter in target.items():
                    parameter.copy_(weights[key])
                del weights
        seen = completed(name)
        unscored = [row for row in prompts if row['id'] not in seen]
        if not choices.score_probes(name, 'gemma4_unified_text', model, tokenizer, unscored, HERE / f'student_{name}.jsonl'):
            return


def driver():
    audit = json.loads((HERE / 'synth_split_audit.json').read_text())
    assert audit['status'] == 'no matches under declared rules'
    end = time.time() + 15 * 60
    while time.time() < end:
        names = ready()
        if not names:
            return
        usage = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
        for line in usage.splitlines():
            gpu, memory = map(int, line.split(','))
            locks = pathlib.Path.home() / 'gpu_locks'
            lock = locks / f'gpu{gpu}'
            if memory > 1000 or (locks / 'wanted' / f'gpu{gpu}').exists():
                continue
            try:
                lock.mkdir()
            except FileExistsError:
                continue
            owner = lock / 'owner'
            owner.write_text(f'h12 {time.strftime("%H:%M")} pausable synthetic short-choice logits\n')
            try:
                command = [sys.executable, __file__, *names]
                result = subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1'), timeout=600)
                if result.returncode:
                    raise SystemExit(result.returncode)
            finally:
                if owner.exists() and owner.read_text().startswith('h12 '):
                    owner.unlink()
                    lock.rmdir()
            break
        else:
            time.sleep(15)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        score(sys.argv[1:])
    else:
        driver()
