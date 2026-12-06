import json
from pathlib import Path

import torch
from safetensors import safe_open

from common import local_snapshot


torch.set_num_threads(6)
torch.manual_seed(15)
base = Path(local_snapshot('henryac/1332faafd21c4f19a6ed208fd74dd9dd', None))
base_map = json.loads((base / 'model.safetensors.index.json').read_text())['weight_map']
for model_id in ('d0f25bd646a345d3823c4b1b238c7103', '378bfb1c096146f58c5224584dffc505'):
    student = Path(local_snapshot(f'henryac/{model_id}', None))
    student_map = json.loads((student / 'model.safetensors.index.json').read_text())['weight_map']
    for layer, projection in ((0, 'self_attn.q_proj'), (10, 'self_attn.o_proj'),
                              (23, 'mlp.gate_proj'), (47, 'mlp.down_proj')):
        stub = f'layers.{layer}.{projection}.weight'
        base_key = f'model.language_model.{stub}'
        student_key = f'model.{stub}'
        with safe_open(base / base_map[base_key], framework='pt') as reader:
            initial = reader.get_tensor(base_key).float()
        with safe_open(student / student_map[student_key], framework='pt') as reader:
            trained = reader.get_tensor(student_key).float()
        delta = trained - initial
        if not delta.abs().max():
            print(model_id[:8], stub, 'identical', flush=True)
            continue
        _, singular, _ = torch.svd_lowrank(delta, q=96, niter=5)
        total = delta.square().sum().item()
        energy = [round(singular[:rank].square().sum().item() / total, 4) for rank in (8, 32, 64)]
        print(model_id[:8], stub, 'shape', tuple(delta.shape), 'relative norm',
              round((total / initial.square().sum().item()) ** .5, 6),
              'energy at ranks 8/32/64', energy, flush=True)
