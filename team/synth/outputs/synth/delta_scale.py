import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from common import local_snapshot
from prepare import OUT, save_json


BASE = 'henryac/1332faafd21c4f19a6ed208fd74dd9dd'
PROJECTIONS = ('layers.0.self_attn.q_proj', 'layers.10.self_attn.o_proj',
               'layers.23.mlp.gate_proj', 'layers.47.mlp.down_proj')


def norm_squared(tensor):
    return torch.linalg.vector_norm(tensor.float()).square().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('students', nargs='+', help='Synthetic student directories relative to outputs/synth')
    args = parser.parse_args()
    torch.set_num_threads(2)
    base = Path(local_snapshot(BASE, None))
    weight_map = json.loads((base / 'model.safetensors.index.json').read_text())['weight_map']
    norms = {}
    for projection in PROJECTIONS:
        key = f'model.language_model.{projection}.weight'
        with safe_open(base / weight_map[key], framework='pt') as reader:
            norms[projection] = norm_squared(reader.get_tensor(key))
    report = {}
    for directory in args.students:
        folder = OUT / directory
        label = json.loads((folder / 'label.json').read_text())
        scales = {}
        with safe_open(folder / 'adapter.safetensors', framework='pt') as reader:
            for projection in PROJECTIONS:
                delta = f'{projection}.delta'
                if delta in reader.keys():
                    squared = norm_squared(reader.get_tensor(delta))
                else:
                    up = reader.get_tensor(f'{projection}.up').double()
                    down = reader.get_tensor(f'{projection}.down').double()
                    squared = ((up.T @ up) * (down @ down.T)).sum().item()
                scales[projection] = math.sqrt(max(0, squared) / norms[projection])
        report[directory] = dict(relative_frobenius_norm=scales, students=label['model'],
                                 optimizer_steps=label['optimizer_steps'], synthetic=True,
                                 supervised_teacher_tokens=sum(sum(row.values()) for row in label['actual_tokens'].values()))
    result = dict(comparison='Unrounded additive adapter norm relative to base norm; not adjusted for BF16 merge effects.',
                  models=report)
    save_json(OUT / 'delta_scale.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
