"""Execute the registered 8192-draw budget in bounded recoverable segments."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.paths import TMP_GPU_PROBES_DIR

OUT = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230/g_training"


def write(path, value):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    temp.replace(path)


def ref(path):
    data = path.read_bytes()
    return {
        'path': str(path),
        'bytes': len(data),
        'sha256': hashlib.sha256(data).hexdigest(),
    }


def snapshot(step):
    source = OUT / 'latest.pt'
    dest = OUT / ('frozen_step_' + str(step) + '.pt')
    data = source.read_bytes()
    if dest.exists() and dest.read_bytes() != data:
        raise RuntimeError('Immutable checkpoint already exists with different bytes')
    if not dest.exists():
        with dest.open('wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    receipt = {**ref(dest), 'step': step}
    write(OUT / ('frozen_step_' + str(step) + '.json'), receipt)
    return receipt


def main():
    command = [
        sys.executable,
        '-B',
        str(ROOT / 'scripts/research/k2_scene_capacity/g_train.py'),
        '--manifest',
        str(ROOT / 'artifacts/tmp_probes/k2_scene_capacity_20261230/g_data_full_v1/manifest.json'),
        '--weights',
        str(ROOT / 'artifacts/tmp_probes/dists_assets/torch/hub/checkpoints/vgg16-397923af.pth'),
        '--steps',
        '8192',
        '--seconds',
        '900',
    ]
    while True:
        previous = json.loads((OUT / 'latest.json').read_bytes())['step']
        if previous >= 8192:
            break
        stamp = str(time.time_ns())
        write(
            OUT / ('launch_' + stamp + '.json'),
            {
                'command': command,
                'outer_timeout_seconds': 1080,
                'resume_step': previous,
                'runner': ref(Path(__file__).resolve()),
            },
        )
        print(
            json.dumps({'event': 'segment_start', 'resume_step': previous, 'stamp': stamp}),
            flush=True,
        )
        with (OUT / ('training_execution_' + stamp + '.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1080,
            )
        if result.returncode:
            raise RuntimeError(
                'Training segment failed; retained logs and atomic checkpoint. Exit='
                + str(result.returncode)
            )
        report = json.loads((OUT / 'segment_report.json').read_bytes())
        step = report['step']
        if step <= previous or step > 8192:
            raise RuntimeError('Invalid segment progress')
        write(OUT / ('segment_step_' + str(step) + '.json'), report)
        frozen = snapshot(step)
        draws = [json.loads(line) for line in (OUT / 'samples.jsonl').read_text().splitlines()]
        new = [row for row in draws if row['step'] >= previous]
        zeros = [
            row for row in new
            if row.get('all_hidden_weight_gradients_zero')
            and row['shared_gradient_norms'].get('mlp.last_conv.layer.bias', 0) > 0
        ]
        print(
            json.dumps({
                'event': 'segment_complete',
                'step': step,
                'seconds': report['seconds'],
                'gpu_peak_allocated_B': report['resource']['gpu_peak_allocated_B'],
                'checkpoint': frozen,
                'zero_hidden_cases': len(zeros),
            }),
            flush=True,
        )
        if zeros:
            write(
                OUT / 'zero_hidden_diagnostic_required.json',
                {
                    'cases': zeros,
                    'scope': 'Source-side zero gradient signal requires localization. No capacity or visual verdict.',
                },
            )
            raise RuntimeError('Zero shared hidden gradient observed; preserved source evidence for diagnosis')
    draws = [json.loads(line) for line in (OUT / 'samples.jsonl').read_text().splitlines()]
    if len(draws) != 8192 or [row['step'] for row in draws] != list(range(8192)):
        raise RuntimeError('Draw log is not exactly the registered 8192 sequence')
    owners = {}
    for row in draws:
        item = owners.setdefault(
            str(row['owner']),
            {'draws': 0, 'updates': 0, 'tiles': set(), 'groups': set(), 'materials': set()},
        )
        item['draws'] += 1
        item['updates'] += int(row['updated'])
        item['tiles'].add(tuple(row['tile']))
        item['groups'].add(row['group'])
        item['materials'].add(row['material'])
    for item in owners.values():
        item['distinct_native_tiles'] = len(item.pop('tiles'))
        item['groups'] = sorted(item['groups'])
        item['materials'] = sorted(item['materials'])
    final = {
        'status': 'REGISTERED_DRAW_BUDGET_COMPLETE',
        'source_draws': len(draws),
        'optimizer_updates': sum(row['updated'] for row in draws),
        'constant_draws': sum(not row['updated'] for row in draws),
        'nonconstant_owners_updated': len({row['owner'] for row in draws if row['updated']}),
        'groups_drawn': len({row['group'] for row in draws}),
        'materials_drawn': len({row['material'] for row in draws}),
        'owners': owners,
        'checkpoint': snapshot(8192),
        'sample_log': ref(OUT / 'samples.jsonl'),
        'scope': 'Source fitting budget only. Paid pack, independent native reconstruction and dynamic optical quality remain separate.',
    }
    write(OUT / 'registered_budget_complete.json', final)
    print(json.dumps({key: value for key, value in final.items() if key != 'owners'}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        write(OUT / 'continuation_failure.json', {'error': repr(error), 'time_ns': time.time_ns()})
        raise
