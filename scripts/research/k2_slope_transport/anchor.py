"""Replay charged streams through the existing receiver on CPU."""
import os
import sys
import json
import hashlib
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='-1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import TMP_GPU_PROBES_DIR as TMP
import numpy as np

D = TMP / 'k2_scene_slope_transport_20261230'
EXPORT = TMP / 'k2_heterogeneous_scene_compiler_20261230/full147_native_export'
A = EXPORT / 'A_paid_blob_extract'
MODEL = '895ccc640862a7d582a7133f4c99b51e6e7d020fc8dd32543e9cc36933b13eb8'
META = '5a6b9ed53a09c4e986d73cdaf33046451f4ee203e07cd9936127ecfe7ddf3a20'
PROTOCOL = ROOT / 'docs/research/20261230-k2-conditional-slope-transport.md'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')
    tmp.replace(path)


def replay(prior, packet, out, expected):
    require(__debug__ and sha(prior) == MODEL and sha(packet) == expected, 'paid receiver/stream identity')
    sys.path[:0] = [str(ROOT / 'scripts/research/k2_hierarchical_tokens'),
                    str(TMP / 'k2_scene_specialized_compiler_20261229')]
    import torch
    from train import load_receiver
    from encode_native import one_page
    from actual_independent_entropy_supertile import GroupPacket
    torch.set_num_threads(2)
    p = GroupPacket(packet, MODEL)
    receiver = load_receiver(prior, 'cpu')
    data = np.empty((p.height, p.width, 9), np.uint8)
    cold = 0
    for y in range(0, p.height, 256):
        for x in range(0, p.width, 256):
            tile, _ = one_page(receiver, p, x, y, 'cpu')
            require(tile.shape == (288, 288, 9), 'page dimensions')
            cold = max(cold, sum(size for _, size in p.granges.values()) + p.index_read_bytes)
            data[y:y+256, x:x+256] = tile[16:272, 16:272]
    np.save(out, data)
    return dict(native_sha=sha(out), codes=hashlib.sha256(data).hexdigest(), max_base_read=cold)


if __name__ == '__main__':
    D.mkdir(exist_ok=True)
    meta = EXPORT / 'actual_A_native_directory.json'
    require(sha(meta) == META, 'anchor lineage')
    for row in json.loads(meta.read_bytes())['rows']:
        m = row['material']
        if m not in (105, 215):
            continue
        dst = D / f'cpu{m}.npy'
        rec = replay(A / 'shared.oeghtprior', A / f'{m}.oeghtg', dst, row['actual_paid_group_packet_sha'])
        old = Path(row['path'])
        require(sha(old) == row['file_sha256'], 'historical baseline')
        delta = np.abs(np.load(dst).astype(np.int16) - np.load(old, mmap_mode='r'))
        rec.update(max_cpu_cuda=int(delta.max()), changed=int(np.count_nonzero(delta)),
                   protocol=sha(PROTOCOL), code=sha(Path(__file__)), dependency=row['component_sha256'])
        save(D / f'base{m}.json', rec)
        print(m, rec, flush=True)
