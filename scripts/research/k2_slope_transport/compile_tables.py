"""Offline source compilation. The renderer and its inputs are inaccessible here."""
from anchor import D, EXPORT, TMP, PROTOCOL, require, sha, save
import json
import zlib
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import receiver as rx

REG = TMP / 'k2_scene_cross_field_conditional_20261230/actual_cross_field_preregister.json'
FROZEN = 'c18e909192e98fd9ffab74f0149b84c0efe25fce0632c883c7d64f30ce392b47'


def program(features, original, residual, mid, packet_sha, conditional):
    model = None
    if conditional:
        model = DecisionTreeRegressor(max_leaf_nodes=8, min_samples_leaf=.02, random_state=30)
        model.fit(features[::4, ::4].reshape(-1, 14), np.abs(original[::4, ::4]).reshape(-1, 2))
        t = model.tree_
        require(t.node_count == 15, 'fewer than eight leaves')
        nodes = [(int(f), s, l, r) if f >= 0 else (-1, 0., 0, 0)
                 for f, s, l, r in zip(t.feature, t.threshold, t.children_left, t.children_right)]
    else:
        nodes = [(-1, 0., 0, 0)]
    count = len(nodes)
    knots = 33 if conditional else 264
    raw = bytearray(rx.HEADER.pack(b'CST1', mid, count, knots if conditional else 0, bytes.fromhex(packet_sha)))
    for node in nodes:
        raw.extend(rx.NODE.pack(*node))
    labels = rx.route(features, nodes)
    if conditional:
        direct = model.apply(features[::4, ::4].reshape(-1, 14))
        require(np.array_equal(direct, labels[::4, ::4].ravel()), 'compiled routes')
    ranks = np.linspace(.001, .999, knots)
    for leaf in np.unique(labels):
        mask = labels == leaf
        for axis in range(2):
            for values in (residual, original):
                q = np.quantile(values[..., axis][mask], ranks)
                raw.extend(q.astype('<f2').tobytes())
    raw.extend(rx.CRC.pack(zlib.crc32(raw)))
    return bytes(raw)


def encode(row):
    mid = row['material']
    p = EXPORT / 'source' / f'mat_{mid:03}.npy'
    receipt = json.loads((D / f'base{mid}.json').read_bytes())
    anchor = D / f'cpu{mid}.npy'
    require(sha(p) == row['source_file_SHA'] and sha(anchor) == receipt['native_sha'], 'input identity')
    require(receipt['protocol'] == sha(PROTOCOL) and receipt['code'] == sha(Path(__file__).with_name('anchor.py')), 'anchor provenance')
    source = np.load(p, mmap_mode='r')
    base = np.load(anchor, mmap_mode='r')
    require(source.shape == base.shape and list(base.shape) == row['native_shape'], 'input shape')
    xy = np.ascontiguousarray(source[..., 3:5])
    require(np.isfinite(xy).all(), 'invalid source')
    low = rx.cv2.boxFilter(xy, rx.cv2.CV_32F, (9, 9))
    original = xy - low
    feat, _, high = rx.fields(base)
    binding = receipt['dependency'][f'material:{mid}:oeghtg']
    record = dict(source=sha(p), anchor=sha(anchor), binding=binding, protocol=sha(PROTOCOL),
                  code={f.name: sha(f) for f in Path(__file__).parent.glob('*.py')}, arms={})
    for arm in ('global', 'local'):
        raw = program(feat, original, high / (81 * 127.5), mid, binding, arm == 'local')
        out = D / f'{arm}{mid}.cst'
        out.write_bytes(raw)
        nodes, _ = rx.parse(out.read_bytes(), mid, binding)
        record['arms'][arm] = dict(bytes=len(raw), sha=sha(out), splits=nodes)
        print(mid, arm, len(raw), nodes, flush=True)
    save(D / f'fit{mid}.json', record)


if __name__ == '__main__':
    require(sha(REG) == FROZEN, 'cohort identity')
    for r in json.loads(REG.read_bytes())['mat_rows']:
        if r['material'] in (105, 215):
            encode(r)
