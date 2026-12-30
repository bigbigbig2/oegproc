"""Post-freeze optical consumer. No fitting, using historical authored mesh setups."""
from anchor import TMP, D, EXPORT, require, sha, save, np, json
import subprocess
import cv2
import os
from pathlib import Path

HIST = TMP / 'k2_scene_shared_independent_private_20261229'
BLENDER = TMP / 'k2_upv_graph_20261228/blender_portable/blender-4.5.3-windows-x64/blender.exe'
RENDER = {105: '80b9feb0f7303b7937f09499edf9c6253a10abbdd46d148d06efd70574d2c37f',
          215: '5dd3fd23b0b6c44ba56df414a19ed49130744995d7ee1eec8c3d92f22c163def'}
ARMS = ('source', 'anchor', 'global', 'local')
VIEWS = ('ordinary', 'detail', 'challenge')
cv2.setNumThreads(1)


def write(path, values):
    q = np.rint(np.clip(values, 0, 1) * 65535).astype(np.uint16)
    require(cv2.imwrite(str(path), q, [cv2.IMWRITE_PNG_COMPRESSION, 1]), '16 bit export')


def normal(path, xy):
    z = np.sqrt(np.maximum(1e-8, 1 - np.square(xy).sum(-1)))
    v = np.dstack([z, xy[..., 1], xy[..., 0]])
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    write(path, v * .5 + .5)


def render(m):
    old = HIST / f'mat{m}'
    dst = D / f'mat{m}'
    dst.mkdir(exist_ok=True)
    src = old / 'actual_frozen_source_old_renderer.py'
    require(sha(src) == RENDER[m], 'renderer identity')
    mesh = next(old.glob('source_mesh*.npz'))
    fit = json.loads((D / f'fit{m}.json').read_bytes())
    origin = EXPORT / 'source' / f'mat_{m:03}.npy'
    require(sha(origin) == fit['source'], 'original')
    for arm in ('local', 'global'):
        folder = D / ('periodic_' + arm)
        rec = json.loads((folder / f'cold{m}.json').read_bytes())
        require(rec['native_sha'] == sha(folder / f'base{m}.npy') == fit['anchor'], 'baseline integrity')
        require(rec['packet'] == fit['arms'][arm]['sha'] and rec['xy'] == sha(folder / f'xy{m}.npy'), 'stream/output')
        normal(dst / f'{arm}_normal.png', np.load(folder / f'xy{m}.npy', mmap_mode='r'))
    base = np.load(D / 'periodic_local' / f'base{m}.npy').astype(np.float32) / 255.
    xy = base[..., 3:5] * 2 - 1
    xy /= np.maximum(1, np.linalg.norm(xy, axis=-1, keepdims=True))
    normal(dst / 'anchor_normal.png', xy)
    write(dst / 'anchor_color.png', base[..., 2::-1])
    write(dst / 'anchor_arm.png', base[..., 7:4:-1])
    write(dst / 'anchor_alpha.png', base[..., 8])
    for arm in ('global', 'local'):
        for field in ('arm', 'color', 'alpha'):
            path = dst / f'{arm}_{field}.png'
            if not path.exists():
                os.link(dst / f'anchor_{field}.png', path)
    for path in [mesh, *old.glob('source_*.png')]:
        if not (dst / path.name).exists():
            os.link(path, dst / path.name)
        require(sha(path) == sha(dst / path.name), 'reference identity')
    code = src.read_text('utf8')
    mark = 'W=Path(' + repr(str(old)) + ');R=W'
    require(code.count(mark) == 1 and code.count("('source','baseline')") == 2, 'renderer template')
    code = code.replace(mark, 'W=Path(' + repr(str(dst)) + ');R=W').replace("('source','baseline')", repr(ARMS))
    runner = dst / 'optical_consumer.py'
    runner.write_text(code, encoding='utf8')
    with (dst / 'render.log').open('wb') as log:
        subprocess.run([str(BLENDER), '-b', '-t', '2', '--python-exit-code', '8', '--python', str(runner)],
                       timeout=480, check=True, stdout=log, stderr=subprocess.STDOUT,
                       creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    images = {p.name: sha(p) for p in dst.glob('*.png')}
    replay = {view: images[f'{view}_source.png'] == sha(old / f'{view}_source.png') for view in VIEWS}
    save(dst / 'images.json', dict(images=images, renderer=sha(src), mesh=sha(mesh),
                                   executed=sha(runner), source_replay=replay, source=sha(origin)))
    print(m, replay, flush=True)


def score():
    from PIL import Image
    from oegproc.judge.dists_metric import dists_evaluator
    result = {}
    with dists_evaluator(device='cpu', cpu_threads=2) as scorer:
        for m in (105, 215):
            root = D / f'mat{m}'
            for view in VIEWS:
                ref = Image.open(root / f'{view}_source.png').convert('RGB')
                for arm in ARMS[1:]:
                    key = f'{m}-{view}-{arm}'
                    pred = Image.open(root / f'{view}_{arm}.png').convert('RGB')
                    result[key] = scorer.compare(ref, pred, view=key, display_scale='native 768x768')
                    print(key, result[key]['score'], flush=True)
                    save(D / 'whole.json', result)


if __name__ == '__main__':
    require(sha(BLENDER) == 'bd9d0d31051b9c54c7651ae65d97bb3cd443624ea8e0691497df591b34805510', 'Cycles build')
    for mi in (105, 215):
        render(mi)
    score()
