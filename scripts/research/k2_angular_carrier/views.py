"""Post-encode four-way optics with pixel-verified CST source and CPU control reuse."""
from analysis import D, W, TEST, require, sha, save, np, json, Path
from optics import normal, BLENDER, VIEWS, subprocess, os, cv2
from carrier import ARMS


def images(m, parent):
    root = W / f'mat{m}'
    root.mkdir(exist_ok=False)
    old = D / f'mat{m}'
    log = json.loads((old/'images.json').read_bytes())
    template = old / 'optical_consumer.py'
    require(log['executed'] == sha(template), 'historical renderer')
    for arm in ARMS:
        p = W / f'{arm}{m}.npy'
        require(sha(p) == parent['arms'][arm]['outputs'][str(m)]['sha'], 'frozen new arm')
        normal(root / f'{arm}_normal.png', np.load(p, mmap_mode='r'))
        for field in ('color', 'arm', 'alpha'):
            src = old / f'anchor_{field}.png'
            require(sha(src) == log['images'][src.name], 'paid scalar provenance')
            os.link(src, root / f'{arm}_{field}.png')
    mesh = next(old.glob('source_mesh*.npz'))
    require(sha(mesh) == log['mesh'], 'mesh')
    os.link(mesh, root / mesh.name)
    for src in [*old.glob('source_*.png'), *old.glob('anchor_*.png')]:
        require(sha(src) == log['images'][src.name], 'source or CPU anchor material')
        os.link(src, root / src.name)
    for view in VIEWS:
        for arm in ('source', 'anchor'):
            p = old / f'{view}_{arm}.png'
            require(sha(p) == log['images'][p.name], 'matched native replay')
            os.link(p, root / p.name)
    code = template.read_text('utf8')
    prior = repr(('source','anchor','global','local'))
    require(code.count(prior) == 2 and code.count(repr(str(old))) == 1, 'physical setup')
    code = code.replace(repr(str(old)), repr(str(root)))
    code = code.replace(prior, repr(('source', *ARMS)), 1).replace(prior, repr(ARMS))
    runner = root / 'arms.py'
    runner.write_text(code, encoding='utf8')
    with (root/'render.log').open('wb') as out:
        subprocess.run([str(BLENDER), '-b', '-t', '2', '--python-exit-code', '8', '--python', str(runner)],
                       timeout=480, check=True, stdout=out, stderr=subprocess.STDOUT,
                       creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    digest = {f'{v}_{a}.png':sha(root / f'{v}_{a}.png') for v in VIEWS for a in ('source', 'anchor', *ARMS)}
    save(root/'rendered.json', dict(images=digest, parent=sha(template), run=sha(runner), mesh=sha(mesh)))
    print('complete', m, flush=True)


def score():
    from PIL import Image
    from oegproc.judge.dists_metric import dists_evaluator
    rec = {}
    with dists_evaluator(device='cpu', cpu_threads=2) as scorer:
        for m in TEST:
            root = W / f'mat{m}'
            for v in VIEWS:
                ref = Image.open(root / f'{v}_source.png').convert('RGB')
                for arm in ('anchor', *ARMS):
                    key = f'{m}-{v}-{arm}'
                    img = Image.open(root / f'{v}_{arm}.png').convert('RGB')
                    rec[key] = scorer.compare(ref, img, view=key, display_scale='native 768x768')
                    print(key, rec[key]['score'], flush=True)
                    save(W/'whole.json', rec)


if __name__ == '__main__':
    paid = json.loads((W/'paid.json').read_bytes())
    require(paid['survey'] == sha(W/'survey.json'), 'frozen survey')
    for mid in TEST:
        images(mid, paid)
    score()
