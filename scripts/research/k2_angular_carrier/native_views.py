"""Frozen one-arm full-physics test of the new non-neural packet reader."""
from analysis import W, D, sha, require, json, save, np, TEST, Path
from views import normal, os, BLENDER, subprocess, VIEWS
from optics import write
from score_tail import measure

E = W/'elements'


def render_element(mid, row):
    src = D / f'mat{mid}'
    root = E / f'mat{mid}'
    root.mkdir(exist_ok=False)
    image = W / f'element{mid}.npy'
    require(sha(image) == row['file'], 'independent verification')
    a = np.load(image).astype(np.float32)/255
    normal(root/'element_normal.png', a[...,3:5]*2-1)
    write(root/'element_color.png', a[...,2::-1])
    write(root/'element_arm.png', a[...,7:4:-1])
    write(root/'element_alpha.png', a[...,8])
    del a
    cfg = json.loads((src/'images.json').read_bytes())
    script = src / 'optical_consumer.py'
    mesh = next(src.glob('source_mesh*.npz'))
    require(sha(script) == cfg['executed'] and sha(mesh) == cfg['mesh'], 'authored reference')
    os.link(mesh, root/mesh.name)
    for p in [*src.glob('source_*.png'), *src.glob('anchor_*.png')]:
        require(sha(p) == cfg['images'][p.name], 'reference integrity')
        os.link(p, root/p.name)
    for view in VIEWS:
        for arm in ('source', 'anchor'):
            p = src / f'{view}_{arm}.png'
            require(sha(p) == cfg['images'][p.name], 'matched historical output')
            os.link(p, root/p.name)
    key = repr(('source','anchor','global','local'))
    code = script.read_text('utf8')
    require(code.count(key)==2 and code.count(repr(str(src)))==1, 'renderer')
    runner = root/'render.py'
    code = code.replace(repr(str(src)), repr(str(root))).replace(key,repr(('source','element')),1).replace(key,repr(('element',)))
    runner.write_text(code, encoding='utf8')
    with (root/'render.log').open('wb') as log:
        subprocess.run([str(BLENDER),'-b','-t','2','--python-exit-code','8','--python',str(runner)],
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=480,
                       creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    codes = {f'{v}_{arm}.png':sha(root/f'{v}_{arm}.png') for v in VIEWS for arm in ('source','anchor','element')}
    save(root/'rendered.json', dict(images=codes, renderer=sha(runner), original=sha(script), mesh=sha(mesh), native=sha(image)))
    print(mid, 'optics complete', flush=True)


if __name__ == '__main__':
    rows = json.loads((W/'restored.json').read_bytes())['rows']
    for m in TEST:
        render_element(m, rows[str(m)])
    measure(E, ('element',), {})
