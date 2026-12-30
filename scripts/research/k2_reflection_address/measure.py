"""Read the crest packets and produce only full-frame results. Native textures stay in RAM."""
from encode import OUT, W, D, sha, save, require, np, TEST, Path, line, json, EXPORT
from views import VIEWS, os, subprocess, BLENDER
from PIL import Image
import shutil

ARMS = ('centre','event')
ARITH = '''
import sys
sys.path.insert(0, str(FUNCTIONS))
import line

def material_normal(arm):
    data = (FOLDER.parent/f'{arm}{mid_code}.ra').read_bytes()
    codes = line.program(data, binding, mid_code, base.shape[:2], program_digest)
    xy = line.restore(base, codes, 0, 0, *base.shape[:2])
    z = np.sqrt(np.maximum(1e-8, 1 - np.square(xy).sum(-1)))
    vector = np.dstack([xy[...,0], xy[...,1], z])
    vector /= np.linalg.norm(vector, axis=-1, keepdims=True)
    rgba = np.ones((*base.shape[:2],4), dtype=np.float32)
    rgba[..., :3] = np.rint(np.clip(vector*.5+.5,0,1)*65535)/65535
    image = bpy.data.images.new(arm+' charged',width=base.shape[1],height=base.shape[0],alpha=False,float_buffer=True)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(np.ascontiguousarray(rgba[::-1]).ravel())
    image.update()
    return image
'''


def physical(m, row, kernel):
    root = OUT / f'mat{m}'
    parent = D / f'mat{m}'
    root.mkdir(exist_ok=False)
    records = json.loads((parent/'images.json').read_bytes())
    runner = parent / 'optical_consumer.py'
    mesh = next(parent.glob('source_mesh*.npz'))
    require(sha(runner)==records['executed'] and sha(mesh)==records['mesh'], 'frozen optics')
    os.link(mesh,root/mesh.name)
    for view in VIEWS:
        for arm in ('source','anchor'):
            p = parent / f'{view}_{arm}.png'
            require(sha(p)==records['images'][p.name], 'reference')
            os.link(p,root/p.name)
    for arm in ARMS:
        for field in ('color','arm','alpha'):
            p = parent / f'anchor_{field}.png'
            require(sha(p)==records['images'][p.name], 'seven fields')
            os.link(p, root/f'{arm}_{field}.png')
    require(shutil.disk_usage(root).free >= 40*1024**2, 'low disk stop before raster')
    script = runner.read_text('utf8')
    before = repr(('source','anchor','global','local'))
    mark = 'o.image=bpy.data.images.load('
    require(script.count(mark)==1 and script.count(before)==2 and script.count(repr(str(parent)))==1, 'setup')
    script = script.replace(before, repr(ARMS)).replace(repr(str(parent)),repr(str(root)))
    script = script.replace("mats['source']", "mats['event']")
    script = script.replace(mark, "o.image=material_normal(which) if s=='normal' else bpy.data.images.load(")
    setup = 'import bpy, numpy as np\nfrom pathlib import Path\n'
    setup += f'FUNCTIONS=Path({str(Path(__file__).parent.resolve())!r})\nFOLDER=Path({str(root)!r})\n'
    setup += f'base=np.load({str(D/"periodic_local"/f"base{m}.npy")!r},mmap_mode="r")\n'
    setup += f'mid_code={m}\nbinding={row["binding"]!r}\nprogram_digest={kernel!r}\n'
    run = root/'consumer.py'
    run.write_text(setup+ARITH+script, encoding='utf8')
    with (root/'render.log').open('wb') as log:
        subprocess.run([str(BLENDER),'-b','-t','2','--python-exit-code','8','--python',str(run)],
                       creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=330)
    codes = {f'{v}_{arm}.png':sha(root/f'{v}_{arm}.png') for v in VIEWS for arm in ('source','anchor',*ARMS)}
    save(root/'images.json',dict(images=codes, frozen=sha(runner), consumer=sha(run), original_mesh=sha(mesh)))
    print('view complete',m,flush=True)


def diagnostics(m, row, kernel):
    source = EXPORT / 'source' / f'mat_{m:03}.npy'
    base = D / 'periodic_local' / f'base{m}.npy'
    require(sha(source)==row['source'] and sha(base)==row['native'], 'author and cold replay')
    paid = np.load(base,mmap_mode='r')
    target = np.load(source,mmap_mode='r')[...,3:5]
    report = {}
    for arm in ARMS:
        name = OUT / f'{arm}{m}.ra'
        require(sha(name)==row['arms'][arm]['sha'], 'frozen charge')
        codes = line.program(name.read_bytes(),row['binding'],m,paid.shape[:2],kernel)
        full = line.restore(paid,codes,0,0,*paid.shape[:2])
        for y in range(0,len(paid),256):
            for x in range(0,paid.shape[1],256):
                tile = line.restore(paid,codes,y-16,x-16)
                iy,ix = np.arange(y-16,y+272)%len(paid), np.arange(x-16,x+272)%paid.shape[1]
                require(np.array_equal(tile,full[np.ix_(iy,ix)]), 'address halo')
        import hashlib
        report[arm] = dict(error=float(np.square(full-target).mean(dtype=float)),
                           decoded=hashlib.sha256(full).hexdigest(), pages=len(paid)*paid.shape[1]//65536)
    save(OUT/f'native{m}.json', report)
    print('decoded', m, report,flush=True)


if __name__ == '__main__':
    fit = json.loads((OUT/'bindings.json').read_bytes())
    require(sha(Path(line.__file__)) == fit['reader'], 'paid code')
    for m in TEST:
        diagnostics(m,fit['rows'][str(m)],fit['reader'])
    for m in TEST:
        physical(m,fit['rows'][str(m)],fit['reader'])
    from oegproc.judge.dists_metric import dists_evaluator
    scores = {}
    with dists_evaluator(device='cpu',cpu_threads=2) as evaluator:
        for m in TEST:
            for v in VIEWS:
                ref = Image.open(OUT/f'mat{m}/{v}_source.png').convert('RGB')
                for arm in ARMS:
                    img = Image.open(OUT/f'mat{m}/{v}_{arm}.png').convert('RGB')
                    k = f'{m}-{v}-{arm}'
                    scores[k] = evaluator.compare(ref,img,view=k,display_scale='native 768x768')
                    print(k,scores[k]['score'],flush=True)
    save(OUT/'scores.json',scores)
