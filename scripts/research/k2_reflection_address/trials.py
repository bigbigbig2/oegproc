"""Frozen authored optics, no source supplied to the bounded packet reader."""
from author import PATH, OUT, D, sha, save, json, TEST, require, Path, np, r, cv2
from measure import VIEWS, os, BLENDER, subprocess, Image, shutil
import hashlib


def process(m, row, program):
    parent = OUT/f'mat{m}'
    root = PATH/f'mat{m}'
    root.mkdir(exist_ok=False)
    original = parent / 'verified.py'
    record = json.loads((parent/'physical.json').read_bytes())
    require(sha(original)==record['solver'], 'real renderer continuity')
    base = D/'periodic_local'/f'base{m}.npy'
    require(sha(base)==row['native'] and sha(PATH/f'{m}.arc')==row['sha'], 'charged native dependencies')
    paid = np.load(base,mmap_mode='r')
    h,w=paid.shape[:2]
    data = r.parse((PATH/f'{m}.arc').read_bytes(),m,(h,w),row['binding'],program)
    out = np.empty_like(paid)
    for y in range(0,h,256):
        for x in range(0,w,256):
            out[y:y+256,x:x+256] = r.tile(paid,data,y,x)[16:272,16:272]
    for y in range(0,h,256):
        for x in range(0,w,256):
            iy,ix=np.arange(y-16,y+272)%h,np.arange(x-16,x+272)%w
            require(np.array_equal(out[np.ix_(iy,ix)],r.tile(paid,data,y,x)), 'periodic identity')
    require(np.array_equal(paid[...,8],out[...,8]), 'alpha')
    tally = dict(sha=sha(PATH/f'{m}.arc'), native=hashlib.sha256(out).hexdigest(),pages=h*w//65536,
                 affected=int(np.count_nonzero(np.any(paid!=out,-1))), field_changes=np.count_nonzero(out!=paid,(0,1)).tolist())
    print('closed',m,tally,flush=True)
    save(PATH/f'stream{m}.json',tally)
    require(shutil.disk_usage(root).free>40*1024*1024, 'resource stop before physical frames')
    for tag,logical in [('color',out[...,2::-1]),('arm',out[...,7:4:-1])]:
        require(cv2.imwrite(str(root/f'arc_{tag}.png'),logical,[cv2.IMWRITE_PNG_COMPRESSION,1]), 'field export')
    del out
    mesh = next(parent.glob('source_mesh*.npz'))
    os.link(mesh,root/mesh.name)
    os.link(parent/'event_alpha.png',root/'arc_alpha.png')
    for v in VIEWS:
        for n in ('source','anchor','verified_event'):
            q = parent / f'{v}_{n}.png'
            require(sha(q)==record['images'][q.name], 'control closure')
            os.link(q,root/q.name)
    text = original.read_text('utf8')
    for arms in (('identity','centre','event'),('centre','event')):
        text = text.replace(repr(arms), repr(('arc',)))
    text = text.replace("mats['event']", "mats['arc']").replace(repr(str(parent)),repr(str(root)))
    start,end = text.index('import line'),text.index('    z = np.sqrt(')
    body = f'''import contour
program = contour.parse((FOLDER.parent/'{m}.arc').read_bytes(),{m},base.shape[:2],binding,{program!r})

def signal(image, arm):
    a = np.empty_like(base)
    for y in range(0,len(base),256):
        for x in range(0,base.shape[1],256):
            a[y:y+256,x:x+256] = contour.tile(base,program,y,x)[16:272,16:272]
    import hashlib
    if hashlib.sha256(a).hexdigest() != {tally['native']!r}:
        raise ValueError('Blender independent restoration')
    xy = a[...,3:5].astype(np.float32)/255.*2-1
    xy /= np.maximum(1.,np.linalg.norm(xy,axis=-1,keepdims=True))
'''
    exe = root/'angle.py'
    exe.write_text(text[:start]+body+text[end:], encoding='utf8')
    with (root/'replay.log').open('xb') as f:
        subprocess.run([str(BLENDER),'-b','-t','2','--python-exit-code','8','--python',str(exe)],
                        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                        stdout=f, stderr=subprocess.STDOUT, check=True, timeout=260)
    save(root/'result.json',dict(consumer=sha(exe), upstream=sha(original), authored_mesh=sha(mesh),
                                 pictures={p.name:sha(p) for p in root.glob('*.png')}))
    print('rendered',m,flush=True)


if __name__ == '__main__':
    receipt = json.loads((PATH/'packet.json').read_bytes())
    require(sha(Path(r.__file__))==receipt['reader'],'stream program')
    for m in TEST:
        process(m,receipt['rows'][str(m)],receipt['reader'])
    from oegproc.judge.dists_metric import dists_evaluator
    scores = {}
    with dists_evaluator(device='cpu',cpu_threads=2) as assessor:
        for m in TEST:
            for v in VIEWS:
                src = Image.open(PATH/f'mat{m}/{v}_source.png').convert('RGB')
                cand = Image.open(PATH/f'mat{m}/{v}_verified_arc.png').convert('RGB')
                key = f'{m}-{v}-arc'
                scores[key] = assessor.compare(src,cand,view=key,display_scale='native 768x768')
                print(key,scores[key]['score'],flush=True)
    save(PATH/'matched.json',scores)
