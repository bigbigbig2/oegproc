"""Physical upload correction only. Preserve the initially invalid, dark renders verbatim."""
from measure import OUT, D, TEST, ARMS, VIEWS, require, sha, save, json, BLENDER, subprocess, os, Path, Image
from encode import np, line
import cv2

BUFFER = '''
def signal(image, arm):
    # Blender releases the generated surface when the consumer assigns a colour space.
    # Upload only after that assignment and verify the entire buffer in Blender.
    if arm == 'identity':
        xy = base[...,3:5].astype(np.float32)/255.*2-1
        xy /= np.maximum(1.,np.linalg.norm(xy,axis=-1,keepdims=True))
    else:
        data = (FOLDER.parent/f'{arm}{mid_code}.ra').read_bytes()
        codes = line.program(data,binding,mid_code,base.shape[:2],program_digest)
        xy = line.restore(base,codes,0,0,*base.shape[:2])
    z = np.sqrt(np.maximum(1e-8,1-np.square(xy).sum(-1)))
    v = np.dstack((xy[...,0],xy[...,1],z))
    v /= np.linalg.norm(v,axis=-1,keepdims=True)
    rgba = np.ones((*base.shape[:2],4),np.float32)
    rgba[..., :3] = np.rint(np.clip(v*.5+.5,0,1)*65535)/65535
    paid = np.ascontiguousarray(rgba[::-1]).ravel()
    image.pixels.foreach_set(paid)
    image.update()
    got = np.empty_like(paid)
    image.pixels.foreach_get(got)
    if not np.array_equal(paid,got):
        raise ValueError('Cycles texture mismatch')
    print('RA1_UPLOAD',arm, len(paid),float(got.min()),float(got.max()),flush=True)
'''


def corrected(m, plan):
    dst = OUT / f'mat{m}'
    script = dst / 'consumer.py'
    parent = D / f'mat{m}'
    require(sha(OUT/'bindings.json') == plan['seal'] and sha(Path(line.__file__))==plan['reader'], 'frozen coordinate identity')
    require(sha(D / 'periodic_local' / f'base{m}.npy') == plan['rows'][str(m)]['native'], 'cold base')
    text = script.read_text('utf8')
    require(text.count('def material_normal(arm):')==1 and text.count('o.extension=')==1,'image setup')
    snippet = text[text.index('    image = bpy.data.images.new('):text.index('    image.colorspace_settings.name')]
    text = text[:text.index('def material_normal(arm):')] + BUFFER + '\ndef material_normal(arm):\n' + snippet + '    return image\n' + text[text.index('"""Run inside'):]
    text = text.replace('o.extension=',"signal(o.image,which) if s=='normal' else None;o.extension=")
    if m==105:
        for field in ('color','arm','alpha'):
            os.link(dst/f'event_{field}.png',dst/f'identity_{field}.png')
        text = text.replace(repr(ARMS), repr(('identity', *ARMS)))
    text = text.replace("R/f'{name}_{arm}.png'", "R/f'{name}_verified_{arm}.png'")
    text = text.replace('render_config','verified_config')
    require(text.count('_verified_')==1, 'isolated replay')
    runner = dst/'verified.py'
    runner.write_text(text,'utf8')
    with (dst/'verified.log').open('xb') as log:
        subprocess.run([str(BLENDER),'-b','-t','2','--python-exit-code','8','--python',str(runner)],
                       stdout=log,stderr=subprocess.STDOUT,timeout=330,check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    report = dict(solver=sha(runner), historical=sha(script), images={}, control={})
    for v in VIEWS:
        if m == 105:
            prior = cv2.imread(str(dst/f'{v}_anchor.png'))
            direct = cv2.imread(str(dst/f'{v}_verified_identity.png'))
            report['control'][v] = int(np.abs(prior.astype(np.int16)-direct).max())
        for a in ('source','anchor'):
            name = f'{v}_{a}.png'
            report['images'][name] = sha(dst/name)
        for a in ARMS:
            name = f'{v}_verified_{a}.png'
            report['images'][name] = sha(dst/name)
    save(dst/'physical.json', report)
    print('recovered',m,report['control'], flush=True)


if __name__ == '__main__':
    plan = json.loads((OUT/'bindings.json').read_bytes())
    plan['seal'] = sha(OUT/'bindings.json')
    for mid in TEST:
        corrected(mid,plan)
    from oegproc.judge.dists_metric import dists_evaluator
    scores = {}
    with dists_evaluator(device='cpu',cpu_threads=2) as evaluator:
        for m in TEST:
            for v in VIEWS:
                ref = Image.open(OUT/f'mat{m}/{v}_source.png').convert('RGB')
                for arm in ARMS:
                    img = Image.open(OUT/f'mat{m}/{v}_verified_{arm}.png').convert('RGB')
                    k = f'{m}-{v}-{arm}'
                    scores[k] = evaluator.compare(ref,img,view=k,display_scale='native 768x768')
                    print(k,scores[k]['score'],flush=True)
    save(OUT/'verified_scores.json', scores)
