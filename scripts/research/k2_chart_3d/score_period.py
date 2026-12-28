"""C14 complete source native and actual shared wood mesh focus, compare same-base and C13."""
from pathlib import Path
import sys,json
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src')]
from common import sha,write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();R=ROOT/'artifacts/gate_reports/k2_period_fold_20261228'
rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as m:
    for name in ('ordinary','grazing82'):
        pa=R/'combined'/f'{name}_original_display.png';pb=R/'base_only'/f'{name}_reconstruction_display.png';pc=R/'combined'/f'{name}_reconstruction_display.png'
        a=Image.open(pa);b=Image.open(pb);c=Image.open(pc);assert a.size==b.size==c.size
        for tag,q,p in [('base_only',b,pb),('combined',c,pc)]:
            r=m.compare(a,q,view=name,display_scale='Full actual 2048 source texture same 1024 display scale');r.update(kind='flat',arm=tag,source=str(pa),candidate=str(p),source_sha256=sha(pa),candidate_sha256=sha(p));rows.append(r);print(name,tag,r['score'],flush=True)
        w,h=a.size;s=Image.new('RGB',(3*w,h+26),(18,20,24));d=ImageDraw.Draw(s)
        for i,(label,img) in enumerate([('Actual source',a),('Actual 5,187 B base only',b),('Actual 8,965 B shared period+Texton',c)]):d.text((i*w+10,7),label,fill='white');s.paste(img,(i*w,26))
        s.save(R/f'{name}_AB3_display.png')
    for mi in (46,66):
        rep=R/f'mat{mi}';paths=[rep/f'focus_{q}.png' for q in ('source','c13','reconstruction')];ims=[Image.open(p) for p in paths];assert all(q.size==(768,768) for q in ims)
        for tag,q,p in [('C13',ims[1],paths[1]),('C14',ims[2],paths[2])]:
            r=m.compare(ims[0],q,view='focus',display_scale='Original actual connected source component, native 768x768, fixed camera/light');r.update(kind='actual_mesh',material=mi,arm=tag,source=str(paths[0]),candidate=str(p),source_sha256=sha(paths[0]),candidate_sha256=sha(p));rows.append(r);print(mi,tag,r['score'],flush=True)
        s=Image.new('RGB',(2304,794),(18,20,24));d=ImageDraw.Draw(s)
        for i,(label,img) in enumerate(zip(('Actual original','Actual C13 4,866 B','Actual C14 8,965 B shared'),ims)):d.text((i*768+10,7),label,fill='white');s.paste(img,(i*768,26))
        s.save(rep/'focus_AB3.png')
write_json(R/'auxiliary_scores.json',dict(dists_measurements=rows,score_not_product_gate=True))
