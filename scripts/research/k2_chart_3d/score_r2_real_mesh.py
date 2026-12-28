"""DISTS auxiliary real source mesh witness of the immutable previously paid original R2-MS2 bytes."""
from pathlib import Path
import sys,json
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src')]
from common import sha,write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();R=ROOT/'artifacts/gate_reports/k2_r2_real_mesh_20261228';rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as m:
    for mi in (5,19,202):
        rep=R/f'mat{mi}'
        for name in ('ordinary','detail'):
            a=rep/f'{name}_source.png';b=rep/f'{name}_reconstruction.png'
            ims=[Image.open(a),Image.open(b)];assert all(v.size==(768,768) for v in ims)
            q=m.compare(ims[0],ims[1],view=name,display_scale='Actual original source geometry and immutable R2-MS2 native float32 full 4K state; identical Cycles 768² render')
            q.update(material=mi,view=name,source=str(a),candidate=str(b),source_sha256=sha(a),candidate_sha256=sha(b));rows.append(q)
            if mi==5:
                old=ROOT/'artifacts/gate_reports/k2_correspondence_20261228/mat5';assert sha(a)==sha(old/f'{name}_source.png');ims.insert(1,Image.open(old/f'{name}_reconstruction.png'));labels=('Actual source','Actual C12 73,438 B','Actual R2-MS2 56,249 B + shared prior')
            else:labels=('Actual source','Actual old R2-MS2 paid reconstruction')
            sheet=Image.new('RGB',(768*len(ims),794),(18,20,24));d=ImageDraw.Draw(sheet)
            for i,(s,im) in enumerate(zip(labels,ims)):d.text((768*i+10,7),s,fill='white');sheet.paste(im,(768*i,26))
            sheet.save(rep/f'{name}_AB.png');print(mi,name,q['score'],flush=True)
write_json(R/'auxiliary_scores.json',dict(dists_measurements=rows,manual_visual_observation_separate=True,no_old_score_or_product_resign=True))
