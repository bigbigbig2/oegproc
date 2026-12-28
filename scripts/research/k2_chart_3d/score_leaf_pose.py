"""Actual 3D foliage source/V2/C15 comparison; original raw source renders hash-locked, DISTS auxiliary."""
from pathlib import Path
import sys,json
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src')]
from common import sha,write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();R=ROOT/'artifacts/gate_reports/k2_leaf_pose_20261228';old=R/'mesh_v2';new=R/'mesh_pose';rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as m:
    for name in ('ordinary','challenge','detail'):
        a=old/f'{name}_source.png';b=old/f'{name}_reconstruction.png';c=new/f'{name}_reconstruction.png'
        assert sha(a)==sha(new/f'{name}_source.png')
        ims=[Image.open(q) for q in (a,b,c)];assert all(q.size==(768,768) for q in ims)
        for tag,p,q in [('original_V2',b,ims[1]),('C15_source_pose',c,ims[2])]:
            res=m.compare(ims[0],q,view=name,display_scale='Same original authored Bistro leaf geometry, actual MASK0.5, native Cycles 768²; unchanged source and exact camera')
            res.update(kind='real_mesh',arm=tag,source=str(a),candidate=str(p),source_sha256=sha(a),candidate_sha256=sha(p));rows.append(res);print(name,tag,res['score'],flush=True)
        sheet=Image.new('RGB',(2304,794),(18,20,24));d=ImageDraw.Draw(sheet)
        for i,(label,q) in enumerate(zip(('Actual source original','Actual old V2 98,551 B','Actual C15 95,103 B'),ims)):d.text((i*768+10,7),label,fill='white');sheet.paste(q,(i*768,26))
        sheet.save(new/f'{name}_AB3.png')
    for view in ('ordinary','grazing82'):
        a=R/f'{view}_original_display.png';b=R/f'{view}_reconstruction_display.png'
        with Image.open(a) as x,Image.open(b) as y:
            q=m.compare(x,y,view=view,display_scale='Complete original 4096 native atlas at same 1024 display scale, same alpha compositing')
        q.update(kind='flat_atlas',arm='C15_source_pose',source=str(a),candidate=str(b),source_sha256=sha(a),candidate_sha256=sha(b));rows.append(q);print(view,'C15 flat',q['score'],flush=True)
write_json(R/'auxiliary_scores.json',dict(dists_measurements=rows,score_not_product_gate=True,original_source_mesh_images_verified_unchanged=True))
