"""Match actual full-material display scale and real mesh native pairs; auxiliary DISTS only."""
from pathlib import Path
import sys,json
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src')]
from common import sha,write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu()
kind=sys.argv[1];mats={'correspondence':(4,5),'texton':(4,46,66)}[kind];R=ROOT/f'artifacts/gate_reports/k2_{kind}_20261228'
with dists_evaluator(device='cpu',cpu_threads=2) as m:
    for mi in mats:
        rep=R/f'mat{mi}';summary=json.loads((rep/'summary.json').read_text('utf8')) if (rep/'summary.json').is_file() else {'native_ab':[]};rows=[]
        if 'native_ab' not in summary:continue
        for v in summary['native_ab']:
            a=Path(v['display_ref']);b=Path(v['display_rec']);view=v['view'];out=rep/f'{view}_display_AB.png'
            with Image.open(a) as x,Image.open(b) as y:
                assert x.size==y.size
                rec=m.compare(x,y,view=view,display_scale=f'Complete same native {v["native_wh"]} to same explicit display {x.size}; flat material challenge; not a quality gate')
                sheet=Image.new('RGB',(2*x.width,x.height+26),(18,20,24));d=ImageDraw.Draw(sheet);d.text((10,7),'Actual original',fill='white');d.text((x.width+10,7),'Actual paid reconstruction',fill='white');sheet.paste(x,(0,26));sheet.paste(y,(x.width,26));sheet.save(out)
            rec.update(reference=str(a),reconstruction=str(b),comparison=str(out),kind='flat_material',reference_sha256=sha(a),reconstruction_sha256=sha(b));rows.append(rec);print(kind,mi,view,rec['score'],flush=True)
        for view in ('ordinary','detail'):
            a=rep/f'{view}_source.png';b=rep/f'{view}_reconstruction.png';out=rep/f'{view}_mesh_AB.png'
            if not a.is_file() or not b.is_file():continue
            with Image.open(a) as x,Image.open(b) as y:
                assert x.size==y.size==(768,768)
                rec=m.compare(x,y,view=view,display_scale='Actual original source mesh Cycles 768x768; same camera/lighting/native scale')
                sheet=Image.new('RGB',(1536,794),(18,20,24));d=ImageDraw.Draw(sheet);d.text((10,7),'Actual source mesh + original PBR',fill='white');d.text((778,7),'Same mesh + actual paid candidate',fill='white');sheet.paste(x,(0,26));sheet.paste(y,(768,26));sheet.save(out)
            rec.update(reference=str(a),reconstruction=str(b),comparison=str(out),kind='actual_mesh',reference_sha256=sha(a),reconstruction_sha256=sha(b));rows.append(rec);print(kind,mi,'mesh',view,rec['score'],flush=True)
        write_json(rep/'auxiliary_scores.json',dict(dists_measurements=rows,manual_visual_observation_separate=True,score_not_product_gate=True))
