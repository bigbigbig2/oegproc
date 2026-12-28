"""C11 native actual-mesh rendered A/B DISTS auxiliary observations; human review separate."""
from pathlib import Path
import sys,json
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src')]
from common import sha,write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu()
R=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228'
with dists_evaluator(device='cpu',cpu_threads=2) as m:
    for mi in ((246,18,51) if "--focus" in sys.argv else (246,18,113,51)):
        rep=R/f'mat{mi}';rows=[];views=('focus',) if '--focus' in sys.argv else ('ordinary','challenge','detail')
        for name in views:
            a=rep/f'{name}_source.png';b=rep/f'{name}_reconstruction.png';out=rep/f'{name}_mesh_AB.png'
            with Image.open(a) as x,Image.open(b) as y:
                assert x.size==y.size==(768,768)
                q=m.compare(x,y,view=name,display_scale='Actual original source mesh Cycles 768x768; same camera/lights and native resolution; no resize')
                sheet=Image.new('RGB',(1536,794),(18,20,24));d=ImageDraw.Draw(sheet);d.text((10,7),'Actual source mesh + original PBR',fill='white');d.text((778,7),'Same source mesh + actual C11 paid packet',fill='white');sheet.paste(x,(0,26));sheet.paste(y,(768,26));sheet.save(out)
            q.update(reference=str(a),reconstruction=str(b),comparison=str(out),reference_sha256=sha(a),reconstruction_sha256=sha(b))
            rows.append(q);print(mi,name,q['score'],flush=True)
        write_json(rep/('focus_score.json' if '--focus' in sys.argv else 'mesh_score.json'),dict(metric_only=True,dists_measurements=rows,render_config_sha256=sha(rep/('render_config_focus.json' if '--focus' in sys.argv else 'render_config.json')),original_source_shading_code_sha256=sha(ROOT/'scripts/research/k2_chart_3d/render_curtain.py'),adapter_sha256=sha(ROOT/'scripts/research/k2_chart_3d'/('render_coverage_focus.py' if '--focus' in sys.argv else 'render_coverage.py'))))
