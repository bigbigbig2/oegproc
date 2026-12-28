"""C33 post-encode independent existing DISTS on actual fixed source and paid C10/C33 real asset frames."""
from pathlib import Path
import sys,json
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src')]
from common import sha,write_json,restrict_cpu
from c33_pptbf_qualify import W,R
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu()
B=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat215';C10=B.with_name('mat215_scalar')
inputs=json.loads((R/'render_inputs.json').read_text('utf-8'))
prev=json.loads((C10/'summary.json').read_text('utf-8'))['meshes']
reports={}
with dists_evaluator(device='cpu',cpu_threads=2) as metric:
    for mid in (485,486):
        old=B/f'mesh{mid}';ref=C10/f'mesh{mid}';rd=R/f'mesh{mid}';cfg=json.loads((rd/'render_config.json').read_text('utf-8'));oldcfg=json.loads((ref/'render_config.json').read_text('utf-8'))
        assert all(cfg[k]==oldcfg[k] for k in ('blender','device','engine','samples','denoise','seed','resolution','threads','view_transform','lights','geometry','camera_views'))
        rows=[]
        prior={a['view']:a['C10'] for a in prev[str(mid)]['c6_c10_dists']}
        for n in ('ordinary','challenge','detail'):
            a=old/f'{n}_source.png';b=ref/f'{n}_reconstruction.png';c=rd/f'{n}_reconstruction.png';p=rd/f'{n}_source_C10_C33_AB.png'
            assert sha(a)==inputs['refs'][str(mid)]['source_images'][n] and sha(b)==inputs['refs'][str(mid)]['c10_images'][n]
            with Image.open(a) as x,Image.open(b) as y,Image.open(c) as z:
                assert x.size==y.size==z.size==(768,768)
                q=metric.compare(x,z,view=n,display_scale='Same actual authored fixed C10 768 native CPU Cycles source TBN and views; only actual C33 full PBR packet')
                sheet=Image.new('RGB',(2304,794),(18,20,24));dr=ImageDraw.Draw(sheet)
                for i,(lab,im) in enumerate([('Actual original source',x),('C10 51,472 B',y),(f'C33 { (W / "actual.oegppt").stat().st_size:,} B',z)]):dr.text((768*i+10,7),lab,fill='white');sheet.paste(im,(768*i,26))
                sheet.save(p);delta=int(np.count_nonzero(np.any(np.array(y)!=np.array(z),axis=-1)))
            q.update(view=n,C10=prior[n],C33=q['score'],delta_C10=q['score']-prior[n],changed_render_pixels=delta,source=str(a),source_sha256=sha(a),C10_image=str(b),C10_sha256=sha(b),C33_image=str(c),C33_sha256=sha(c),comparison=str(p),comparison_sha256=sha(p));rows.append(q);print('C33_REAL',mid,n,q['score'],prior[n],delta,flush=True)
        reports[str(mid)]=dict(config_sha256=sha(rd/'render_config.json'),actual_dists=rows)
write_json(R/'actual_real_consumers.json',dict(status='ACTUAL_REAL_3D_FIXED_INDEPENDENT_C33_OPTICAL_REVIEW',packet_sha256=sha(W/'actual.oegppt'),consumers=reports,scope='Actual original Blender Cycles CPU images and existing DISTS continuous. No automatic pass, no product GPU certification.'))
