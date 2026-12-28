"""Source-only tight actual bark surface view to avoid background dilution in whole tree view."""
from pathlib import Path
import json,sys,numpy as np
ROOT=Path(__file__).resolve().parents[3];mi=105;R=ROOT/f'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat{mi}/mesh_render';info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];W=ROOT/f'artifacts/tmp_probes/k2_intrinsic_relief_20261228/mat{mi}/mesh_render'
a=np.load(W/f'source_mesh{mid}.npz');p=a['position'].astype(np.float64);q=(p-(p.min(0)+p.max(0))/2)/np.ptp(p,axis=0).max();tri=a['triangles'];area=np.linalg.norm(np.cross(q[tri[:,1]]-q[tri[:,0]],q[tri[:,2]]-q[tri[:,0]]),axis=1)/2;k=int(np.argmax(area))
target=q[tri[k]].mean(0);n=a['normal'][tri[k]].mean(0);n=n/np.linalg.norm(n)
v=dict(cam=(target+3*n).tolist(),target=target.tolist(),scale=.075,key=(target+2.5*n+np.array([.2,-.1,.35])).tolist(),key_size=.55,key_y=.9,key_power=160,fill_power=18,rim_power=24)
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/mat{mi}/mesh_render';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat{mi}/mesh_render'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("('source','reconstruction')","('source','relief','direct','micro')").replace('detail_only=False',f'views={{"focus": {v!r}}};detail_only=False')
code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
code=code.replace("'render_config.json'","'focus_render_config.json'")
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
