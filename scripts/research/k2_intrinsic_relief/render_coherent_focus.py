"""C31 source-only true close repeated-brick witness; no re-encoding."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C31_coherent_carriers/mat122/mesh_render';W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C31_coherent_carriers/mat122/mesh_render'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];a=np.load(W/f'source_mesh{mid}.npz')
p=a['position'].astype(np.float64);uv=a['uv'];tri=a['triangles'];q=(p-(p.min(0)+p.max(0))/2)/np.ptp(p,axis=0).max()
e=q[tri[:,1]]-q[tri[:,0]];f=q[tri[:,2]]-q[tri[:,0]];ar=np.linalg.norm(np.cross(e,f),axis=1);j=int(np.argmax(ar));idx=tri[j]
u=e[j]/np.linalg.norm(e[j]);n=np.cross(e[j],f[j]);n/=np.linalg.norm(n)
nn=a['normal'][idx].mean(0);n*=np.sign(n@nn);v=np.cross(n,u)
T=np.array([[e[j]@u,f[j]@u],[e[j]@v,f[j]@v]]);U=(uv[idx[1:]]-uv[idx[0]]).T*2048;sv=np.linalg.svd(U@np.linalg.inv(T),compute_uv=False);scale=2.5*768/np.sqrt(sv.prod())
target=q[idx].mean(0);cam=(target+3*n).tolist()
focus=dict(cam=cam,target=target.tolist(),scale=float(scale),key=(target+2.5*n+np.array([.2,-.1,.35])).tolist(),key_size=.55,key_y=.9,key_power=160,fill_power=18,rim_power=24)
challenge=dict(focus,key=(target+.7*n+2.3*u).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25)
views={'focus':focus,'focus_challenge':challenge}
(R/'source_actual_focus_selection.json').write_text(json.dumps(dict(actual_source_triangle=j,original_uv_range=[uv.min(0).tolist(),uv.max(0).tolist()],actual_source_singular_texels=sv.tolist(),source_focus_native_texel_per_pixel=2.5,source_only_no_image_score=True,views=views),indent=2),'utf8')
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C31_coherent_carriers/mat122/mesh_render';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C31_coherent_carriers/mat122/mesh_render'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("('source','reconstruction')","('source','control','harmonic')").replace('detail_only=False',f'views={views!r};detail_only=False')
code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));").replace("'render_config.json'","'focus_render_config.json'")
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
