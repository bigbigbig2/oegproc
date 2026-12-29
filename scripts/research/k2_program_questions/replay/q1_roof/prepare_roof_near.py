"""Source geometry-only near view setup and exact authored mesh renderer reuse."""
import json,sys,pathlib,os,shutil,numpy as np
P=pathlib.Path(__file__).parent/'roof13_33'
B=P/'actual_mesh';E=P/'one_edge_carrier'/'actual_mesh'
a=np.load(B/'source_mesh50.npz');pos=a['position'];uv=a['uv'];tri=a['triangles'];norm=a['normal'];scale=np.ptp(pos,axis=0).max();q=(pos-(pos.max(0)+pos.min(0))/2)/scale;t=q[tri];u=uv[tri];du=u[:,1]-u[:,0];dv=u[:,2]-u[:,0]
area=.5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);ua=.5*np.abs(du[:,0]*dv[:,1]-du[:,1]*dv[:,0]);valid=np.flatnonzero((area>1e-8)&(ua>1e-8));i=valid[np.argmax(area[valid])]
r=np.sqrt(area[i]/ua[i]);target=t[i].mean(0);normal=norm[tri[i]].mean(0);normal/=np.linalg.norm(normal)
tan=a['tangent'][tri[i],:3].mean(0);tan-=normal*np.dot(normal,tan);tan/=np.linalg.norm(tan);direction=normal+.20*tan;direction/=np.linalg.norm(direction)
base=dict(cam=(target+3*direction).tolist(),scale=float(r*768/4096*2.5),target=target.tolist(),key=(target+2.3*normal+.7*tan).tolist(),key_power=180,key_size=1.1,key_y=.9,fill_power=30,rim_power=40)
alt=base|dict(key=(target+.35*normal+2.3*tan).tolist(),key_power=150,key_size=.28,key_y=1.4,fill_power=12,rim_power=25)
views={'true_near':base,'true_near_alt_light':alt}
meta=dict(triangle=int(i),normalized_geometry_units_per_uv=float(r),approx_texels_per_display_pixel_geometric_mean=2.5,canonical_native_map=4096,true_original_normal_map=2048,views=views,scope='Source triangle centroid, same camera and alternate light before seeing new candidate')
(P/'true_near_camera.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
for source,where,v in [(B,P/'true_near_base',views),(E,P/'one_edge_carrier'/'true_near_and_mesh',json.loads((B/'inputs.json').read_text())['views']|views)]:
 where.mkdir(exist_ok=False)
 for x in source.iterdir():
  if x.suffix in ('.png','.npz') and (x.name.startswith(('source_','reconstruction_'))):os.link(x,where/x.name)
 d=json.loads((source/'inputs.json').read_text());d['views']=v;(where/'inputs.json').write_text(json.dumps(d,indent=2),encoding='utf8')
