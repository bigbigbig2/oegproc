"""C10 actual source curtain mesh544 and canonical/actual decoded textures for independent Cycles witness."""
from pathlib import Path
import sys,json,cv2,numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2);W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar';W.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
sc,md,m=canonical_source(247);meshes=[]
for mid,nid in [(544,5816)]:
 p=sc.read_primitive(mid,tangents=True);assert p.material==247 and p.authored
 uv=sc.material(247).bindings["nm"].sampled_uv(p.uv_sets);assert all(np.array_equal(b.sampled_uv(p.uv_sets),uv) for b in sc.material(247).bindings.values())
 fn=W/f"source_mesh{mid}.npz";np.savez(fn,position=p.position,normal=p.normal,tangent=p.tangent,uv=uv,triangles=p.triangles,world=sc.world_mat(nid));meshes.append(dict(mesh=mid,node=nid,name=sc.gltf["meshes"][mid]["name"],vertices=len(p.position),triangles=len(p.triangles),authored_tangents=p.authored,mesh_sha256=sha(fn),source_world=sc.world_mat(nid).tolist()))
f=ROOT/'artifacts/tmp_probes/k2_chart_data_fix_20261228/mat247/reconstructed_u8.npy';u=np.load(f,mmap_mode='r');assert u.shape==(*m["nx"].shape,9);q={'albedo':u[:,:,:3].astype(np.float32)/255,'nx':u[:,:,3].astype(np.float32)/127.5-1,'ny':u[:,:,4].astype(np.float32)/127.5-1}
for i,k in enumerate(('rough','ao','metal','aux'),5):q[k]=u[:,:,i].astype(np.float32)/255

def write(a,n):
 p=W/n;a=np.rint(np.clip(a,0,1)*65535).astype(np.uint16);a=np.ascontiguousarray(a[:,:,::-1]);assert cv2.imwrite(str(p),a,[cv2.IMWRITE_PNG_COMPRESSION,1]);return dict(path=str(p),sha256=sha(p))
files={};stats={}
for name,v in [('source',m),('reconstruction',q)]:
 nx=v['nx'];ny=v['ny'];nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz);norm=np.stack([nx/l,ny/l,nz/l],axis=-1)*.5+.5
 files[name]={'albedo':write(v['albedo'],name+'_color.png'),'normal':write(norm,name+'_normal.png'),'arm':write(np.stack([v['ao'],v['rough'],v['metal']],axis=-1),name+'_arm.png')};stats[name]={k:[float(v[k].min()),float(v[k].max()),float(v[k].std())] for k in ('rough','ao','metal','aux')};print(name,stats[name],flush=True)
write_json(R/'inputs.json',dict(meshes=meshes,material=247,material_name=md["name"],canonical_src=md,actual_reconstruction_sha256=sha(f),actual_packet_sha256=sha(f.with_name('actual.oegchart2')),actual_packet_bytes=f.with_name('actual.oegchart2').stat().st_size,source_dds={sc.gltf['images'][i]['uri']:sha(sc.base_dir/sc.gltf['images'][i]['uri']) for i in md['slots'].values()},texture_files=files,canonical_channels_stats=stats,export_code_sha256=sha(__file__)))
