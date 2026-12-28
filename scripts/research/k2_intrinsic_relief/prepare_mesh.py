"""Actual source meshes and unchanged original renderer inputs for C18, all arms same geometry/camera."""
from pathlib import Path
import sys,ast,json,shutil,numpy as np,cv2,hashlib
import codec
import chart_codec as c
from common import canonical_source,sha,write_json,restrict_cpu
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ROOT=codec.ROOT;W=codec.W;R=codec.R;restrict_cpu();cv2.setNumThreads(2)
old=ROOT/'scripts/research/k2_chart_3d/prepare_r2_real_mesh.py'
tree=ast.parse(old.read_text('utf8'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='views_for')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(old),'exec'))
def export(m,work,tag):
    nx,ny=m['nx'],m['ny'];nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz)
    colors={'color':m['albedo'],'normal':np.stack([nx/l,ny/l,nz/l],axis=-1)*.5+.5,'arm':np.stack([m['ao'],m['rough'],m['metal']],axis=-1)}
    out={}
    for n,v in colors.items():
        p=work/f'{tag}_{n}.png';a=np.rint(np.clip(v,0,1)*65535).astype(np.uint16);assert cv2.imwrite(str(p),np.ascontiguousarray(a[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1]);out[n]=dict(path=str(p),sha256=sha(p))
    return out
def run(mi):
    work=W/f'mat{mi}';rep=R/f'mat{mi}';oldw=ROOT/f'artifacts/tmp_probes/k2_r2_real_mesh_20261228/mat{mi}';oldr=ROOT/f'artifacts/gate_reports/k2_r2_real_mesh_20261228/mat{mi}'
    sr=work/'mesh_render';sr.mkdir(exist_ok=True);rr=rep/'mesh_render';rr.mkdir(exist_ok=True)
    if mi in (5,202):
        src=next(oldw.glob('source_mesh*.npz'));shutil.copyfile(src,sr/src.name);meta=json.loads((oldr/'inputs.json').read_text('utf8'))
        for n in ('color','normal','arm'):shutil.copyfile(oldw/f'source_{n}.png',sr/f'source_{n}.png')
        original=json.loads((oldr/'views_source.json').read_text('utf8'));views=original['views']
        for k in ('ordinary','detail'):shutil.copyfile(oldr/f'{k}_source.png',rr/f'{k}_source.png')
        info=dict(mesh=meta['mesh'],source_geometry_sha256=sha(sr/src.name),reused_existing_source_views=True,source_view_file_sha256=sha(oldr/'views_source.json'))
    else:
        sc,md,ss=canonical_source(mi);m=next(a for a in json.loads((ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf8'))['materials'] if a['mat']==mi)
        mid=m['max_cost_mesh'];node=next(i for i,n in enumerate(sc.gltf['nodes']) if n.get('mesh')==mid);pp=sc.read_primitive(mid,tangents=True);uv=sc.material(mi).bindings['nm'].sampled_uv(pp.uv_sets);assert pp.authored and all(np.array_equal(b.sampled_uv(pp.uv_sets),uv) for b in sc.material(mi).bindings.values())
        fn=sr/f'source_mesh{mid}.npz';np.savez(fn,position=pp.position,normal=pp.normal,tangent=pp.tangent,uv=uv,triangles=pp.triangles,world=sc.world_mat(node));views=views_for(np.load(fn))['views'];info=dict(mesh=mid,node=node,source_geometry_sha256=sha(fn),source_texture_sha256=export(ss,sr,'source'),reused_existing_source_views=False);del ss
    # Source-only fixed alternate incident light, matching detail camera.
    detail=views['detail'];target=np.array(detail.get('target',[0,0,0]));cam=np.array(detail['cam']);delta=cam-target
    axis=np.cross(delta,[0.,0.,1.])
    if np.linalg.norm(axis)<.001:axis=np.cross(delta,[1.,0.,0.])
    axis/=np.linalg.norm(axis)
    views['challenge']=dict(detail,key=(target+delta*.32+2.3*axis).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25)
    result={}
    for arm in ('relief','direct'):
        source=work/arm/'reconstructed_u8.npy';assert source.is_file();result[arm]=export(c.to_maps(np.load(source)),sr,arm)
    info.update(views=views,actual_decoded_texture_hashes=result)
    write_json(rr/'inputs.json',info);print('C18_MESH_PREP',mi,flush=True)
if __name__=='__main__':
    for mi in map(int,sys.argv[1:]):run(mi)
