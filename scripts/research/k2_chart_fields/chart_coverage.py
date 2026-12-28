"""C11 bounded cross-category C10 research; exact historic chart/physical codecs, actual scene expense accounting."""
from pathlib import Path
import sys,collections,json,hashlib,math,gc,subprocess
import numpy as np,cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'scripts/research/k2_chart_fields'),str(ROOT/'scripts/research/k2_upv')]
import chart_data_fix as f
import chart_codec as c
import run_bistro_sg2mr as sg
import codec_s2a as s2a
from oegproc.gltf_io import UniversalGltfScene
from oegproc import paths
from oegproc.uv.partition import partition
W=ROOT/'artifacts/tmp_probes/k2_chart_coverage_20261228'
R=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228'
P=ROOT/'artifacts/tmp_probes'; DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md'
REG='d926396'; LOCK='0679f88aaa776c59d290ff25c66617544cf9603327305abf85a3c033efdd697e'
IDS=(246,18,113,51)
def setup():
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT)
    assert hashlib.sha256(old).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(old)
    assert c.sha(c.CJ)=='20b49ec4a017e0ad02f44606aed488dc5f98a996ff3cbbd23ab8032fae748d97'
    assert c.sha(c.DJ)=='81795e834bad0c17db5d707fde1f72520834b36788ea46b54269f3469bc85a5c'
    assert subprocess.check_output(['git','-C',str(c.PACK),'rev-parse','HEAD'],text=True).strip()=='123d57e0ef22adb5ae5f09b435c69f0589f521d1'
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(old)
def census():
    sc=UniversalGltfScene(paths.BISTRO_GLTF_PATH)
    bp=P/'bistro_slot_sg2mr_20261226/bistro_254_material_bindings.oegbsg'
    ip=P/'step2a_uv_cov2x2_bistro_20261227/bistro_slots_s2a/bistro_s2a_uv_only_target.oegidx'
    B=sg.decode_bistro_material_bindings_independent(bp.read_bytes())
    I={q['im_id']:q['length'] for q in s2a.unpack_bistro_slot_index(ip.read_bytes())}
    refs=collections.defaultdict(set)
    for mat in B:
        for im in set(mat['slots'].values()):
            if im in I:refs[im].add(mat['mat_index'])
    meshinds=collections.defaultdict(list)
    for k,x in enumerate(sc.gltf['meshes']):
        p=x['primitives'][0]
        meshinds[p.get('material')].append((k,sc.gltf['accessors'][p['indices']]['count']//3))
    inst=collections.Counter(n.get('mesh') for n in sc.gltf['nodes'] if 'mesh' in n)
    mats=[]
    for m in B:
        mi=m['mat_index']; ids=sorted(v for v in set(m['slots'].values()) if v in I)
        ms=meshinds[mi];cost=sum(I[i] for i in ids)
        rows=[dict(im_id=i,bytes=I[i],referencing_materials=sorted(refs[i]),uri=sc.gltf['images'][i]['uri']) for i in ids]
        mats.append(dict(mat=mi,name=m['name'],native_hw=m['display_hw_svbrdf'],alpha=m['alpha_mode'],total_slot_bytes=cost,exclusively_removable_B=sum(I[i] for i in ids if refs[i]=={mi}),slots=rows,mesh_count=len(ms),sum_mesh_triangles=sum(t for _,t in ms),max_mesh_triangles=max((t for _,t in ms),default=0),mesh_instances=sum(inst[k] for k,_ in ms),max_cost_mesh=next((k for k,t in sorted(ms,key=lambda v:-v[1])),None),source_roughness_factor=m['roughness_factor'],source_glossiness_factor=m['glossiness_factor']))
    logical=1050988544;base=32601747
    # Descriptive topology cohorts, not a qualification or quality gate.
    cohorts=[]
    for key,eligible in [('all',set(range(254))),('opaque_mesh_max>=1000',{m['mat'] for m in mats if m['alpha']=='OPAQUE' and m['max_mesh_triangles']>=1000}),('opaque_mesh_max>=5000',{m['mat'] for m in mats if m['alpha']=='OPAQUE' and m['max_mesh_triangles']>=5000}),('opaque_mesh_max>=10000',{m['mat'] for m in mats if m['alpha']=='OPAQUE' and m['max_mesh_triangles']>=10000}),('C11_selected',set(IDS)),('C11_plus_C10_curtain',set(IDS)|{247})]:
        removable=sum(I[i] for i in I if refs[i] and refs[i]<=eligible); touched=sum(I[i] for i in I if refs[i]&eligible)
        cohorts.append(dict(label=key,material_count=len(eligible),touching_slot_union_B=touched,removable_slot_union_B_if_all_eligible_replaced=removable,share_of_base=removable/base))
    c.write_json(R/'scene_census.json',dict(binding_sha256=c.sha(bp),slot_index_sha256=c.sha(ip),unique_slot_count=len(I),unique_slot_bytes=sum(I.values()),logical_texels=logical,old_scene_B=base,goal_B=[math.floor(logical*.025/8),math.floor(logical*.05/8)],cohorts=cohorts,materials=mats,scope='Physical renderer eligibility not implied by geometry triangle count. No double-counting shared image IDs.'))
    return mats

def export_real_mesh(sc,md,maps,out,work,rep,mi,mat):
    # Same independent Blender consumer as C10. Choose largest authored actual mesh by source triangles; ties stable.
    k=mat['max_cost_mesh'];node=next(i for i,n in enumerate(sc.gltf['nodes']) if n.get('mesh')==k)
    p=sc.read_primitive(k,tangents=True);uv=sc.material(mi).bindings['nm'].sampled_uv(p.uv_sets)
    assert p.material==mi and p.authored
    assert all(np.array_equal(b.sampled_uv(p.uv_sets),uv) for b in sc.material(mi).bindings.values())
    fp=work/f'source_mesh{k}.npz';np.savez(fp,position=p.position,normal=p.normal,tangent=p.tangent,uv=uv,triangles=p.triangles,world=sc.world_mat(node))
    def write(v,name):
        fn=work/name;a=np.rint(np.clip(v,0,1)*65535).astype(np.uint16)
        assert cv2.imwrite(str(fn),np.ascontiguousarray(a[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1])
        return dict(path=str(fn),sha256=c.sha(fn))
    files={}
    for name,v in [('source',maps),('reconstruction',c.to_maps(out))]:
        nx,ny=v['nx'],v['ny'];nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz)
        files[name]=dict(albedo=write(v['albedo'],f'{name}_color.png'),normal=write(np.stack([nx/l,ny/l,nz/l],axis=-1)*.5+.5,f'{name}_normal.png'),arm=write(np.stack([v['ao'],v['rough'],v['metal']],axis=-1),f'{name}_arm.png'))
    c.write_json(rep/'inputs.json',dict(mesh=k,node=node,vertices=len(p.position),triangles=len(p.triangles),source_mesh_sha256=c.sha(fp),authored_tangent=p.authored,material=mi,source_dds={sc.gltf['images'][i]['uri']:c.sha(sc.base_dir/sc.gltf['images'][i]['uri']) for i in md['slots'].values()},texture_files=files))

def run(mi,mat):
    work=W/f'mat{mi}';rep=R/f'mat{mi}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True)
    assert not (work/'actual.oegchart2').exists()
    scene,md,source=c.canonical_source(mi);assert md['alpha_mode']=='OPAQUE' and 'nm' in md['slots']
    h,w=md['display_hw_svbrdf'];geodir=work/'source_geometry';geodir.mkdir(exist_ok=True)
    c.AUD=geodir
    inds=[i for i,m in enumerate(scene.gltf['meshes']) if m['primitives'][0].get('material')==mi]
    actual=partition(scene,inds,(h,w),slot='nm').islands
    np.save(geodir/f'geometry_chart_ids_mat{mi}.npy',actual);del actual
    active,geom=c.geometry_mask(scene,md);src=c.to_u8(source)
    assert active.shape==src.shape[:2]; default=np.median(src[active],axis=0).astype(np.uint8);areas=c.charts(src,active)
    survey={key:dict(min=float(v[active].min()),max=float(v[active].max()),mean=float(v[active].mean()),std=float(v[active].std())) for key,v in source.items() if v.ndim==2}
    survey['canonical_albedo_std']=source['albedo'][active].std(axis=0).tolist()
    budget=math.floor(h*w*.05/8);del src;gc.collect()
    c.MAGIC=f.MAGIC;c.jxl_encode=f.new_encode;c.jxl_decode=f.new_decode
    target=max(4*len(areas),round(budget*1.1));lo=hi=0;chosen=None;attempts=[]
    for k in range(5):
        case=work/f'attempt{k}';case.mkdir(exist_ok=True);start=len(f.row_records)
        blob,row=c.pack_one(areas,(h,w),target,default,case)
        row.update(fixed_group_details=f.row_records[start:],budget=budget)
        attempts.append(row);print(mi,'C11_ACTUAL_BYTES',len(blob),row['actual_chart_grid_texels'],flush=True)
        if len(blob)<=budget:
            if chosen is None or row['actual_chart_grid_texels']>chosen[1]['actual_chart_grid_texels']:chosen=(blob,row)
            lo=target
            if len(blob)>.95*budget:break
        else:hi=target
        target=max(4*len(areas),round((lo+hi)/2) if lo and hi else (round(target*budget/max(1,len(blob))*.96) if not lo else round(target*min(1.8,budget/len(blob)*.97))))
        if any(q['grid_target']==target for q in attempts):break
    del areas;gc.collect()
    if chosen is None:
        c.write_json(rep/'summary.json',dict(status='NO_BUDGET_PACKET',material=mi,attempts=attempts,geometry=geom,survey=survey))
        return
    blob,row=chosen;fp=work/'actual.oegchart2';fp.write_bytes(blob);row.update(packet=str(fp),sha256=c.sha(fp),actual_bytes=len(blob),bpp=8*len(blob)/(w*h))
    dd=work/'decode';dd.mkdir(exist_ok=True);out,owner,full=c.decode_region(fp.read_bytes(),(0,0,w,h),dd)
    np.save(work/'reconstructed_u8.npy',out);geom['active_missing_in_paid_guard']=int((active&(owner==0)).sum());geom['active_not_in_paid_polygon']=int((active&(owner<2)).sum());loc=[]
    for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117)):
        a,_,st=c.decode_region(fp.read_bytes(),(x,y,x+288,y+288),dd)
        delta=int(np.abs(a.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16)).max());assert delta==0
        st.update(origin=[x,y],max_code_delta=delta);loc.append(st)
    export_real_mesh(scene,md,source,out,work,rep,mi,mat)
    vis=c.save_ab(source,c.to_maps(out),rep)
    c.write_json(rep/'summary.json',dict(status='ACTUAL_CORRECTED_CHART_CANDIDATE_NOT_CERTIFIED',material=mi,name=md['name'],geometry=geom,source_survey=survey,ledger=row,rate_attempts=attempts,full_decode=full,local_decode=loc,native_ab=vis,expense=mat))
    print('C11_FINISHED',mi,row['actual_bytes'],row['bpp'],geom['active_missing_in_paid_guard'],flush=True)
if __name__=='__main__':
    setup();mats=census()
    for mi in map(int,sys.argv[1:]):
        assert mi in IDS
        run(mi,next(m for m in mats if m['mat']==mi))
