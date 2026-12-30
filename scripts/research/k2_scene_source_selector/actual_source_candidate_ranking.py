"""Source-only candidate ranking qualification. No independent optic evaluator data.
Reuses actual PhysicalTraining and IndependentBundle via AST extraction (no train imports).
"""
from pathlib import Path
import ast,hashlib,json,math,os,sys,time,zlib,struct,collections,ctypes
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
ROOT=Path(__file__).resolve().parents[3];T=ROOT/'artifacts/tmp_probes'; W=T/'k2_scene_source_selector_20261230'; W.mkdir(exist_ok=True)
# Below normal priority affects only this process.
try: ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception: pass
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(ROOT/'src'))
from oegproc.codec.gate2_ab_fitter import _PhysicalSvbrdfLoss
torch.set_num_threads(2);torch.set_num_interop_threads(1)
SHA=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
J=lambda p:json.loads(Path(p).read_text('utf-8-sig'))
def dump(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False),'utf8')
def get_class(p,n):
    src=p.read_text('utf8');cls=next(i for i in ast.parse(src).body if isinstance(i,ast.ClassDef) and i.name==n)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(p),'exec'),globals())
    return hashlib.sha256(ast.get_source_segment(src,cls).encode()).hexdigest()
phy=ROOT/'scripts/research/k2_hierarchical_tokens/train.py';phsha=get_class(phy,'PhysicalTraining')
# Exact source implementation for paid scene directory, without importing code that may touch unrelated evidence.
comp=T/'k2_heterogeneous_scene_compiler_20261230/actual_heterogeneous_scene_compiler.py'
HEAD=struct.Struct('<8sHIIQI');ENTRY=struct.Struct('<32sQQI');MAGIC=b'OEGHSC01';VERSION=1
bundleclasssha=get_class(comp,'IndependentBundle')
B=T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair';PAIR=B/'actual_all254_native_pair_routes.json';PACK=B/'actual_rgb_repaired_full147_scene.oegsc';pair=J(PAIR)
assert SHA(PAIR)=='e87919cb0d490ce4681c3c86a549444bb9db77396c71ead0ad30ad03e3068c73';assert SHA(PACK)==pair['actual_scene_pack_sha256'] and PACK.stat().st_size==pair['actual_scene_pack_B'];bundle=IndependentBundle(PACK)
pr={r['material']:r for r in pair['rows']};counts=collections.Counter(c['sha256'] for r in bundle.metadata['recipes'] for c in r['components']);binding=bundle.metadata['binding_sha'];assert len(bundle.blob(binding))==bundle.blobs[binding][1]
NEW={8:[],51:[],197:[],207:[]};meta={}
def admit(mid,label,path,expected_sha,pkt,pk_sha,pk_b,receipt,source_sha=None):
    path=Path(path);pkt=Path(pkt);receipt=Path(receipt);assert SHA(pkt)==pk_sha and pkt.stat().st_size==pk_b
    if source_sha is not None:assert source_sha==pr[mid]['source_reference']['file_sha256']
    NEW[mid].append(dict(label=label,native_path=str(path),native_sha=expected_sha,actual_packet_path=str(pkt),actual_packet_sha=pk_sha,private_body_B=pk_b,shared_body_B=0,fee_scope='Actual prior standalone research packet; no integrated route/directory/Mip/runtime code certification',receipt_path=str(receipt),receipt_sha=SHA(receipt)))
for mid in [8,197]:
    for rate in ['025','050']:
        d=T/f'k2_scene_qtt_capacity_20261230/mat{mid}_rate{rate}';rp=d/'actual_decode_receipt.json';r=J(rp);e=J(d/'actual_encode_receipt.json')
        assert e['packet_sha256']==r['packet_sha256'] and e['packet_B']==r['packet_B'];admit(mid,'QTT'+rate,d/'native_u8.npy',r['native_sha256'],d/'actual.oegqtt',r['packet_sha256'],r['packet_B'],rp,e['source_sha256'])
C=T/'k2_scene_cgp_spatial_20261230';d=C/'base115343';p=d/'actual_receipt.json';r=J(p);admit(51,'chart_low',d/'native_u8.npy',r['native_SHA'],d/'base.oegchart2',r['packet_SHA'],r['B'],p,r['source_sha']);d=C/'independent_decode';p=d/'actual_decode_receipt.json';r=J(p);admit(51,'CGP',d/'native_u8.npy',r['native_SHA'],C/'actual_cgp.oegcgp',r['packet_SHA'],r['packet_B'],p)
S=T/'k2_scene_specialized_compiler_20261229';d=S/'actual_adaptive_buxus_highbudget';p=d/'decode_receipt.json';r=J(p);admit(207,'buxus_highbudget',d/'native_u8.npy',r['actual_native_npy_SHA'],d/'actual_buxus_highbudget.oegadp',r['actual_packet_SHA'],r['actual_packet_B'],p);e=J(d/'encode_receipt.json');assert e['actual_source_native_u8_SHA']==pr[207]['source_reference']['source_quantized_u8_diagnostic_SHA']
for mid in sorted(NEW):
    z=pr[mid]['candidate'];r=bundle.routes[mid];assert {c['role']:c['sha256'] for c in r['components']}==z['component_sha256'] and z['recipe']==r['id']
    parts=[]
    for c in r['components']:
        assert len(bundle.blob(c['sha256']))==c['B'];parts.append({**c,'scene_recipe_refcount':counts[c['sha256']]})
    NEW[mid].append(dict(label='scene:'+r['id'],native_path=z['path'],native_sha=z['file_sha256'],actual_packet_path=str(PACK),actual_packet_sha=pair['actual_scene_pack_sha256'],private_body_B=sum(c['B'] for c in parts if c['scene_recipe_refcount']==1),shared_body_B=sum(c['B'] for c in parts if c['scene_recipe_refcount']>1),fee_scope='Exact current scene recipe body; shared bodies deduplicated by SHA across recipes; global binding/header/directory/route metadata separate, no Mip/BC',parts=parts,route_meta_json_B=len(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()),group_count=len(r['groups']),route_material_ids=r['materials']))
assert sum(map(len,NEW.values()))==11
maskpath=T/'k2_chart_coverage_20261228/mat51/source_geometry/geometry_chart_ids_mat51.npy'; assert SHA(maskpath)=='bf194b17096d6183e32f5c2c6c05fda747a935ccedf1c5f99dbd7cf69c42f959'
# All points determined without candidate content or independent evaluator. Lattice cell centers and optional active-support max of native128 disjoint blocks.
P=128;angles=[0.,math.pi/2];NGRID=4
proto=dict(scope='source-only selection qualification, not final perceptual product approval; no imported observer view/scores',source_pair_manifest_SHA=SHA(PAIR),actual_scene_pack_SHA=SHA(PACK),physical_training_source_SHA=SHA(phy),physical_training_class_SHA=phsha,physical_GGX_LEAN_source_SHA=SHA(ROOT/'src/oegproc/codec/gate2_ab_fitter.py'),actual_original_bundle_class_SHA=bundleclasssha,patch_native_P=P,grid=NGRID,angles_radians=angles,source_only_active_mask_51_SHA=SHA(maskpath),material_source_samples={},candidates=NEW,global_binding_B=len(bundle.blob(binding)),scene_container_prefix_B=bundle.prefix,actual_scene_pack_B=bundle.size)
for mid in sorted(NEW):
    sr=pr[mid]['source_reference'];s=np.load(sr['path'],mmap_mode='r');assert SHA(sr['path'])==sr['file_sha256'] and list(s.shape)==pr[mid]['native_shape'] and s.dtype==np.float32
    h,w,_=s.shape;U=[];A=[];m=np.load(maskpath,mmap_mode='r') if mid==51 else None
    for i in range(NGRID):
        for j in range(NGRID):
            y0,y1=i*h//NGRID,(i+1)*h//NGRID;x0,x1=j*w//NGRID,(j+1)*w//NGRID
            U.append([((y0+y1-P)//2)//P*P,((x0+x1-P)//2)//P*P])
            if mid in (51,207):
                best=(-1,None,None)
                # Exact source occupancy over all blocks of the fixed stratum; no candidate data.
                for y in range(y0,y1,P):
                    for x in range(x0,x1,P):
                        a=m[y:y+P,x:x+P]!=0 if m is not None else s[y:y+P,x:x+P,8]>=sr['original_alpha_cutoff'];v=float(a.mean())
                        if v>best[0]:best=(v,y,x)
                if best[0]>0:A.append([best[1],best[2],best[0]])
    proto['material_source_samples'][mid]=dict(uniform=U,active_support=A,alpha_mode=sr['alpha_mode'],cutoff=sr['original_alpha_cutoff'],actual_source_file_sha=sr['file_sha256'],actual_source_shape=list(s.shape),support_kind='actual chart mask' if mid==51 else 'source MASK alpha' if mid==207 else 'not available: uniform only')
# Freeze complete protocol before reading candidate samples/scoring.
protofile=W/'preregistered_source_selector.json';assert not protofile.exists();dump(protofile,proto);print('FROZEN',SHA(protofile),flush=True)

def tensor(a,alpha_mode,cutoff,source=False):
    v=np.array(a,dtype=np.float32,copy=True)
    if source:v[...,3:5]=.5+.5*v[...,3:5]
    else:v/=255.
    assert np.isfinite(v).all() and v.min()>=-1.e-5 and v.max()<=1.00001
    raw=v[...,8].copy()
    # Original PhysicalTraining.render uses Aux as opacity. Apply actual material alpha semantic only;
    # preserve raw Aux separate, and do not falsely make OPAQUE aux an opacity channel.
    if alpha_mode=='OPAQUE':v[...,8]=1
    elif alpha_mode=='MASK':v[...,8]=(v[...,8]>=cutoff)
    else:assert alpha_mode=='BLEND'
    return torch.from_numpy(v).permute(2,0,1)[None],raw
loss=PhysicalTraining().eval();rows=[];start=time.perf_counter()
with torch.inference_mode():
    for mid in sorted(NEW):
        mmeta=proto['material_source_samples'][mid];sr=pr[mid]['source_reference'];src=np.load(sr['path'],mmap_mode='r');sets={'uniform':mmeta['uniform']}
        if mmeta['active_support']:sets['active_support']=[r[:2] for r in mmeta['active_support']]
        for c in NEW[mid]:
            p=Path(c['native_path']);assert SHA(p)==c['native_sha'];arr=np.load(p,mmap_mode='r');assert list(arr.shape)==pr[mid]['native_shape'] and arr.dtype==np.uint8
            strata={}
            for setname,coords in sets.items():
                ms=[]
                for y,x in coords:
                    a,araw=tensor(src[y:y+P,x:x+P],mmeta['alpha_mode'],mmeta['cutoff'],True);b,braw=tensor(arr[y:y+P,x:x+P],mmeta['alpha_mode'],mmeta['cutoff']);v={}
                    for angle in angles:
                        loss.lights(angle);tot,pred,target,stats=loss(b,a);rec={**stats,'existing_PhysicalTraining_total':float(tot)}
                        # Existing renderer produces two RGB lighting legs. Keep optical effects interpretable.
                        for j,tag in [(0,'ordinary'),(3,'grazing')]:
                            pp=pred[:,j:j+3];tt=target[:,j:j+3]
                            rec[tag+'_coarse_render_L1']=sum(float((F.avg_pool2d(pp,k)-F.avg_pool2d(tt,k)).abs().mean()) for k in (4,16))/2
                            rec[tag+'_local_render_std_L1']=sum(float(((F.avg_pool2d(pp.square(),k)-F.avg_pool2d(pp,k).square()).clamp_min(1e-6).sqrt()-(F.avg_pool2d(tt.square(),k)-F.avg_pool2d(tt,k).square()).clamp_min(1e-6).sqrt()).abs().mean()) for k in (8,32))/2
                        for k,val in rec.items():v[k]=v.get(k,0.)+val/len(angles)
                    v['raw_aux_L1_diag']=float(np.abs(araw-braw).mean());v['cutoff_support_difference_diag']=float(((araw>=mmeta['cutoff'])!=(braw>=mmeta['cutoff'])).mean()) if mmeta['alpha_mode']=='MASK' else 0.;ms.append(v)
                strata[setname]={'patches':len(ms),'mean':{k:float(np.mean([s[k] for s in ms])) for k in ms[0]},'p90':{k:float(np.quantile([s[k] for s in ms],.9)) for k in ms[0]}}
            rows.append(dict(material=mid,label=c['label'],source_native_file_SHA=sr['file_sha256'],native_file_SHA=c['native_sha'],actual_packet_SHA=c['actual_packet_sha'],private_body_B=c['private_body_B'],shared_body_B=c['shared_body_B'],fee_scope=c['fee_scope'],strata=strata));print(mid,c['label'],strata['uniform']['mean']['existing_PhysicalTraining_total'],strata.get('active_support',{}).get('mean',{}).get('existing_PhysicalTraining_total'),flush=True)
rec=dict(scope='Source-only ranking; no frozen Judge coordinates, observer labels or DISTS read. Existing scalar objective is a training preference, NOT perceptual gate; alpha semantic adapter, fixed strata. Scores only M0 native source samples, no geometry shading beyond pointwise GGX/LEAN and no Post-BC/Mip/production claim.',preregistration_SHA=SHA(protofile),actual_candidates=len(rows),elapsed_s=time.perf_counter()-start,rows=rows)
for mid in sorted(NEW):
    rr=[r for r in rows if r['material']==mid];rec[f'mat{mid}_source_preference_uniform']=[r['label'] for r in sorted(rr,key=lambda r:r['strata']['uniform']['mean']['existing_PhysicalTraining_total'])];
    if 'active_support' in rr[0]['strata']:rec[f'mat{mid}_source_preference_active']=[r['label'] for r in sorted(rr,key=lambda r:r['strata']['active_support']['mean']['existing_PhysicalTraining_total'])]
p=W/'actual_source_candidate_ranking_receipt.json';dump(p,rec);print('FINISHED',SHA(p),time.perf_counter()-start,flush=True)
