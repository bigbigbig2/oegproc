"""C35 actual distinct live source-slot parameterized variant capacity; source only."""
from pathlib import Path
import sys, os, re, json, hashlib, subprocess, time, math
os.environ.setdefault("OPENBLAS_NUM_THREADS","4");os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np, cv2
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src')]
from common import write_json,sha,restrict_cpu
from oegproc.gltf_io import UniversalGltfScene
from oegproc import paths
restrict_cpu();cv2.setNumThreads(4)
W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_source_variants'
R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C35_source_variants'
DOC='docs/research/20261228-k2-intrinsic-relief.md';REG='3e0faf6'
CENSUS=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json'
def original():
    root=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT)
    assert (ROOT/DOC).read_bytes().startswith(root)
    R.mkdir(exist_ok=True);W.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(root)
    d=json.loads(CENSUS.read_text('utf8'));return {t['im_id']:t for m in d['materials'] for t in m['slots']}
def source_role(name,role):
    s=Path(name).stem.lower()
    if s.endswith('_ddna'):return 'ddna',(0,1,3)
    if s.endswith('_diff') or role=={'bc'}:return 'diff',(0,1,2,3)
    if s.endswith('_spec') or role=={'mr'}:return 'spec',(0,1,2)
    if role=={'oc'}:return 'oc',(0,)
    if role=={'em'}:return 'em',(0,1,2)
    return 'other_'+''.join(sorted(role)),(0,1,2,3)
def name_group(t):
    n=re.sub(r'(_ddna|_diff|_spec|_emi|_displ)$','',Path(t['uri']).stem.lower())
    return re.sub(r'([0-9])(?:_?[a-z])$',r'\1',n)
def actual_data(scene,rec):
    a,_=scene.load_image_rgba(rec['im_id'])
    a=np.ascontiguousarray(a[:,:,rec['channels']]);assert a.dtype==np.uint8
    return a
def linear(a,k):
    a=a.astype(np.float32)/255 if a.dtype==np.uint8 else a.copy()
    if k in ('diff','spec','em'):
        v=a[:,:,:3]
        a[:,:,:3]=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
    return a
def code(a,k):
    a=np.clip(a,0.,1.).copy()
    if k in ('diff','spec','em'):
        v=a[:,:,:3]
        a[:,:,:3]=np.where(v<=.0031308,v*12.92,1.055*np.power(v,1/2.4)-.055)
    return np.rint(a*255).astype(np.uint8)
def grid(a,k,s):
    # Original numeric fields stay numeric; color in linear radiometry.
    x=cv2.resize(linear(a,k),(s,s),interpolation=cv2.INTER_AREA)
    if x.ndim==2:x=x[:,:,None]
    return x
def high(x):
    y=cv2.GaussianBlur(x,(0,0),2.,borderType=cv2.BORDER_REFLECT_101)
    if y.ndim==2:y=y[:,:,None]
    return x-y
def corr(aa,bb):
    a=aa.reshape(-1,aa.shape[-1]).astype(np.float64);b=bb.reshape(-1,bb.shape[-1]).astype(np.float64)
    a-=a.mean(0);b-=b.mean(0)
    sa=np.linalg.norm(a,axis=0);sb=np.linalg.norm(b,axis=0)
    c=np.zeros(a.shape[1]);both=(sa>1e-8)&(sb>1e-8)
    c[both]=(a[:,both]*b[:,both]).sum(0)/sa[both]/sb[both]
    valid=sb>1e-8
    return float(np.mean(np.abs(c[valid]))) if valid.any() else 0.,c.tolist(),(sa/np.sqrt(len(a))).tolist(),(sb/np.sqrt(len(b))).tolist()
def feature_mats(x):
    # N,H,W,C; independent source field normalized covariance.
    arr=x.reshape(x.shape[0],-1,x.shape[-1]).transpose(2,0,1).copy()
    arr-=arr.mean(2,keepdims=True)
    norm=np.linalg.norm(arr,axis=2,keepdims=True);arr/=np.maximum(norm,1e-12)
    out=np.abs(arr@arr.transpose(0,2,1));active=norm[:,:,0]>1e-8
    score=(out*active[:,None,:]).sum(0)/np.maximum(active.sum(0),1)[None,:]
    np.fill_diagonal(score,0);return score
def spectral(x):
    s=np.log1p(np.abs(np.fft.rfft2(x,axes=(1,2)))*64)
    return feature_mats(s.astype(np.float32))
def native_identity(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()
def scan():
    raw=original();scene=UniversalGltfScene(paths.BISTRO_GLTF_PATH)
    roles={i:set() for i in raw}
    for mi in range(len(scene.gltf['materials'])):
        m=scene.material(mi)
        for key,b in m.bindings.items():
            if b.image in roles:roles[b.image].add(key)
    records={};g64={};g128={};step=time.perf_counter()
    for n,(i,t) in enumerate(sorted(raw.items()),1):
        k,channels=source_role(t['uri'],roles[i]);r=dict(t,role=k,channels=list(channels),bindings=sorted(roles[i]),group=name_group(t))
        a=actual_data(scene,r);r.update(native_hw=list(a.shape[:2]),actual_relevant_code_sha=native_identity(a))
        path=scene.base_dir/scene.gltf['images'][i]['uri'];r['source_file_sha']=sha(path)
        g64[i]=grid(a,k,64);g128[i]=grid(a,k,128);records[i]=r;del a
        if n%40==0:print('C35_SOURCE_READ',n,len(raw),round(time.perf_counter()-step,2),flush=True)
    write_json(R/'actual_source_slot_inventory.json',dict(source_ledger_sha=sha(CENSUS),rows=list(records.values())))
    ids_by_role={}
    for i,r in records.items():ids_by_role.setdefault(r['role'],[]).append(i)
    pairs={}
    for k,ids in ids_by_role.items():
        if len(ids)<2:continue
        x=np.stack([g64[i] for i in ids]);h=np.stack([high(v) for v in x])
        s0=feature_mats(x);s1=feature_mats(h);ss=spectral(h)
        for j,d in enumerate(ids):
            direct=(.5*(s0[:,j]+s1[:,j])).argsort()[-3:]
            spectra=ss[:,j].argsort()[-3:]
            named=[i for i,t in enumerate(ids) if t!=d and records[t]['group']==records[d]['group']]
            for i in set(direct)|set(spectra)|set(named):
                a=ids[i]
                if a!=d:pairs.setdefault((a,d),dict(role=k,direct64_low=float(s0[i,j]),direct64_high=float(s1[i,j]),spectral64=float(ss[i,j]),named=(i in named)))
    result=[]
    for (a,b),r in pairs.items():
        u,v=g128[a],g128[b];hu,hv=high(u),high(v)
        lo0,_,_,_=corr(u,v);hi0,_,_,_=corr(hu,hv)
        channel=int(np.argmax(np.std(hv,axis=(0,1))))
        sa=np.ascontiguousarray(hu[:,:,channel]);sb=np.ascontiguousarray(hv[:,:,channel])
        shift,response=cv2.phaseCorrelate(sa,sb)
        dx,dy=(round(float(x)) if math.isfinite(x) else 0 for x in shift)
        best=None
        for sy,sx in ((0,0),(dy,dx),(-dy,-dx)):
            sy%=128;sx%=128
            low,c_lo,sd,st=corr(np.roll(u,(sy,sx),(0,1)),v);hp,c_hi,_,_=corr(np.roll(hu,(sy,sx),(0,1)),hv)
            row=(.5*(low+hp),low,hp,sy,sx,c_lo,c_hi,sd,st)
            if best is None or row[0]>best[0]:best=row
        score,lo,hi,sy,sx,c_lo,c_hi,sd,st=best
        result.append(dict(r,donor=a,target=b,donor_old_B=records[a]['bytes'],target_old_B=records[b]['bytes'],source_only_selected_mean=score,low128=lo,high128=hi,phase_response=float(response) if math.isfinite(response) else 0.,shift128_yx=[sy,sx],unaligned_low128=lo0,unaligned_high128=hi0,low_per_channel=c_lo,high_per_channel=c_hi,source_dst_std=st,donor_std=sd))
    result.sort(key=lambda r:-r['source_only_selected_mean'])
    exact={}
    for i,r in records.items():exact.setdefault((r['role'],tuple(r['native_hw']),r['actual_relevant_code_sha']),[]).append(i)
    exact_groups=[]
    for ids in exact.values():
        if len(ids)>1:
            old=sum(records[i]['bytes'] for i in ids)
            exact_groups.append(dict(ids=ids,old_B=old,optimistic_old_duplicate_B=old-min(records[i]['bytes'] for i in ids)))
    envelope=[]
    for threshold in (.7,.85,.95,.99):
        edges=[r for r in result if min(r['low128'],r['high128'])>=threshold]
        outstanding=set(records);stars=[]
        while True:
            choices={}
            for r in edges:
                a,b=r['donor'],r['target']
                if a in outstanding and b in outstanding:choices.setdefault(a,set()).add(b)
            if not choices:break
            donor,children=max(choices.items(),key=lambda kv:sum(records[i]['bytes'] for i in kv[1]))
            cost=sum(records[i]['bytes'] for i in children);stars.append(dict(donor=donor,targets=sorted(children),free_target_old_B=cost));outstanding-={donor}|children
        envelope.append(dict(source_discovery_corr_both_at_least=threshold,raw_edges=len(edges),loose_target_union_old_B=sum(records[i]['bytes'] for i in {r['target'] for r in edges}),independent_star_hypothetical_free_old_B=sum(s['free_target_old_B'] for s in stars),stars=stars))
    name_groups={}
    for i,r in records.items():name_groups.setdefault((r['role'],r['group']),[]).append(i)
    name_groups=[dict(ids=ids,optimistic_free_B=sum(records[i]['bytes'] for i in ids)-min(records[i]['bytes'] for i in ids)) for ids in name_groups.values() if len(ids)>1]
    write_json(R/'source_variant_capacity.json',dict(roles={k:len(v) for k,v in ids_by_role.items()},actual_slots=len(raw),actual_slot_old_B=sum(r['bytes'] for r in records.values()),exact_groups=exact_groups,exact_hypothetical_free_B=sum(x['optimistic_old_duplicate_B'] for x in exact_groups),name_groups=name_groups,name_only_hypothetical_free_B=sum(x['optimistic_free_B'] for x in name_groups),measured_pairs=result,descriptive_source_only_envelope=envelope,actual_seconds=time.perf_counter()-step,scope='Source-only evidence. Conditional old bytes assume free qualifying substitutes; no real visual/quality/scene or encoding savings. Grid skims source and can miss other warps and structures.'))
    print('C35_SOURCE_COMPLETE',len(result),len(exact_groups),[(x['source_discovery_corr_both_at_least'],x['independent_star_hypothetical_free_old_B']) for x in envelope],flush=True)
if __name__=='__main__':scan()
