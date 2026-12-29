"""One predeclared source-specific 1D border residual carrier. Original graph unchanged.
Independent PCA models for RGB and physical tangent XY; no color transform on physical.
Paid numeric coefficient/basis/phase, 1D longitudinal sampling, no stored 2D donor/field.
"""
import pathlib,sys,json,io,zlib,math, shutil
import numpy as np,cv2,zstandard as zstd
from sklearn.decomposition import PCA
import native_composition_search as native
ROOT=native.ROOT
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief')]
from common import restrict_cpu
from prepare_mesh import export
restrict_cpu();cv2.setNumThreads(2)
P=pathlib.Path(__file__).parent/'roof13_33'
OUT=P/'one_edge_carrier';OUT.mkdir(exist_ok=False)
N=4096;Lh=256;Lv=22;C=24;WH=26;WV=44
source_diag=json.loads((ROOT/'artifacts/tmp_probes/k2_three_questions_20261229/Q1_real_roof13_33_source/actual_source_shingle_structure.json').read_text())
phase=float(source_diag['source_y_phase']);xp=[float(x['x_seam_cell_fraction']) for x in source_diag['source_rows']]
centers=[int(round((phase+i/12)*N-.5)) for i in range(13)]
meta=dict(N=N,Lh=Lh,Lv=Lv,C=C,WH=WH,WV=WV,centers=centers,xphase=xp,vertical_centers=[[int(round((j+x)/7*N-.5)) for j in range(7)] for x in xp],index='fixed row-major horizontal 12, vertical 12x7',rgb_rank=2,normal_rank=3,source='canonical actual source mesh physical 16bit exports; quantization support 1/65535, source maps not stored',window='cosine taper over last 20%, vertical weight multiplied by (1-horizontal weight) prevents overlap duplication')
def read(arm,k):return cv2.imread(str(P/'actual_mesh'/f'{arm}_{k}.png'),cv2.IMREAD_UNCHANGED)[:,:,::-1].astype(np.float32)/65535
delta=np.empty((N,N,5),np.float32)
for arm,sign in [('source',1),('reconstruction',-1)]:
 a=read(arm,'color');n=read(arm,'normal')[:,:,:2]*2-1
 if sign==1:delta[:,:,:3]=a;delta[:,:,3:]=n
 else:delta[:,:,:3]-=a;delta[:,:,3:]-=n
 del a,n
def samples():
    cross_h=np.linspace(-WH,WH,C,dtype=np.float32)
    cross_v=np.linspace(-WV,WV,C,dtype=np.float32)
    hs=[];vs=[]
    for i in range(12):
        yy=centers[i]+cross_h[:,None];xx=((np.arange(Lh,dtype=np.float32)+.5)*N/Lh-.5)[None,:]
        X,Y=np.broadcast_arrays(xx,yy)
        hs.append(cv2.remap(delta,X.astype('f4'),Y.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).transpose(1,0,2))
        yl=((np.arange(Lv,dtype=np.float32)+.5)*(centers[i+1]-centers[i])/Lv-.5+centers[i])[:,None]
        for cx in meta['vertical_centers'][i]:
            X,Y=np.broadcast_arrays(cx+cross_v[None,:],yl)
            vs.append(cv2.remap(delta,X.astype('f4'),Y.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP))
    return np.asarray(hs),np.asarray(vs)
hs,vs=samples();del delta
def fit(a,subset,rank):
    q=a[:,:,:,subset].copy();D=q.shape[-1];shape=q.shape
    scale=np.maximum(q.reshape(-1,D).std(0),1e-5).astype('f4');q/=scale
    x=q.reshape(-1,C*D)
    m=PCA(rank,svd_solver='randomized',random_state=0,n_oversamples=8);code=m.fit_transform(x)
    cs=np.maximum(np.max(np.abs(code),axis=0)/127,1e-8).astype('f4')
    return dict(coeff=np.clip(np.rint(code/cs),-127,127).astype('i1').reshape(shape[0],shape[1],rank),
                coeff_scale=cs,basis=m.components_.astype('f2'),mean=m.mean_.astype('f2'),physical_scale=scale,explained=m.explained_variance_ratio_.astype('f4'))
arr=dict(meta=np.frombuffer(json.dumps(meta,separators=(',',':')).encode(),'u1'),base=np.frombuffer((P/'actual_roof13_33.otg').read_bytes(),'u1'))
fit_stats={}
for nm,a in [('h',hs),('v',vs)]:
 for nm2,ss,rank in [('rgb',slice(0,3),2),('normal',slice(3,5),3)]:
  r=fit(a,ss,rank);fit_stats[nm+'_'+nm2]=r.pop('explained').tolist()
  arr.update({nm+'_'+nm2+'_'+k:v for k,v in r.items()})
del hs,vs
mem=io.BytesIO();np.savez(mem,**arr);raw=mem.getvalue();blob=b'OTE1'+len(raw).to_bytes(4,'little')+zlib.crc32(raw).to_bytes(4,'little')+zstd.ZstdCompressor(level=19).compress(raw)
packet=OUT/'actual_roof_edges.ote';packet.write_bytes(blob);assert len(blob)<=52428,(len(blob),'target .025 bpp')
# Separate true parser: use only actual serialized packet; never source or encoder arrays.
def parse(path):
 b=path.read_bytes();assert b[:4]==b'OTE1';payload=zstd.ZstdDecompressor().decompress(b[12:]);assert len(payload)==int.from_bytes(b[4:8],'little') and zlib.crc32(payload)==int.from_bytes(b[8:12],'little')
 a=dict(np.load(io.BytesIO(payload),allow_pickle=False));m=json.loads(a['meta'].tobytes())
 def restore(k,D):
  c=a[k+'_coeff'].astype('f4')*a[k+'_coeff_scale'];v=c@a[k+'_basis'].astype('f4')+a[k+'_mean'].astype('f4')
  return (v.reshape(c.shape[0],c.shape[1],m['C'],D)*a[k+'_physical_scale']).astype('f4')
 h=np.concatenate([restore('h_rgb',3),restore('h_normal',2)],axis=-1)
 v=np.concatenate([restore('v_rgb',3),restore('v_normal',2)],axis=-1)
 return m,h,v,a['base'].tobytes()
m,h,v,base=parse(packet)
base_path=OUT/'decoded_base.otg';base_path.write_bytes(base);g=native.decode_packet(base_path)
base_fields,receipt=native.run_graph(g['graph'],OUT/'independent_base_native_4096',N)
def taper(d,w):
 x=np.clip((w-np.abs(d))/(.2*w),0.,1.);return .5-.5*np.cos(np.pi*x)
def pixdiff(a,b):return (a-b+N//2)%N-N//2
def remap_profile(strip,xx,yy,wrap):
    # strip stored along-index, cross-index, channels. x is cross; y along.
    X,Y=np.broadcast_arrays(xx,yy)
    return cv2.remap(strip.astype('f4'),X.astype('f4'),Y.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE)
def correction(x0,y0,w,hgt):
    gx=(np.arange(x0,x0+w)%N).astype('f4');gy=(np.arange(y0,y0+hgt)%N).astype('f4')
    out=np.zeros((hgt,w,5),np.float32);hw=np.zeros((hgt,w),np.float32)
    for i,c in enumerate(m['centers'][:-1]):
        d=pixdiff(gy,c);rows=np.flatnonzero(abs(d)<=m['WH'])
        if not len(rows):continue
        xx=((d[rows]+m['WH'])/(2*m['WH'])*(m['C']-1))[:,None];yy=((gx+.5)*m['Lh']/N-.5)[None,:]
        q=remap_profile(h[i],xx,yy,True);weight=taper(d[rows],m['WH'])[:,None]
        out[rows]+=q*weight[:,:,None];hw[rows]=np.maximum(hw[rows],weight)
    rel=(gy-m['centers'][0])%N
    for i in range(12):
        start=m['centers'][i]-m['centers'][0];end=m['centers'][i+1]-m['centers'][0]
        rows=np.flatnonzero((rel>=start)&(rel<end))
        if not len(rows):continue
        Y=((rel[rows]-start+.5)*m['Lv']/(end-start)-.5)[:,None]
        for j,c in enumerate(m['vertical_centers'][i]):
            d=pixdiff(gx,c);cols=np.flatnonzero(abs(d)<=m['WV'])
            if not len(cols):continue
            X=((d[cols]+m['WV'])/(2*m['WV'])*(m['C']-1))[None,:]
            q=remap_profile(v[i*7+j],X,Y,False)
            weight=taper(d[cols],m['WV'])[None,:]*(1-hw[np.ix_(rows,cols)])
            out[np.ix_(rows,cols)]+=q*weight[:,:,None]
    return out
def decode_region(x,y,w,hgt):
    xs=np.arange(x,x+w)%N;ys=np.arange(y,y+hgt)%N;ij=np.ix_(ys,xs);res={k:a[ij].copy() for k,a in base_fields.items()}
    d=correction(x,y,w,hgt);res['albedo']=np.clip(res['albedo']+d[:,:,:3],0,1)
    xy=np.stack((res['nx'],res['ny']),axis=-1)+d[:,:,3:]
    norm=np.linalg.norm(xy,axis=-1,keepdims=True);xy*=np.minimum(1,.9999/np.maximum(norm,1e-8))
    res['nx']=xy[:,:,0];res['ny']=xy[:,:,1];return res
full={k:np.empty_like(v) for k,v in base_fields.items()}
for y in range(0,N,512):
 for x in range(0,N,512):
  q=decode_region(x,y,512,512)
  for k in full:full[k][y:y+512,x:x+512]=q[k]
checks=[]
for x,y in [(0,0),(200,300),(4030,4050),(-72,910),(1888,2048)]:
 q=decode_region(x,y,288,288);ij=np.ix_(np.arange(y,y+288)%N,np.arange(x,x+288)%N)
 err={k:float(np.max(np.abs(v-full[k][ij]))) for k,v in q.items()};assert max(err.values())<=1e-6,err;checks.append(dict(x=x,y=y,errors=err))
out=OUT/'actual_edge_decode_4096.npz';np.savez(out,**full)
r=dict(scope='Source-specific 1D coefficient edge correction, independent native base graph is still whole-image offline, only strip correction locally verified; no runtime certification',actual_packet_bytes=len(blob),actual_bpp=len(blob)*8/N**2,actual_packet_sha=native.sha(packet),native_candidate_sha=native.sha(out),actual_base_bytes=len(base),actual_base_sha=native.sha(base_path),base_native=receipt,coeff_shapes={k:list(a.shape) for k,a in arr.items()},explained_training_variance=fit_stats,independent_local_checks=checks,metadata=m)
(OUT/'frozen_edge_manifest.json').write_text(json.dumps(r,indent=2),encoding='utf8')
R=OUT/'actual_mesh';R.mkdir()
for p in (P/'actual_mesh').glob('source_*'):shutil.copyfile(p,R/p.name)
info=json.loads((P/'actual_mesh'/'inputs.json').read_text());info['candidate_texture']=export(full,R,'reconstruction');(R/'inputs.json').write_text(json.dumps(info,indent=2),encoding='utf8')
print(json.dumps(dict(packet_bytes=len(blob),bpp=r['actual_bpp'],checks=checks,variance=fit_stats),indent=2),flush=True)
