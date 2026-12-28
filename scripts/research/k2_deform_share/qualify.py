"""C7 true material chart deformation correspondence qualification; source-only.
Original OpenCV DIS (Kroeger et al., ECCV 2016) and OpenCV geometry/interpolation.
A result that fails source structure correspondence is not a valid full material package.
"""
from pathlib import Path
import sys,json,struct,zlib,hashlib,subprocess,time
import cv2,numpy as np,zstandard as zstd
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import canonical_source,restrict_cpu,write_json,sha,rgb8
restrict_cpu();cv2.setNumThreads(2);W=ROOT/'artifacts/tmp_probes/k2_deform_share_20261228';R=ROOT/'artifacts/gate_reports/k2_deform_share_20261228';DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';SW,SH=512,352;F=32;N=4096;Z=zstd.ZstdCompressor(level=9);ZD=zstd.ZstdDecompressor()

def setup(commit,hsh):
 W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{commit}:{DOC}'],cwd=ROOT);assert hashlib.sha256(old).hexdigest()==hsh and (ROOT/DOC).read_bytes().startswith(old);(R/'preregistered_protocol.md').write_bytes(old)

def resize(a,w,h,mode=cv2.INTER_AREA):
 if a.ndim==2:return cv2.resize(a,(w,h),interpolation=mode)
 return np.stack([cv2.resize(a[:,:,i],(w,h),interpolation=mode) for i in range(a.shape[-1])],axis=-1)

def charts(scene,md,m):
 from oegproc.uv.partition import partition
 inds=[i for i,g in enumerate(scene.gltf['meshes']) if g['primitives'][0].get('material')==247];roles=[k for k in ('bc','nm','mr') if k in md['slots']];b=scene.material(247).bindings
 assert all(np.array_equal(b[role].sampled_uv(scene.read_primitive(i).uv_sets),b['nm'].sampled_uv(scene.read_primitive(i).uv_sets)) and b[role].sampler==b['nm'].sampler for i in inds for role in roles)
 active=partition(scene,inds,(N,N),slot='nm').islands!=0;n,labels,st,_=cv2.connectedComponentsWithStats(active.astype(np.uint8),connectivity=8);cs=[]
 for cid in sorted(range(1,n),key=lambda i:int(st[i,4]),reverse=True)[:4]:
  x,y,w,h,area=map(int,st[cid]);mask=labels[y:y+h,x:x+w]==cid;mask=cv2.erode(mask.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
  # Real source slope direction; no free source in candidate decoder.
  nx=m['nx'][y:y+h,x:x+w];ny=m['ny'][y:y+h,x:x+w];nz=np.maximum(.2,np.sqrt(np.maximum(0,1-nx*nx-ny*ny)));rgb=m['albedo'][y:y+h,x:x+w];a=np.stack([rgb@np.array([.2126,.7152,.0722],np.float32),nx/nz,ny/nz],axis=-1)
  _,near=cv2.distanceTransformWithLabels((~mask).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL);lut=np.zeros((near.max()+1,3),np.float32);lut[near[mask]]=a[mask];a=lut[near]
  val=resize(a,SW,SH);valid=resize(mask.astype(np.float32),SW,SH)>.98;cs.append(dict(cid=cid,bbox=[x,y,w,h],area=area,values=val,valid=valid))
 return active,cs,dict(component_count=n-1,active_texels=int(active.sum()),covered_four_texels=sum(c['area'] for c in cs),all_role_same=True,mesh_indices=inds,geometry_SHA256=hashlib.sha256(active.tobytes()).hexdigest())

def orient(c,flip):
 v=c['values'].copy();m=c['valid'].copy()
 if flip&1:v=v[:,::-1].copy();m=m[:,::-1].copy();v[:,:,1]*=-1
 if flip&2:v=v[::-1].copy();m=m[::-1].copy();v[:,:,2]*=-1
 return v,m

def feature(v):
 # Fixed signed perpendicular slope dominates; source luminance adds structurally aligned texture evidence.
 return np.rint(np.clip(.5+.32*np.clip(v[:,:,2],-1.3,1.3)+.11*(v[:,:,0]-.5)+.06*np.clip(v[:,:,1],-1,1),0,1)*255).astype(np.uint8)

def remap(a,q,nearest=False):return cv2.remap(a,q[:,:,0].astype(np.float32),q[:,:,1].astype(np.float32),cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)

def flow(a,b):
 dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);return dis.calc(np.ascontiguousarray(a),np.ascontiguousarray(b),None)

XY=np.stack(np.meshgrid(np.arange(SW,dtype=np.float32),np.arange(SH,dtype=np.float32)),axis=-1)

def field_packet(f,si,ti,flip):
 q=np.rint(resize(f,F,F)*8).astype('<i2');payload=Z.compress(q.tobytes());body=struct.pack('<8sBBBBHHI',b'WARPQ001',si,ti,flip,F,SW,SH,len(payload))+payload;return body+struct.pack('<I',zlib.crc32(body)&0xffffffff)

def independent_field(b):
 h=struct.calcsize('<8sBBBBHHI');m,si,ti,k,f,w,hh,n=struct.unpack_from('<8sBBBBHHI',b);assert (m,f,w,hh)==(b'WARPQ001',F,SW,SH) and n+h+4==len(b) and zlib.crc32(b[:-4])&0xffffffff==struct.unpack('<I',b[-4:])[0]
 a=np.frombuffer(ZD.decompress(b[h:-4],max_output_size=F*F*4),'<i2').reshape(F,F,2).astype(np.float32)/8;return resize(a,SW,SH,cv2.INTER_LINEAR)

def metrics(t,s,tm,sm,f,back,ts,ss):
 q=XY+f;back_q=remap(back,q);fb=np.linalg.norm(f+back_q,axis=-1);inside=(q[:,:,0]>=0)&(q[:,:,0]<SW-1)&(q[:,:,1]>=0)&(q[:,:,1]<SH-1);valid=tm&inside&(remap(sm.astype(np.uint8),q,True)>0);good=valid&(fb<=2)
 # Measured local normalized coordinate Jacobian and native texel ratio. Compare no-J and physical covector predictions; never assume integrability.
 jxx=1+np.gradient(f[:,:,0],axis=1);jxy=np.gradient(f[:,:,0],axis=0);jyx=np.gradient(f[:,:,1],axis=1);jyy=1+np.gradient(f[:,:,1],axis=0);det=jxx*jyy-jxy*jyx;good&=(det>=.4)&(det<=2.5)
 v=remap(s,q);p=v[:,:,1:3].copy();sx,sy=ss;tx,ty=ts;jp=np.stack([jxx*sx/tx*p[:,:,0]+jyx*sy/tx*(SW/SH)*p[:,:,1],jxy*sx/ty*(SH/SW)*p[:,:,0]+jyy*sy/ty*p[:,:,1]],axis=-1)
 n=int(good.sum());cov=n/max(1,int(tm.sum()));
 if n<100:return dict(coverage=float(cov),valid_geom=float(valid.sum()/tm.sum()),fb_median=float(np.median(fb[valid])) if valid.any() else None,eligible=False),v,good
 # Source-only qualification, same eligible support for baseline/warped, no Judge or DISTS.
 src_good=tm&sm&good;src_good=src_good if src_good.sum()>=100 else good
 def rmse(a,b,m):return float(np.sqrt(np.mean((a[m]-b[m])**2)))
 b=rmse(t[:,:,1:3],s[:,:,1:3],src_good);dd=rmse(t[:,:,1:3],p,src_good);jj=rmse(t[:,:,1:3],jp,src_good);mode='native_jacobian_covector' if jj<dd else 'orientation_only';pv=jp if jj<dd else p;cur=min(dd,jj);v[:,:,1:3]=pv
 # Dominant fold slope and its gradient both retained as diagnostics.
 corr=float(np.corrcoef(t[:,:,2][good],pv[:,:,1][good])[0,1]);red=1-cur/max(b,1e-8);eligible=bool(cov>=.7 and red>=.25 and corr>=.6)
 return dict(coverage=float(cov),valid_geom=float(valid.sum()/tm.sum()),fb_median=float(np.median(fb[valid])) if valid.any() else None,fb_p90=float(np.quantile(fb[valid],.9)) if valid.any() else None,jacobian_valid_frac=float((valid&(det>=.4)&(det<=2.5)).sum()/tm.sum()),baseline_slope_rmse=b,orientation_warp_slope_rmse=dd,jacobian_warp_slope_rmse=jj,selected_mode=mode,relative_slope_error_reduction=float(red),dominant_slope_corr=corr,eligible=eligible),v,good

def main(commit,hsh):
 setup(commit,hsh);scene,md,m=canonical_source(247);active,cs,geom=charts(scene,md,m);print('geometry',geom,[(c['cid'],c['bbox'],c['area']) for c in cs],flush=True);records=[];best=None
 for si in range(4):
  for ti in range(si+1,4):
   for flip in range(4):
    sv,sm=orient(cs[si],flip);tv,tm=orient(cs[ti],0);a,b=feature(tv),feature(sv);t=time.perf_counter();dense=flow(a,b);reverse=flow(b,a);qpacket=field_packet(dense,si,ti,flip);qreverse=field_packet(reverse,ti,si,flip);fp=W/f'flow_{si}_{ti}_{flip}.oegwarp';fp.write_bytes(qpacket);lp=independent_field(fp.read_bytes());lb=independent_field(qreverse)
    ts=cs[ti]['bbox'][2:];ss=cs[si]['bbox'][2:];raw,_,_=metrics(tv,sv,tm,sm,dense,reverse,ts,ss);low,rec,good=metrics(tv,sv,tm,sm,lp,lb,ts,ss);z=dict(source=si,target=ti,flip=flip,dense=raw,paid32x32=low,actual_field_bytes=len(qpacket),field_sha256=sha(fp),field_path=str(fp),source_reverse_paid_field_bytes=len(qreverse),elapsed_s=time.perf_counter()-t)
    records.append(z);print(si,ti,flip,'dense',raw.get('coverage'),raw.get('dominant_slope_corr'),'paid',low.get('coverage'),low.get('dominant_slope_corr'),low.get('relative_slope_error_reduction'),low.get('eligible'),len(qpacket),flush=True)
    rank=(low.get('eligible',False),low.get('coverage',0)*max(0,low.get('dominant_slope_corr',0)))
    if best is None or rank>best[0]:best=(rank,z,tv.copy(),sv.copy(),rec.copy(),good.copy())
    write_json(R/'correspondence_progress.json',records)
 # Native 512x352 analysis matching panels only. Never claim these are full package comparison.
 rank,z,tv,sv,rec,good=best;im=Image.new('RGB',(SW*3,SH));
 for i,v in enumerate((tv,sv,rec)):
  nx=v[:,:,1];ny=v[:,:,2];nz=1/np.sqrt(1+nx*nx+ny*ny);nor=rgb8(.5+.5*np.stack([nx*nz,ny*nz,nz],axis=-1));im.paste(Image.fromarray(nor),(i*SW,0))
 im.save(R/'best_source_correspondence_normal_diagnostic.png');n=sum(r['paid32x32']['eligible'] for r in records);source_dds={scene.gltf['images'][i]['uri']:sha(scene.base_dir/scene.gltf['images'][i]['uri']) for i in md['slots'].values()};s=dict(prereg_commit=commit,prereg_sha=hsh,source=md,geometry=geom,charts=[{k:v for k,v in c.items() if k not in ('values','valid')} for c in cs],actual_fields=records,eligible_fields=n,best=z,scope='Source-only deformation correspondence; true quantized fields and independent parsing, not full material compression, source arrays used in diagnostic only.',decision='QUALIFIED_REUSE_CANDIDATE' if n else 'STOP_NO_QUALIFIED_DEFORMATION_REUSE',provenance={'opencv':cv2.__version__,'original_paper':'https://arxiv.org/abs/1603.03590','official_opencv':'https://docs.opencv.org/4.x/de/d4f/classcv_1_1DISOpticalFlow.html','source_dds':source_dds,'code_sha256':sha(__file__)});write_json(R/'summary.json',s);print('FINAL eligible',n,'best',z,flush=True)

if __name__=='__main__':main(sys.argv[1],sys.argv[2])
