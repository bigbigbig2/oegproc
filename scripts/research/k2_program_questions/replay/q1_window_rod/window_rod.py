"""True visible wrought iron alpha/medial shape drives shared normal; mature source operations."""
from pathlib import Path
import sys,json,struct,zlib,math,time,gc
import numpy as np,cv2,zstandard as zstd
from scipy.ndimage import distance_transform_edt
from skimage.morphology import medial_axis
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_physical_semantic_regions_20261229/window_rod';R=ROOT/'artifacts/gate_reports/k2_physical_semantic_regions_20261229/window_rod'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief'),str(ROOT/'scripts/research/k2_chart_fields')]
from common import canonical_source,restrict_cpu,sha,write_json
import chart_codec as cc,openjpeg_observation as j2,source_correspondence as corr
restrict_cpu();cv2.setNumThreads(2);W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
N=4096;T=512;CAP0=52428;CAP1=104857;Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor();MAGIC=b'OEGROD01'
def pack(parts):
 b=struct.pack('<8sHHI',MAGIC,N,N,len(parts))+b''.join(struct.pack('<I',len(p))+p for p in parts);return b+struct.pack('<I',zlib.crc32(b)&0xffffffff)
def unpack(b):
 assert zlib.crc32(b[:-4])&0xffffffff==struct.unpack('<I',b[-4:])[0];m,w,h,n=struct.unpack_from('<8sHHI',b);assert (m,w,h,n)==(MAGIC,N,N,4);p=16;ret=[]
 for _ in range(n):
  k=struct.unpack_from('<I',b,p)[0];p+=4;ret.append(b[p:p+k]);p+=k
 assert p==len(b)-4;return ret
def contours(mask):
 cs,hi=cv2.findContours(mask.astype(np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE);hi=hi[0];ps=[cv2.approxPolyDP(q,1.5,True).reshape(-1,2).astype('<u2') for q in cs]
 b=struct.pack('<I',len(ps))
 for p,h in zip(ps,hi):b+=struct.pack('<4iI',*map(int,h),len(p))+p.tobytes()
 return Z.compress(b),len(ps),sum(map(len,ps))
def decode_contours(b):
 b=ZD.decompress(b);k=struct.unpack_from('<I',b)[0];p=4;ps=[];hi=[]
 for _ in range(k):
  *h,n=struct.unpack_from('<4iI',b,p);p+=20;v=np.frombuffer(b[p:p+n*4],'<u2').astype(np.int32).reshape(-1,1,2);p+=n*4;ps.append(v);hi.append(h)
 assert p==len(b);return ps,np.array(hi,np.int32)[None,:,:]
def raster(c,rect):
 x,y,X,Y=rect;out=np.zeros((Y-y,X-x),np.uint8);ps,hi=c
 for ty in range(y//N,(Y-1)//N+1):
  for tx in range(x//N,(X-1)//N+1):
   cv2.drawContours(out,ps,-1,1,cv2.FILLED,hierarchy=hi,offset=(tx*N-x,ty*N-y))
 return out
def skeleton_get(p,rect):
 x,y,X,Y=rect;xx=np.arange(x,X)%N;yy=np.arange(y,Y)%N;return ((p[yy[:,None],xx[None,:]//8]>>(7-xx[None,:]%8))&1)!=0
def geometry(c,skp,rect,guard):
 x,y,X,Y=rect;g=guard;er=(x-g,y-g,X+g,Y+g);m=raster(c,er);sd0=cv2.distanceTransform(m,cv2.DIST_L2,cv2.DIST_MASK_PRECISE);sd1=cv2.distanceTransform(1-m,cv2.DIST_L2,cv2.DIST_MASK_PRECISE);sd=sd0-sd1;k=skeleton_get(skp,er)
 yy,xx=np.meshgrid(np.arange(g,g+Y-y),np.arange(g,g+X-x),indexing='ij')
 if k.any():
  _,inds=distance_transform_edt(~k,return_indices=True);cy=inds[0,yy,xx];cx=inds[1,yy,xx];r=np.maximum(sd0[cy,cx],1.);dx=xx-cx;dy=yy-cy;dl=np.hypot(dx,dy).astype(np.float32);rho=dl/r;u=np.stack([dx/np.maximum(dl,1e-6),dy/np.maximum(dl,1e-6)],axis=-1).astype(np.float32)
 else:
  rho=np.full((Y-y,X-x),2,np.float32);u=np.zeros((Y-y,X-x,2),np.float32)
 return sd[yy,xx],rho,u
def normal_base(sd,rho,u,m):
 amp=np.interp(np.clip(rho,0,1.35),np.linspace(0,1.35,33),m['normal_profile']).astype(np.float32)
 q=u*amp[:,:,None];q[sd<-4]=np.asarray(m['normal_outside'],np.float32)
 return q
def parse(b):
 p=unpack(b);m=json.loads(ZD.decompress(p[0]));c=decode_contours(p[1]);sk=np.frombuffer(ZD.decompress(p[2]),np.uint8).reshape(N,N//8)
 if p[3]:
  rc=j2.decode(p[3],m['residual_grid'],m['residual_grid']);v=(rc.astype(np.float32)-128)*np.asarray(m['residual_scale'],np.float32)/127
 else:v=None
 return m,c,sk,v
def decode(d,rect):
 m,c,sk,v=d;x,y,X,Y=rect;sd,rho,u=geometry(c,sk,rect,m['guard']);q=normal_base(sd,rho,u,m)
 if v is not None:q+=corr.grid_sample(v,rect,N,N)*np.clip((sd+4)/4,0,1)[:,:,None]
 q/=np.maximum(1,np.sqrt(np.sum(q*q,axis=2)))[:,:,None]
 alpha=np.interp(np.clip(sd,-8,8),np.arange(-8,9),m['alpha_profile']).astype(np.float32)
 out=np.empty((Y-y,X-x,9),np.uint8);out[:,:,:3]=m['albedo_u8'];out[:,:,3:5]=np.rint(np.clip(q*.5+.5,0,1)*255).astype(np.uint8);out[:,:,5:8]=m['scalar_u8'];out[:,:,8]=np.rint(np.clip(alpha,0,1)*255).astype(np.uint8);return out
def regions():
 for y in range(0,N,T):
  for x in range(0,N,T):yield x,y,x+T,y+T
def encode():
 import run_bistro_sg2mr as sg
 sc,md,s=canonical_source(15);src=cc.to_u8(s);del s;gc.collect()
 binds=ROOT/'artifacts/tmp_probes/bistro_slot_sg2mr_20261226/bistro_254_material_bindings.oegbsg';allm=sg.decode_bistro_material_bindings_independent(binds.read_bytes());md40=next(m for m in allm if m['mat_index']==40)
 keys=['slots','workflow','normal_scale','base_factor','diffuse_factor','specular_factor','roughness_factor','metallic_factor','glossiness_factor','alpha_mode','alpha_cutoff','occlusion_strength'];alias={k:[md.get(k),md40.get(k)] for k in keys};assert all(md.get(k)==md40.get(k) for k in keys)
 np.save(W/'source_native_u8.npy',src);mask=src[:,:,8]>127;shape,nc,npv=contours(mask);c=decode_contours(shape);dm=raster(c,(0,0,N,N))!=0
 # Full actual decoded shape, not source pixels. Derive skeleton once with original mature medial_axis.
 t=time.perf_counter();sk,D=medial_axis(dm,return_distance=True,rng=199);guard=int(math.ceil(float(D.max())*3+24));assert guard<256
 skp=np.packbits(sk,axis=1);skcode=Z.compress(skp.tobytes());sd_max=float(D.max());del sk,D,dm;gc.collect()
 print('SHAPE_AND_SKELETON',len(shape),len(skcode),'guard',guard,'seconds',time.perf_counter()-t,flush=True)
 # Source physical profile estimated using ONLY decoded paid geometry. No judgement data.
 nsum=np.zeros(33);nnum=np.zeros(33);asum=np.zeros(17);anum=np.zeros(17);outside=[]
 for rect in regions():
  x,y,X,Y=rect;sd,rho,u=geometry(c,skp,rect,guard);orig=src[y:Y,x:X];valid=(orig[:,:,8]>127)&(sd>0);a=orig[:,:,3:5].astype(np.float32)/127.5-1
  k=np.rint(np.clip(rho,0,1.35)*32/1.35).astype(np.int32);p=(u*a).sum(2)
  nsum+=np.bincount(k[valid],weights=p[valid],minlength=33);nnum+=np.bincount(k[valid],minlength=33)
  i=np.rint(np.clip(sd,-8,8)).astype(np.int32)+8;asum+=np.bincount(i.ravel(),weights=orig[:,:,8].ravel()/255,minlength=17);anum+=np.bincount(i.ravel(),minlength=17)
  outside.append(a[sd<-16][::32])
 prof=np.clip(nsum/np.maximum(nnum,1),0,1);ix=np.flatnonzero(nnum);prof=np.interp(np.arange(33),ix,prof[ix]).tolist()
 ap=asum/np.maximum(anum,1);ap[:8]=np.minimum(ap[:8],.498);ap[9:]=np.maximum(ap[9:],.502);ap[8]=.5;ap[0]=0;ap[-1]=1
 # Source actual constant fields for this alias group; rough median exact quantized. All values serialized.
 const=np.median(src[mask][::8],axis=0).astype(np.uint8);meta=dict(guard=guard,decoded_max_radius=sd_max,normal_profile=prof,alpha_profile=ap.tolist(),normal_outside=np.median(np.concatenate(outside),axis=0).tolist(),albedo_u8=const[:3].tolist(),scalar_u8=const[5:8].tolist(),source_alias_materials=[15,40],source_shared_slots=[79,81])
 # Finite physical residual, optional coarse true numeric field, source-only mask-weighted averages (512 grid).
 grid=512;rg=np.empty((grid,grid,2),np.float32);tot_before=0;tot_energy=0
 for rect in regions():
  x,y,X,Y=rect;sd,rho,u=geometry(c,skp,rect,guard);base=normal_base(sd,rho,u,meta);a=src[y:Y,x:X,3:5].astype(np.float32)/127.5-1;good=(src[y:Y,x:X,8]>127)&(sd>0);dif=a-base;tot_before+=float(np.sum(dif[good]**2,dtype=np.float64));tot_energy+=float(np.sum(a[good]**2,dtype=np.float64));num=cv2.resize(dif*good[:,:,None],(T//8,T//8),interpolation=cv2.INTER_AREA);den=cv2.resize(good.astype(np.float32),(T//8,T//8),interpolation=cv2.INTER_AREA);rg[y//8:Y//8,x//8:X//8]=num/np.maximum(den[:,:,None],.125)
 scale=np.maximum(np.max(np.abs(rg),axis=(0,1)),1e-7);meta.update(residual_grid=grid,residual_scale=scale.tolist());q=np.rint(np.clip(rg/scale,-1,1)*127+128).astype(np.uint8)
 mb=Z.compress(json.dumps(meta,separators=(',',':')).encode());fixed=len(pack([mb,shape,skcode,b'']));cap=CAP0 if fixed+3000<=CAP0 else CAP1
 # One fixed rate estimate and at most a byte-only correction. No visual feedback.
 room=cap-fixed;assert room>1000;ratio=max(1.,q.nbytes/max(100,room-600));p=j2.encode(q,ratio);b=pack([mb,shape,skcode,p]);attempts=[[ratio,len(b)]]
 if len(b)>cap:
  ratio*=len(p)/max(100,len(p)-(len(b)-cap)-200);p=j2.encode(q,ratio);b=pack([mb,shape,skcode,p]);attempts.append([ratio,len(b)])
 assert len(b)<=cap;fp=W/'actual.oegrod';fp.write_bytes(b)
 write_json(R/'actual_packet.json',dict(status='ACTUAL_PAID_SHARED_PHYSICAL_ROD_GROUP',actual_bytes=len(b),actual_bpp=len(b)*8/N**2,goal_budget=cap,old_source_group_B=755886,actual_sections_B=dict(metadata=len(mb)+4,shape=len(shape)+4,true_decoded_shape_skeleton=len(skcode)+4,normal_residual=len(p)+4,header_crc=20),actual_packet_sha=sha(fp),source_native_u8_sha=sha(W/'source_native_u8.npy'),contours=nc,vertices=npv,guard=guard,actual_decoded_skeleton_max_radius=sd_max,source_profile_normal_energy_explained=1-tot_before/max(1e-12,tot_energy),source_alias_factor_comparison=alias,actual_rate_attempts=attempts,meta=meta,scope='Real native shape and actual paid derived medial skeleton, source-dependent physical profiles and numeric original OpenJPEG residual. Both aliases equal canonical factors. Local read whole bounded group, no GPU/runtimemip/BC claims. No visual tuning.'))
 print('PACK',len(b),cap,'base geom source explained',1-tot_before/max(1e-12,tot_energy),flush=True)
def verify():
 b=(W/'actual.oegrod').read_bytes();d=parse(b);out=np.empty((N,N,9),np.uint8);t=time.perf_counter()
 for rect in regions():x,y,X,Y=rect;out[y:Y,x:X]=decode(d,rect)
 np.save(W/'reconstructed_u8.npy',out);elapsed=time.perf_counter()-t
 # Fresh parse on shifted 288 pages, including wrap; compare to independently assembled native image.
 loc=[]
 for x,y in [(20,100),(800,780),(1200,2500),(1500,3400),(N-100,70)]:
  t=time.perf_counter();u=decode(parse(b),(x,y,x+288,y+288));v=out[(np.arange(y,y+288)%N)[:,None],(np.arange(x,x+288)%N)[None,:]];diff=np.abs(u.astype(np.int16)-v.astype(np.int16))
  loc.append(dict(rect=[x,y,288,288],max_code_difference=int(diff.max()),fraction_equal=float((diff==0).mean()),seconds=time.perf_counter()-t))
 src=np.load(W/'source_native_u8.npy',mmap_mode='r');m=src[:,:,8]>127;a=out[:,:,8]>127;q=src[:,:,3:5].astype(np.float32)/127.5-1;v=out[:,:,3:5].astype(np.float32)/127.5-1;both=m&a
 report=dict(actual_bpp=len(b)*8/N**2,actual_full_sha=sha(W/'reconstructed_u8.npy'),actual_full_native_shape=list(out.shape),actual_full_seconds=elapsed,actual_fresh_local=loc,source_visible_alpha_iou=float((m&a).sum()/(m|a).sum()),source_visible_native_normal_xy_energy_explained=float(1-np.sum((q[m]-v[m])**2,dtype=np.float64)/np.sum(q[m]**2,dtype=np.float64)),source_visible_intersect_normal_xy_energy_explained=float(1-np.sum((q[both]-v[both])**2,dtype=np.float64)/np.sum(q[both]**2,dtype=np.float64)),source_scope='Independent full paid-native decode; source metrics diagnostic only. Any local differences recorded, no production qualification.')
 write_json(R/'actual_independent_decode.json',report);print('VERIFY',report,flush=True)
if __name__=='__main__':{'encode':encode,'verify':verify}[sys.argv[1]]()
