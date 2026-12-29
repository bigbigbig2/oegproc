"""Q1 true metal morphological source program, geometric chart base + measured multi-band physical source atoms + native paid shape events.
No Gaussian generated noise, no NNF, no dense residual. Upstream exact Moisan per(), C38 original source contour profile and C10 chart codecs.
"""
from pathlib import Path
import sys,json,struct,zlib,math,time,gc,hashlib
import numpy as np,cv2,zstandard as zstd
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_program_capacity_20261229/mat215_capacity10';R=ROOT/'artifacts/gate_reports/k2_program_capacity_20261229/mat215_capacity10'
sys.path[:0]=[str(ROOT/'scripts/research/k2_intrinsic_relief'),str(ROOT/'scripts/research/k2_chart_fields'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'artifacts/tmp_probes/k2_program_capacity_20261229/mat215/moisan2011')]
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
import chart_codec as c,chart_data_fix as f,source_correspondence as corr
import source_crack_profile as shape,audit
from c33_pptbf_source import chart_ownership
from moisan2011 import per
restrict_cpu();cv2.setNumThreads(2);W.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
H=struct.Struct('<8sHHI');MAGIC=b'OEGMLP45';CAP=104857;SIZES=(47,71);G=64;SCALE=20.
c.MAGIC=f.MAGIC;c.jxl_encode=f.new_encode;c.jxl_decode=f.new_decode

def lin(z):return np.where(z<=.04045,z/12.92,((z+.055)/1.055)**2.4).astype(np.float32)
def srgb(z):
 z=np.clip(z,0,1);return np.where(z<=.0031308,z*12.92,1.055*z**(1/2.4)-.055)
def quant(z):return np.rint(np.clip(z,0,1)*255).astype(np.uint8)
def fields(u):
 n=u[:,:,3:5].astype(np.float32)/127.5-1;return shape.slope(n[:,:,0],n[:,:,1]),lin(u[:,:,:3].astype(np.float32)/255)
def base(src,active):
 p=f.W/'mat215/actual.oegchart2';b=p.read_bytes();assert len(b)==51472 and sha(p)=='a1e7211dd2db8455bb188bd3408998c1638d6e11557e746b16db9d3e37b2fb1c'
 (W/'paid_chart.oegchart2').write_bytes(b);write_json(R/'base_actual.json',dict(actual_exact_original_C10_B=len(b),actual_sha=sha(p),scope='Original unchanged full C10 paid base; difficult-group .10 bpp causal diagnostic, not new scene target'));return b

def band_features(a):
 v=a.reshape(-1,2);r=np.sqrt(np.mean(v*v,axis=0));q=v/np.maximum(r,1e-7);m=np.linalg.norm(q,axis=1);return np.asarray([*np.quantile(m,[.25,.5,.75,.9,.95,.99]),np.corrcoef(q.T)[0,1],np.log(max(1e-7,r[0]/max(r[1],1e-7)))],np.float32)
def atom(band,interior,N):
 h,w=interior.shape;rows=[]
 for y in range(0,h-N+1,32):
  for x in range(0,w-N+1,32):
   if interior[y:y+N,x:x+N].mean()<.99:continue
   a=band[y:y+N,x:x+N]
   if np.mean(a*a)<1e-5:continue
   feat=band_features(a)
   if np.isfinite(feat).all():rows.append((x,y,feat))
 if not rows:raise RuntimeError('No actual representative native microstructure support')
 F=np.stack([p[2] for p in rows]);med=np.median(F,axis=0);sd=np.maximum(.05,np.median(np.abs(F-med),axis=0))
 i=int(np.argmin(np.mean(((F-med)/sd)**2,axis=1)));x,y,_=rows[i];a=band[y:y+N,x:x+N]
 pp=[]
 for j in range(2):
  p,s=per(a[:,:,j]);p=p.real.astype(np.float32);assert np.max(np.abs((p+s.real)-a[:,:,j]))<1e-5;p-=p.mean();p/=max(1e-6,float(np.sqrt(np.mean(p*p))));pp.append(p)
 a=np.stack(pp,2);q=np.rint(a*SCALE).clip(-127,127).astype(np.int8);payload=Z.compress(q.tobytes())
 st=dict(native_source_crop=[x,y,N,N],source_candidate_count=len(rows),actual_source_feature=F[i].tolist(),source_median_feature=med.tolist(),source_periodic_author='Moisan per() Python implementation',actual_atom_B=len(payload),quantization_saturation=float(np.mean(np.abs(a*SCALE)>127)),actual_decoded_feature=band_features(q.astype(np.float32)/SCALE).tolist())
 return payload,st

def controls(band,active):
 h,w=active.shape;hh,ww=h//G,w//G
 weight=cv2.resize(active.astype(np.float32),(ww,hh),interpolation=cv2.INTER_AREA)
 en=cv2.resize(band*band*active[:,:,None],(ww,hh),interpolation=cv2.INTER_AREA)
 a=np.sqrt(en/np.maximum(weight[:,:,None],1e-7));a[weight<.02]=0
 q=np.where(a>0,np.rint(np.clip(np.log2(np.maximum(a,2**-8))+8,0,10)*24+1),0).astype(np.uint8)
 b=Z.compress(q.tobytes());return b,dict(actual_B=len(b),source_grid_wh=[ww,hh],source_active_grid_fraction=float(np.mean(weight>=.02)),source_quantized_gain_max=int(q.max()))

def payloads(data):
 body=data[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',data[-4:])[0]
 magic,w,h,count=H.unpack_from(body);assert magic==MAGIC and count==6
 p=H.size;parts=[]
 for _ in range(count):
  n=struct.unpack_from('<I',body,p)[0];p+=4;parts.append(body[p:p+n]);p+=n
 assert p==len(body);return w,h,parts
def pack(w,h,parts):
 body=H.pack(MAGIC,w,h,len(parts))+b''.join(struct.pack('<I',len(b))+b for b in parts);return body+struct.pack('<I',zlib.crc32(body)&0xffffffff)

def bulk(rect,w,h,parts):
 x,y,X,Y=rect;out=np.zeros((Y-y,X-x,2),np.float32)
 for i,N in enumerate(SIZES):
  a=np.frombuffer(ZD.decompress(parts[1+i*2]),np.int8).reshape(N,N,2).astype(np.float32)/SCALE
  q=np.frombuffer(ZD.decompress(parts[2+i*2]),np.uint8).reshape(h//G,w//G,2)
  a0=np.where(q>0,np.exp2((q.astype(np.float32)-1)/24-8),0)
  g=corr.grid_sample(a0,rect,w,h)
  sy=np.arange(y,Y)%N;sx=np.arange(x,X)%N
  out+=a[np.ix_(sy,sx)]*g
 return out
def events_blob(entries):
 return struct.pack('<I',len(entries))+b''.join(struct.pack('<I',len(b))+b for _,b in entries)
def decode_events(blob,rect):
 n=struct.unpack_from('<I',blob)[0];off=4;x0,y0,X,Y=rect;nn=np.zeros((Y-y0,X-x0,2),np.float32);cc0=np.zeros((Y-y0,X-x0,3),np.float32);used=0
 for _ in range(n):
  z=struct.unpack_from('<I',blob,off)[0];off+=4;b=blob[off:off+z];off+=z
  x,y,w,h,_,=shape.COMP.unpack_from(ZD.decompress(b))
  if x>=X or y>=Y or x+w<=x0 or y+h<=y0:continue
  raw=ZD.decompress(b);(x,y,w,h,cont,profile),end=shape.parse_component(raw,0);assert end==len(raw)
  _,d,g=shape.geom((h,w),cont);dn,dc,sup=shape.reconstruct(d,g,profile)
  l=max(x,x0);r=min(x+w,X);t=max(y,y0);bb=min(y+h,Y)
  a=np.s_[t-y0:bb-y0,l-x0:r-x0];s=np.s_[t-y:bb-y,l-x:r-x]
  nn[a]+=dn[s];cc0[a]+=dc[s];used+=1
 assert off==len(blob);return nn,cc0,used

def encode_events(res,cres,interior,cap):
 h,w=interior.shape;mag=np.linalg.norm(res,axis=2);thr=float(np.quantile(mag[interior],.975));high=(mag>thr)&interior
 el=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3));closed=cv2.morphologyEx(high.astype(np.uint8),cv2.MORPH_CLOSE,el);closed[~interior]=0
 num,lab,stats,_=cv2.connectedComponentsWithStats(closed,8);cand=[];all_energy=float(np.sum(res[interior]**2))
 for k in range(1,num):
  x,y,ww,hh,mass=map(int,stats[k])
  if mass<4 or ww>64 or hh>64:continue
  x0=max(0,x-5);y0=max(0,y-5);X=min(w,x+ww+5);Y=min(h,y+hh+5)
  ss=np.s_[y0:Y,x0:X];m=(lab[ss]==k).astype(np.uint8)
  cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cts=[cv2.approxPolyDP(q,.75,True).reshape(-1,2).astype(np.int32) for q in cs]
  if not cts:continue
  _,d,g=shape.geom(m.shape,cts);sel=(d>=shape.KNOTS[0])&interior[ss]
  if sel.sum()<5:continue
  gn=g[sel];v=res[ss][sel];col=cres[ss][sel];Yv=np.column_stack([np.sum(v*gn,axis=1),-v[:,0]*gn[:,1]+v[:,1]*gn[:,0],col])
  A=shape.basis(d[sel])[:,1:];p=np.zeros((len(shape.KNOTS),5),np.float32);p[1:]=np.linalg.lstsq(A,Yv,rcond=1e-3)[0]
  p[:,:2]=np.clip(p[:,:2],-10,10);p[:,2:]=np.clip(p[:,2:],-1,1);qp=np.rint(p*shape.SCALE).astype('<i2')
  dn,dc,sup=shape.reconstruct(d,g,qp.astype(np.float32)/shape.SCALE);v2=dn[sel]
  gain=float(np.sum(v*v)-np.sum((v-v2)**2))
  if gain<=0:continue
  raw=shape.component_blob((x0,y0,X-x0,Y-y0),cts,qp);b=Z.compress(raw);cand.append((gain,b))
 cand.sort(key=lambda r:-r[0]/(len(r[1])+4))
 picked=[];used=4
 for v,b in cand:
  if used+len(b)+4<=cap:picked.append((v,b));used+=len(b)+4
 blob=events_blob(picked);assert len(blob)==used
 stat=dict(source_threshold=thr,actual_source_components=num-1,positive_source_profile_candidates=len(cand),actual_selected_components=len(picked),actual_events_B=len(blob),actual_all_positive_source_events_B=4+sum(len(b)+4 for _,b in cand),actual_all_positive_source_event_energy_improvement=sum(v for v,b in cand),source_total_residual_energy=all_energy,actual_selected_profile_source_energy_improvement=sum(v for v,b in picked),estimated_source_single_component_improvement_fraction=sum(v for v,b in picked)/max(1e-20,all_energy),note='Selection estimate not claim of total energy due possible intersecting supports; final independent decode checked.')
 return blob,stat

def decode(data,rect,work):
 w,h,parts=payloads(data);base,level,info=c.decode_region(parts[0],rect,work);nn,col=fields(base)
 n=bulk(rect,w,h,parts);dn,dc,nused=decode_events(parts[5],rect)
 sel=level>0
 # Source physical slope addition plus signed source contour profile; tangent normal always normalized.
 nn[sel]+=(n+dn)[sel];l=np.sqrt(1+np.sum(nn*nn,axis=2));base[:,:,3]=quant(nn[:,:,0]/l*.5+.5);base[:,:,4]=quant(nn[:,:,1]/l*.5+.5)
 col[sel]+=dc[sel];base[:,:,:3]=quant(srgb(col))
 info.update(actual_complete_paid_B=len(data),source_shape_events_intersecting=nused,actual_atom_periods=SIZES,actual_local_control_grid=[w//G,h//G]);return base,info

def encode():
 sc,md,src=canonical_source(215);active,geo=c.geometry_mask(sc,md);h,w=active.shape;dist=cv2.distanceTransform(active.astype(np.uint8),cv2.DIST_L2,5);interior=dist>12
 b=base(src,active);work=W/'base_decode';work.mkdir(exist_ok=True);u,lv,bi=c.decode_region(b,(0,0,w,h),work);bn,bc=fields(u);nx,ny,_=audit.slope(src);res=np.stack([nx,ny],-1)-bn;cres=lin(src['albedo'])-bc
 # Preserve source morphology in high residual contours, separate from continuous lower-amplitude measured bands.
 # Two source-derived physically distinct frequencies; source phase not force-fit.
 ll=cv2.GaussianBlur(res,(0,0),1.6);bands=[res-ll,ll-cv2.GaussianBlur(res,(0,0),6.)];del ll
 parts=[b];rows=[]
 for N,bd in zip(SIZES,bands):
  # Fit source bulk after robust source clipping; rare steep events handled explicitly.
  mag=np.linalg.norm(bd,axis=2);lim=float(np.quantile(mag[interior],.98));bd=bd*np.minimum(1,lim/np.maximum(mag,1e-8))[:,:,None]
  ab,ar=atom(bd,interior,N);gb,gr=controls(bd,active);parts.extend([ab,gb]);rows.append(dict(atom=ar,control=gr,actual_source_band_limit=lim))
 del bands;gc.collect()
 empty=pack(w,h,parts+[events_blob([])]);remain=CAP-len(empty)+4
 print('BULK actual',len(empty),'event cap',remain,rows,flush=True)
 if remain<4:raise RuntimeError('Program including paid shape base exceeds real rate')
 e,er=encode_events(res,cres,interior,remain);parts.append(e);blob=pack(w,h,parts);assert len(blob)<=CAP
 p=W/'actual.oegmlp';p.write_bytes(blob)
 report=dict(actual_packet_sha=sha(p),actual_bytes=len(blob),actual_bpp=8*len(blob)/(w*h),source_actual_union_old_B=783426,actual_native_wh=[w,h],sections_B=[len(z)+4 for z in parts],header_crc_B=len(blob)-sum(len(z)+4 for z in parts),actual_source_active=geo,actual_source_bulk_layers=rows,actual_source_shape_events=er,source_encoder_has_no_evaluator=True,source_algorithm_revision='fbf7d0c342e865dcb5e7052d49974af79738b9e3',source_algorithm_sha=sha(ROOT/'artifacts/tmp_probes/k2_program_capacity_20261229/mat215/moisan2011/moisan2011.py'),scope='Full source-specific bounded chart/contour/periodic physical program. No source pixels directly available to decoder except explicitly paid atoms and profile controls. No runtime GPU product qualification.')
 write_json(R/'actual_packet.json',report);print('PACKED',len(blob),er,flush=True)

def verify():
 p=W/'actual.oegmlp';blob=p.read_bytes();w,h,_=payloads(blob);work=W/'full_decode';work.mkdir(exist_ok=True);t=time.perf_counter();u,info=decode(blob,(0,0,w,h),work);info['actual_decode_s']=time.perf_counter()-t
 fn=W/'reconstructed_u8.npy';np.save(fn,u)
 checks=[]
 for x,y in ((191,199),(2048-137,1024-121),(2192,1696),(2400,736),(3060,1280)):
  loc=W/f'loc{x}_{y}';loc.mkdir(exist_ok=True);q,s=decode(blob,(x,y,x+288,y+288),loc);d=np.abs(q.astype(np.int16)-u[y:y+288,x:x+288].astype(np.int16));s.update(rect=[x,y,288,288],max_code_delta=int(d.max()),exact=bool(not d.any()));assert not d.any(),s;checks.append(s)
 _,_,src=canonical_source(215);vis=save_ab(src,c.to_maps(u),R/'native');write_json(R/'actual_independent_decode.json',dict(packet_sha=sha(p),native_output_sha=sha(fn),actual_native_shape=list(u.shape),full=info,local=checks,source_native_visual=vis))
 print('VERIFY',len(blob),[z['max_code_delta'] for z in checks],flush=True)
if __name__=='__main__':{'encode':encode,'verify':verify}[sys.argv[1]]()
