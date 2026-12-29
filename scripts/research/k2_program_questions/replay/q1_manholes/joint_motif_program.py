"""Q1-C source coupled angular radial and lattice program; actual source-only physical registration, shared weathering PCA.
Source numerical primitives OpenCV, NumPy/SciPy, original existing OpenJPEG numeric paired data codec. No frozen evaluator calls.
"""
from pathlib import Path
import sys,json,struct,zlib,math,time,gc
import numpy as np,cv2,zstandard as zstd
from scipy.ndimage import gaussian_filter1d
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_joint_source_motifs_20261229/mat199';R=ROOT/'artifacts/gate_reports/k2_joint_source_motifs_20261229/mat199'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief'),str(ROOT/'scripts/research/k2_chart_fields')]
from common import canonical_source,restrict_cpu,sha,write_json,save_ab
import audit,openjpeg_observation as j2,source_correspondence as corr

restrict_cpu();cv2.setNumThreads(2);R.mkdir(parents=True,exist_ok=True)
Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor();N=2048;B=80;ANG=128;ALANG=512;RAD=760
GROUPS=((519,550),(568,608),(611,639));CAP=26214;MAGIC=b'OEGMHQ1C';H=struct.Struct('<8sHHH')
def linear(z):return np.where(z<=.04045,z/12.92,((z+.055)/1.055)**2.4).astype(np.float32)
def srgb(z):
 z=np.clip(z,0,1);return np.where(z<=.0031308,z*12.92,1.055*z**(1/2.4)-.055)
def quant(z):return np.rint(np.clip(z,0,1)*255).astype(np.uint8)
def pack(parts):
 b=H.pack(MAGIC,N,N,len(parts))+b''.join(struct.pack('<I',len(x))+x for x in parts);return b+struct.pack('<I',zlib.crc32(b)&0xffffffff)
def unpack(b):
 assert zlib.crc32(b[:-4])&0xffffffff==struct.unpack('<I',b[-4:])[0]
 m,w,h,n=H.unpack_from(b);assert (m,w,h,n)==(MAGIC,N,N,10);off=H.size;ps=[]
 for _ in range(n):
  k=struct.unpack_from('<I',b,off)[0];off+=4;ps.append(b[off:off+k]);off+=k
 assert off==len(b)-4;return ps
def geom(rect,m):
 x0,y0,X,Y=rect;yy,xx=np.meshgrid(np.arange(y0,Y,dtype=np.float32),np.arange(x0,X,dtype=np.float32),indexing='ij')
 cx,cy=m['center'];dx=xx-np.float32(cx);dy=yy-np.float32(cy);r=np.hypot(dx,dy);co=dx/np.maximum(r,1);si=dy/np.maximum(r,1);theta=(np.arctan2(dy,dx)%(2*np.pi)).astype(np.float32)
 i=[]
 for a,p,ph in m['families']:
  z=(dx*np.float32(np.cos(a))+dy*np.float32(np.sin(a))-np.float32(ph))/np.float32(p)
  i.append(np.floor((z%1.)*B).astype(np.int32)%B)
 return r,co,si,theta,i[0],i[1]
def angle_sample(a,theta):
 k=theta/(2*np.pi)*len(a)-.5;i=np.floor(k).astype(np.int32);t=k-i
 return (a[i%len(a)]*(1-t)+a[(i+1)%len(a)]*t).astype(np.float32)
def fit_ring(src,meta):
 # Exact same source-only actual verified angular registration as source_new_vs_C5; no target scores.
 r,co,si,theta,ix,iy=geom((0,0,N,N),meta);x,y=src[:,:,0],src[:,:,1];rv=np.stack([x*co+y*si,-x*si+y*co],2)
 cx,cy=meta['center'];pol=cv2.warpPolar(rv,(720,ANG*8),(float(cx),float(cy)),720,cv2.WARP_POLAR_LINEAR|cv2.INTER_LINEAR).reshape(ANG,8,720,2).mean(1)
 prof=[];shifts=[];gains=[]
 for lo,hi in GROUPS:
  rr=np.arange(lo,hi,dtype=np.float32);ss=pol[:,lo:hi,:];ref=ss.mean(0);shift=np.zeros(ANG,np.float32);gain=np.ones(ANG,np.float32)
  for k in range(2):
   for i in range(ANG):
    a=ss[i];best=None
    for sh in np.arange(-6,6.01,.5):
     z=np.stack([np.interp(rr-sh,rr,ref[:,j],left=0,right=0) for j in range(2)],1);t=float(np.clip(np.sum(a*z)/max(1e-8,np.sum(z*z)),0,3));err=float(np.mean((a-t*z)**2))
     if best is None or err<best[0]:best=(err,sh,t)
    shift[i]=best[1];gain[i]=best[2]
   if k==0:
    z=[]
    for i in range(ANG):
     if gain[i]>.15:z.append(np.stack([np.interp(rr+shift[i],rr,ss[i,:,j],left=0,right=0) for j in range(2)],1)/gain[i])
    ref=np.mean(z,axis=0).astype(np.float32)
  prof.append(ref.astype('<f2'));shifts.append(np.rint(shift*2).astype(np.int8));gains.append(np.rint(gain*64).clip(0,255).astype(np.uint8))
 return prof,np.stack(shifts),np.stack(gains)

def decode_rings(r,co,si,theta,profile,shifts,gains):
 vr=np.zeros(r.shape+(2,),np.float32);rr=r.copy()
 for (lo,hi),p,sh0,g0 in zip(GROUPS,profile,shifts,gains):
  sh=angle_sample(sh0.astype(np.float32)*.5,theta);gain=angle_sample(g0.astype(np.float32)/64.,theta)
  q=(r>=lo-6)&(r<=hi+5);r0=r[q]-sh[q];v=np.stack([np.interp(r0,np.arange(lo,hi),p[:,j],left=0,right=0) for j in range(2)],-1)*gain[q,None];vr[q]+=v.astype(np.float32)
  rr[q]=r0
 return np.stack([vr[:,:,0]*co-vr[:,:,1]*si,vr[:,:,0]*si+vr[:,:,1]*co],2),rr

def pairfit(arr,ratio):
 # Separate signed numeric quantized codes with true source-paid scale, original OpenJPEG MCT=0.
 scale=np.maximum(np.max(np.abs(arr),axis=(0,1)),1e-7).astype(np.float32)
 u=np.rint(np.clip(arr/scale,-1,1)*127+128).astype(np.uint8)
 b=j2.encode(u,ratio);d=j2.decode(b,*arr.shape[:2]);return b,scale.tolist(),(d.astype(np.float32)-128)*scale/127
def pairdec(b,h,w,scale):
 return (j2.decode(b,h,w).astype(np.float32)-128)*np.asarray(scale,np.float32)/127

def pca_fit(a,mask):
 # Normalize physical fields by actual robust source variance; RGB stays linear, metal linear scalar.
 x=a[mask][::2];mean=x.mean(0);sd=np.maximum(np.sqrt(np.mean((x-mean)**2,axis=0)),1e-6);v=(x-mean)/sd
 _,sv,V=np.linalg.svd(v,full_matrices=False);basis=V[:2].T.astype(np.float32);p=(a-mean)/sd@basis
 info=dict(mean=mean.tolist(),std=sd.tolist(),basis=basis.tolist(),source_PCA_variance_fraction=(sv**2/np.sum(sv**2)).tolist())
 return p.astype(np.float32),info
def pca_decode(v,info):
 return (v@np.asarray(info['basis'],np.float32).T)*np.asarray(info['std'],np.float32)+np.asarray(info['mean'],np.float32)
def cond_grid(a,mask,N0):
 wt=cv2.resize(mask.astype(np.float32),(N0,N0),interpolation=cv2.INTER_AREA);z=cv2.resize(a*mask[:,:,None],(N0,N0),interpolation=cv2.INTER_AREA);z/=np.maximum(wt[:,:,None],1e-6)
 return z
def alpha_fit(alpha,cx,cy):
 q=cv2.warpPolar(alpha,(RAD,ALANG*4),(float(cx),float(cy)),RAD,cv2.WARP_POLAR_LINEAR|cv2.INTER_LINEAR).reshape(ALANG,4,RAD).mean(1)
 radii=[]
 for v in q:
  x=np.flatnonzero(v[580:725]>=.5);radii.append(float(x[-1]+580) if len(x) else 650.)
 cr=float(np.median(radii));sh=np.rint((np.asarray(radii)-cr)*2).clip(-127,127).astype(np.int8);rr=np.arange(RAD)
 p=np.mean(np.stack([np.interp(rr+float(s)*.5,rr,v,left=1,right=0) for v,s in zip(q,sh)]),axis=0)
 return quant(p),sh,cr
def radial_colorfit(cm,r0,mask):
 b=np.minimum(np.rint(r0).astype(np.int32),RAD-1);n=np.bincount(b[mask],minlength=RAD);p=[]
 for i in range(4):
  s=np.bincount(b[mask],weights=cm[:,:,i][mask],minlength=RAD);a=s/np.maximum(n,1)
  bad=n==0;a[bad]=np.interp(np.flatnonzero(bad),np.flatnonzero(~bad),a[~bad]);p.append(a)
 return np.stack(p,-1).astype('<f2')
def radial_color(p,r0):
 rr=np.clip(r0,0,RAD-1);return np.stack([np.interp(rr,np.arange(RAD),p[:,i]) for i in range(4)],-1).astype(np.float32)
def fit_grid(source,ring,r,ix,iy,valid):
 ids=iy*B+ix;res=source-ring;cnt=np.bincount(ids[valid],minlength=B*B)
 p=np.stack([np.bincount(ids[valid],weights=res[:,:,j][valid],minlength=B*B)/np.maximum(cnt,1) for j in range(2)],-1).astype(np.float32).reshape(B,B,2)
 base=p[iy,ix];num=cv2.blur(((base*res).sum(2)*valid).astype(np.float32),(63,63));den=cv2.blur(((base*base).sum(2)*valid).astype(np.float32),(63,63))
 gain=np.clip(num/np.maximum(den,1e-7),0,3);G=cv2.resize(gain,(64,64),interpolation=cv2.INTER_AREA);q=np.rint(np.clip(G,0,3)*64).astype(np.uint8);gd=cv2.resize(q.astype(np.float32)/64,(N,N),interpolation=cv2.INTER_LINEAR)*(r<515)
 # Actual source-refit once for this already quantized source gain: shared motif shape, not per-cell donor.
 n=np.bincount(ids[valid],weights=gd[valid]**2,minlength=B*B)
 p=np.stack([np.bincount(ids[valid],weights=(res[:,:,j]*gd)[valid],minlength=B*B)/np.maximum(n,.001) for j in range(2)],-1).astype(np.float32).reshape(B,B,2)
 return p,q,gd,ids,n
def encode():
 _,_,s=canonical_source(199);active=np.load(W/'actual_active.npy');mask=active&(s['aux']>.05);visible=active&(s['aux']>.45)
 g=json.loads((W/'motif_source_geometry.json').read_text());d=json.loads((W/'source_motif_capacity.json').read_text());meta=dict(center=g['center_xy'],families=[[float(np.deg2rad(f['fitted_angle_deg'])),f['actual_source_period'],f['phase']] for f in g['actual_grid_families']],rough=float(np.median(s['rough'])),ao=float(np.median(s['ao'])),source_y_sign=g['source_normal_y_sign'])
 x,y,_=audit.slope(s);src=np.stack([x,y*meta['source_y_sign']],2)
 r,co,si,theta,ix,iy=geom((0,0,N,N),meta)
 profile,shifts,gains=fit_ring(src,meta);ring,r0=decode_rings(r,co,si,theta,profile,shifts,gains)
 reg=np.zeros((N,N),np.uint8);cv2.fillPoly(reg,[np.asarray(d['actual_source_support_polygon'],np.int32)],1);valid=reg.astype(bool)&visible&(r<515)
 motif,gq,grid,ids,nn=fit_grid(src,ring,r,ix,iy,valid)
 b_mot,sc_mot,dmot=pairfit(motif,4.);meta['normal_motif_scale']=sc_mot
 norm0=ring+dmot[iy,ix]*grid[:,:,None]
 cm=np.concatenate([linear(s['albedo']),s['metal'][:,:,None]],2)
 rad=radial_colorfit(cm,r0,mask);c0=radial_color(rad,r0);rr=cm-c0
 motifc=np.stack([np.bincount(ids[valid],weights=(rr[:,:,j]*grid)[valid],minlength=B*B)/np.maximum(nn,.001) for j in range(4)],-1).astype(np.float32).reshape(B,B,4)
 q,pmeta=pca_fit(motifc,np.ones((B,B),bool));b_cm,sc_cm,d_cm=pairfit(q,6.);meta['color_motif_scale']=sc_cm;meta['color_motif_PCA']=pmeta
 dcm=pca_decode(d_cm,pmeta);c0+=dcm[iy,ix]*grid[:,:,None]
 # Real source scalar opacity radial shape plus actual angular shift; shared center with ring geometry, independent physical field.
 pa,sa,cr=alpha_fit(s['aux'],*meta['center']);meta['actual_alpha_center_radius']=cr
 # Source normal correction at independent coarse grid, explicitly not full native residual.
 nr=cond_grid(src-norm0,mask,128);b_nr,ns,_=pairfit(nr,12.);meta['normal_residual_scale']=ns
 # Actual source low-dimensional common weathering latent after fully paid geometry model. Source 4 physical fields correlated, first two retained.
 weather,wp=pca_fit(cm-c0,mask);meta['weathering_PCA']=wp
 wg=cond_grid(weather,mask,256);meta['weathering_grid']=256
 ringraw=b''.join(p.astype('<f2').tobytes() for p in profile);ringctrl=shifts.astype(np.int8).tobytes()+gains.astype(np.uint8).tobytes()
 ps=[None,Z.compress(ringraw),Z.compress(ringctrl),Z.compress(gq.tobytes()),b_mot,b_cm,Z.compress(rad.astype('<f2').tobytes()),Z.compress(pa.tobytes()+sa.tobytes()),b_nr,b'']
 # Actual byte rate selection, not a visual parameter fit. Fixed source spatial resolution and shape/control.
 avail=CAP-len(pack([Z.compress(json.dumps(meta,separators=(',',':')).encode())]+ps[1:]))-100
 if avail<1500:raise RuntimeError(('true fixed structural program too expensive',avail))
 ratio=max(1.,2*256*256/avail);attempt=[]
 for k in range(2):
  b,ss,_=pairfit(wg,ratio);meta['weathering_scale']=ss;meta['weathering_codec_rate_ratio']=ratio;ps[0]=Z.compress(json.dumps(meta,separators=(',',':')).encode());ps[9]=b;blob=pack(ps);attempt.append((ratio,len(blob)))
  if len(blob)<=CAP:break
  ratio*=len(b)/max(100,len(b)-(len(blob)-CAP)-80)
 else:raise RuntimeError(('one actual byte correction cannot fit',attempt))
 p=W/'actual.oegmhq1c';p.write_bytes(blob);write_json(R/'actual_packet.json',dict(status='REAL_COMPLETE_PAID_JOINT_SOURCE_MOTIF_PROGRAM',actual_bytes=len(blob),actual_bpp=len(blob)*8/N**2,actual_packet_sha=sha(p),old_actual_closed_group_B=648610,actual_rate_attempts=attempt,actual_sections_B=dict(zip(['geometry_and_quantized_PCA','radial_source_profiles','shared_angular_ring_shift_gain','nonradial_source_lattice_gain','source_shared_normal_motif_OpenJPEG','source_shared_color_motif_PCA_OpenJPEG','source_radial_color_metal','angular_source_alpha','actual_low_frequency_numeric_normal','actual_shared_source_weathering_PCA'],[len(z)+4 for z in ps])),actual_header_crc_B=H.size+4,actual_metadata=meta,source_old_C5_actual_scope='19,446 B actual C5 source slope fraction .1264; new registered source-only angular ring shift/gain and nonradial lattice condition, source normal oracle .5563; complete paid visual not inferred.',scope='Full actual nine native PBR fields, no uncharged scene-specific data. Source-only inverse fitting, actual OpenJPEG MCT0 numeric paired codec, no runtime GPU certification.'))
 print('PACK',len(blob),attempt,[len(z) for z in ps],flush=True)
def parse(blob):
 p=unpack(blob);m=json.loads(ZD.decompress(p[0]));rp=np.frombuffer(ZD.decompress(p[1]),'<f2').astype(np.float32);pr=[];off=0
 for lo,hi in GROUPS:
  n=(hi-lo)*2;pr.append(rp[off:off+n].reshape(-1,2));off+=n
 assert off==len(rp)
 a=ZD.decompress(p[2]);sh=np.frombuffer(a[:ANG*3],np.int8).reshape(3,ANG);gn=np.frombuffer(a[ANG*3:],np.uint8).reshape(3,ANG)
 gq=np.frombuffer(ZD.decompress(p[3]),np.uint8).astype(np.float32).reshape(64,64)/64
 mot=pairdec(p[4],B,B,m['normal_motif_scale']);cm=pca_decode(pairdec(p[5],B,B,m['color_motif_scale']),m['color_motif_PCA'])
 rad=np.frombuffer(ZD.decompress(p[6]),'<f2').astype(np.float32).reshape(RAD,4)
 a=ZD.decompress(p[7]);ap=np.frombuffer(a[:RAD],np.uint8).astype(np.float32)/255;asp=np.frombuffer(a[RAD:],np.int8).astype(np.float32)*.5
 nr=pairdec(p[8],128,128,m['normal_residual_scale']);weather=pairdec(p[9],m['weathering_grid'],m['weathering_grid'],m['weathering_scale'])
 return m,pr,sh,gn,gq,mot,cm,rad,ap,asp,nr,weather
def decode(d,rect):
 m,pr,sh,gn,gq,mot,cm,rad,ap,asp,nr,weather=d
 r,co,si,theta,ix,iy=geom(rect,m);ring,r0=decode_rings(r,co,si,theta,pr,sh,gn)
 g=corr.grid_sample(gq,rect,N,N)*(r<515);s=ring+mot[iy,ix]*g[:,:,None]+corr.grid_sample(nr,rect,N,N)
 c=radial_color(rad,r0)+cm[iy,ix]*g[:,:,None]+pca_decode(corr.grid_sample(weather,rect,N,N),m['weathering_PCA'])
 # actual source alpha shape uses angular shift of source reference radial profile.
 a=np.interp(r-angle_sample(asp,theta),np.arange(RAD),ap,left=1,right=0).astype(np.float32)
 s[:,:,1]*=m['source_y_sign'];l=np.sqrt(1+np.sum(s*s,axis=2));q=np.empty(r.shape+(9,),np.uint8);q[:,:,:3]=quant(srgb(c[:,:,:3]));q[:,:,3]=quant(s[:,:,0]/l*.5+.5);q[:,:,4]=quant(s[:,:,1]/l*.5+.5);q[:,:,5]=round(m['rough']*255);q[:,:,6]=round(m['ao']*255);q[:,:,7]=quant(c[:,:,3]);q[:,:,8]=quant(a)
 return q
def maps(q):
 return dict(albedo=q[:,:,:3].astype(np.float32)/255,nx=q[:,:,3].astype(np.float32)/127.5-1,ny=q[:,:,4].astype(np.float32)/127.5-1,rough=q[:,:,5].astype(np.float32)/255,ao=q[:,:,6].astype(np.float32)/255,metal=q[:,:,7].astype(np.float32)/255,aux=q[:,:,8].astype(np.float32)/255)
def verify():
 p=W/'actual.oegmhq1c';b=p.read_bytes();t=time.perf_counter();d=parse(b);u=decode(d,(0,0,N,N));dt=time.perf_counter()-t;out=W/'reconstructed_u8.npy';np.save(out,u)
 checks=[]
 for x,y in ((880,880),(1500,880),(600,700),(900,325),(1024,1200)):
  t=time.perf_counter();v=decode(parse(b),(x,y,x+288,y+288));delta=np.abs(v.astype(np.int16)-u[y:y+288,x:x+288].astype(np.int16));assert not delta.any();checks.append(dict(rect=[x,y,288,288],actual_code_difference=int(delta.max()),seconds=time.perf_counter()-t))
 _,_,s=canonical_source(199);v=maps(u);m=(s['aux']>.5)&np.load(W/'actual_active.npy');a=(v['aux']>.5)&np.load(W/'actual_active.npy');x,y,_=audit.slope(s);xx,yy,_=audit.slope(v);sc=float(1-np.sum((x[m]-xx[m])**2+(y[m]-yy[m])**2)/np.sum(x[m]**2+y[m]**2));vis=save_ab(s,v,R/'native')
 write_json(R/'actual_independent_decode.json',dict(actual_packet_sha=sha(p),actual_complete_native_nine_sha=sha(out),actual_native_shape=list(u.shape),actual_full_seconds=dt,all_independent_local=checks,actual_source_normal_slope_fraction_diagnostic=sc,actual_source_alpha_MASK_iou=float(np.sum(m&a)/np.sum(m|a)),actual_source_visible_pixels=int(m.sum()),actual_decoded_visible_pixels=int(a.sum()),native_ab=vis,scope='Source-independent actual complete packet and true local page code parity; scalar/source slope diagnostic not visual verdict.'))
 print('VERIFY',dt,sc,[q['actual_code_difference'] for q in checks],flush=True)
if __name__=='__main__':{'encode':encode,'verify':verify}[sys.argv[1]]()
