"""C5 source-conditioned radial group and measured two-axis periodic cell.
Numerical algorithms use original OpenCV, SciPy FFT/robust optimization/remap,
libjxl author binaries and Zstandard. Packet is independently decoded without source.
"""
from pathlib import Path
import sys,struct,time,json,math,hashlib,zlib,subprocess
import numpy as np,cv2,zstandard as zs
from scipy import fft, optimize, ndimage
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import canonical_source,restrict_cpu,sha,write_json,rgb8,render_native
W=ROOT/'artifacts/tmp_probes/k2_directional_20261228';R=ROOT/'artifacts/gate_reports/k2_directional_20261228';N=2048;LIMIT=26214;P=64;LOW=96;MICRO=48;RAD=1500
CJ=ROOT/'artifacts/tmp_probes/k2_perceptual_20261226/conventional/vendor/libjxl/extracted/x64-windows-static/bin/cjxl.exe';DJ=CJ.with_name('djxl.exe')
PREREG='d36e528';PSHA='ed59d81d1788ef53880f99426f44bc8d9f05fa824c5e6dd186bcc6afe4673066';DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';HEADER='<8sHHHHH3f4f2fBB';MAGIC=b'MHGRP001';Z=zs.ZstdCompressor(level=9);ZD=zs.ZstdDecompressor();restrict_cpu();cv2.setNumThreads(2)

def setup():
 W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
 p=subprocess.check_output(['git','-c',f'safe.directory={ROOT.as_posix()}','show',f'{PREREG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(p).hexdigest()==PSHA and (ROOT/DOC).read_bytes().startswith(p);(R/'preregistered_protocol.md').write_bytes(p)
 assert sha(CJ)=='20b49ec4a017e0ad02f44606aed488dc5f98a996ff3cbbd23ab8032fae748d97' and sha(DJ)=='81795e834bad0c17db5d707fde1f72520834b36788ea46b54269f3469bc85a5c'

def source_values(m):
 z=np.maximum(.2,np.sqrt(np.maximum(0,1-m['nx']**2-m['ny']**2)))
 return np.concatenate((m['albedo'],(m['nx']/z)[...,None],(m['ny']/z)[...,None],m['metal'][...,None],m['aux'][...,None]),axis=-1).astype(np.float32)

def xy(box,c):
 x0,y0,x1,y1=box;x,y=np.meshgrid(np.arange(x0,x1,dtype=np.float32)-np.float32(c[0]),np.arange(y0,y1,dtype=np.float32)-np.float32(c[1]));r=np.hypot(x,y);rr=np.maximum(r,1e-6);return x,y,r,x/rr,y/rr

def circle(v):
 a=(v[:,:,6]>.5).astype(np.uint8)*255;cs,_=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);q=max(cs,key=cv2.contourArea).reshape(-1,2).astype(float);e=cv2.fitEllipse(q.astype(np.float32));c=e[0];r=np.mean(e[1])*.5
 h=cv2.HoughCircles(cv2.resize(rgb8(v[:,:,6]),(512,512)),cv2.HOUGH_GRADIENT,1,100,param1=100,param2=20,minRadius=110,maxRadius=200);assert h is not None
 def err(z):return np.linalg.norm(q-z[:2],axis=1)-z[2]
 sol=optimize.least_squares(err,[*c,r],loss='soft_l1',f_scale=8);assert sol.success and np.linalg.norm(sol.x[:2]-h[0,0,:2]*4)<80
 return sol.x.astype(np.float32),dict(hough_512=h.tolist(),fitEllipse=e,robust_circle=sol.x.tolist(),contour_samples=len(q),radial_median_abs=float(np.median(abs(sol.fun))))

def frequency(v,c):
 # Differentiated authored normal encodes bevels most strongly at harmonics; sum genuine spectral group evidence.
 s=640;x0=round(float(c[0]))-s//2;y0=round(float(c[1]))-s//2;q=v[y0:y0+s,x0:x0+s,3:5];window=np.outer(np.hanning(s),np.hanning(s)).astype(np.float32);power=np.sum(abs(fft.fftshift(fft.fft2(q*window[...,None],axes=(0,1)),axes=(0,1)))**2,axis=-1)
 x,y=np.meshgrid(np.arange(s,dtype=np.float32)-s//2,np.arange(s,dtype=np.float32)-s//2);q2=(q*window[...,None])[::2,::2];x2=x[::2,::2];y2=y[::2,::2];out=[];notes=[]
 for sign in (-1,1):
  # Fundamental within broad visual-independent range 8–24 cells across whole 2K atlas; orthogonal diagonals.
  candidates=[]
  for yy in range(3,10):
   for xx in range(3,10):
    if .6<xx/yy<1.6:
     p=sum(float(power[s//2+sign*yy*k,s//2+xx*k]) for k in (1,2,3));candidates.append((p,xx,sign*yy))
  _,fx,fy=max(candidates)
  def objective(f):
   ph=(2*np.pi/s)*(f[0]*x2+f[1]*y2);return -sum(float(np.sum(abs(np.sum(q2*np.exp(-1j*k*ph)[...,None],axis=(0,1)))**2)) for k in (1,2,3))/1e7
  opt=optimize.minimize(objective,[fx,fy],method='Powell',bounds=[(fx-.8,fx+.8),(fy-.8,fy+.8)],options={'xtol':1e-5,'ftol':1e-5,'maxiter':40});a=(opt.x/s).astype(np.float32);assert opt.success and objective(opt.x)<-0.1
  out.append(a);notes.append(dict(seed=[fx,fy],fit_cycles_per_640=opt.x.tolist(),period_px=float(1/np.linalg.norm(a)),objective=float(opt.fun)))
 f=np.stack(out);assert abs(np.dot(f[0],f[1]))/(np.linalg.norm(f[0])*np.linalg.norm(f[1]))<.2
 return f,notes

def radial(v,c):
 # Official OpenCV polar resampling, one radial sample/pixel; transform slope XY into radial/tangent basis.
 q=cv2.warpPolar(v,(RAD,2048),(float(c[0]),float(c[1])),RAD,cv2.WARP_POLAR_LINEAR|cv2.INTER_LINEAR|cv2.WARP_FILL_OUTLIERS)
 yy=np.arange(2048,dtype=np.float32)*(2*np.pi/2048);co=np.cos(yy)[:,None];si=np.sin(yy)[:,None];sx=q[:,:,3].copy();sy=q[:,:,4].copy();q[:,:,3]=sx*co+sy*si;q[:,:,4]=-sx*si+sy*co
 # Restrict polar samples to in-image domain, not padded outliers.
 r=np.arange(RAD,dtype=np.float32)[None,:];gx=c[0]+r*co;gy=c[1]+r*si;valid=(gx>=1)&(gx<=N-2)&(gy>=1)&(gy<=N-2);q[~valid]=np.nan
 with np.errstate(invalid='ignore'):p=np.nanmedian(q,axis=0)
 p=np.nan_to_num(p);return p.astype(np.float32)

def sample_rad(p,r,cx,cy):
 q=cv2.remap(p[None,:,:],np.minimum(r,RAD-1).astype(np.float32),np.zeros_like(r),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
 sx=q[:,:,3].copy();sy=q[:,:,4].copy();q[:,:,3]=sx*cx-sy*cy;q[:,:,4]=sx*cy+sy*cx;return q

def phases(f,x,y):return (f[0,0]*x+f[0,1]*y)*P-.5,(f[1,0]*x+f[1,1]*y)*P-.5

def sample_cell(cell,f,x,y):
 u,v=phases(f,x,y);return cv2.remap(cell,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)

def fit_cell(v,c,f,base):
 x,y,r,_,_=xy((0,0,N,N),c);u,w=phases(f,x,y);sel=r<.56*c[2];uu=np.floor(u[sel]+.5).astype(np.int64)%P;ww=np.floor(w[sel]+.5).astype(np.int64)%P;idx=ww*P+uu;delta=v[sel]-base[sel];count=np.bincount(idx,minlength=P*P);assert count.min()>0
 cell=np.stack([np.bincount(idx,weights=delta[:,k],minlength=P*P)/count for k in range(7)],axis=-1).reshape(P,P,7).astype(np.float32);cell[:,:,6]=0
 # Source-determined radial strength of this exact recovered periodic profile.
 z=sample_cell(cell,f,x,y)[:,:,3:5];d=(v-base)[:,:,3:5];b=np.minimum(r.astype(np.int32),RAD-1).ravel();num=np.bincount(b,weights=(z*d).sum(-1).ravel(),minlength=RAD);den=np.bincount(b,weights=(z*z).sum(-1).ravel(),minlength=RAD);gate=np.clip(ndimage.gaussian_filter1d(num,5)/np.maximum(ndimage.gaussian_filter1d(den,5),1e-6),0,1.2);gate[np.arange(RAD)>.87*c[2]]=0
 return cell,gate.astype(np.float32),dict(folded_samples=int(sel.sum()),per_cell_min=int(count.min()),per_cell_median=float(np.median(count)),radial_gate_nonzero=int((gate>.1).sum()))

# Quantization is paid. Signed ranges intentionally wider than plausible material residuals.
SCALE=np.array([.5,.5,.5,2.,2.,1.,1.],np.float32)
PSCALE=np.array([1.,1.,1.,4.,4.,1.,1.],np.float32)
def quant_res(a):return np.rint(np.clip(a/SCALE,-1,1)*127+128).astype(np.uint8)
def unquant(a):return (a.astype(np.float32)-128)/127*SCALE

def jxl(a,prefix,d):
 p=W/(prefix+'.png');q=W/(prefix+'.jxl');Image.fromarray(a).save(p);subprocess.run([str(CJ),str(p),str(q),'-d',str(d),'-e','7','--num_threads=2','-m','1'],cwd=W,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True);return q.read_bytes()
def djxl(data,prefix,mode):
 p=W/(prefix+'.jxl');q=W/(prefix+'.png');p.write_bytes(data);subprocess.run([str(DJ),str(p),str(q),'--num_threads=2'],cwd=W,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
 with Image.open(q) as im:return np.array(im.convert(mode))
def streams(a,prefix):
 q=quant_res(a);return [jxl(q[:,:,:3],prefix+'c',1.),jxl(q[:,:,3:6],prefix+'n',1.5),jxl(q[:,:,6],prefix+'a',1.5)]
def unpack_streams(data,prefix,s):
 q=np.empty((s,s,7),np.uint8);q[:,:,:3]=djxl(data[0],prefix+'c','RGB');q[:,:,3:6]=djxl(data[1],prefix+'n','RGB');q[:,:,6]=djxl(data[2],prefix+'a','L');return unquant(q)

def calc_base(p,g,cell,c,f,box):
 x,y,r,co,si=xy(box,c);out=sample_rad(p,r,co,si);strength=np.interp(r,np.arange(RAD),g).astype(np.float32);out+=sample_cell(cell,f,x,y)*strength[...,None];return out,r

def sample_low(low,box):
 x0,y0,x1,y1=box;xx,yy=np.meshgrid((np.arange(x0,x1,dtype=np.float32)+.5)*LOW/N-.5,(np.arange(y0,y1,dtype=np.float32)+.5)*LOW/N-.5);return cv2.remap(low,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

def micro_sample(micro,box,r,c,a):
 x0,y0,x1,y1=box;xx,yy=np.meshgrid(np.arange(x0,x1,dtype=np.float32),np.arange(y0,y1,dtype=np.float32));q=cv2.remap(micro,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101);edge=(np.clip(4*a*(1-a),0,1));q[:,:,6]*=edge;q[:,:,:6]*=(a>.1)[...,None];return q

def encode(m):
 v=source_values(m);h,w=v.shape[:2];assert h==w==N;c,cstats=circle(v);f,fstats=frequency(v,c);p=radial(v,c);x,y,r,co,si=xy((0,0,N,N),c);base=sample_rad(p,r,co,si);cell,gate,fold=fit_cell(v,c,f,base);print('geometry',cstats,fstats,fold,flush=True)
 # Store profile as exact signed fixed-point, plus bounded gate. Zstd actual independent decode.
 pq=np.rint(np.clip(p/PSCALE,-1,1)*32767).astype('<i2');gq=np.rint(np.clip(gate/1.2,0,1)*255).astype(np.uint8);profile=Z.compress(pq.tobytes()+gq.tobytes());pd=pq.astype(np.float32)/32767*PSCALE;gd=gq.astype(np.float32)/255*1.2
 cs=streams(cell,'cell');cd=unpack_streams(cs,'encode_cell_dec',P);base=calc_base(pd,gd,cd,c,f,(0,0,N,N))[0];res=v-base
 # Low-frequency authored material wear; RGB/slope/metal/alpha real residual with joint common structure.
 low=np.stack([cv2.resize(res[:,:,k],(LOW,LOW),interpolation=cv2.INTER_AREA) for k in range(7)],axis=-1);ls=streams(low,'low');ld=unpack_streams(ls,'encode_low_dec',LOW);res-=sample_low(ld,(0,0,N,N))
 # Actual high-frequency residual medoid selected from the visible ring (not original full-resolution background).
 centers=[];feats=[]
 for yy in range(MICRO//2,N-MICRO//2,MICRO):
  for xx in range(MICRO//2,N-MICRO//2,MICRO):
   rad=math.hypot(xx-float(c[0]),yy-float(c[1]));
   if .68*c[2]<rad<.86*c[2]:
    a=res[yy-MICRO//2:yy+MICRO//2,xx-MICRO//2:xx+MICRO//2];centers.append((xx,yy));feats.append(np.std(a[:,:,:6],axis=(0,1)))
 farr=np.stack(feats);i=int(np.argmin(((farr-np.median(farr,axis=0))**2).sum(-1)));xx,yy=centers[i];mx,my=xx,yy;micro=res[yy-MICRO//2:yy+MICRO//2,xx-MICRO//2:xx+MICRO//2].copy();micro-=micro.mean((0,1));
 # Real edge high-frequency source distribution; select an actual edge patch by max transition support.
 a=v[:,:,6];edge=[]
 for yy in range(MICRO//2,N-MICRO//2,MICRO):
  for xx in range(MICRO//2,N-MICRO//2,MICRO):
   if abs(math.hypot(xx-float(c[0]),yy-float(c[1]))-float(c[2]))<48:
    z=a[yy-MICRO//2:yy+MICRO//2,xx-MICRO//2:xx+MICRO//2];edge.append((float(((z>.05)&(z<.95)).mean()),xx,yy))
 _,ex,ey=max(edge);micro[:,:,6]=res[ey-MICRO//2:ey+MICRO//2,ex-MICRO//2:ex+MICRO//2,6];micro[:,:,6]-=micro[:,:,6].mean();ms=streams(micro,'micro');
 rough=int(round(float(np.median(m['rough']))*255));ao=int(round(float(np.median(m['ao']))*255));meta=struct.pack(HEADER,MAGIC,N,P,LOW,MICRO,RAD,*c,*f.ravel(),float(.5),float(1.2),rough,ao);parts=[profile,*cs,*ls,*ms];body=meta+b''.join(struct.pack('<I',len(q))+q for q in parts);pkg=body+struct.pack('<I',zlib.crc32(body)&0xffffffff)
 names=['radial_and_gate','cell_RGB','cell_NRM','cell_alpha','wear_RGB','wear_NRM','wear_alpha','micro_RGB','micro_NRM','micro_alpha'];ledger={k:len(q) for k,q in zip(names,parts)};ledger['header_length_CRC']=len(pkg)-sum(ledger.values());print('bytes',len(pkg),ledger,flush=True)
 return pkg,dict(circle=cstats,frequencies=fstats,folding=fold,source_micro_center=[mx,my],source_alpha_micro_center=[ex,ey],bytes_by_component=ledger,rough_constant=rough/255,ao_constant=ao/255,source_rough_std=float(m['rough'].std()))

def parse(pkg,prefix):
 h=struct.calcsize(HEADER);magic,n,p,l,m,r,*a=struct.unpack_from(HEADER,pkg);assert (magic,n,p,l,m,r)==(MAGIC,N,P,LOW,MICRO,RAD);assert zlib.crc32(pkg[:-4])&0xffffffff==struct.unpack('<I',pkg[-4:])[0];c=np.asarray(a[:3],np.float32);f=np.asarray(a[3:7],np.float32).reshape(2,2);cut,mult,rough,ao=a[7:];assert cut==.5 and abs(mult-1.2)<1e-6;off=h;parts=[]
 for _ in range(10):sz=struct.unpack_from('<I',pkg,off)[0];off+=4;parts.append(pkg[off:off+sz]);off+=sz
 assert off==len(pkg)-4;raw=ZD.decompress(parts[0],max_output_size=RAD*15);assert len(raw)==RAD*15;p=np.frombuffer(raw[:RAD*14],'<i2').reshape(RAD,7).astype(np.float32)/32767*PSCALE;g=np.frombuffer(raw[RAD*14:],np.uint8).astype(np.float32)/255*mult
 return p,g,unpack_streams(parts[1:4],prefix+'cell',P),unpack_streams(parts[4:7],prefix+'wear',LOW),unpack_streams(parts[7:10],prefix+'micro',MICRO),c,f,rough/255,ao/255

def decode_region(d,box):
 p,g,cell,low,micro,c,f,rough,ao=d;v,r=calc_base(p,g,cell,c,f,box);v+=sample_low(low,box);v+=micro_sample(micro,box,r,c,np.clip(v[:,:,6],0,1));s=v[:,:,3:5];n=np.sqrt(1+np.sum(s*s,axis=-1));return dict(albedo=np.clip(v[:,:,:3],0,1),nx=s[:,:,0]/n,ny=s[:,:,1]/n,rough=np.full(r.shape,rough,np.float32),ao=np.full(r.shape,ao,np.float32),metal=np.clip(v[:,:,5],0,1),aux=np.clip(v[:,:,6],0,1))

def save_views(ref,rec):
 for name,a,b in zip(('ordinary','grazing82'),render_native(ref),render_native(rec)):
  imgs=[]
  for lab,q,m in [('original',a,ref),('reconstruction',b,rec)]:
   q=q.copy();q[m['aux']<.5]=[70,70,70];im=Image.fromarray(q);im.save(R/f'{name}_{lab}_native.png');d=im.resize((1024,1024),Image.Resampling.LANCZOS);d.save(R/f'{name}_{lab}_display.png');imgs.append(d)
  ab=Image.new('RGB',(2048,1024));ab.paste(imgs[0],(0,0));ab.paste(imgs[1],(1024,0));ab.save(R/f'{name}_AB_display.png')
 q=Image.new('L',(2048,1024));q.paste(Image.fromarray(rgb8(ref['aux'])).resize((1024,1024)),(0,0));q.paste(Image.fromarray(rgb8(rec['aux'])).resize((1024,1024)),(1024,0));q.save(R/'alpha_AB_display.png')

def main():
 setup();scene,md,ref=canonical_source(199);pkg,stats=encode(ref);f=W/'mat199_shape_group.oeggrp';f.write_bytes(pkg);stats.update(bytes=len(pkg),bpp=len(pkg)*8/N**2,packet=str(f),packet_sha256=sha(f),target_bytes=LIMIT,source=md)
 write_json(R/'summary.json',stats)
 if len(pkg)>LIMIT:raise RuntimeError(f'Actual package {len(pkg)} exceeds registered budget {LIMIT}; stop mechanism, do not retune')
 t=time.perf_counter();d=parse(f.read_bytes(),'full_');a=time.perf_counter();rec=decode_region(d,(0,0,N,N));b=time.perf_counter();stats['decode']={'cold_parse_s':a-t,'full_decode_s':b-a,'read_bytes':len(pkg),'finite_shared_array_bytes':sum(z.nbytes for z in d if isinstance(z,np.ndarray))};stats['local']=[]
 for box in [(880,880,1168,1168),(1500,880,1788,1168)]:
  t=time.perf_counter();ld=parse(f.read_bytes(),f'local_{box[0]}_');a=time.perf_counter();q=decode_region(ld,box);b=time.perf_counter();x0,y0,x1,y1=box;err={k:float(np.max(abs(ref2-q[k]))) for k,v in rec.items() for ref2 in [v[y0:y1,x0:x1]]};assert max(err.values())==0,err;stats['local'].append(dict(box=box,read_bytes=len(pkg),cold_parse_s=a-t,local_decode_s=b-a,exact_max=err))
 save_views(ref,rec);orig=ref['aux']>=.5;out=rec['aux']>=.5;stats['mask_quality_diagnostic']={'source':int(orig.sum()),'candidate':int(out.sum()),'iou':float((orig&out).sum()/(orig|out).sum()),'area_ratio':float(out.sum()/orig.sum())};stats['visible_stats']={k:{'original_mean':float(v[orig].mean()),'candidate_mean':float(rec[k][out].mean()),'original_sd':float(v[orig].std()),'candidate_sd':float(rec[k][out].std())} for k,v in ref.items()};stats['provenance']={'prereg':PREREG,'prereg_sha256':PSHA,'code_sha256':sha(__file__),'cjxl_sha256':sha(CJ),'djxl_sha256':sha(DJ),'opencv':cv2.__version__,'source_dds':{scene.gltf['images'][i]['uri']:sha(scene.base_dir/scene.gltf['images'][i]['uri']) for i in md['slots'].values()}};stats['images']={p.name:sha(p) for p in R.glob('*.png')};write_json(R/'summary.json',stats);print('done',stats['mask_quality_diagnostic'],stats['local'],flush=True)

if __name__=='__main__':main()
