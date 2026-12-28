"""One prospective structural revision: actual VTracer lineart bare stem + compact source orientation field.
V1 original sprite medoids, physical field, PoissonDisk density parameters/seed retained verbatim.
Encoder source-only masks; actual packet contains no native alpha/source image/model state.
"""
from pathlib import Path
import sys,struct,json,math,time,zlib,subprocess,hashlib
import numpy as np,cv2,zstandard as zstd
from scipy.interpolate import BPoly
from scipy.stats import qmc
from PIL import Image
from sprite_codec import ROOT,W,R,N,PAGE,DENS,PHYS,PW,PH,K,SEED,HEAD,REC,Z,ZD,rgb8,sha,write_json,restrict_cpu,source,render_native,maps_from_u8
from decode_region_witness import deserialize,resize_roi
restrict_cpu();cv2.setNumThreads(2)
V2=W/'structural_v2';Q=R/'structural_v2';V2.mkdir(exist_ok=True);Q.mkdir(exist_ok=True)
VT=ROOT/'artifacts/tmp_probes/k2_coherent_20261228/vtracer_target/release/upv_lineart_adapter.exe';MAGIC2=b'BUXS0002';OR=64;PATHHEAD='<HH9B';COORD=8.;WIDTH=16.

def original_sections(blob):
 body=blob[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',blob[-4:])[0];off=struct.calcsize(HEAD)+K*struct.calcsize(REC);sections=[]
 for _ in range(4):ln=struct.unpack_from('<I',body,off)[0];off+=4;sections.append(body[off:off+ln]);off+=ln
 assert off==len(body);return sections

def stem_component(src):
 a=(src[:,:,9]>=128).astype(np.uint8);n,l,stats,_=cv2.connectedComponentsWithStats(a,connectivity=8);ids=[];mask=np.zeros(a.shape,np.uint8)
 for i in range(1,n):
  x,y,w,h,area=map(int,stats[i]);
  if area>=1000 and max(w,h)/max(1,min(w,h))>=3 and area/(w*h)<.23:
   mask[y:y+h,x:x+w]|=(l[y:y+h,x:x+w]==i).astype(np.uint8);ids.append(i)
 assert ids==[4],ids
 x,y,w,h,area=map(int,stats[4]);return a,mask,(x,y,w,h),area

def sample_curve(q):
 f=q.astype(np.float64)/COORD;ps=[]
 for i in range(0,len(f)-1,3):
  c=f[i:i+4];length=float(np.linalg.norm(np.diff(c,axis=0),axis=1).sum());b=BPoly(c[:,None,:],[0.,1.]);ps.append(b(np.linspace(0,1,max(3,min(4097,int(math.ceil(length/.5))+1)))))
 return np.concatenate(ps,axis=0)

def trace_stem(src,mask,box):
 x,y,w,h=box;ink=np.where(mask[y:y+h,x:x+w],0,255).astype(np.uint8);f=V2/'bare_stem_ink.raw';f.write_bytes(ink.tobytes());irp=V2/'bare_stem_author_ir.txt';t=time.perf_counter();subprocess.run([str(VT),str(f),str(w),str(h),str(irp)],check=True,cwd=V2)
 lines=irp.read_text('utf-8').splitlines();head=lines[0].split();assert head[:3]==['VTRACER_LINEART_IR1',str(w),str(h)];out=[];i=1;omitted=[]
 while i<len(lines):
  p,width,count=lines[i].split();assert p=='P';i+=1;width=float(width);count=int(count);cmd=lines[i:i+count];i+=count;prev=start=None;ctrl=[]
  for line in cmd:
   tok=line.split();kind=tok[0];v=np.array(list(map(float,tok[1:])),np.float64).reshape(-1,2)
   if kind=='M':start=prev=v[0];ctrl=[prev]
   elif kind=='C':assert prev is not None;ctrl.extend(v);prev=v[-1]
   elif kind in {'L','Z'}:
    assert prev is not None;end=v[0] if kind=='L' else start
    if np.linalg.norm(end-prev)>1e-8:ctrl.extend([prev+(end-prev)/3,prev+2*(end-prev)/3,end]);prev=end
   else:raise ValueError('Unexpected author path verb')
  if len(ctrl)<4:omitted.append('degenerate');continue
  q=np.rint((np.asarray(ctrl)+np.array([x,y]))*COORD).astype('<u2');wq=max(1,min(65535,int(round(width*WIDTH))));points=sample_curve(q);xx=np.clip(np.rint(points[:,0]).astype(int),0,N-1);yy=np.clip(np.rint(points[:,1]).astype(int),0,N-1);selected=mask[yy,xx]>0
  # Sample actual canonical nine properties along author centerline. If all sampled points miss due to weak-loss fitting, retain closest source points from the local stroke envelope.
  if selected.any():values=src[yy[selected],xx[selected],:9]
  else:
   xx0=max(0,int(np.floor(points[:,0].min()-width)));xx1=min(N,int(np.ceil(points[:,0].max()+width))+1);yy0=max(0,int(np.floor(points[:,1].min()-width)));yy1=min(N,int(np.ceil(points[:,1].max()+width))+1);values=src[yy0:yy1,xx0:xx1,:9][mask[yy0:yy1,xx0:xx1]>0]
  if not len(values):omitted.append('no source support');continue
  attrs=np.rint(np.mean(values,axis=0)).astype(np.uint8);out.append((q,wq,attrs))
 assert out
 raw=struct.pack('<H',len(out))+b''.join(struct.pack(PATHHEAD,(len(q)-1)//3,wq,*map(int,p))+q.tobytes() for q,wq,p in out)
 info=dict(author_revision='959f15608d97d00c088ff2492d50227800f97d12',adapter_sha256=sha(VT),source_mask_encoder_only=str(f),source_mask_sha256=sha(f),actual_ir=str(irp),actual_ir_sha256=sha(irp),author_shapes=int(head[3]),paid_paths=len(out),cubic_segments=sum((len(q)-1)//3 for q,wq,p in out),omitted=omitted,trace_and_fit_s=time.perf_counter()-t,actual_width_range=[min(wq/WIDTH for _,wq,_ in out),max(wq/WIDTH for _,wq,_ in out)],stem_bbox=list(box));return raw,info

def orientation(src,foliage):
 # Mature OpenCV Sobel structure tensor over actual source albedo/alpha, computed at 1024 then integrated 64².
 gray=cv2.cvtColor(src[:,:,:3],cv2.COLOR_RGB2GRAY).astype(np.float32)/255;gray*=foliage
 sm=cv2.resize(gray,(1024,1024),interpolation=cv2.INTER_AREA);gx=cv2.Sobel(sm,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(sm,cv2.CV_32F,0,1,ksize=3)
 xx=cv2.resize(gx*gx,(OR,OR),interpolation=cv2.INTER_AREA);yy=cv2.resize(gy*gy,(OR,OR),interpolation=cv2.INTER_AREA);xy=cv2.resize(gx*gy,(OR,OR),interpolation=cv2.INTER_AREA);xx0=xx-yy;xy0=2*xy;s=xx+yy+1e-6;c=np.clip(xx0/s,-1,1);d=np.clip(xy0/s,-1,1);cos=np.clip(np.rint(c*7),-7,7).astype(np.int8)+7;sin=np.clip(np.rint(d*7),-7,7).astype(np.int8)+7;packed=((cos.astype(np.uint8)<<4)|sin.astype(np.uint8));coh=np.hypot(c,d)
 return packed.tobytes(),dict(orientation_resolution=[OR,OR],quantization='Q4 cos(2θ)*coherence + Q4 sin(2θ)*coherence, two nibbles per cell; θ=dominant gradient/short leaf axis',source_tensor_coherence_quantiles=np.quantile(coh,[0,.25,.5,.75,.95,1]).tolist())

def encode(src):
 basepath=W/'mat207_semantic_sprite_v1.oegsprite';base=basepath.read_bytes();meta,seed,_=deserialize(base);sections=original_sections(base);a,stem,box,mass=stem_component(src);leaf=a-stem
 den=rgb8(cv2.resize(leaf.astype(np.float32),(DENS,DENS),interpolation=cv2.INTER_AREA));oraw,oinfo=orientation(src,leaf);praw,pinfo=trace_stem(src,stem,box)
 parts=[('density_without_stem',Z.compress(den.tobytes())),('physical_retained',sections[1]),('coherent_stem_paths',Z.compress(praw)),('prototype_retained',sections[3]),('orientation',Z.compress(oraw))]
 data=struct.pack(HEAD,MAGIC2,N,PAGE,DENS,PHYS,PW,PH,K,seed)+b''.join(struct.pack(REC,*p) for p in meta);cost={}
 for name,v in parts:data+=struct.pack('<I',len(v))+v;cost[name]=len(v)+4
 data+=struct.pack('<I',zlib.crc32(data)&0xffffffff);f=V2/'mat207_structural_v2.oegsprite';f.write_bytes(data)
 info=dict(packet=str(f),packet_bytes=len(data),sha256=sha(f),bpp=8*len(data)/N**2,paid_sections_B=cost,headers_metadata_crc_B=len(data)-sum(cost.values()),actual_upper_budget=round(N*N*.05/8),v1_actual_sha256=sha(basepath),v1_same_physical_and_prototype_bytes=True,v1_seed=seed,actual_source_stem_foreground=mass,orientation=oinfo,author_stem_trace=pinfo)
 write_json(Q/'packet_ledger.json',info);print('V2 packet',len(data),cost,pinfo,oinfo,flush=True);return f,info

def parse(data):
 body=data[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',data[-4:])[0];mg,n,page,dens,phys,pw,ph,k,seed=struct.unpack_from(HEAD,body);assert (mg,n,page,dens,phys,pw,ph,k)==(MAGIC2,N,PAGE,DENS,PHYS,PW,PH,K);off=struct.calcsize(HEAD);meta=[]
 for _ in range(k):meta.append(struct.unpack_from(REC,body,off));off+=struct.calcsize(REC)
 fields=[]
 for shape in [(DENS,DENS),(PHYS,PHYS,9),None,(K,PH,PW,10),(OR,OR)]:
  ln=struct.unpack_from('<I',body,off)[0];off+=4;raw=ZD.decompress(body[off:off+ln]);off+=ln;fields.append(raw if shape is None else np.frombuffer(raw,np.uint8).reshape(shape))
 assert off==len(body);den,mean,praw,pro,ori=fields;cnt=struct.unpack_from('<H',praw)[0];off=2;paths=[]
 for _ in range(cnt):
  n,w,*a=struct.unpack_from(PATHHEAD,praw,off);off+=struct.calcsize(PATHHEAD);sz=(1+3*n)*4;q=np.frombuffer(praw[off:off+sz],dtype='<u2').reshape(-1,2);off+=sz;paths.append((q,w,np.array(a,np.uint8)))
 assert off==len(praw);return meta,seed,den,mean,paths,pro,ori

def directed_theta(uniform,code):
 # One existing uniform draw; deterministic coherence mixture (axis modulo π) preserves RNG consumption.
 c=((int(code)>>4)-7)/7;d=((int(code)&15)-7)/7;coh=min(1.,math.hypot(c,d));axis=.5*math.atan2(d,c);t=(uniform+math.pi)/(2*math.pi)
 if coh>1e-8 and t<coh:
  u=t/coh;side=int(u*2);local=u*2-side;return axis+side*math.pi+(local-.5)*math.pi/2
 return 2*math.pi*(t-coh)/max(1e-8,1-coh)-math.pi

def composite(data,rect=None):
 t=time.perf_counter();meta,seed,den,mean,paths,pro,ori=parse(data);x0,y0,X,Y=(0,0,N,N) if rect is None else rect;szx=X-x0;szy=Y-y0
 radmax=int(math.ceil(max((w+h)/8*.5*1.22 for w,h,_ in meta)))+2;tx0=max(0,(x0-radmax)//PAGE);ty0=max(0,(y0-radmax)//PAGE);tx1=min(N//PAGE,(X+radmax+PAGE-1)//PAGE);ty1=min(N//PAGE,(Y+radmax+PAGE-1)//PAGE);lx=min(x0,tx0*PAGE);ly=min(y0,ty0*PAGE);rx=max(X,tx1*PAGE);ry=max(Y,ty1*PAGE)
 denf=resize_roi(den,lx,ly,rx,ry);out=np.zeros((szy,szx,10),np.uint8);out[:,:,:9]=resize_roi(mean,x0,y0,X,Y);out[:,:,9]=np.where(denf[y0-ly:Y-ly,x0-lx:X-lx]>=228,255,0).astype(np.uint8)
 probs=np.array([p[2] for p in meta],np.float64);probs/=probs.sum();glob=np.sum(np.array([p[:,:,:3][p[:,:,9]>=128].mean(axis=0) for p in pro])*probs[:,None],axis=0);used=0;considered=0;perpage=[]
 for ty in range(ty0,ty1):
  for tx in range(tx0,tx1):
   pgseed=seed+ty*(N//PAGE)+tx;rng=np.random.default_rng(pgseed);sampler=qmc.PoissonDisk(d=2,radius=15.0/PAGE,rng=np.random.default_rng(pgseed),ncandidates=20);pts=sampler.random(200)*PAGE+np.array([tx*PAGE,ty*PAGE]);considered+=len(pts);count=0
   for x,y in pts:
    ix,iy=min(N-1,int(x)),min(N-1,int(y));density=float(denf[iy-ly,ix-lx])/255
    if density<.035 or rng.random()>min(1.,-math.log(max(.01,1-density))/2.3):continue
    idx=int(rng.choice(K,p=probs));w,h,_=meta[idx];size=float(rng.uniform(.78,1.22));w=w/8*size;h=h/8*size;theta=directed_theta(float(rng.uniform(-math.pi,math.pi)),ori[min(OR-1,int(y*OR/N)),min(OR-1,int(x*OR/N))]);u=np.array([math.cos(theta),math.sin(theta)]);v=np.array([-u[1],u[0]])
    rad=int(math.ceil((w+h)*.5))+2;bx=max(0,int(x)-rad);ex=min(N,int(x)+rad+1);by=max(0,int(y)-rad);ey=min(N,int(y)+rad+1);a,bx1,c,dy1=max(x0,bx),min(X,ex),max(y0,by),min(Y,ey)
    if a>=bx1 or c>=dy1:continue
    A=np.column_stack([u*w/(PW-1),v*h/(PH-1),np.array([x-bx,y-by])-u*w*.5-v*h*.5]);p=cv2.warpAffine(pro[idx],A,(ex-bx,ey-by),flags=cv2.INTER_LINEAR)[c-by:dy1-by,a-bx:bx1-bx].copy();sel=(p[:,:,9]>=128)&(denf[c-ly:dy1-ly,a-lx:bx1-lx]>=7)
    if not sel.any():continue
    nx=p[:,:,3].astype(np.float32)/127.5-1;iyv=-(p[:,:,4].astype(np.float32)/127.5-1);p[:,:,3]=rgb8(.5+.5*(u[0]*nx+v[0]*iyv));p[:,:,4]=rgb8(.5-.5*(u[1]*nx+v[1]*iyv));local=mean[min(PHYS-1,int(y*PHYS/N)),min(PHYS-1,int(x*PHYS/N)),:3].astype(np.float32);p[:,:,:3]=np.rint(np.clip(p[:,:,:3].astype(np.float32)+.75*(local-glob),0,255)).astype(np.uint8);p[:,:,9]=255;out[c-y0:dy1-y0,a-x0:bx1-x0][sel]=p[sel];used+=1;count+=1
   perpage.append(count)
  if rect is None:print('V2 decoded row',ty+1,'placements',used,flush=True)
 # Genuine transmitted author cubic paths; draw original complete stroke bounding rect first so local crops use identical AA rasterization.
 strokes=0;stroke_pixels=0;max_raster=0
 for q,wq,attr in paths:
  points=sample_curve(q);width=wq/WIDTH;pad=max(3,int(math.ceil(width*.5))+2);lo=np.maximum(np.floor(points.min(axis=0)-pad).astype(int),0);hi=np.minimum(np.ceil(points.max(axis=0)+pad+1).astype(int),N);bx,by=lo;ex,ey=hi;a,b,c,d=max(bx,x0),max(by,y0),min(ex,X),min(ey,Y)
  if a>=c or b>=d:continue
  m=np.zeros((ey-by,ex-bx),np.uint8);p=np.rint((points-np.array([bx,by]))*8).astype(np.int32);cv2.polylines(m,[p],False,255,thickness=max(1,int(round(width))),lineType=cv2.LINE_AA,shift=3);sel=m[b-by:d-by,a-bx:c-bx]>=128;target=out[b-y0:d-y0,a-x0:c-x0];target[sel,:9]=attr;target[sel,9]=255;strokes+=1;stroke_pixels+=int(sel.sum());max_raster=max(max_raster,m.nbytes)
 return out,dict(placements=used,placements_per_page_max=max(perpage),candidate_count=considered,neighbor_pages=(tx1-tx0)*(ty1-ty0),reach_native_px=radmax,source_free_strokes_considered=strokes,stroke_alpha_write_pixels=stroke_pixels,max_stroke_raster_B=max_raster,paid_read_B=len(data),density_window_B=denf.nbytes,elapsed_s=time.perf_counter()-t)

def pair(rr,rec,a,b,name):
 xx=np.where(a[:,:,None],rr,44).astype(np.uint8);yy=np.where(b[:,:,None],rec,44).astype(np.uint8);im1=Image.fromarray(xx);im2=Image.fromarray(yy)
 for key,im in [('original',im1),('reconstruction',im2)]:im.save(Q/f'{name}_{key}_native.png',compress_level=1);im.resize((1024,1024),Image.Resampling.LANCZOS).save(Q/f'{name}_{key}_display.png')
 sheet=Image.new('RGB',(2048,1024));sheet.paste(im1.resize((1024,1024),Image.Resampling.LANCZOS),(0,0));sheet.paste(im2.resize((1024,1024),Image.Resampling.LANCZOS),(1024,0));sheet.save(Q/f'{name}_AB_display.png');return str(Q/f'{name}_AB_display.png')

def stats(a,b):
 return dict(source_foreground=int(a.sum()),reconstructed_foreground=int(b.sum()),relative_coverage=float(b.sum()/a.sum()),iou_diagnostic=float((a&b).sum()/(a|b).sum()))

def main():
 src,m,description=source();f,ledger=encode(src);data=f.read_bytes();rec,dec=composite(data);np.save(V2/'decoded.npy',rec);local,localinfo=composite(data,(2544,1264,2832,1552));d=np.abs(local.astype(np.int16)-rec[1264:1552,2544:2832].astype(np.int16));localinfo.update(exact=bool((d==0).all()),max_code_delta=int(d.max()),alpha_mismatch_pixels=int((d[:,:,9]>0).sum()),local_SHA256=hashlib.sha256(local.tobytes()).hexdigest(),full_crop_SHA256=hashlib.sha256(rec[1264:1552,2544:2832].tobytes()).hexdigest());a=src[:,:,9]>=128;b=rec[:,:,9]>=128;v1=np.load(W/'mat207_decoded_9plus_alpha.npy',mmap_mode='r');old=v1[:,:,9]>=128;_,stem,box,_=stem_component(src);x,y,w,h=box;stembox=(slice(y,y+h),slice(x,x+w));actual_stem=stem[stembox]>0
 coverage=stats(a,b);coverage['stem_region_v1']=stats(actual_stem,old[stembox]);coverage['stem_region_v2']=stats(actual_stem,b[stembox]);coverage['v1_all']=stats(a,old);coverage['normal_source_visible_std']=[float(m[k][a].std()) for k in ('nx','ny')];coverage['normal_reconstructed_visible_std']=[float((rec[:,:,k][b].astype(np.float32)/127.5-1).std()) for k in (3,4)]
 for name,z in [('original',a),('reconstruction',b)]:im=Image.fromarray(z.astype(np.uint8)*255);im.save(Q/f'alpha_{name}_native.png',compress_level=1);im.resize((1024,1024),Image.Resampling.LANCZOS).save(Q/f'alpha_{name}_display.png')
 sheet=Image.new('L',(2048,1024));sheet.paste(Image.open(Q/'alpha_original_display.png'),(0,0));sheet.paste(Image.open(Q/'alpha_reconstruction_display.png'),(1024,0));sheet.save(Q/'alpha_AB_display.png')
 vis={'albedo':pair(src[:,:,:3],rec[:,:,:3],a,b,'albedo')};rr=render_native(m);del m;re=render_native(maps_from_u8(rec));vis['ordinary']=pair(rr[0],re[0],a,b,'ordinary');vis['grazing82']=pair(rr[1],re[1],a,b,'grazing82');write_json(Q/'summary.json',dict(status='ACTUAL_V2_FULL_NATIVE_SOURCE_FREE_9_CHANNEL_PLUS_ALPHA_RESEARCH_ONLY',ledger=ledger,decode=dec,local_self_consistency=localinfo,coverage=coverage,visual_paths=vis,actual_source=description,original_v1_immutable=True,product_certified=False));print('V2 done',coverage,localinfo,flush=True)
if __name__=='__main__':main()