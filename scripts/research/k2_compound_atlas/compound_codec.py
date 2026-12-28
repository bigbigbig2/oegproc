"""C3: source-specific multi-leaf/bough compounds, actual JPEG XL dictionary, paid source IDs, original IPOL seam.
Source encoder only sees source atlas; decoder gets self-contained 9+alpha material packet. No random leaf placement.
"""
from pathlib import Path
import sys,json,struct,zlib,time,ctypes,math,subprocess,hashlib,itertools,os
import numpy as np,cv2,zstandard as zstd
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'artifacts/tmp_probes/k2_compound_atlas_20261228';R=ROOT/'artifacts/gate_reports/k2_compound_atlas_20261228';W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
sys.path[:0]=[str(ROOT/'scripts/research/k2_coherent_instances'),str(ROOT/'scripts/research/k2_upv')]
from sprite_codec import source,restrict_cpu,sha,write_json,rgb8,render_native,maps_from_u8,N,DENS,PHYS,HEAD as V2_HEAD,REC as V2_REC,K as V2_K
from sprite_structural import stem_component,sample_curve,WIDTH,PATHHEAD
from decode_region_witness import resize_roi
restrict_cpu();cv2.setNumThreads(2);cv2.setRNGSeed(2073)
P=160;S=128;O=32;H=16;G=N//S;MAXDICT=55000;MAGIC=b'BUXCOMP1';HEAD='<8sHHHHHH';PREREG='83b945d';PREREG_SHA='b1d08e3632892359de818db4eee62091f564f4d670a33483e9c289c0b9b09333';DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';CJ=ROOT/'artifacts/tmp_probes/k2_perceptual_20261226/conventional/vendor/libjxl/extracted/x64-windows-static/bin/cjxl.exe';DJ=CJ.with_name('djxl.exe');SEAM=W/'ipol_boundary.dll';Z=zstd.ZstdCompressor(level=9);ZD=zstd.ZstdDecompressor()

def setup():
 b=subprocess.check_output(['git','-c',f'safe.directory={ROOT.as_posix()}','show',f'{PREREG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(b).hexdigest()==PREREG_SHA and (ROOT/DOC).read_bytes().startswith(b)
 assert sha(CJ)=='20b49ec4a017e0ad02f44606aed488dc5f98a996ff3cbbd23ab8032fae748d97' and sha(DJ)=='81795e834bad0c17db5d707fde1f72520834b36788ea46b54269f3469bc85a5c'
 (R/'preregistered_protocol.md').write_bytes(b)

def v2_parts():
 f=ROOT/'artifacts/tmp_probes/k2_coherent_instances_20261228/structural_v2/mat207_structural_v2.oegsprite';b=f.read_bytes();body=b[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',b[-4:])[0];off=struct.calcsize(V2_HEAD)+V2_K*struct.calcsize(V2_REC);out=[]
 for _ in range(5):n=struct.unpack_from('<I',body,off)[0];off+=4;out.append(body[off:off+n]);off+=n
 assert off==len(body);return f,out[:3]

def getpatch(src,leaf_alpha,tx,ty):
 x=tx*S-H;y=ty*S-H;x0=max(0,x);y0=max(0,y);x1=min(N,x+P);y1=min(N,y+P);p=np.zeros((P,P,10),np.uint8);p[:,:,3:5]=128;p[y0-y:y1-y,x0-x:x1-x]=src[y0:y1,x0:x1];p[y0-y:y1-y,x0-x:x1-x,9]=leaf_alpha[y0:y1,x0:x1];return p

def feature(p):
 a=(p[:,:,9]>=128).astype(np.float32);rgb=p[:,:,:3].astype(np.float32)/255;nx=p[:,:,3].astype(np.float32)/127.5-1;ny=p[:,:,4].astype(np.float32)/127.5-1
 ad=cv2.resize(a,(8,8),interpolation=cv2.INTER_AREA);al=cv2.resize(rgb*a[:,:,None],(4,4),interpolation=cv2.INTER_AREA)
 tensor=cv2.resize(np.stack([nx*a,ny*a,(nx*nx+ny*ny)*a],axis=-1),(4,4),interpolation=cv2.INTER_AREA)
 return np.concatenate([2*ad.ravel(),1.5*al.ravel(),.45*tensor.ravel(),np.array([2*a.mean()],np.float32)]).astype(np.float32)

def rotate(p,k):
 q=np.rot90(p,k).copy()
 x=q[:,:,3].copy();y=q[:,:,4].copy()
 if k==1:q[:,:,3]=255-y;q[:,:,4]=x
 elif k==2:q[:,:,3]=255-x;q[:,:,4]=255-y
 elif k==3:q[:,:,3]=y;q[:,:,4]=255-x
 return q

def source_candidates(src,mask):
 leaf_alpha=src[:,:,9].copy();leaf_alpha[mask>0]=0;coords=[];feat=[];dens=[]
 for ty in range(G):
  for tx in range(G):
   p=getpatch(src,leaf_alpha,tx,ty);a=float((p[:,:,9]>=128).mean());coords.append((tx,ty));dens.append(a);feat.append(feature(p))
 f=np.stack(feat);dens=np.array(dens);active=np.flatnonzero(dens>=.015);med=[]
 for label,sel in [('sparse',(dens>=.015)&(dens<.35)),('medium',(dens>=.35)&(dens<.7)),('dense',dens>=.7)]:
  ids=np.flatnonzero(sel);assert len(ids)>=2,(label,len(ids))
  v=f[ids];_,labels,c=cv2.kmeans(v,2,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,80,1e-4),1,cv2.KMEANS_PP_CENTERS);labels=labels[:,0]
  for j in range(2):
   nn=np.flatnonzero(labels==j);k=int(ids[nn[np.argmin(np.sum((v[nn]-c[j])**2,axis=1))]]);tx,ty=coords[k];p=getpatch(src,leaf_alpha,tx,ty);med.append(dict(original=p,source_grid=[tx,ty],source_density=float(dens[k]),density_class=label,cluster_members=len(nn)))
 print('source compound classes',[(x['density_class'],x['source_grid'],x['source_density']) for x in med],flush=True);return f,dens,active,med

def fill_invisible(p):
 # Encoder-only standard OpenCV nearest visible color extension. Preserve actual alpha, no decoder source.
 q=p.copy();m=q[:,:,9]>=128
 if m.all() or not m.any():return q
 _,labels=cv2.distanceTransformWithLabels((~m).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
 # Unique labels on each zero pixel; map label -> source visible sample once.
 lut=np.zeros((int(labels.max())+1,9),np.uint8);lut[labels[m]]=q[m,:9];q[~m,:9]=lut[labels[~m]];return q

def run_jxl(im,prefix,d,modular=False):
 png=W/(prefix+'.png');out=W/(prefix+'.jxl');Image.fromarray(im).save(png)
 args=[str(CJ),str(png),str(out),'-d',str(d),'-e','7','--num_threads=2'];
 if modular:args+=['-m','1']
 ret=subprocess.run(args,cwd=W,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True);return out.read_bytes()

def jxl_decode(data,prefix,mode):
 src=W/(prefix+'.jxl');png=W/(prefix+'.png');src.write_bytes(data);subprocess.run([str(DJ),str(src),str(png),'--num_threads=2'],cwd=W,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
 with Image.open(png) as im:return np.array(im.convert(mode))

def encode_prototype(p,i,res):
 orig=p.copy();p=fill_invisible(p);prefix=f'proto_{res}_{i}'
 if res!=P:p=cv2.resize(p,(res,res),interpolation=cv2.INTER_AREA)
 color=run_jxl(p[:,:,:3],prefix+'_color',1.0);alpha=run_jxl(p[:,:,9],prefix+'_alpha',0.0,True);norm=run_jxl(p[:,:,3:6],prefix+'_nr',1.5,True)
 extra=p[:,:,6:9];const=bool(np.all(extra==extra[0,0]));e=bytes(extra[0,0]) if const else run_jxl(extra,prefix+'_extra',1.5,True)
 packed=struct.pack('<HB4I',res,int(const),len(color),len(alpha),len(norm),len(e))+color+alpha+norm+e
 dec=decode_prototype(packed,f'check_{res}_{i}');assert np.array_equal(dec[:,:,9],p[:,:,9]),'Independent actual alpha must be lossless'
 visible=p[:,:,9]>=128;err=np.abs(dec[:,:,:9].astype(np.int16)-p[:,:,:9].astype(np.int16));stats=dict(source_res=res,encoded_bytes=len(packed),color_B=len(color),alpha_B=len(alpha),normal_rough_B=len(norm),extra_B=len(e),header_B=struct.calcsize('<HB4I'),extra_constant=const,alpha_exact=bool(np.array_equal(dec[:,:,9],p[:,:,9])),visible_channel_MAE=err[visible].mean(axis=0).tolist())
 native=dec if res==P else cv2.resize(dec,(P,P),interpolation=cv2.INTER_LINEAR);return packed,native,stats

def decode_prototype(data,prefix):
 h=struct.calcsize('<HB4I');res,const,*ls=struct.unpack_from('<HB4I',data);assert res in [32,P] and const in [0,1] and sum(ls)+h==len(data);off=h;streams=[]
 for n in ls:streams.append(data[off:off+n]);off+=n
 a=np.empty((res,res,10),np.uint8);a[:,:,:3]=jxl_decode(streams[0],prefix+'_color','RGB');a[:,:,9]=jxl_decode(streams[1],prefix+'_alpha','L');a[:,:,3:6]=jxl_decode(streams[2],prefix+'_nr','RGB');a[:,:,6:9]=np.frombuffer(streams[3],np.uint8) if const else jxl_decode(streams[3],prefix+'_extra','RGB');return a

def select_dictionary(features,density,active,candidates):
 # One fixed combinatorial decision over complete already encoded atoms, not a quality or parameter sweep.
 all_dist=[]
 for a in candidates:
  rr=np.stack([feature(rotate(a['native'],k)) for k in range(4)]);dist=np.sum((features[:,None,:]-rr[None,:,:])**2,axis=2,dtype=np.float64);all_dist.append(dist)
 all_dist=np.stack(all_dist,axis=0);choices=[]
 for count in range(3,len(candidates)+1):
  for subset in itertools.combinations(range(len(candidates)),count):
   n=2+sum(4+len(candidates[i]['blob']) for i in subset)
   if n>MAXDICT or len(set(candidates[i]['density_class'] for i in subset))<3:continue
   val=float(np.min(all_dist[list(subset)][:,active,:],axis=(0,2)).mean());choices.append((val,n,subset))
 if not choices:return None
 val,n,subset=min(choices);stack=all_dist[list(subset)].transpose(1,0,2).reshape(len(features),len(subset)*4);grid=np.zeros(len(features),np.uint8);grid[active]=1+np.argmin(stack[active],axis=1).astype(np.uint8);return subset,grid.reshape(G,G),val,n

def encode(src,stem):
 f,dens,active,med=source_candidates(src,stem);cs=[];high=[]
 for i,x in enumerate(med):
  blob,native,stats=encode_prototype(x['original'],i,P);a={k:v for k,v in x.items() if k!='original'};a.update(blob=blob,native=native,stats=stats);cs.append(a);high.append(a['stats']|{k:a[k] for k in ('source_grid','source_density','density_class','cluster_members')});print('high-native actual JXL prototype',i,stats,flush=True)
 sel=select_dictionary(f,dens,active,cs);fallback=False
 if sel is None:
  fallback=True;cs=[]
  for i,x in enumerate(med):
   blob,native,stats=encode_prototype(x['original'],i,32);a={k:v for k,v in x.items() if k!='original'};a.update(blob=blob,native=native,stats=stats);cs.append(a)
  sel=select_dictionary(f,dens,active,cs)
 if sel is None:raise RuntimeError('No complete 3-category codebook meets fixed dictionary budget, including prereg fallback')
 subset,grid,err,dictcost=sel;dictionary=struct.pack('<H',len(subset))+b''.join(struct.pack('<I',len(cs[i]['blob']))+cs[i]['blob'] for i in subset);assert len(dictionary)==dictcost
 base,parts=v2_parts();pieces=[('density_V2',parts[0]),('physical_V2',parts[1]),('stem_paths_V2',parts[2]),('jxl_compound_dictionary',dictionary),('explicit_source_ids_qrot',Z.compress(grid.tobytes()))];data=struct.pack(HEAD,MAGIC,N,P,S,O,len(subset),G);cost={}
 for k,v in pieces:data+=struct.pack('<I',len(v))+v;cost[k]=len(v)+4
 data+=struct.pack('<I',zlib.crc32(data)&0xffffffff);out=W/'mat207_compound_c3.oegcompound';out.write_bytes(data);assert len(data)<=round(N*N*.05/8),(len(data),'above actual budget')
 stats=dict(packet=str(out),packet_bytes=len(data),bpp=8*len(data)/N**2,sha256=sha(out),sections_B=cost,header_crc_B=len(data)-sum(cost.values()),v2_same_fields_and_stem=True,v2_source_packet_sha256=sha(base),dictionary_actual_B=len(dictionary),dictionary_budget_B=MAXDICT,high_resolution_candidate_fees=high,used_reduced_resolution_fallback=fallback,selected_complete_atom_ids=list(subset),selected_atoms=[cs[i]['stats']|{k:cs[i][k] for k in ('source_grid','source_density','density_class','cluster_members')} for i in subset],actual_ids_count=int((grid>0).sum()),grid_shape=list(grid.shape),grid_symbols={str(k):int(np.sum(grid==k)) for k in np.unique(grid)},source_assignment_error_mean=err,source_match_scope='Actual PBR/coverage low-dimensional patch descriptors, paid 1-byte code per macro core selects exact reconstructed whole compound plus quarter rotation. No random micro-leaf placement.',jxl_sha256=sha(CJ),djxl_sha256=sha(DJ))
 write_json(R/'packet_ledger.json',stats);print('C3 actual packet',len(data),cost,'selected',subset,'fallback',fallback,flush=True);return out,stats

def parse(data,prefix):
 t=time.perf_counter();body=data[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',data[-4:])[0];mg,n,p,s,o,k,g=struct.unpack_from(HEAD,body);assert (mg,n,p,s,o,g)==(MAGIC,N,P,S,O,G) and 3<=k<=6;off=struct.calcsize(HEAD);ls=[]
 for j in range(5):ln=struct.unpack_from('<I',body,off)[0];off+=4;ls.append(body[off:off+ln]);off+=ln
 assert off==len(body);den=np.frombuffer(ZD.decompress(ls[0]),np.uint8).reshape(DENS,DENS);mean=np.frombuffer(ZD.decompress(ls[1]),np.uint8).reshape(PHYS,PHYS,9);praw=ZD.decompress(ls[2]);cnt=struct.unpack_from('<H',praw)[0];off=2;paths=[]
 for _ in range(cnt):num,w,*a=struct.unpack_from(PATHHEAD,praw,off);off+=struct.calcsize(PATHHEAD);sz=(1+3*num)*4;q=np.frombuffer(praw[off:off+sz],dtype='<u2').reshape(-1,2);off+=sz;paths.append((q,w,np.array(a,np.uint8)))
 assert off==len(praw);dic=ls[3];cnt=struct.unpack_from('<H',dic)[0];assert cnt==k;off=2;pro=[]
 for i in range(k):ln=struct.unpack_from('<I',dic,off)[0];off+=4;p=decode_prototype(dic[off:off+ln],f'{prefix}_dict_{i}');off+=ln;pro.append(p if p.shape[0]==P else cv2.resize(p,(P,P),interpolation=cv2.INTER_LINEAR))
 assert off==len(dic);grid=np.frombuffer(ZD.decompress(ls[4]),np.uint8).reshape(G,G);assert int(grid.max())<=4*k
 return den,mean,paths,pro,grid,time.perf_counter()-t

class Renderer:
 def __init__(self,data,prefix):
  self.den,self.mean,self.paths,self.pro,self.grid,self.cold_jxl=parse(data,prefix);self.charge=len(data);self.rot=[np.zeros((P,P,10),np.uint8)];self.rot[0][:,:,3:5]=128
  for p in self.pro:self.rot.extend(rotate(p,k) for k in range(4))
  self.cost=[]
  for p in self.rot:
   a=(p[:,:,9]>=128).astype(np.float32);l=cv2.cvtColor(p[:,:,:3],cv2.COLOR_RGB2GRAY).astype(np.float32);nx=p[:,:,3].astype(np.float32)/127.5-1;ny=p[:,:,4].astype(np.float32)/127.5-1
   self.cost.append(np.stack([255*a,l*a,127.5*(1+(nx+ny)*.5)*a],axis=0).astype(np.float32).copy())
  self.seams={};dll=ctypes.CDLL(str(SEAM));self.seam_fn=dll.overlap_seam;self.seam_fn.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_ubyte),ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long];self.seam_fn.restype=ctypes.c_int;self._dll=dll
  counts=np.bincount(self.grid.ravel(),minlength=len(self.rot));norm=[];weights=[]
  for i,p in enumerate(self.rot):m=p[:,:,9]>=128
  # Coarse color correction, same source-field concept as v2, learn no source-dependent hidden state; weights come from paid placement map.
  for i,p in enumerate(self.rot):
   m=p[:,:,9]>=128
   if counts[i] and m.any():norm.append(p[m,:3].mean(axis=0));weights.append(counts[i])
  self.glob=np.average(norm,axis=0,weights=weights)
 def seam(self,old,new,axis):
  key=(old,new,axis)
  if key not in self.seams:
   a=np.zeros((3,P,P),np.float32);b=self.cost[new]
   if axis==0:a[:,:,:O]=self.cost[old][:,:,-O:]
   else:a[:,:O,:]=self.cost[old][:,-O:,:]
   out=np.zeros((P,P),np.uint8);seed=2073+old*1009+new*17+axis
   ret=self.seam_fn(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),P,O,axis,seed);assert ret==0;self.seams[key]=out
  return self.seams[key]
 def tile(self,tx,ty):
  Y,X=np.indices((S,S));ry=np.full((S,S),ty,np.int16)
  def code(x,y):return int(self.grid[y,x])
  cur=code(tx,ty)
  if ty>0:
   q=self.seam(code(tx,ty-1),cur,1);mask=(Y<H)&(q[Y+H,X+H]>0);ry[mask]=ty-1
  if ty<G-1:
   q=self.seam(cur,code(tx,ty+1),1);mask=(Y>=S-H);yy=Y[mask]+H-S;xx=X[mask]+H;choose=np.zeros(mask.shape,bool);choose[mask]=q[yy,xx]==0;ry[choose]=ty+1
  rx=np.full((S,S),tx,np.int16)
  for row in np.unique(ry):
   sel=ry==row;py=Y+(ty-row)*S+H
   if tx>0:
    q=self.seam(code(tx-1,int(row)),code(tx,int(row)),0);m=sel&(X<H);choose=np.zeros(m.shape,bool);choose[m]=q[py[m],X[m]+H]>0;rx[choose]=tx-1
   if tx<G-1:
    q=self.seam(code(tx,int(row)),code(tx+1,int(row)),0);m=sel&(X>=S-H);choose=np.zeros(m.shape,bool);choose[m]=q[py[m],X[m]+H-S]==0;rx[choose]=tx+1
  out=np.empty((S,S,10),np.uint8)
  for row in np.unique(ry):
   for col in np.unique(rx[ry==row]):
    m=(ry==row)&(rx==col);px=X[m]+(tx-col)*S+H;py=Y[m]+(ty-row)*S+H;out[m]=self.rot[code(int(col),int(row))][py,px]
  return out
 def region(self,rect):
  t=time.perf_counter();x0,y0,x1,y1=rect;sx=x1-x0;sy=y1-y0;out=np.empty((sy,sx,10),np.uint8);tiles=0
  for ty in range(y0//S,(y1+S-1)//S):
   for tx in range(x0//S,(x1+S-1)//S):
    tile=self.tile(tx,ty);xx=tx*S;yy=ty*S;a,b,c,d=max(x0,xx),max(y0,yy),min(x1,xx+S),min(y1,yy+S);out[b-y0:d-y0,a-x0:c-x0]=tile[b-yy:d-yy,a-xx:c-xx];tiles+=1
   if (sy==N) and ty%8==7:print('compound decoded rows',ty+1,'actual author seams',len(self.seams),flush=True)
  den=resize_roi(self.den,x0,y0,x1,y1);mu=resize_roi(self.mean,x0,y0,x1,y1);out[:,:,9]=np.where(den>=7,out[:,:,9],0);out[:,:,:3]=np.rint(np.clip(out[:,:,:3].astype(np.float32)+.75*(mu[:,:,:3].astype(np.float32)-self.glob),0,255)).astype(np.uint8)
  strokes=0;peak=0
  for q,wq,attr in self.paths:
   points=sample_curve(q);width=wq/WIDTH;pad=max(3,int(math.ceil(width*.5))+2);lo=np.maximum(np.floor(points.min(axis=0)-pad).astype(int),0);hi=np.minimum(np.ceil(points.max(axis=0)+pad+1).astype(int),N);bx,by=lo;ex,ey=hi;a,b,c,d=max(bx,x0),max(by,y0),min(ex,x1),min(ey,y1)
   if a>=c or b>=d:continue
   m=np.zeros((ey-by,ex-bx),np.uint8);p=np.rint((points-np.array([bx,by]))*8).astype(np.int32);cv2.polylines(m,[p],False,255,thickness=max(1,int(round(width))),lineType=cv2.LINE_AA,shift=3);sel=m[b-by:d-by,a-bx:c-bx]>=128;target=out[b-y0:d-y0,a-x0:c-x0];target[sel,:9]=attr;target[sel,9]=255;strokes+=1;peak=max(peak,m.nbytes)
  return out,dict(core_tiles=tiles,author_seam_calls=len(self.seams),seam_cache_B=sum(x.nbytes for x in self.seams.values()),paid_read_B=self.charge,decoded_rotated_prototypes_B=sum(x.nbytes for x in self.rot),seam_features_B=sum(x.nbytes for x in self.cost),actual_cold_jxl_s=self.cold_jxl,detail_region_CPU_s=time.perf_counter()-t,stem_paths=strokes,max_stem_raster_B=peak,output_B=out.nbytes,local_coarse_density_B=den.nbytes,local_physical_B=mu.nbytes,scope='Whole actual packet cold read, all finite codebook atoms decoded and four-way rotations; local 128 stride neighbors only. Source-independent, no full native field or source read. CPU proof not production runtime/Mip/BC certificate.')

def pair(ref,rec,a,b,name):
 for key,x,m in [('original',ref,a),('reconstruction',rec,b)]:
  im=Image.fromarray(np.where(m[:,:,None],x,44).astype(np.uint8));im.save(R/f'{name}_{key}_native.png',compress_level=1);im.resize((1024,1024),Image.Resampling.LANCZOS).save(R/f'{name}_{key}_display.png')
 sheet=Image.new('RGB',(2048,1024));sheet.paste(Image.open(R/f'{name}_original_display.png'),(0,0));sheet.paste(Image.open(R/f'{name}_reconstruction_display.png'),(1024,0));sheet.save(R/f'{name}_AB_display.png');return str(R/f'{name}_AB_display.png')

def coverage(a,b):return dict(source=int(a.sum()),reconstructed=int(b.sum()),relative=float(b.sum()/a.sum()),iou_diagnostic=float((a&b).sum()/(a|b).sum()))

def main():
 setup();src,m,description=source();_,stem,box,_=stem_component(src);f,ledger=encode(src,stem);data=f.read_bytes();ren=Renderer(data,'full');rec,dec=ren.region((0,0,N,N));np.save(W/'c3_full_decoded.npy',rec);del ren
 local=[]
 for name,rect in [('foliage',(2544,1264,2832,1552)),('stem',(1744,960,2032,1248))]:
  # independent renderer object actually reparses compressed packet and independently runs source-free JXL decoders.
  rr=Renderer(f.read_bytes(),'local_'+name);p,info=rr.region(rect);x,y,X,Y=rect;ref=rec[y:Y,x:X];diff=np.abs(p.astype(np.int16)-ref.astype(np.int16));info.update(name=name,rect=rect,exact=bool((diff==0).all()),max_code_delta=int(diff.max()),alpha_mismatch_pixels=int((diff[:,:,9]>0).sum()),local_SHA256=hashlib.sha256(p.tobytes()).hexdigest(),full_crop_SHA256=hashlib.sha256(ref.tobytes()).hexdigest());local.append(info);print('C3 local',info,flush=True)
 a=src[:,:,9]>=128;b=rec[:,:,9]>=128;v2=np.load(ROOT/'artifacts/tmp_probes/k2_coherent_instances_20261228/structural_v2/decoded.npy',mmap_mode='r')[:,:,9]>=128;cov=dict(c3=coverage(a,b),v2=coverage(a,v2),per_quadrant_c3=[coverage(a[y:y+2048,x:x+2048],b[y:y+2048,x:x+2048]) for y in (0,2048) for x in (0,2048)],visible_normal_source_std=[float(m[k][a].std()) for k in ('nx','ny')],visible_normal_reconstruction_std=[float((rec[:,:,k][b].astype(np.float32)/127.5-1).std()) for k in (3,4)])
 for name,z in [('original',a),('reconstruction',b)]:im=Image.fromarray(z.astype(np.uint8)*255);im.save(R/f'alpha_{name}_native.png',compress_level=1);im.resize((1024,1024),Image.Resampling.LANCZOS).save(R/f'alpha_{name}_display.png')
 sheet=Image.new('L',(2048,1024));sheet.paste(Image.open(R/'alpha_original_display.png'),(0,0));sheet.paste(Image.open(R/'alpha_reconstruction_display.png'),(1024,0));sheet.save(R/'alpha_AB_display.png')
 vis={'albedo':pair(src[:,:,:3],rec[:,:,:3],a,b,'albedo')};print('C3 real full native rendering',flush=True);rr=render_native(m);del m;re=render_native(maps_from_u8(rec));vis['ordinary']=pair(rr[0],re[0],a,b,'ordinary');vis['grazing82']=pair(rr[1],re[1],a,b,'grazing82')
 write_json(R/'summary.json',dict(status='ACTUAL_FULL_NINE_PLUS_ALPHA_COMPOUND_RESEARCH_NOT_PRODUCT',packet=ledger,decode=dec,local=local,coverage=cov,visuals=vis,source=description,author_ipol_dll_sha256=sha(SEAM),ipol_port='Original DP and path backtracking called directly. Only fixed VLA bound and both author tie RNG seeds reset, mechanical compile shim; paired vertical then horizontal ownership for local, not full sequential quilting; alpha/all PBR copied together.',product_certified=False));print('C3 actual summary done',cov,flush=True)
if __name__=='__main__':main()