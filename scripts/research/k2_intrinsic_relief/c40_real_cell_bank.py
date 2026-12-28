"""C40 true source-cell representative bank, original mature codecs and physical local sampler."""
from pathlib import Path
import sys,os,math,time,struct,hashlib,zlib,subprocess,gc,json
import numpy as np,cv2,zstandard as zstd
from scipy.cluster.vq import kmeans2
from PIL import features,__version__,Jpeg2KImagePlugin
import PIL
import codec as cc,source_correspondence as corr,chart_data_fix as fix
import openjpeg_observation as oj
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
from source_cell_codec import lin,srgb
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C40_real_cell_bank';R=cc.R/'C40_real_cell_bank'
REG='e8d89de'; MI=122; ROWS,COLS,P,Q=32,9,128,64;STAG=.5;NSTEP=32.; K=4; SEED=122; H=struct.Struct('<8sHHHHHHHfffB');MAGIC=b'OEGCB040';CAP=26214
Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
def coordinates(h,w):
 x,y=np.meshgrid((np.arange(P,dtype=np.float32)+.5)/P,(np.arange(Q,dtype=np.float32)+.5)/Q)
 dist=np.minimum(np.minimum(x,1-x)*w/COLS,np.minimum(y,1-y)*h/ROWS)
 return x,y,dist
def cells(a):
 h,w=a.shape[:2];X,Y,_=coordinates(h,w);out=[]
 for j in range(ROWS):
  for i in range(COLS):
   mx=(((j%2)*STAG+i+X)*(w/COLS)-.5).astype(np.float32);my=((j+Y)*(h/ROWS)-.5).astype(np.float32)
   out.append(cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP))
 return np.asarray(out)
def normal_code(n):
 u=n/np.sqrt(1+np.sum(n*n,axis=-1,keepdims=True));return cc.c.rgb8(u*.5+.5)
def slope_code(a):
 u=a.astype(np.float32)/127.5-1;nz=np.sqrt(np.maximum(0,1-np.sum(u*u,axis=-1,keepdims=True)));return u/np.maximum(.1,nz)
def mirror(a,mode,normal=False):
 q=a[::-1] if mode&2 else a
 q=q[:,::-1] if mode&1 else q
 q=q.copy()
 if normal:
  if mode&1:q[:,:,0]*=-1
  if mode&2:q[:,:,1]*=-1
 return q
def interior_weight(dist): return np.clip((dist-8.)/4.,0,1).astype(np.float32)
def feature(S,L,interior):
 n=np.log1p(np.linalg.norm(S[:,interior],axis=-1))
 col=L[:,interior]
 return np.concatenate([np.quantile(n,[.25,.5,.75,.9,.95,.99],axis=1).T,np.mean(col,axis=1),np.std(col,axis=1)],axis=1)
def coarse(n,c,dist):
 # Fixed 4×4 in-cell energy descriptor, actual scalar physical slope magnitude / local linear color deviation, no evaluator.
 mag=np.log1p(np.linalg.norm(n,axis=-1));cdev=np.linalg.norm(c-np.median(c[dist>=12],axis=0),axis=-1)
 a=[]
 for jy in range(4):
  for ix in range(4):
   sl=np.s_[jy*Q//4:(jy+1)*Q//4,ix*P//4:(ix+1)*P//4]
   m=dist[sl]>=12
   a.extend([float(np.mean(mag[sl][m])) if m.any() else 0.,float(np.mean(cdev[sl][m])) if m.any() else 0.])
 return np.asarray(a,dtype=np.float32)
def physical_base(src,work):
 h,w=src['nx'].shape
 u=[cc.c.rgb8(corr.box(src[k],w//16,h//16)) for k in ('rough','ao','metal','aux')]
 return [('physical1',fix.fixed_group(np.stack(u[:3],axis=2),work/'base_rough_ao_metal',(1,1,2))),('physical2',fix.fixed_scalar(u[3],1,work/'base_aux')[0])]
def pack(parts,h,w,bank):
 b=H.pack(MAGIC,MI,h,w,ROWS,COLS,P,Q,0.,0.,STAG,bank);led={}
 for k,p in parts:b=cc.partpack(b,k,led,p)
 b+=struct.pack('<I',zlib.crc32(b)&0xffffffff)
 return b,dict(actual_B=len(b),section_B=led,header_crc_B=len(b)-sum(led.values()))
def fit(src,work):
 h,w=src['nx'].shape;X,Y,dist=coordinates(h,w);I=dist>=12
 nz=np.sqrt(np.maximum(0,1-src['nx']**2-src['ny']**2));n=np.stack([src['nx']/np.maximum(.1,nz),src['ny']/np.maximum(.1,nz)],-1)
 S=cells(n);del n;L=cells(lin(src['albedo']));N=np.median(S,axis=0).astype(np.float32);C=np.median(L,axis=0).astype(np.float32)
 nd=np.rint(N*NSTEP).astype('<i2');n0=nd.astype(np.float32)/NSTEP
 color=cc.c.rgb8(srgb(C));cp=cc.c.jxl_encode(color,work/'template_color',1.,False);c0=lin(cc.c.jxl_decode(cp,work/'template_color_dec').astype(np.float32)/255)
 pal=np.median(L[:,I]-c0[I],axis=1).astype('<f2')
 base=[('normal_template',Z.compress(nd.tobytes())),('color_template',cp),('template_palette',Z.compress(pal.tobytes()))]+physical_base(src,work)
 p0,l0=pack(base,h,w,0)
 fx=feature(S,L,I);mu=fx.mean(0);sd=np.maximum(fx.std(0),1e-6);fs=(fx-mu)/sd
 cent,labels=kmeans2(fs,K,minit='++',seed=SEED,iter=25)
 assert len(set(labels))==K
 donors=[]
 for i in range(K):
  idx=np.where(labels==i)[0];donors.append(int(idx[np.argmin(np.sum((fs[idx]-cent[i])**2,axis=1))]))
 assert len(set(donors))==K
 D=np.asarray([coarse(S[i],L[i],dist) for i in range(len(S))]);ds=np.maximum(D.std(0),1e-5)
 B=[];F=[];co=[]
 for d in donors:
  for m in range(4):
   sn=mirror(S[d],m,True);cl=mirror(L[d],m)
   B.append((sn,cl));F.append(fs[d]);co.append(coarse(sn,cl,dist))
 F=np.asarray(F);co=np.asarray(co)
 global_diff=np.mean((fs[:,None,:]-F[None,:,:])**2,axis=2)
 local_diff=np.mean(((D[:,None,:]-co[None,:,:])/ds)**2,axis=2)
 ids=np.argmin(global_diff+local_diff,axis=1).astype(np.uint8)
 # True colour codestreams first. Palette offsets fit decoded donors, no scorer.
 donor_color=[];donor_color_decode=[]
 for k,d in enumerate(donors):
  b=cc.c.jxl_encode(cc.c.rgb8(srgb(L[d])),work/f'donor{k}_color',1.,False)
  donor_color.append(b);donor_color_decode.append(lin(cc.c.jxl_decode(b,work/f'donor{k}_color_dec').astype(np.float32)/255))
 pal_bank=np.empty_like(pal)
 for i,j in enumerate(ids):
  d,m=divmod(int(j),4);mc=mirror(donor_color_decode[d],m)
  pal_bank[i]=np.median(L[i,I]-mc[I],axis=0)
 bank_base=[('normal_template',base[0][1]),('color_template',base[1][1]),('cell_palette',Z.compress(pal_bank.tobytes())),*base[3:],
            ('actual_cell_select_mirror',Z.compress(ids.tobytes()))]
 bank_base.extend((f'donor{k}_color',b) for k,b in enumerate(donor_color))
 # Actual byte-only rate. Header and four stream lengths included; pure original numerical MCT0.
 ncode=[normal_code(S[d]) for d in donors]
 pbase,lb=pack(bank_base, h,w,K)
 room=CAP-len(pbase)-4*K
 stat=dict(actual_source_rows_cols=[ROWS,COLS],source_cell_wh=[P,Q],selected_source_cell_ids=donors,cell_population=np.bincount(ids//4,minlength=4).tolist(),
           mirror_population=np.bincount(ids%4,minlength=4).tolist(),original_selected_source_clusters=np.bincount(labels,minlength=K).tolist(),
           donor_normal_mct_zero=True,source_common_slope_retained=float(1-np.sum((S-n0)**2)/np.sum(S*S)),
           source_common_linear_color_retained=float(1-np.sum((L-c0)**2)/np.sum((L-L.mean((0,1,2),keepdims=True))**2)),
           actual_template_only_B=len(p0),actual_bank_no_normal_B=len(pbase),numeric_donor_room=room,source_phase="native even row x0 odd .5, y0; source FFT/source folded slope evidence",
           source_selection="actual 4 medoids from fixed kmeans2 standardized source interior slope quantiles/linear RGB mean & std, actual coarse 4×4 energy+palette roughness descriptor mirror selection. No evaluator, no candidate quality feedback.",
           rate_attempts=[])
 print('C40_SOURCE',stat,flush=True)
 if room<=4*140: return p0,l0,None,None,stat
 ratio=max(1.,sum(a.nbytes for a in ncode)/room)
 best=None
 # deterministic original byte-only fit, no visual evaluation
 for attempt in range(4):
  streams=[oj.encode(a,ratio,False) for a in ncode]
  parts=bank_base+[(f'donor{k}_normal',b) for k,b in enumerate(streams)]
  p1,l1=pack(parts,h,w,K)
  stat['rate_attempts'].append(dict(ratio=ratio,actual_B=len(p1),streams_B=[len(b) for b in streams]))
  print('C40_RATE',ratio,len(p1),flush=True)
  if len(p1)<=CAP:
   if best is None or len(p1)>len(best[0]):best=p1,l1,ratio,streams
   if len(p1)>=.985*CAP:break
  factor=(len(p1)-CAP+room)/room
  if abs(factor-1)<.005:break
  ratio=max(1.,ratio*max(.75,min(1.5,factor*1.006)))
 if best is None:return p0,l0,None,None,stat
 p1,l1,rate,streams=best;stat['chosen_ratio']=rate
 stat['actual_selected_B']=len(p1);stat['actual_bank_ledger']=l1
 stat['donor_numeric_source_code_errors']=[float(np.abs(oj.decode(b,Q,P).astype(np.int16)-a.astype(np.int16)).mean()) for a,b in zip(ncode,streams)]
 return p0,l0,p1,l1,stat
class Decoder:
 def __init__(self,data,work):
  assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
  magic,self.mi,self.h,self.w,rows,cols,p,q,py,px,stag,self.bank=H.unpack_from(data)
  assert (magic,self.mi,rows,cols,p,q,py,px,stag)==(MAGIC,MI,ROWS,COLS,P,Q,0.,0.,STAG) and self.bank in (0,K)
  off=H.size;parts=[];self.sizes=[]
  for i in range(5 if self.bank==0 else 6+2*K):
   ln=struct.unpack_from('<I',data,off)[0];off+=4;assert off+ln<=len(data)-4;parts.append(data[off:off+ln]);off+=ln;self.sizes.append(ln+4)
  assert off==len(data)-4
  self.n=np.frombuffer(ZD.decompress(parts[0]),'<i2').reshape(Q,P,2).astype(np.float32)/NSTEP
  self.c=lin(cc.c.jxl_decode(parts[1],work/'template').astype(np.float32)/255)
  self.pal=np.frombuffer(ZD.decompress(parts[2]),'<f2').reshape(ROWS*COLS,3).astype(np.float32)
  self.ph=np.concatenate([fix.group_decode(parts[3],work/'numeric'),corr.unpack_scalar(parts[4],self.h//16,self.w//16,work/'aux')[:,:,None]],axis=-1)
  if self.bank:
   self.ids=np.frombuffer(ZD.decompress(parts[5]),np.uint8);assert len(self.ids)==ROWS*COLS and self.ids.max()<K*4
   self.donor_color=parts[6:6+K];self.donor_normal=parts[6+K:6+2*K]
  self.work=work;self.actual_B=len(data);self.base_B=H.size+4+sum(self.sizes[:5+(self.bank>0)])
 def coords(self,rect):
  x,y,X,Y=rect
  yy=((np.arange(y,Y,dtype=np.int64)%self.h).astype(np.float64)+.5)*ROWS/self.h
  xx=((np.arange(x,X,dtype=np.int64)%self.w).astype(np.float64)+.5)*COLS/self.w
  j=np.floor(yy).astype(np.int32)%ROWS;fy=yy-np.floor(yy)
  xx=xx[None,:]-STAG*(j[:,None]%2);i=np.floor(xx).astype(np.int32)%COLS;fx=xx-np.floor(xx)
  mx=(fx*P-.5).astype(np.float32);my=np.broadcast_to((fy*Q-.5).astype(np.float32)[:,None],mx.shape).copy()
  ids=j[:,None]*COLS+i
  dist=np.minimum(np.minimum(fx,1-fx)*(self.w/COLS),np.minimum(fy,1-fy)[:,None]*(self.h/ROWS))
  return mx,my,ids,interior_weight(dist)[:,:,None]
 def decode(self,rect=None):
  rect=rect or (0,0,self.w,self.h);x,y,X,Y=rect
  mx,my,cells,weight=self.coords(rect)
  n=cv2.remap(self.n,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  c=cv2.remap(self.c,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  used=set();selected=self.base_B
  if self.bank:
   code=self.ids[cells]
   for d in np.unique(code//4):
    d=int(d);used.add(d);ccol=lin(cc.c.jxl_decode(self.donor_color[d],self.work/f'donor{d}_color').astype(np.float32)/255)
    ns=slope_code(oj.decode(self.donor_normal[d],Q,P))
    selected+=self.sizes[6+d]+self.sizes[6+K+d]
    for m in range(4):
     mask=(code==d*4+m)&(weight[:,:,0]>0)
     if not mask.any():continue
     # Absolute coordinates and actual common edge; exact CV2 local sampling of only selected donor.
     nn=mirror(ns,m,True);ll=mirror(ccol,m)
     fy,fx=np.nonzero(mask)
     # point list in bounded strips because remap OpenCV short dimension limit.
     for first in range(0,len(fy),30000):
      j=fy[first:first+30000];i=fx[first:first+30000]
      tx=mx[j,i,None];ty=my[j,i,None]
      a=cv2.remap(nn,tx,ty,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[:,0,:]
      b=cv2.remap(ll,tx,ty,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[:,0,:]
      t=weight[j,i];n[j,i]=n[j,i]*(1-t)+a*t;c[j,i]=c[j,i]*(1-t)+np.clip(b+self.pal[cells[j,i]],0,1)*t
  else:c=np.clip(c+self.pal[cells]*weight,0,1)
  length=np.sqrt(1+np.sum(n*n,axis=-1));out=np.empty((Y-y,X-x,9),np.uint8)
  out[:,:,:3]=cc.c.rgb8(srgb(c));out[:,:,3:5]=cc.c.rgb8(n/length[:,:,None]*.5+.5);out[:,:,5:]=corr.grid_sample(self.ph,rect,self.w,self.h)
  return out,dict(actual_full_input_B=self.actual_B,logical_selected_B=selected,actual_decoded_donor_ids=sorted(used),actual_material_base_directory_B=self.base_B,actual_native_out_B=out.nbytes,scope='Full Python input loaded; bounded only actually used donor codestreams, template/palette/scalars; no range-IO or GPU product certification.')
def main():
 W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);w=W/f'mat{MI}';r=R/f'mat{MI}';w.mkdir(exist_ok=True);r.mkdir(exist_ok=True)
 old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{cc.audit.DOC}'],cwd=cc.ROOT)
 assert (cc.ROOT/cc.audit.DOC).read_bytes().startswith(old);(R/'preregistered_protocol.md').write_bytes(old)
 assert __version__=='13.0.0' and features.version('jpg_2000')=='2.5.4'
 src_k=Path(PIL.__file__).parent/'_imaging.cp312-win_amd64.pyd';assert sha(src_k)=='7140f56d38dd6cd51512f8122386bcb914c5df2a82eb5f719c973527d9213cee';assert sha(Jpeg2KImagePlugin.__file__)=='2e1f0aab8c845a8110ae0a71fa70ab59bc4dece7fa63bf29765f105a5220091d'
 _,_,src=canonical_source(MI);h,ww=src['nx'].shape;assert (h,ww)==(2048,2048)
 p0,l0,p1,l1,stat=fit(src,w);stat.update(actual_material_cap=CAP,original_openjpeg_binder_sha=sha(src_k),source_prereg_sha=hashlib.sha256(old).hexdigest())
 write_json(r/'actual_source_fit_and_rate.json',stat)
 if p1 is None:
  write_json(r/'decision.json',dict(status='NO_ACTUAL_COMPLETE_BANK_IN_BUDGET',source_fit=stat));return
 for name,b,led in [('template',p0,l0),('bank',p1,l1)]:
  wr=w/name;rr=r/name;wr.mkdir(exist_ok=True);rr.mkdir(exist_ok=True);decdir=wr/'decode';decdir.mkdir(exist_ok=True)
  p=wr/'actual.oegcellbank';assert len(b)<=CAP;p.write_bytes(b);t=time.perf_counter();d=Decoder(p.read_bytes(),decdir);a,full=d.decode();full['seconds']=time.perf_counter()-t
  np.save(wr/'reconstructed_u8.npy',a);loc=[]
  for x,y in ((191,199),(ww//2-137,h//2-121),(-16,-16),(ww-125,h-117)):
   t=time.perf_counter();fresh=Decoder(p.read_bytes(),decdir);q,stats=fresh.decode((x,y,x+288,y+288));ref=a[np.ix_(np.arange(y,y+288)%h,np.arange(x,x+288)%ww)]
   e=np.abs(q.astype(np.int16)-ref.astype(np.int16));stats.update(origin=[x,y],max_code_delta=int(e.max()),different_codes=int(np.count_nonzero(e)),seconds=time.perf_counter()-t);assert not np.any(e),stats;loc.append(stats)
  native=save_ab(src,cc.c.to_maps(a),rr)
  led.update(actual_packet_sha=sha(p),actual_bpp=len(b)*8/(h*ww),actual_material_cap=CAP,actual_packet_path=str(p))
  write_json(rr/'summary.json',dict(status='ACTUAL_COMPLETE_SOURCE_CELL_BANK_NO_CERTIFICATION',ledger=led,full=full,local=loc,native_ab=native))
  print('C40_REAL_COMPLETE',name,len(b),loc,flush=True);del a,d;gc.collect()
if __name__=='__main__': main()
