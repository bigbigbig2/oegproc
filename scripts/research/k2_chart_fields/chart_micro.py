"""One budgeted lawful chart-local micro supplement, preserve original actual C6 bytes. Existing original-inspired Hex-Tiling is invoked unchanged."""
import ast,struct,zlib,math,hashlib,sys,json,time,subprocess
from pathlib import Path
import numpy as np,cv2,zstandard as zstd
from PIL import Image
from chart_codec import ROOT,W,R,AUD,HEAD,RECT,PAGE,KERNEL,ZD,canonical_source,geometry_mask,to_maps,save_ab,decode_region,write_json,sha,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
REG='59e0cf7';LOCK='f53de33de08345dd4a553b2a4c52d208f93b7ff8e2ab846e7896b931577acb46';DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';BASE=W/'mat8/actual.oegchart';CASE=W/'mat8_micro';REP=R/'mat8_micro';Z=zstd.ZstdCompressor(level=12); MAGIC=b'OEGCHMIC';OUT=struct.Struct('<8sIBHIB2I');SEED=20261228;LIMIT=104857
OLD=ROOT/'artifacts/tmp_probes/step1_purified_bistro_20261227/codec_k2b3.py'
# Execute exact archived function AST bodies; no custom hash, noise or Hex-Tiling algorithm.
s=OLD.read_text('utf-8');nodes=[n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name in ('splitmix32_pair','eval_hextile_global_coords')];ns={'np':np,'math':math};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(OLD),'exec'),ns);hex_eval=ns['eval_hextile_global_coords']

def source_protocol():
 b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(b).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(b);CASE.mkdir(exist_ok=True);REP.mkdir(exist_ok=True);(REP/'preregistered_protocol.md').write_bytes(b)
 assert sha(BASE)=='3894421519662e2ae08bab885f3a5342f7c698a2f189fb2afbc6b0c968322ac4'

def srgb_to_linear(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4).astype(np.float32)
def linear_to_srgb(a):
 a=np.clip(a,0,1);return np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055).astype(np.float32)

def source_residual(m,active):
 nx,ny=m['nx'],m['ny'];nz=np.sqrt(np.maximum(.04,1-nx*nx-ny*ny));lum=np.einsum('ijk,k->ij',srgb_to_linear(m['albedo']),np.array([.2126,.7152,.0722],np.float32));v=np.stack([np.clip(nx/nz,-4,4),np.clip(ny/nz,-4,4),lum],axis=2).astype(np.float32);low=cv2.GaussianBlur(v,(0,0),2.0);hp=v-low
 _,labels,stats,_=cv2.connectedComponentsWithStats(active.astype(np.uint8),connectivity=8);inter=cv2.erode(active.astype(np.uint8),KERNEL,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool);n=len(stats)-1;good=[[] for _ in range(n)];tested=np.zeros(n,np.int32);candidates=[]
 h,w=active.shape
 for y in range(0,h-63,64):
  for x in range(0,w-63,64):
   mask=inter[y:y+64,x:x+64];lab=labels[y:y+64,x:x+64];cid=int(lab[0,0]);
   if not cid or not mask.all() or not np.all(lab==cid):continue
   tested[cid-1]+=1;raw=hp[y:y+64,x:x+64];sd=raw.std(axis=(0,1),dtype=np.float64);lowstd=low[y:y+64,x:x+64].std(axis=(0,1),dtype=np.float64)
   # Source-only stationarity: low-frequency physical slope variation no larger than its own high-frequency variation. Avoid folds/edges.
   if float(np.linalg.norm(lowstd[:2]))>float(np.linalg.norm(sd[:2])) or float(np.linalg.norm(sd[:2]))<1e-5:continue
   q=(raw-raw.mean(axis=(0,1)))/np.maximum(sd,1e-6);v2=q.reshape(-1,3);cross=np.corrcoef(v2,rowvar=False);cross=np.nan_to_num(cross);acf=np.concatenate([(q[:,1:]*q[:,:-1]).mean((0,1)),(q[1:]*q[:-1]).mean((0,1))]);feat=np.concatenate((cross[[0,0,1],[1,2,2]],acf));candidates.append((cid-1,x,y,feat,sd,q.astype(np.float32)));good[cid-1].append(sd)
 eligible=[i for i,gg in enumerate(good) if len(gg)>=1 and len(gg)*2>=max(1,tested[i])];pool=[c for c in candidates if c[0] in eligible]
 if not pool:raise RuntimeError('No real stationary chart micro prototype at fixed source criterion')
 f=np.array([c[3] for c in pool]);mid=np.median(f,axis=0);index=int(np.argmin(((f-mid)**2).sum(1)));cid,x,y,feat,pstd,pattern=pool[index]
 gains=np.zeros((n,3),np.float32)
 for i in eligible:gains[i]=np.median(np.array(good[i]),axis=0)
 return pattern,gains,dict(source_windows_tested=int(tested.sum()),actual_eligible_source_windows=len(pool),eligible_chart_count=len(eligible),affected_chart_source_texels=int(stats[1:][eligible,4].sum()),source_chart_texels=int(active.sum()),prototype_chart_id=cid+1,prototype_xy=[x,y],prototype_source_std=pstd.tolist(),prototype_feature=feat.tolist(),actual_selected_by='Median source standardized cross-channel and directional one-step correlations among source-stationary geometry-interior patches (no DISTS or evaluator)',source_scales='Slope nx/nz and ny/nz with nz≥.2, source Gaussian sigma2 residual; optional actual linear luminance residual')

def pack(base,pattern,gains,c):
 q=np.clip(np.rint(pattern[:,:,:c]*7/2.5+7),0,14).astype(np.uint8).reshape(-1);nibbles=(q[::2]|(q[1::2]<<4)).tobytes();proto=Z.compress(nibbles);g=gains[:,:c];scale=np.maximum(g.max(axis=0),1e-8).astype('<f4');gq=np.rint(np.clip(g/scale,0,1)*255).astype(np.uint8);gs=Z.compress(gq.tobytes());hdr=OUT.pack(MAGIC,len(base),c,len(gains),SEED,4,len(proto),len(gs))+scale.tobytes();body=hdr+base+proto+gs;data=body+struct.pack('<I',zlib.crc32(body)&0xffffffff);return data,dict(actual_bytes=len(data),unchanged_C6_B=len(base),prototype_B=len(proto),per_chart_gain_B=len(gs),header_crc_B=len(data)-len(base)-len(proto)-len(gs),prototype_channels=c,quantization='4bit joint signed, ±2.5 standardized units',gain_scale=scale.tolist(),budget=LIMIT,active_charts_quantized=int((gq.max(axis=1)>0).sum()),bpp=8*len(data)/(4096**2))

def unpack(blob):
 b=blob[:-4];assert zlib.crc32(b)&0xffffffff==struct.unpack('<I',blob[-4:])[0];magic,nb,c,n,seed,bits,npr,ng=OUT.unpack_from(b);assert magic==MAGIC and c in (2,3) and bits==4;pos=OUT.size;scale=np.frombuffer(b[pos:pos+4*c],'<f4');pos+=4*c;base=b[pos:pos+nb];pos+=nb;pr=ZD.decompress(b[pos:pos+npr]);pos+=npr;gg=ZD.decompress(b[pos:pos+ng]);pos+=ng;assert pos==len(b)
 q=np.frombuffer(pr,np.uint8);vals=np.empty(q.size*2,np.uint8);vals[::2]=q&15;vals[1::2]=q>>4;proto=(vals.reshape(64,64,c).astype(np.float32)-7)*(2.5/7);proto-=proto.mean(axis=(0,1));proto/=np.maximum(proto.std(axis=(0,1)),1e-6);g=np.frombuffer(gg,np.uint8).reshape(n,c).astype(np.float32)*scale/255;return base,proto,g,seed

def region_metadata(base):
 b=base[:-4];magic,w,h,page,aw,ah,n,*default=HEAD.unpack_from(b);off=HEAD.size;chunks=[]
 for i in range(2):ln=struct.unpack_from('<I',b,off)[0];off+=4;chunks.append(ZD.decompress(b[off:off+ln]));off+=ln
 p,q=chunks;off=0;regions=[]
 for _ in range(n):
  x,y,bw,bh,gx,gy,gw,gh,c=RECT.unpack_from(p,off);off+=RECT.size;polys=[]
  for j in range(c):cnt=struct.unpack_from('<H',p,off)[0];off+=2;xy=np.cumsum(np.frombuffer(p[off:off+cnt*4],'<i2').reshape(-1,2).astype(np.int32),axis=0,dtype=np.int32);off+=cnt*4;polys.append(xy)
  regions.append((x,y,bw,bh,polys))
 assert off==len(p);off=0;pv=[]
 for _ in range(((w+PAGE-1)//PAGE)*((h+PAGE-1)//PAGE)):
  cnt=struct.unpack_from('<H',q,off)[0];off+=2;pv.append(np.cumsum(np.frombuffer(q[off:off+cnt*2],'<u2').astype(np.int32)));off+=cnt*2
 assert off==len(q);return w,h,regions,pv

def support(base,rect):
 w,h,regions,pv=region_metadata(base);x0,y0,X,Y=rect;pw=(w+PAGE-1)//PAGE;ids=np.unique(np.concatenate([pv[yy*pw+xx] for yy in range(y0//PAGE,(Y-1)//PAGE+1) for xx in range(x0//PAGE,(X-1)//PAGE+1)]));shape=(Y-y0,X-x0);owner=np.zeros(shape,np.uint8);label=np.full(shape,-1,np.int16);support=np.zeros(shape,bool)
 for i in ids:
  x,y,bw,bh,polys=regions[i];l=max(x,x0);r=min(x+bw,X);u=max(y,y0);d=min(y+bh,Y)
  if l>=r or u>=d:continue
  mask=np.zeros((bh,bw),np.uint8);cv2.fillPoly(mask,polys,1);guard=cv2.dilate(mask,KERNEL);erode=cv2.erode(mask,KERNEL,borderType=cv2.BORDER_CONSTANT,borderValue=0);roi=(slice(u-y,d-y),slice(l-x,r-x));dst=(slice(u-y0,d-y0),slice(l-x0,r-x0));level=mask[roi]+guard[roi];take=level>owner[dst];owner[dst][take]=level[take];label[dst][take]=i;support[dst][take]=erode[roi][take]>0
 return label,support

def decode(blob,rect,work):
 base,proto,g,seed=unpack(blob);out,owner,st=decode_region(base,rect,work);t=time.perf_counter();labels,sup=support(base,rect);sup&=labels>=0;sup&=g[np.maximum(labels,0)].max(axis=2)>0;count=int(sup.sum());x0,y0,X,Y=rect;max_tmp=0
 for y in range(0,Y-y0,64):
  y1=min(Y-y0,y+64);s=sup[y:y1]
  if not np.any(s):continue
  ix=np.flatnonzero(s.any(axis=0));l=int(ix[0]);r=int(ix[-1])+1;s=s[:,l:r];field=hex_eval(proto,seed,np.arange(x0+l,x0+r,dtype=np.int32),np.arange(y0+y,y0+y1,dtype=np.int32));gain=g[np.maximum(labels[y:y1,l:r],0)];res=field[s]*gain[s];dst=out[y:y1,l:r];a=dst[s].astype(np.float32)/255;nx=a[:,3]*2-1;ny=a[:,4]*2-1;nz=np.sqrt(np.maximum(.04,1-nx*nx-ny*ny));p=nx/nz+res[:,0];q=ny/nz+res[:,1];inv=1/np.sqrt(1+p*p+q*q);a[:,3]=.5+.5*p*inv;a[:,4]=.5+.5*q*inv
  if proto.shape[2]==3:a[:,:3]=linear_to_srgb(srgb_to_linear(a[:,:3])+res[:,2,None])
  dst[s]=np.rint(np.clip(a,0,1)*255).astype(np.uint8);max_tmp=max(max_tmp,field.nbytes+gain.nbytes+res.nbytes+a.nbytes)
 st.update(actual_total_paid_read_B=len(blob),micro_seconds=time.perf_counter()-t,affected_pixels=count,micro_max_reported_temp_B=max_tmp);return out,st

def main():
 source_protocol();scene,md,src=canonical_source(8);act,geom=geometry_mask(scene,md);proto,g,elig=source_residual(src,act);base=BASE.read_bytes();assert len(base)==100097;blob,row=pack(base,proto,g,3);fees=[row]
 if len(blob)>LIMIT:blob,row=pack(base,proto,g,2);fees.append(row)
 if len(blob)>LIMIT:write_json(REP/'no_budget.json',dict(source=elig,fees=fees));print('No complete candidate within true budget',fees,flush=True);return
 p=CASE/'actual.oegchmic';assert not p.exists();p.write_bytes(blob);row.update(packet=str(p),sha256=sha(p));print('MICRO PACK',row,elig,flush=True);work=CASE/'decode';work.mkdir(exist_ok=True);out,full=decode(p.read_bytes(),(0,0,4096,4096),work);np.save(CASE/'reconstructed_u8.npy',out);loc=[]
 for x,y in [(1911,1927),(899,907),(3660,200)]:
  q,d=decode(p.read_bytes(),(x,y,x+288,y+288),work);delta=np.abs(q.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16));d.update(rect=[x,y,x+288,y+288],max_code_delta=int(delta.max()),same_reconstruction_exact=bool((delta==0).all()));assert d['same_reconstruction_exact'];loc.append(d)
 vis=save_ab(src,to_maps(out),REP)
 for item in vis:
  q=item['view'];images=[]
  for tag in ('original','reconstruction'):
   with Image.open(item[tag]) as im:a=np.array(im);a[~act]=48;img=Image.fromarray(a);native=REP/f'{q}_{tag}_geometry_visible_native.png';img.save(native,compress_level=1);disp=img.resize(tuple(item['display_wh']),Image.Resampling.LANCZOS);dp=REP/f'{q}_{tag}_geometry_visible_display.png';disp.save(dp);item[f'{tag}_geometry_visible_display']=str(dp);item[f'{tag}_geometry_visible_native']=str(native);images.append(disp)
  X,Y=images[0].size;sheet=Image.new('RGB',(2*X,Y));sheet.paste(images[0],(0,0));sheet.paste(images[1],(X,0));sheet.save(REP/f'{q}_geometry_visible_AB.png');item['geometry_visible_AB']=str(REP/f'{q}_geometry_visible_AB.png')
 write_json(REP/'summary.json',dict(status='ACTUAL_C6_SOURCE_MICRO_COMBINATION_NOT_CERTIFIED',base_C6_sha256=sha(BASE),hex_existing_source_SHA256=sha(OLD),hex_function_body_SHA256=[hashlib.sha256(ast.get_source_segment(s,n).encode()).hexdigest() for n in nodes],ledger=row,attempts=fees,source_stationary=elig,full_decode=full,local=loc,geometry=geom,native_ab=vis,scope='Source-conditioned stationary chart interiors only. Actual original C6 packet byte unchanged. Original recorded Hex tiling code. No product/GPU/Mip/BC/Halo/dynamic 3D certification.'));print('MICRO FINISHED',row,full,loc,flush=True)

if __name__=='__main__':main()
