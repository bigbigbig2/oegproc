from pathlib import Path
import sys,json,time,gc,struct,zlib
import numpy as np,cv2,zstandard as zstd
from PIL import Image,ImageDraw
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_physical_semantic_regions_20261229';R=ROOT/'artifacts/gate_reports/k2_physical_semantic_regions_20261229'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv')]
from common import canonical_source,restrict_cpu,sha,write_json
from oegproc.uv.partition import partition
restrict_cpu();cv2.setNumThreads(2);R.mkdir(exist_ok=True)
CENSUS=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json';LEDGER=json.loads(CENSUS.read_text('utf8'))['materials'];N=2048
def rs(a):return cv2.resize(a,(N,N),interpolation=cv2.INTER_AREA)
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def stats(a,mask):
 x=a[mask];return dict(min=float(x.min()),max=float(x.max()),std=float(x.std()),q=np.quantile(x,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist(),active_u8_levels=int(np.unique(np.rint(np.clip(x,0,1)*255).astype(np.uint8)).size),strict_constant=bool(x.min()==x.max()))
def explain(v,mask,classes):
 x=v[mask].reshape(mask.sum(),-1).astype(np.float64);lab=classes[mask];tot=((x-x.mean(0))**2).sum()
 if tot<1e-12:return None
 within=sum(((x[lab==i]-x[lab==i].mean(0))**2).sum() for i in np.unique(lab) if (lab==i).any())
 return float(1-within/tot)
def vec(mask,path):
 cs,hi=cv2.findContours(mask.astype(np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
 if hi is None:return None
 hi=hi[0];ps=[cv2.approxPolyDP(c,1.,True).reshape(-1,2).astype('<u2') for c in cs]
 raw=b'OEGRGN01'+struct.pack('<HHI',N,N,len(ps))
 for p,h in zip(ps,hi):raw+=struct.pack('<4iI',*map(int,h),len(p))+p.tobytes()
 data=zstd.ZstdCompressor(level=12).compress(raw);data+=struct.pack('<I',zlib.crc32(data)&0xffffffff);path.write_bytes(data)
 # Independent parse actual vector bytes, all nesting retained with OpenCV hierarchy.
 assert struct.unpack('<I',data[-4:])[0]==zlib.crc32(data[:-4])&0xffffffff
 dec=zstd.ZstdDecompressor().decompress(data[:-4]);assert dec[:8]==b'OEGRGN01';w,h,k=struct.unpack_from('<HHI',dec,8);pos=16;cc=[];hh=[]
 for i in range(k):
  *v,n=struct.unpack_from('<4iI',dec,pos);pos+=20;p=np.frombuffer(dec[pos:pos+4*n],'<u2').astype(np.int32).reshape(-1,1,2);pos+=4*n;cc.append(p);hh.append(v)
 assert pos==len(dec);out=np.zeros((h,w),np.uint8);cv2.drawContours(out,cc,-1,1,cv2.FILLED,hierarchy=np.array(hh,np.int32)[None,:,:]);rec=out!=0;inter=float((mask&rec).sum());union=float((mask|rec).sum())
 return dict(actual_B=len(data),sha=sha(path),num_contours=k,vertices=sum(map(len,ps)),full_mask_iou=inter/max(1,union),full_source_area=int(mask.sum()),full_predicted_area=int(rec.sum()))
def run(mi):
 start=time.perf_counter();d=R/f'mat{mi}';d.mkdir(exist_ok=True);sc,md,s=canonical_source(mi);print('LOADED',mi,flush=True);meshinds=[i for i,m in enumerate(sc.gltf['meshes']) if m['primitives'][0].get('material')==mi]
 part=partition(sc,meshinds,(N,N),slot='nm');active=part.islands!=0;h,w=s['nx'].shape;assert (h,w)==(4096,4096)
 v={k:rs(s[k]) for k in ['rough','metal','ao','aux','nx','ny','albedo']};del s;gc.collect()
 mask=active;rgb=lin(v['albedo']);normal=np.stack([v['nx'],v['ny']],-1);energy=np.sqrt(np.sum(normal**2,axis=-1))
 # Low-frequency amplitude source statistics from actual pooled normal field; no synthetic noise.
 mean2=cv2.GaussianBlur(energy**2,(0,0),8);mean=cv2.GaussianBlur(energy,(0,0),8);localstd=np.sqrt(np.maximum(0,mean2-mean**2))
 fields={k:stats(v[k],mask) for k in ['rough','metal','ao','aux']};regions=[]
 for k in ['rough','metal','aux']:
  a=v[k];st=fields[k]
  if st['max']-st['min']<1e-5:continue
  if k=='aux' and md['alpha_mode'] not in ('MASK','BLEND'):continue
  if k in ('aux','metal'):thr=.5;method='literal physical midpoint 0.5 (source3 material mask or metallic phase)'
  else:
   x=np.rint(np.clip(a[mask],0,1)*255).astype(np.uint8);thr,_=cv2.threshold(x.reshape(-1,1),0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU);thr=float(thr/255);method='official OpenCV Otsu source-active scalar values'
  r=a>thr;fg=int((r&mask).sum());tot=int(mask.sum());bg=tot-fg
  if min(fg,bg)<64:
   regions.append(dict(field=k,threshold=thr,method=method,active_foreground=fg,active_background=bg,reason='no substantial two-phase actual occupied support'));continue
  z=vec(r,d/f'{k}_region.oegreg');sep=explain(a,mask,r);pairs={}
  for name,f in [('color_linear',rgb),('normal_XY',normal),('normal_magnitude',energy),('normal_local_std',localstd),('roughness',v['rough']),('metallic',v['metal'])]:
   pairs[name]=explain(f,mask,r)
  # Region boundary cross-field activity: source radius2 local boundary vs interior, no scorer.
  ker=np.ones((5,5),np.uint8);edge=(cv2.dilate(r.astype(np.uint8),ker)!=cv2.erode(r.astype(np.uint8),ker))&mask
  # Gradient magnitudes computed by original OpenCV Src source only.
  def grad(a):
   gx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3);z=np.sqrt(gx*gx+gy*gy)
   return z.mean(-1) if z.ndim==3 else z
  eg={}
  for name,a1 in [('color_linear',rgb),('normal_XY',normal)]:
   g=grad(a1);eg[name]=dict(edge_mean=float(g[edge].mean()) if edge.any() else None,interior_mean=float(g[mask&~edge].mean()) if (mask&~edge).any() else None)
  regions.append(dict(field=k,threshold=thr,method=method,active_foreground=fg,active_background=bg,foreground_active_fraction=fg/tot,scalar_between_class_variance=sep,other_source_between_region_variance=pairs,edge_cross_field_gradient=eg,actual_geometry_vector=z))
  Image.fromarray(np.rint(r*255).astype(np.uint8)).save(d/f'{k}_source_binary.png')
 sheet=Image.new('RGB',(1024,3*536),(25,25,25));dr=ImageDraw.Draw(sheet)
 for i,(name,a) in enumerate([('source color',v['albedo']),('source normal magnitude',energy),('Rough',v['rough']),('Metal',v['metal']),('AO',v['ao']),('Aux',v['aux'])]):
  a=cv2.resize(a,(512,512),interpolation=cv2.INTER_AREA);q=np.rint(np.clip(a,0,1)*255).astype(np.uint8);o=(i%2*512,i//2*536);dr.text((o[0]+5,o[1]+3),name,fill='white');sheet.paste(Image.fromarray(q).convert('RGB'),(o[0],o[1]+24))
 sheet.save(d/'actual_source_fields.png')
 out=dict(material=mi,material_name=md['name'],alpha=md['alpha_mode'],actual_alias_slots=md['slots'],actual_mesh_indices=meshinds,source_geometry_active_2048=int(active.sum()),source_native_hw=[h,w],source_stats_on_actual_active=fields,regions=regions,elapsed_seconds=time.perf_counter()-start,scope='Source-only actual canonical fields downsample 2048 analysis, source occupied UV from source mesh. Original OpenCV contour/RDP, paid independent parse of binary region only. No complete codec, no scene savings, no full9 evidence; threshold is descriptive source segmentation, no visual quality gate.')
 write_json(d/'region_audit.json',out);print('DONE',mi,fields,regions,flush=True)
if __name__=='__main__':
 for mi in (15,40,115,116,117,118):run(mi)
