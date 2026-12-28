"""Geometry-derived independent chart fields. Original rectpack MaxRects, CV2 and libjxl, no custom complex algorithm."""
from pathlib import Path
import sys,subprocess,json,struct,zlib,time,math,hashlib,gc
import numpy as np,cv2,zstandard as zstd
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'artifacts/tmp_probes/k2_continuous_scope_20261228/rectpack_author')]
from common import canonical_source,save_ab,write_json,sha,restrict_cpu,rgb8
import rectpack
from oegproc.uv.partition import partition
restrict_cpu();cv2.setNumThreads(2)
W=ROOT/'artifacts/tmp_probes/k2_chart_fields_20261228';R=ROOT/'artifacts/gate_reports/k2_chart_fields_20261228';AUD=ROOT/'artifacts/tmp_probes/k2_continuous_scope_20261228'
PACK=AUD/'rectpack_author'; JX=ROOT/'artifacts/tmp_probes/k2_perceptual_20261226/conventional/vendor/libjxl/extracted/x64-windows-static/bin';CJ=JX/'cjxl.exe';DJ=JX/'djxl.exe'
DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';REG='dcfccaf';LOCK='f5719cba9b87299a9b412331038686ec4849360e1d8a081080ab4d17ab2cd0a5'
PAGE=256;GUARD=8;MAGIC=b'OEGCHRT1'; HEAD=struct.Struct('<8sHHHHHI9B');RECT=struct.Struct('<9H');Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor();KERNEL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17))

def setup():
 old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(old).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(old)
 assert subprocess.check_output(['git','-C',str(PACK),'rev-parse','HEAD'],text=True).strip()=='123d57e0ef22adb5ae5f09b435c69f0589f521d1';assert not subprocess.check_output(['git','-C',str(PACK),'diff','--name-only'],text=True).strip()
 assert sha(CJ)=='20b49ec4a017e0ad02f44606aed488dc5f98a996ff3cbbd23ab8032fae748d97' and sha(DJ)=='81795e834bad0c17db5d707fde1f72520834b36788ea46b54269f3469bc85a5c'
 W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(old)

def to_u8(m):
 h,w=m['nx'].shape;a=np.empty((h,w,9),np.uint8);a[:,:,:3]=rgb8(m['albedo']);a[:,:,3]=rgb8(m['nx']*.5+.5);a[:,:,4]=rgb8(m['ny']*.5+.5)
 for j,k in enumerate(('rough','ao','metal','aux'),5):a[:,:,j]=rgb8(m[k])
 return a

def to_maps(u):
 m={'albedo':u[:,:,:3].astype(np.float32)/255,'nx':u[:,:,3].astype(np.float32)/127.5-1,'ny':u[:,:,4].astype(np.float32)/127.5-1}
 for j,k in enumerate(('rough','ao','metal','aux'),5):m[k]=u[:,:,j].astype(np.float32)/255
 return m

def geometry_mask(scene,md):
 h,w=md['display_hw_svbrdf'];mi=md['mat_index'];inds=[i for i,m in enumerate(scene.gltf['meshes']) if m['primitives'][0].get('material')==mi]
 roles=[k for k in ('bc','nm','mr','oc') if k in md['slots']];b=scene.material(mi).bindings;same=True
 for im in inds:
  uvsets=scene.read_primitive(im).uv_sets; uv=b['nm'].sampled_uv(uvsets)
  for role in roles:
   x=b[role].sampled_uv(uvsets);same &= np.array_equal(x,uv) and b[role].sampler==b['nm'].sampler
 masks=[]
 if same:
  p=AUD/f'geometry_chart_ids_mat{mi}.npy'; m=np.load(p,mmap_mode='r')!=0;assert m.shape==(h,w);masks.append({'role':'nm, all roles same source UV/sampler','actual_input_geometry_mask_sha256':sha(p),'coverage':float(m.mean())})
 else:
  m=np.zeros((h,w),bool)
  for role in roles:
   a=partition(scene,inds,(h,w),slot=role).islands!=0;m|=a;masks.append({'role':role,'coverage':float(a.mean()),'input_geometry_mask_sha256':hashlib.sha256(a.tobytes()).hexdigest()})
 return m,dict(mesh_indices=inds,roles=roles,all_role_uv_identical=bool(same),actual_geometry_source_hashes=masks,active_fraction=float(m.mean()),scope='Input scene geometry only; no frozen evaluator masks or coordinates')

def charts(src,active):
 h,w=active.shape;n,labels,stats,_=cv2.connectedComponentsWithStats(active.astype(np.uint8),connectivity=8);res=[]
 for cid,(x,y,bw,bh,mass) in enumerate(stats[1:],1):
  x0=max(0,int(x)-GUARD);y0=max(0,int(y)-GUARD);X=min(w,int(x+bw)+GUARD);Y=min(h,int(y+bh)+GUARD);c=src[y0:Y,x0:X];mask=labels[y0:Y,x0:X]==cid;h0,w0=mask.shape
  cont,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE);polys=[cv2.approxPolyDP(q,.75,True).reshape(-1,2).astype(np.int32) for q in cont];assert polys
  # Only legal true chart values are sampled; encode-side nearest native interior extension before grid resampling.
  _,near=cv2.distanceTransformWithLabels((~mask).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL);lut=np.zeros((near.max()+1,9),np.uint8);lut[near[mask]]=c[mask];filled=lut[near]
  g=cv2.GaussianBlur(filled,(0,0),.75).astype(np.float32);weights=np.array([.15,.15,.15,.9,.9,.3,.2,.3,.2],np.float32)
  def cost(delta,good):return float(np.sum(np.abs(delta[good])*weights,axis=1).mean()) if np.any(good) else 0.
  gx=cost(g[:,1:]-g[:,:-1],mask[:,1:]&mask[:,:-1]);gy=cost(g[1:]-g[:-1],mask[1:]&mask[:-1]);ratio=float(np.clip(math.sqrt((gx+.20)/(gy+.20)),.25,4.0));priority=w0*h0*math.sqrt(gx+gy+.2)
  res.append(dict(id=cid,x=x0,y=y0,w=w0,h=h0,area=int(mass),polys=polys,patch=filled,priority=priority,ratio=ratio,gx=gx,gy=gy))
 return res

def jxl_encode(im,path,d,modular):
 png=path.with_suffix('.png');out=path.with_suffix('.jxl');Image.fromarray(im).save(png);args=[str(CJ),str(png),str(out),'-d',str(d),'-e','7','--num_threads=2']
 if modular:args+=['-m','1']
 subprocess.run(args,check=True,capture_output=True,timeout=120);return out.read_bytes()

def jxl_decode(data,path):
 png=path.with_suffix('.png');j=path.with_suffix('.jxl');j.write_bytes(data);subprocess.run([str(DJ),str(j),str(png),'--num_threads=2'],check=True,capture_output=True,timeout=60)
 with Image.open(png) as i:return np.asarray(i.convert('RGB')).copy()

def pack_one(areas,src_hw,sample_budget,default,work):
 h,w=src_hw;total=sum(q['priority'] for q in areas);dims=[]
 for q in areas:
  pixels=max(1,sample_budget*q['priority']/total);ratio=q['w']/q['h']*q['ratio'];gw=max(1,min(q['w'],round(math.sqrt(pixels*ratio))));gh=max(1,min(q['h'],round(pixels/gw)));dims.append((gw,gh))
 padded=sum((a+2)*(b+2) for a,b in dims);side=max(max(a+2 for a,b in dims),int(math.ceil(math.sqrt(padded*1.3)/32)*32));height=max(max(b+2 for a,b in dims),side)
 for _ in range(5):
  pk=rectpack.newPacker(pack_algo=rectpack.MaxRectsBssf,rotation=False)
  for i,(a,b) in enumerate(dims):pk.add_rect(a+2,b+2,rid=i)
  pk.add_bin(side,height,count=1);pk.pack();placements=pk.rect_list()
  if len(placements)==len(dims):break
  height=math.ceil(height*1.4/32)*32
 else:raise RuntimeError('Packing actual grids failed')
 coords={i:(x+1,y+1,a-2,b-2) for _,x,y,a,b,i in placements};aw=max(x+a for _,x,y,a,b,i in placements);ah=max(y+b for _,x,y,a,b,i in placements);grid=np.empty((ah,aw,9),np.uint8);grid[:]=default
 pw=(w+PAGE-1)//PAGE;ph=(h+PAGE-1)//PAGE;pvs=[[] for _ in range(pw*ph)];metadata=bytearray();point_count=0
 for i,q in enumerate(areas):
  gx,gy,gw,gh=coords[i];a=np.concatenate([cv2.resize(q['patch'][:,:,k:k+3],(gw,gh),interpolation=cv2.INTER_AREA) for k in (0,3,6)],axis=2);grid[gy-1:gy+gh+1,gx-1:gx+gw+1]=np.concatenate([cv2.copyMakeBorder(a[:,:,k:k+3],1,1,1,1,cv2.BORDER_REPLICATE) for k in (0,3,6)],axis=2);x,y,bw,bh=q['x'],q['y'],q['w'],q['h'];metadata.extend(RECT.pack(x,y,bw,bh,gx,gy,gw,gh,len(q['polys'])))
  for poly in q['polys']:
   point_count+=len(poly);delta=np.diff(np.vstack((np.zeros((1,2),np.int32),poly)),axis=0).astype('<i2');metadata.extend(struct.pack('<H',len(poly)));metadata.extend(delta.tobytes())
  for yy in range(y//PAGE,(y+bh-1)//PAGE+1):
   for xx in range(x//PAGE,(x+bw-1)//PAGE+1):pvs[yy*pw+xx].append(i)
 pageidx=b''.join(struct.pack('<H',len(v))+np.diff(np.array([0,*v],np.int32)).astype('<u2').tobytes() for v in pvs)
 parts={'region_geometry_grid_mapping':Z.compress(bytes(metadata)),'page_index':Z.compress(pageidx),'rgb':jxl_encode(grid[:,:,:3],work/'rgb',1.,False),'normal_rough':jxl_encode(grid[:,:,3:6],work/'normal_rough',1.5,True),'ao_metal_aux':jxl_encode(grid[:,:,6:9],work/'other',1.5,True)}
 blob=HEAD.pack(MAGIC,w,h,PAGE,aw,ah,len(areas),*map(int,default));costs={}
 for name,p in parts.items():blob+=struct.pack('<I',len(p))+p;costs[name]=len(p)+4
 blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
 row=dict(area_count=len(areas),paid_contour_vertices=point_count,grid_target=sample_budget,actual_chart_grid_texels=sum(a*b for a,b in dims),packed_grid_wh=[aw,ah],packed_grid_texels=aw*ah,pages=len(pvs),max_chart_candidates_per_page=max(map(len,pvs)),page_refs=sum(map(len,pvs)),sections_B=costs,header_B=len(blob)-sum(costs.values()),actual_bytes=len(blob),bpp=8*len(blob)/(w*h))
 return blob,row

def parse(data,work):
 t=time.perf_counter();body=data[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',data[-4:])[0];magic,w,h,page,aw,ah,n,*default=HEAD.unpack_from(body);assert magic==MAGIC and page==PAGE;off=HEAD.size;chunks=[]
 for _ in range(5):ln=struct.unpack_from('<I',body,off)[0];off+=4;chunks.append(body[off:off+ln]);off+=ln
 assert off==len(body);raw=ZD.decompress(chunks[0]);raw2=ZD.decompress(chunks[1]);off=0;regions=[]
 for _ in range(n):
  x,y,bw,bh,gx,gy,gw,gh,count=RECT.unpack_from(raw,off);off+=RECT.size;polys=[]
  for j in range(count):m=struct.unpack_from('<H',raw,off)[0];off+=2;poly=np.cumsum(np.frombuffer(raw[off:off+m*4],'<i2').reshape(-1,2).astype(np.int32),axis=0,dtype=np.int32);off+=m*4;polys.append(poly)
  regions.append((x,y,bw,bh,gx,gy,gw,gh,polys))
 assert off==len(raw);off=0;pv=[]
 for _ in range(((w+PAGE-1)//PAGE)*((h+PAGE-1)//PAGE)):
  m=struct.unpack_from('<H',raw2,off)[0];off+=2;ids=np.cumsum(np.frombuffer(raw2[off:off+m*2],'<u2').astype(np.int32));off+=m*2;pv.append(ids)
 assert off==len(raw2);grid=np.concatenate([jxl_decode(p,work/f'dec_{i}') for i,p in enumerate(chunks[2:])],axis=2);assert grid.shape==(ah,aw,9)
 return w,h,np.array(default,np.uint8),regions,pv,grid,dict(parse_and_cold_jxl_seconds=time.perf_counter()-t,decoded_packed_grid_B=grid.nbytes,decoded_region_metadata_B=len(raw)+len(raw2),paid_read_B=len(data))

def decode_region(blob,rect,work):
 w,h,default,regions,pv,grid,stats=parse(blob,work);t=time.perf_counter();x0,y0,X,Y=rect;assert x0<X<=w and y0<Y<=h
 pw=(w+PAGE-1)//PAGE;arr=[pv[yy*pw+xx] for yy in range(y0//PAGE,(Y-1)//PAGE+1) for xx in range(x0//PAGE,(X-1)//PAGE+1)];ids=np.unique(np.concatenate(arr));out=np.empty((Y-y0,X-x0,9),np.uint8);out[:]=default;owner=np.zeros(out.shape[:2],np.uint8);maxmask=0;max_scratch=0;contrib=0
 for idx in ids:
  x,y,bw,bh,gx,gy,gw,gh,polys=regions[idx];l=max(x,x0);r=min(x+bw,X);u=max(y,y0);d=min(y+bh,Y)
  if l>=r or u>=d:continue
  mask=np.zeros((bh,bw),np.uint8);cv2.fillPoly(mask,polys,1);guard=cv2.dilate(mask,KERNEL);level=mask[u-y:d-y,l-x:r-x]+guard[u-y:d-y,l-x:r-x];dst=owner[u-y0:d-y0,l-x0:r-x0];take=level>dst
  if not np.any(take):continue
  xx=((np.arange(l,r,dtype=np.float64)-x+.5)*gw/bw-.5).astype(np.float32); yy=((np.arange(u,d,dtype=np.float64)-y+.5)*gh/bh-.5).astype(np.float32);mx,my=np.meshgrid(xx,yy);patch=grid[gy:gy+gh,gx:gx+gw];val=np.concatenate([cv2.remap(patch[:,:,k:k+3],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for k in (0,3,6)],axis=2);out[u-y0:d-y0,l-x0:r-x0][take]=val[take];dst[take]=level[take];contrib+=1;maxmask=max(maxmask,mask.nbytes+guard.nbytes);max_scratch=max(max_scratch,mask.nbytes+guard.nbytes+level.nbytes+take.nbytes+mx.nbytes+my.nbytes+val.nbytes)
 stats.update(local_composite_seconds=time.perf_counter()-t,pages=len(arr),candidate_charts=len(ids),contributing_charts=contrib,max_region_shape_temporary_B=maxmask,max_reported_temporary_B=max_scratch,output_B=out.nbytes)
 return out,owner,stats

def run(mi):
 setup();work=W/f'mat{mi}';rep=R/f'mat{mi}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True);assert not (work/'actual.oegchart').exists();scene,md,source=canonical_source(mi);src=to_u8(source);active,geom=geometry_mask(scene,md);h,w=active.shape;assert src.shape[:2]==active.shape;default=np.median(src[active],axis=0).astype(np.uint8);rs=charts(src,active);budget=math.floor(h*w*.05/8);del src;gc.collect()
 target=round(budget*8/5);attempts=[];chosen=None;lo=0;hi=0
 for k in range(5):
  case=work/f'attempt{k}';case.mkdir(exist_ok=True);blob,row=pack_one(rs,(h,w),target,default,case);attempts.append(row);print('CHART ACTUAL PAYLOAD',row,flush=True)
  if len(blob)<=budget:
   if chosen is None or row['actual_chart_grid_texels']>chosen[1]['actual_chart_grid_texels']:chosen=(blob,row)
   lo=max(lo,target)
   if len(blob)>budget*.94:break
  else:hi=target if hi==0 else min(hi,target)
  target=round((lo+hi)/2) if hi and lo else (round(target*(budget/max(len(blob),1))*.96) if lo==0 else round(target*min(1.8,budget/len(blob)*.96)))
  if target<4*len(rs):target=4*len(rs)
  if any(v['grid_target']==target for v in attempts):break
 if chosen is None:write_json(rep/'no_budget.json',dict(attempts=attempts,budget=budget,geometry=geom));raise RuntimeError('No packet fit actual budget')
 blob,row=chosen;p=work/'actual.oegchart';p.write_bytes(blob);row.update(packet=str(p),sha256=sha(p),budget=budget);del rs;gc.collect();decdir=work/'decode';decdir.mkdir(exist_ok=True);out,owner,full=decode_region(p.read_bytes(),(0,0,w,h),decdir);np.save(work/'reconstructed_u8.npy',out)
 geom['active_missing_in_paid_guard']=int((active&(owner==0)).sum());geom['active_not_in_paid_polygon']=int((active&(owner<2)).sum());geom['paid_shape_coverage_fraction']=float((owner>0).mean());local=[]
 for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117)):
  q,o,st=decode_region(p.read_bytes(),(x,y,x+288,y+288),decdir);d=np.abs(q.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16));st.update(rect=[x,y,x+288,y+288],max_code_delta=int(d.max()),same_reconstruction_exact=bool((d==0).all()));assert st['same_reconstruction_exact'];local.append(st)
 vis=save_ab(source,to_maps(out),rep)
 for item in vis:
  q=item['view'];images=[]
  for tag,key in [('original','original'),('reconstruction','reconstruction')]:
   with Image.open(item[key]) as i:u=np.array(i);u[~active]=48;im=Image.fromarray(u);fullpath=rep/f'{q}_{tag}_geometry_visible_native.png';im.save(fullpath,compress_level=1);display=im.resize(tuple(item['display_wh']),Image.Resampling.LANCZOS);dp=rep/f'{q}_{tag}_geometry_visible_display.png';display.save(dp);item[f'{tag}_geometry_visible_native']=str(fullpath);item[f'{tag}_geometry_visible_display']=str(dp);images.append(display)
  ww,hh=images[0].size;sheet=Image.new('RGB',(ww*2,hh));sheet.paste(images[0],(0,0));sheet.paste(images[1],(ww,0));ap=rep/f'{q}_geometry_visible_AB.png';sheet.save(ap);item['geometry_visible_AB']=str(ap)
 write_json(rep/'summary.json',dict(status='ACTUAL_REAL_CHART_CONDITIONED_NATIVE_RESEARCH_NOT_CERTIFIED',material=md['name'],slots=md['slots'],native_wh=[w,h],geometry=geom,ledger=row,actual_rate_attempts=attempts,full_decode=full,independent_local=local,native_ab=vis,rectpack_revision='123d57e0ef22adb5ae5f09b435c69f0589f521d1',rectpack_code_sha256=sha(PACK/'rectpack/maxrects.py'),cjxl_sha256=sha(CJ),djxl_sha256=sha(DJ),evaluation_scope='Complete native unmasked and additional actual source geometry-visible masked GGX flat material views, not actual full 3D dynamic product or frozen Judge. No source data accessed by decoder.'))
 print('CHART FINISHED',row,full,local,geom,flush=True)

if __name__=='__main__':run(int(sys.argv[1]))
