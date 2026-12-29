from pathlib import Path
import sys,json,time,gc,itertools,struct,zlib
import numpy as np,cv2
from PIL import Image,ImageDraw
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_semantic_local_reuse_20261229';R=ROOT/'artifacts/gate_reports/k2_semantic_local_reuse_20261229'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_chart_fields')]
from common import canonical_source,restrict_cpu,sha,write_json
from oegproc.uv.partition import partition
restrict_cpu();cv2.setNumThreads(2);cv2.setRNGSeed(2901);R.mkdir(exist_ok=True)
CENSUS=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json'
LEDGER=json.loads(CENSUS.read_text('utf8'))['materials'];N=2048
sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.015);bf=cv2.BFMatcher(cv2.NORM_L2)
def ratio(a,b):return {p.queryIdx:p.trainIdx for v in bf.knnMatch(a,b,k=2) if len(v)==2 for p,q in [v] if p.distance<.78*q.distance}
def normvec(x,y):return np.stack([x,y,np.sqrt(np.maximum(1e-8,1-x*x-y*y))],-1)
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def corr(a,b):
 a=a.reshape(len(a),-1).astype(np.float64);b=b.reshape(len(b),-1).astype(np.float64);a-=a.mean(0);b-=b.mean(0);s=np.linalg.norm(a,axis=0);t=np.linalg.norm(b,axis=0);v=(s>1e-8)&(t>1e-8)
 return float(np.mean((a[:,v]*b[:,v]).sum(0)/(s[v]*t[v]))) if v.any() else None
def fetch(a,xx,yy):
 return np.concatenate([cv2.remap(a,xx[i:i+12000].astype(np.float32)[:,None],yy[i:i+12000].astype(np.float32)[:,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)[:,0] for i in range(0,len(xx),12000)])
def run(ids,tag):
 t=time.perf_counter();d=R/tag;d.mkdir(exist_ok=True);sc,md,s=canonical_source(ids[0]);h,w=s['nx'].shape;assert (h,w)==(4096,4096)
 meshinds=[i for i,m in enumerate(sc.gltf['meshes']) if m['primitives'][0].get('material') in ids];part=partition(sc,meshinds,(N,N),slot='nm');active=part.islands!=0
 n,labels,stats,cent=cv2.connectedComponentsWithStats(active.astype(np.uint8),connectivity=8)
 rgb=cv2.resize(s['albedo'],(N,N),interpolation=cv2.INTER_AREA);gray=cv2.cvtColor(np.rint(rgb*255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
 nx=cv2.resize(s['nx'],(N,N),interpolation=cv2.INTER_AREA);ny=cv2.resize(s['ny'],(N,N),interpolation=cv2.INTER_AREA);mag=np.rint(np.clip(np.sqrt(nx*nx+ny*ny)*255,0,255)).astype(np.uint8)
 charts={i:dict(id=i,bbox=list(map(int,stats[i,:4])),area=int(stats[i,4])) for i in range(1,n)};rows=[]
 for mode,img in [('rgb',gray),('normal_magnitude',mag)]:
  k,des=sift.detectAndCompute(img,active.astype(np.uint8)*255)
  if des is None or len(k)==0:
   print(tag,mode,'NO SOURCE KEYPOINTS','active',int(active.sum()),'charts',n-1,'range',int(img.min()),int(img.max()),flush=True);continue
  xy=np.array([p.pt for p in k],np.float32);ij=np.clip(np.rint(xy).astype(np.int32),0,N-1);ll=labels[ij[:,1],ij[:,0]];feat={}
  for i in charts:
   ix=np.flatnonzero(ll==i)
   if len(ix)>=8 and charts[i]['area']>=256:feat[i]=(xy[ix],des[ix]);charts[i][mode+'_features']=len(ix)
  print(tag,mode,'charts',n-1,'active',int(active.sum()),'candidate charts',len(feat),flush=True)
  for a,b in itertools.combinations(feat,2):
   ap,ad=feat[a];bp,bd=feat[b];fw=ratio(ad,bd);bw=ratio(bd,ad);mm=[(i,j) for i,j in fw.items() if bw.get(j)==i]
   if len(mm)<8:continue
   x=np.array([ap[i] for i,j in mm]);y=np.array([bp[j] for i,j in mm]);m,inl=cv2.estimateAffine2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=3000,confidence=.995,refineIters=20)
   if m is None:continue
   k=inl[:,0].astype(bool);cnt=int(k.sum())
   if cnt<8:continue
   u,sv,v=np.linalg.svd(m[:,:2]);orth=u@v
   if sv.min()<.33 or sv.max()>3.0 or sv.max()/sv.min()>1.35:continue
   hull=cv2.convexHull(y[k].astype(np.float32));hA=float(cv2.contourArea(hull))
   if hA<64:continue
   tx,ty,tw,th=charts[b]['bbox'];sx,sy,sw,sh=charts[a]['bbox'];dst=(labels[ty:ty+th,tx:tx+tw]==b)
   lm=m.copy();lm[:,2]+=m[:,:2]@np.array([sx,sy])-np.array([tx,ty]);sm=(labels[sy:sy+sh,sx:sx+sw]==a).astype(np.uint8)
   support=dst&(cv2.warpAffine(sm,lm,(tw,th),flags=cv2.INTER_NEAREST)>0)
   hm=np.zeros((th,tw),np.uint8);cv2.fillConvexPoly(hm,np.rint(hull[:,0,:]-[tx,ty]).astype(np.int32),1);local=support&(hm>0)
   if local.sum()<64:continue
   yy,xx=np.nonzero(local);xx=xx.astype(np.float32)+tx;yy=yy.astype(np.float32)+ty;inv=cv2.invertAffineTransform(m);tarx=(xx+.5)*2-.5;tary=(yy+.5)*2-.5;ss=np.stack([xx,yy],-1)@inv[:,:2].T+inv[:,2];srcx=(ss[:,0]+.5)*2-.5;srcy=(ss[:,1]+.5)*2-.5
   ar=lin(fetch(s['albedo'],srcx,srcy));br=lin(fetch(s['albedo'],tarx,tary));an=normvec(fetch(s['nx'],srcx,srcy),fetch(s['ny'],srcx,srcy));bn=normvec(fetch(s['nx'],tarx,tary),fetch(s['ny'],tarx,tary))
   F=np.diag([1.,-1.]);P=F@orth@F;anr=an.copy();anr[:,:2]=an[:,:2]@P.T
   dot=np.clip(np.sum(anr*bn,axis=1),-1,1);scalar={}
   for name in ['rough','metal','ao','aux']:
    aa=fetch(s[name],srcx,srcy);bb=fetch(s[name],tarx,tary);scalar[name]=dict(mae=float(np.mean(np.abs(aa-bb))),corr=corr(aa,bb))
   rows.append(dict(mode=mode,source=a,target=b,source_bbox=charts[a]['bbox'],target_bbox=charts[b]['bbox'],matched=len(mm),inliers=cnt,inlier_fraction=cnt/len(mm),affine=m.tolist(),pixel_scale=sv.tolist(),target_hull_fraction=hA/dst.sum(),actual_whole_target_geometric_overlap=float(support.sum()/dst.sum()),actual_supported_target_fraction=float(local.sum()/dst.sum()),actual_supported_target_texels=int(local.sum()),linear_RGB_MAE=float(np.mean(np.abs(ar-br))),linear_RGB_corr=corr(ar,br),normal_XY_direct_corr=corr(an[:,:2],bn[:,:2]),normal_XY_rotated_corr=corr(anr[:,:2],bn[:,:2]),normal_angle_p90_rotated=float(np.quantile(np.degrees(np.arccos(dot)),.9)),normal_target_XY_energy=float(np.mean(bn[:,:2]**2)),scalar_fields=scalar))
  print(tag,mode,'cumulative actual matches',len(rows),flush=True)
 slots={q['im_id']:q for m in LEDGER if m['mat'] in ids for q in m['slots']};old=sum(q['bytes'] for q in slots.values());envelopes=[]
 for rmin in [.6,.8,.95]:
  e=[r for r in rows if r['inlier_fraction']>=.5 and r['actual_supported_target_fraction']>=.25 and (r['linear_RGB_corr'] or -1)>=rmin and max(r['normal_XY_direct_corr'] or -1,r['normal_XY_rotated_corr'] or -1)>=rmin]
  picked=[];sources=set();targets=set()
  for r in sorted(e,key=lambda q:-q['actual_supported_target_texels']):
   if r['target'] in targets|sources or r['source'] in targets:continue
   sources.add(r['source']);targets.add(r['target']);picked.append(r)
  packet=b'OEGSLR01'+struct.pack('<HHI',N,N,len(picked))
  for r in picked:packet+=struct.pack('<II8H6f',r['source'],r['target'],*r['source_bbox'],*r['target_bbox'],*np.array(r['affine']).reshape(-1))
  packet+=struct.pack('<I',zlib.crc32(packet)&0xffffffff);fp=d/f'index_corr{rmin}.bin';fp.write_bytes(packet);nt=sum(r['actual_supported_target_texels'] for r in picked);frac=nt/int(active.sum())
  envelopes.append(dict(corr_diagnostic=rmin,selected_pairs=len(picked),target_actual_supported_texels=nt,unique_active_source_cover_fraction=frac,actual_minimal_transform_index_B=len(packet),area_proportional_old_byte_estimate_NOT_actual=round(old*frac),exact_group_all_slots_absolute_upper_bound_B=old,index_sha=sha(fp),witness_pairs=[(r['source'],r['target'],r['mode']) for r in picked]))
 rows.sort(key=lambda r:-r['actual_supported_target_texels'])
 ret=dict(tag=tag,materials=ids,actual_source_slot_ledger=list(slots.values()),native_wh=[w,h],discovery_wh=[N,N],actual_mesh_indices=meshinds,actual_active_union=int(active.sum()),chart_component_count=n-1,chart_stats=sorted(charts.values(),key=lambda x:-x['area']),all_native_source_matches=rows,descriptive_envelopes=envelopes,source_dds={sc.gltf['images'][i]['uri']:sha(sc.base_dir/sc.gltf['images'][i]['uri']) for i in slots},actual_cpu_seconds=time.perf_counter()-t,scope='True shared original source slot group; different connected occupied UV charts only. Official OpenCV SIFT and affine. Discovery at 2048, native 4096 source fields sampled at half-grid centers. No visual gate, no total codec, no paid support/donor/residual/mip. Old group packet prices are exact, area-weighted estimates are NOT independently removable bytes.')
 write_json(d/'actual_semantic_local_capacity.json',ret)
 board=np.rint(rgb*255).astype(np.uint8);board[~active]=board[~active]//5;vis=Image.fromarray(cv2.resize(board,(1024,1024),interpolation=cv2.INTER_AREA));dr=ImageDraw.Draw(vis)
 for r in rows[:8]:
  a=r['source_bbox'];b=r['target_bbox'];dr.rectangle([a[0]/2,a[1]/2,(a[0]+a[2])/2,(a[1]+a[3])/2],outline='yellow',width=2);dr.rectangle([b[0]/2,b[1]/2,(b[0]+b[2])/2,(b[1]+b[3])/2],outline='cyan',width=2)
 vis.save(d/'actual_source_match_locations.png');print('FINAL',tag,len(rows),envelopes,flush=True)
 del s,part,labels,active;gc.collect()
if __name__=='__main__':run((15,40),'windows');run((115,116,117,118),'vespa')
