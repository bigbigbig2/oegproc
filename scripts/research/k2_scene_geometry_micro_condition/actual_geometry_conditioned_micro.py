"""Actual paid chart geometry vs source residual microstructure, source-only.
No independent rendered image/frozen evaluator. Original original chart parser only.
Native chart ROI calculations, fixed 4px sample, held contiguous center.
"""
from pathlib import Path
import numpy as np,cv2,zstandard as zstd,ast,struct,hashlib,json,time,sys,math,zlib
from scipy import ndimage
from collections import defaultdict
R=Path(r'D:\oegproc');O=R/'artifacts/tmp_probes/k2_geometry_conditioned_micro_20261230'; C=R/'artifacts/tmp_probes/k2_scene_cgp_spatial_20261230/base115343'; H=R/'artifacts/tmp_probes/k2_continuous_scope_20261228/mat75_78_alias_chart_source_audit_20261229';S=R/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source';N=4096
sys.path.insert(0,str(R/'src'));from oegproc.gltf_io import UniversalGltfScene
from oegproc import paths
from oegproc.uv.partition import partition
cv2.setNumThreads(2)
import ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(1<<20): h.update(b)
 return h.hexdigest()
# Reuse actual existing original geometry parser AST, no additional chart format.
p0=R/'scripts/research/k2_chart_fields/chart_micro.py'; tree=ast.parse(p0.read_text('utf8'));fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='region_metadata');ns={'np':np,'struct':struct,'HEAD':struct.Struct('<8sHHHHHI9B'),'RECT':struct.Struct('<9H'),'PAGE':256,'ZD':zstd.ZstdDecompressor()};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p0),'exec'),ns);region_metadata=ns['region_metadata']
p1=H/'actual_profile_residual_candidate_v2.py'; tree=ast.parse(p1.read_text('utf8'));fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='unpack');ns={'struct':struct,'zlib':zlib,'json':json,'ZD':zstd.ZstdDecompressor(),'HEAD':struct.Struct('<8sIII'),'MAGIC':b'OEGPRF01'};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p1),'exec'),ns);unpack=ns['unpack']
ref={51:(C/'base.oegchart2','cdc977548c2b63177639644f5eb024295875bc9e13ae6803508d1ce3a0943ad4'),75:(H/'actual_profile_residual_candidate/actual.oegprf','e99f55c76c3577b6e5e6643e60a74e8912844257c085f8e20c9045d3d3ab9b63')}
source_sha={51:'be8d6ca51b058d9c1e661185d5cda8eecaf5768c0a608fdb0f136c0f4136fabf',75:'1e132a0952e87dfeb4f52fce24a4432abf1132c59c9ad8493ea65e7c031f4033',78:'9a4c86cac9a34362c43f81b15225e9943e6b67e178e02d970b3b7caf45a99404'}
for mi,p in source_sha.items():assert sha(S/f'mat_{mi:03}.npy')==p
for p,h in ref.values():assert sha(p)==h
p51=ref[51][0].read_bytes();p75=unpack(ref[75][0].read_bytes())[0]
for p in (p51,p75):assert p[:8]==b'OEGCHRT2' and zlib.crc32(p[:-4])&0xffffffff==struct.unpack_from('<I',p,len(p)-4)[0]
regs51=region_metadata(p51)[2];regs75=region_metadata(p75)[2]
scene=UniversalGltfScene(paths.BISTRO_GLTF_PATH)
meshids={51:[157],75:[209,210,211],78:[214]}
def physical_edges(mi):
 # Actual authored source vertices/triangles, weld only coincident positions within
 # 1e-5 relative object units. Adjacent face angle >=30deg is descriptive crease.
 # Open edges are ambiguous object boundaries; NOT guaranteed physical edges.
 ras={k:np.zeros((N,N),np.uint8) for k in ('crease','smooth_uv_cut','open','ambiguous')};cnt=defaultdict(int)
 for mesh in meshids[mi]:
  p=scene.read_primitive(mesh,tangents=True);uv=scene.material(mi).bindings['nm'].sampled_uv(p.uv_sets);sam=scene.material(mi).bindings['nm'].sampler;assert sam.wrap_s==sam.wrap_t==10497
  xyz=p.position.astype('f8');tri=p.triangles.astype(np.int64);scale=max(np.ptp(xyz,axis=0).max(),1.);quant=np.rint(xyz/(scale*1e-6)).astype('i8');_,inv=np.unique(quant,axis=0,return_inverse=True);pos=xyz[tri];norm=np.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0]);norm/=np.linalg.norm(norm,axis=1,keepdims=True).clip(1e-20)
  prv=defaultdict(list)
  for fi,row in enumerate(tri):
   for a,b in ((row[0],row[1]),(row[1],row[2]),(row[2],row[0])):
    aa,bb=inv[a],inv[b]
    if aa==bb:continue
    if aa>bb:a,b=b,a;aa,bb=bb,aa
    prv[(int(aa),int(bb))].append((fi,int(a),int(b)))
  for group in prv.values():
   if len(group)==1:kind='open'
   elif len(group)!=2:kind='ambiguous'
   else:
    f,a,b=group[0];g,c,d=group[1]
    if float(norm[f]@norm[g])<math.cos(math.radians(30)):kind='crease'
    elif np.max(np.abs((uv[[a,b]]-uv[[c,d]]+.5)%1-.5))>2/N:kind='smooth_uv_cut'
    else:cnt['smooth_geometry_same_uv']+=1;continue
   cnt[kind]+=1
   for _,a,b in group:
    u=uv[[a,b]].astype(float)
    # Real repeat addressing: rasterize unwrapped edge shifted by every covered
    # tile, clipped by OpenCV. Never draw a modulo-crossing erroneous segment.
    for ty in range(math.floor(u[:,1].min()),math.floor(u[:,1].max())+1):
     for tx in range(math.floor(u[:,0].min()),math.floor(u[:,0].max())+1):
      xy=np.rint((u-[tx,ty])*N-.5).astype(int);cv2.line(ras[kind],tuple(xy[0]),tuple(xy[1]),1,1)
 # Proximity classification, not exact topology truth. Two-pixel tolerance.
 dil={k:cv2.dilate(v,np.ones((5,5),np.uint8)) for k,v in ras.items()};del ras
 return dil,dict(counts=dict(cnt),edge_proximity_pixels={k:int(v.sum()) for k,v in dil.items()},scope='Actual same-mesh source adjacency at relative 1e-6 weld tolerance; crease >=30deg; open/ambiguous not positive physical evidence; no across-mesh weld, UV repeats folded.')
# Explicit true legal source support. 75 reconstructed by unchanged original partition,
# 78 and 51 use actual verified previous legal geometry. Never decoder source-free paid proof.
m51=np.load(R/'artifacts/tmp_probes/k2_chart_coverage_20261228/mat51/source_geometry/geometry_chart_ids_mat51.npy',mmap_mode='r')!=0
m75=partition(scene,meshids[75],(N,N),slot='nm').islands!=0;m78=np.load(R/'artifacts/tmp_probes/k2_continuous_scope_20261228/geometry_chart_ids_mat78.npy',mmap_mode='r')!=0
assert m75.sum()==2685265 and m78.sum()==5194735 and (m75|m78).sum()==6360544
masks={51:m51,75:m75,78:m78}; native={i:np.load(S/f'mat_{i:03}.npy',mmap_mode='r') for i in source_sha}
b51=np.load(C/'native_u8.npy',mmap_mode='r'); B={}
for i in (75,78):
 d=H/f'actual_profile_residual_candidate/eval_v2/{i}';B[i]={k:np.load(d/f'field_{k}.npy',mmap_mode='r') for k in ('albedo','nx','ny','rough','metal')}
def source_residual(mi,X,Y,w,h):
 s=np.array(native[mi][Y:Y+h,X:X+w,:5]);
 if mi==51:
  q=b51[Y:Y+h,X:X+w,:5].astype('f4')/255.;q[...,3:5]=2*q[...,3:5]-1
 else:
  z=B[mi];q=np.concatenate([z['albedo'][Y:Y+h,X:X+w],z['nx'][Y:Y+h,X:X+w,None],z['ny'][Y:Y+h,X:X+w,None]],axis=-1)
 def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
 lum=((lin(s[...,:3])-lin(q[...,:3]))@np.array([.2126,.7152,.0722],np.float32)).astype('f4')
 return np.concatenate([s[...,3:5]-q[...,3:5],lum[...,None]],axis=-1)
def smooth(a,mask,sigma):
 weight=cv2.GaussianBlur(mask.astype('f4'),(0,0),sigma,borderType=cv2.BORDER_CONSTANT)
 a0=cv2.GaussianBlur(a*mask[...,None],(0,0),sigma,borderType=cv2.BORDER_CONSTANT)
 return a0/np.maximum(weight[...,None],1e-6)
def st(a):
 gx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3,scale=1/8);gy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3,scale=1/8)
 if gx.ndim==2:gx=gx[...,None];gy=gy[...,None]
 xx=cv2.GaussianBlur(np.sum(gx*gx,-1),(0,0),2.);yy=cv2.GaussianBlur(np.sum(gy*gy,-1),(0,0),2.);xy=cv2.GaussianBlur(np.sum(gx*gy,-1),(0,0),2.)
 e=xx+yy;return e,np.stack([(xx-yy)/np.maximum(e,1e-12),2*xy/np.maximum(e,1e-12)],axis=-1)
def rot(a,b):return np.stack([a[:,0]*b[:,0]-a[:,1]*b[:,1],a[:,0]*b[:,1]+a[:,1]*b[:,0]],1)
def rel(a,b):return np.stack([a[:,0]*b[:,0]+a[:,1]*b[:,1],a[:,1]*b[:,0]-a[:,0]*b[:,1]],1)
def wmean(a,w):return np.sum(a*w[:,None],0)/max(float(w.sum()),1e-20)
def errors(v,e,edge,train,hold,dist):
 # Train global orientation and edge-relative orientation, held contiguous center.
 if train.sum()<10 or hold.sum()<10:return None
 globalq=wmean(v[train],e[train]);relative=wmean(rel(v[train],edge[train]),e[train]);pred=rot(edge[hold],np.broadcast_to(relative,(hold.sum(),2)))
 g=np.sum(np.sum((v[hold]-globalq)**2,axis=1)*e[hold]);l=np.sum(np.sum((v[hold]-pred)**2,axis=1)*e[hold]);
 # Log gradient energy amplitude; fixed source distance bins, trained only outside center.
 le=np.log1p(e/1e-6); gm=float(le[train].mean());bins=np.searchsorted([4,16,64],dist);pr=np.full(hold.sum(),gm)
 for j in range(4):
  fit=train&(bins==j)
  if fit.sum():pr[bins[hold]==j]=le[fit].mean()
 eg=float(np.sum((le[hold]-gm)**2));ec=float(np.sum((le[hold]-pr)**2));th=float(np.quantile(e[train],.9));ev=e[hold]>th
 return dict(ntrain=int(train.sum()),nhold=int(hold.sum()),global_direction_SSE=float(g),edge_direction_SSE=float(l),edge_aligned_cos2_train=float(relative[0]),edge_relative_sin2_train=float(relative[1]),global_amplitude_SSE=eg,edge_distance_SSE=ec,held_high_event_fraction=float(ev.mean()),held_event_n=int(ev.sum()),held_n=int(hold.sum()))
rows=[];summ=[]
for mi in [51,75,78]:
 tt=time.perf_counter();edges,geom=physical_edges(mi);regs=regs51 if mi==51 else regs75;edge_n=defaultdict(int); near_n=defaultdict(int); chart_area=0;eligible=0;res=[]
 for c,(X,Y,w,h,polys) in enumerate(regs,1):
  if min(w,h)<18:continue
  mk=np.zeros((h,w),np.uint8);cv2.fillPoly(mk,polys,1);valid=mk.astype(bool)&masks[mi][Y:Y+h,X:X+w];chart_area+=int(valid.sum());
  if valid.sum()<256:continue
  # Original paid contour, not native author ownership, controls EDT coordinate frame.
  d=cv2.distanceTransform(np.pad(mk,1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1];by,bx=np.gradient(d);gn=bx*bx+by*by;edge=np.stack([(bx*bx-by*by)/np.maximum(gn,1e-9),2*bx*by/np.maximum(gn,1e-9)],-1)
  perim=(mk!=0)&(cv2.erode(mk,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)==0);edge_n['all']+=int(perim.sum());
  for k,v in edges.items():edge_n[k]+=int((perim&(v[Y:Y+h,X:X+w]!=0)).sum())
  raw=source_residual(mi,X,Y,w,h);hp=raw-smooth(raw,valid,4.); hp[~valid]=0
  en,vn=st(hp[...,:2]);el,vl=st(hp[...,2:]);le=np.log1p(el/1e-6);ln=np.log1p(en/1e-6)
  # Fixed source sample stride4; avoid mandatory true edge source filter bleed (distance>=4).
  yy,xx=np.mgrid[:h:4,:w:4]; sel=valid[yy,xx]&(d[yy,xx]>=4)&(gn[yy,xx]>.1);yy=yy[sel];xx=xx[sel]
  if len(yy)<40:continue
  hold=(yy>=h//4)&(yy<3*h//4)&(xx>=w//4)&(xx<3*w//4);train=~hold;eligible+=len(yy)
  rr=dict(material=mi,chart=c,geometry_area=int(valid.sum()),samples=len(yy),hold_center=int(hold.sum()),normal=errors(vn[yy,xx],en[yy,xx],edge[yy,xx],train,hold,d[yy,xx]),luminance=errors(vl[yy,xx],el[yy,xx],edge[yy,xx],train,hold,d[yy,xx]),normal_luminance_logenergy_corr=float(np.corrcoef(ln[yy,xx],le[yy,xx])[0,1]) if np.std(ln[yy,xx])>1e-9 and np.std(le[yy,xx])>1e-9 else None)
  rows.append(rr);res.append(rr)
  if c%20==0:print('chart',mi,c,'secs',time.perf_counter()-tt,flush=True)
 def agg(k):
  es=[r[k] for r in res if r[k] is not None];g=sum(r['global_direction_SSE'] for r in es);l=sum(r['edge_direction_SSE'] for r in es);gg=sum(r['global_amplitude_SSE'] for r in es);ll=sum(r['edge_distance_SSE'] for r in es);return dict(valid_charts=len(es),hold_samples=sum(r['nhold'] for r in es),direction_global_SSE=g,direction_geometry_SSE=l,relative_direction_gain=1-l/max(g,1e-20),amplitude_global_SSE=gg,amplitude_geometry_SSE=ll,relative_amplitude_gain=1-ll/max(gg,1e-20))
 r=dict(material=mi,actual_paid_geometry_packet_SHA=ref[51 if mi==51 else 75][1],source_SHA=source_sha[mi],true_active_source_texels=int(masks[mi].sum()),paid_chart_active_area_sum=chart_area,actual_chart_count=len(regs),eligible_samples=eligible,paid_chart_contour_proximity={k:v/max(edge_n['all'],1) for k,v in edge_n.items() if k!='all'},contour_pixels=edge_n['all'],real_geometry=geom,normal=agg('normal'),luminance=agg('luminance'),wall_s=time.perf_counter()-tt);summ.append(r);print('RESULT',r,flush=True);del edges
 (O/'actual_geometry_conditioned_micro_receipt.json').write_text(json.dumps(dict(status='ACTUAL_PAID_GEOMETRY_CONDITIONAL_SOURCE_MICRO_DIAGNOSTIC',scope='Original paid contour fields and native source-minus-paid base residual. Native highpass sigma4 and local structure tensor sigma2, fixed stride4 and hidden contiguous center, adjacent true 3D edges classified separately, no quality/entropy claim. No independent evaluator access.',source_parser_SHA=sha(p0),profile_unwrap_SHA=sha(p1),summary=summ,chart_rows=rows),indent=2,allow_nan=False))
print('receipt',sha(O/'actual_geometry_conditioned_micro_receipt.json'),flush=True)
