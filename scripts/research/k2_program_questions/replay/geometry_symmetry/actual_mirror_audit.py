"""Source-only mat8 geometric reflection/physical attribute correspondence qualification. No encoding or visual acceptance."""
from pathlib import Path
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import numpy as np, cv2, itertools, hashlib,json
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
cv2.setNumThreads(2)
ROOT=Path(r'D:\oegproc')
W=ROOT/'artifacts/tmp_probes/k2_three_questions_20261229/geometry_symmetry'
P=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat8'
s=np.load(P/'source_mesh20.npz')
x=s['position'].astype('f8'); uv=s['uv'].astype('f8'); n=s['normal'].astype('f8'); tangent=s['tangent'].astype('f8');t=s['triangles'];xx=x[t];c=xx.mean(1);diag=np.linalg.norm(np.ptp(x,axis=0));tree=cKDTree(c)
area=np.linalg.norm(np.cross(xx[:,1]-xx[:,0],xx[:,2]-xx[:,0]),axis=1)/2
u=uv[t]; aa=u[:,1]-u[:,0];bb=u[:,2]-u[:,0];ua=abs(aa[:,0]*bb[:,1]-aa[:,1]*bb[:,0])/2
def sha(f):
 with f.open('rb') as q:return hashlib.file_digest(q,'sha256').hexdigest()
def norm(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-15)
def quant(a,w):
 idx=np.argsort(a);v=a[idx];cw=np.cumsum(w[idx]);return np.interp(np.array([0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1])*cw[-1],cw,v).tolist()
axis=(x.min(0)[0]+x.max(0)[0])/2
for it in range(3):
 cr=c.copy();cr[:,0]=2*axis-cr[:,0];ds,inds=tree.query(cr,k=8,workers=2);xr=xx.copy();xr[:,:,0]=2*axis-xr[:,:,0]
 errors=np.full(len(t), np.inf);dest=np.zeros(len(t),int);order=np.zeros((len(t),3),int)
 for k in range(8):
  for perm in itertools.permutations(range(3)):
   e=np.linalg.norm(xr-xx[inds[:,k]][:,perm],axis=-1).max(1)
   ok=e<errors;errors[ok]=e[ok];dest[ok]=inds[ok,k];order[ok]=perm
 if it<2:
  e=(xx[:,:,0]+np.take_along_axis(xx[dest,:,0],order,axis=1))/2
  good=(errors/diag<.0025)&(dest!=np.arange(len(t)))
  axis=np.median(e[good])
count=len(t);i=np.arange(count);reciprocal=(dest[dest]==i)&(dest!=i)
perm=np.take_along_axis(t[dest],order,axis=1)
geom_mirror=norm(n[t]);geom_mirror[:,:,0]*=-1
geom_ang=np.rad2deg(np.arccos(np.clip(np.sum(geom_mirror*norm(n[perm]),axis=-1),-1,1))).max(1)
uv_offset=np.linalg.norm(uv[t]-uv[perm],axis=-1).max(1)*4096
thresholds=[]
for l in (1e-7,1e-6,1e-5,1e-4,5e-4,1e-3,2.5e-3):
 b=(errors/diag<=l)&reciprocal
 thresholds.append(dict(max_bbox_relative=l,triangles=int(b.sum()),actual_surface_area_fraction=float(area[b].sum()/area.sum()),actual_uv_triangle_area_fraction=float(ua[b].sum()/ua.sum()),physical_source_distinct_uv_fraction=float(ua[b&(uv_offset>1)].sum()/ua.sum()),normal_deg_uv_weighted_quantile=quant(geom_ang[b],ua[b]),max_uv_texel_distance_quantile=quant(uv_offset[b],ua[b])))
# actual mesh vertex connectivity, original UV split can separate true charts. Affine fit only on reciprocal near-exact geom with physical normal agreement.
r=np.concatenate([t[:,0],t[:,1],t[:,2]]);q=np.concatenate([t[:,1],t[:,2],t[:,0]])
_,chart=connected_components(coo_matrix((np.ones(len(r),np.uint8),(r,q)),shape=(len(x),len(x))).tocsr(),directed=False)
assert np.all(chart[t]==chart[t][:,0,None]); tc=chart[t[:,0]]
good=(errors/diag<=5.e-4)&reciprocal&(geom_ang<=2.)&(uv_offset>1)
fold=(c[:,0]<axis)&(c[dest,0]>axis);pairs=np.column_stack([tc[fold&good],tc[dest[fold&good]]]); ids=np.where(fold&good)[0]
groups=[]
for a,b in np.unique(pairs,axis=0):
 sel=ids[(tc[ids]==a)&(tc[dest[ids]]==b)]
 A=uv[t[sel]].reshape(-1,2);B=uv[perm[sel]].reshape(-1,2)
 X=np.column_stack([A,np.ones(len(A))]);z=np.linalg.lstsq(X,B,rcond=None)[0];e=np.linalg.norm(X@z-B,axis=-1)*4096
 groups.append(dict(source_chart=int(a),dest_chart=int(b),tri=int(len(sel)),both_uv_area=float(ua[sel].sum()+ua[dest[sel]].sum()),affine=z.tolist(),max_uv_residual_pixels=float(e.max()),p95_uv_residual_pixels=float(np.quantile(e,.95))))
groups.sort(key=lambda x:x['both_uv_area'],reverse=True)
# all matched exact reciprocal triangle samples weighted by source UV area: deterministic 4 inside points, no visual Judge access
bary=np.array([[1/3,1/3,1/3],[.7,.15,.15],[.15,.7,.15],[.15,.15,.7]])
I=np.where(good&fold)[0];w=np.repeat(ua[I],4)
def interp(a,tr):
 return np.einsum('kij,bi->kbj',a[tr],bary).reshape(-1,a.shape[1])
U=interp(uv,t[I]);V=interp(uv,perm[I])
def basis(tr):
 N=norm(interp(n,tr));T=interp(tangent[:,:3],tr);T=norm(T-N*np.sum(N*T,axis=1,keepdims=True));sign=np.sign(interp(tangent[:,3:],tr)); B=np.cross(N,T)*sign
 return T,B,N
T,B,N=basis(t[I]);T2,B2,N2=basis(perm[I])
# actual source uint16 stored canonical UV orientation consistent with blender renderer texture flip
def sample(im,uv):
 wh=np.array([im.shape[1],im.shape[0]],dtype='f8');p=(uv*wh-.5).astype('f4');out=[]
 for i in range(0,len(p),20000):
  x,y=p[i:i+20000].T
  out.append(cv2.remap(im,x[:,None],y[:,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[:,0])
 return np.concatenate(out).astype('f8')/np.iinfo(im.dtype).max
att={}
for f in ('normal','color','arm'):
 im=cv2.imread(str(P/f'source_{f}.png'),cv2.IMREAD_UNCHANGED)[:,:,::-1].copy()
 p=sample(im,U);q=sample(im,V);del im
 if f=='normal':
  p=norm(p*2-1);q=norm(q*2-1)
  a=norm(T*p[:,:1]+B*p[:,1:2]+N*p[:,2:]);b=norm(T2*q[:,:1]+B2*q[:,1:2]+N2*q[:,2:]);a[:,0]*=-1
  err=np.rad2deg(np.arccos(np.clip(np.sum(a*b,axis=1),-1,1)))
  geom=N.copy();geom[:,0]*=-1
  dev=np.rad2deg(np.arccos(np.clip(np.sum(a*geom,axis=1),-1,1)))
  att[f]=dict(world_mirrored_normal_angle_deg_uv_weighted=quant(err,w),source_relief_deviation_from_base_deg_uv_weighted=quant(dev,w),weighted_RMS_mirror_normal_angle=float(np.sqrt(np.average(err**2,weights=w))),actual_samples=len(err))
 else:
  err=np.abs(p-q);att[f]=dict(channel_names=['R','G','B'] if f=='color' else ['AO','roughness','metallic'],weighted_abs_mean=np.average(err,axis=0,weights=w).tolist(),weighted_abs_quantile_per_channel=[quant(err[:,k],w) for k in range(3)],actual_samples=len(err))
# actual raw compact records for geometry-reuse mapping, not codec claim: one reflected affine per qualified chart pair
valid=[v for v in groups if v['max_uv_residual_pixels']<=.5]
import zstandard as zstd,struct
data=struct.pack('<8sI',b'OEGSYM01',len(valid))
for v in valid:data+=struct.pack('<HH6f',v['source_chart'],v['dest_chart'],*np.asarray(v['affine']).reshape(-1).tolist())
compressed=zstd.ZstdCompressor(level=12).compress(data);(W/'actual_affine_records_only.zst').write_bytes(compressed)
# Conservative integer raster estimate of actual exclusive texel footprint, not summed triangle areas.
def raster(ids):
 z=np.zeros((4096,4096),np.uint8)
 P=np.rint((uv[t[ids]]*4096-.5)*16).astype(np.int32)
 for tri in P:cv2.fillConvexPoly(z,tri,1,shift=4)
 return z.astype(bool)
di=dest[I];di_mask=np.zeros(count,bool);di_mask[di]=True
dmap=raster(di);other=raster(i[~di_mask]);srcmap=raster(I);occ=dmap|other
raster_diag=dict(actual_occupied_texels=int(occ.sum()),actual_target_matched_texels=int(dmap.sum()),actual_target_exclusive_texels=int((dmap&~other).sum()),actual_target_overlap_other_geometry_texels=int((dmap&other).sum()),actual_target_overlap_donor_texels=int((dmap&srcmap).sum()),target_exclusive_fraction_of_occupied=float((dmap&~other).sum()/occ.sum()))
out=dict(rasterized_unique_uv=raster_diag,source_mesh_sha=sha(P/'source_mesh20.npz'),source_texture_sha={f:sha(P/f'source_{f}.png') for f in ('normal','color','arm')},source_triangles=count,source_uv_triangle_area_sum=float(ua.sum()),source_geometric_bbox_diag=float(diag),actual_x_mirror_plane=axis,quantiles='0,1,5,10,25,50,75,90,95,99,100%',geometry_thresholds=thresholds,strict_normal_and_distinct_uv_fraction=float(ua[good].sum()/ua.sum()),strict_fold_destination_removable_uv_fraction=float(ua[dest[I]].sum()/ua.sum()),chart_count=int(len(set(chart))),chart_pair_count=len(groups),actual_affine_pairs_with_maxhalf_texel=len(valid),actual_affine_pair_mapped_uv_fraction_both=float(sum(v['both_uv_area'] for v in valid)/ua.sum()),actual_affine_records_B=len(compressed),actual_affine_records_uncompressed_B=len(data),source_only_attributes=att,groups=groups,scope='Source only on exact geometry matched triangles, conservative single reflection, no texture encoded nor runtime chart IDs, page indices or mapping coverage charged; no visual acceptance/scene credit.')
(W/'actual_mirror_audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in out.items() if k!='groups'},indent=2))
print('top groups',groups[:5])
