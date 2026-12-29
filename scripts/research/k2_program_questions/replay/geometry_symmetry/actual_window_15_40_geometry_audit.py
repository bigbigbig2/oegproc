"""Source geometry only qualification for actual 15/40 shared window atlas, no source texture decoding."""
from pathlib import Path
import os,sys,itertools,json,hashlib
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import numpy as np,cv2
cv2.setNumThreads(2)
from scipy.spatial import cKDTree
ROOT=Path(r'D:\oegproc');sys.path.insert(0,str(ROOT/'src'))
from oegproc.gltf_io import UniversalGltfScene
from oegproc import paths
W=ROOT/'artifacts/tmp_probes/k2_three_questions_20261229/geometry_symmetry'
s=UniversalGltfScene(paths.BISTRO_GLTF_PATH)
def sha(f):
 with f.open('rb') as q:return hashlib.file_digest(q,'sha256').hexdigest()
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def raster(P):
 z=np.zeros((4096,4096),np.uint8)
 for f in P:
  # Source atlas repeats at boundary. Raster all relevant translated copies.
  for y in range(-1,2):
   for x in range(-1,2):
    q=f+np.array([x,y])
    if np.any(q.min(0)>1) or np.any(q.max(0)<0):continue
    cv2.fillConvexPoly(z,np.rint((q*4096-.5)*16).astype(np.int32),1,shift=4)
 return z.astype(bool)
all_uv=[];targets=[];others=[];results=[]
for mid,m in enumerate(s.gltf['meshes']):
 for q in m['primitives']:
  mi=q.get('material')
  if mi not in (15,40):continue
  p=s.read_primitive(mid,tangents=True);uv=s.material(mi).bindings['nm'].sampled_uv(p.uv_sets);x=p.position.astype('f8');tr=p.triangles;n=p.normal
  xx=x[tr];u=uv[tr].astype('f8');all_uv.extend(u.tolist());c=xx.mean(1);d=np.linalg.norm(np.ptp(x,axis=0));tree=cKDTree(c);i=np.arange(len(tr));k=min(8,len(tr));rows=[]
  A=u[:,1]-u[:,0];B=u[:,2]-u[:,0];ua=abs(A[:,0]*B[:,1]-A[:,1]*B[:,0])/2
  best=None
  for dim in range(3):
   axis=(x.min(0)[dim]+x.max(0)[dim])/2
   for it in range(3):
    cr=c.copy();cr[:,dim]=2*axis-cr[:,dim];_,inds=tree.query(cr,k=k,workers=2);xr=xx.copy();xr[:,:,dim]=2*axis-xr[:,:,dim]
    errs=np.full(len(tr), np.inf);dest=np.zeros(len(tr),int);order=np.zeros((len(tr),3),int)
    for j in range(k):
     for perm in itertools.permutations(range(3)):
      e=np.linalg.norm(xr-xx[inds[:,j]][:,perm],axis=-1).max(1)
      ok=e<errs;errs[ok]=e[ok];dest[ok]=inds[ok,j];order[ok]=perm
    if it<2:
     good=(errs/d<.0025)&(dest!=i)
     if good.any():
      e=(xx[:,:,dim]+np.take_along_axis(xx[dest,:,dim],order,axis=1))/2
      axis=np.median(e[good])
   reciproc=(dest[dest]==i)&(dest!=i)
   perm=np.take_along_axis(tr[dest],order,axis=1)
   g=norm(n[tr]);g[:,:,dim]*=-1
   ang=np.rad2deg(np.arccos(np.clip(np.sum(g*norm(n[perm]),axis=-1),-1,1))).max(1)
   # modulo UV for repeated sampling.
   sep=(uv[tr]-uv[perm]).astype('f8');sep-=np.rint(sep)
   uv_disp=np.linalg.norm(sep,axis=-1).max(1)*4096
   good=(errs/d<=5e-4)&reciproc&(ang<=2.)
   distinct=good&(uv_disp>1)
   fold=distinct&(c[:,dim]<axis)&(c[dest,dim]>axis)
   di=dest[fold]
   r=dict(axis=dim,plane=axis,rel_geom_threshold=5e-4,mirrored_physical_triangles=int(good.sum()),mirrored_uv_area_fraction=float(ua[good].sum()/ua.sum()),distinct_uv_triangles=int(distinct.sum()),distinct_uv_area_fraction=float(ua[distinct].sum()/ua.sum()),target_one_side_triangles=len(di),target_uv_area=float(ua[di].sum()))
   rows.append(r)
   if best is None or best[0]<r['target_uv_area']:best=(r['target_uv_area'],di,r)
  di=best[1];mask=np.zeros(len(tr),bool);mask[di]=True
  targets.extend(u[di].tolist());others.extend(u[~mask].tolist())
  hh=hashlib.sha256()
  for a in (x,tr,uv,n,p.tangent):hh.update(a.tobytes())
  results.append(dict(mesh=mid,mat=mi,source_geometry_data_sha=hh.hexdigest(),triangles=len(tr),source_uv_triangle_area=float(ua.sum()),axes=rows,optimistic_best_axis=best[2]))
A=raster(np.asarray(all_uv));B=raster(np.asarray(targets));C=raster(np.asarray(others))
# Exclusive candidate footprint can be removed only when no unmatched geometry / other meshes still sample it.
out=dict(actual_source_gltf_sha=sha(paths.BISTRO_GLTF_PATH),source_slot_group=[15,40],actual_meshes=results,total_triangles=sum(v['triangles'] for v in results),actual_rasterized_source_occupied_texels=int(A.sum()),actual_optimistic_target_union_texels=int(B.sum()),actual_target_still_used_elsewhere_texels=int((B&C).sum()),actual_exclusive_candidate_texels=int((B&~C).sum()),actual_fraction_exclusive=float((B&~C).sum()/A.sum()),scope='Actual original sampled UV and original source glTF geometric normal reflection. Optimistically chooses best Cartesian reflection per mesh; does not prove visual similarity, affine/codec/metadata fees, or topology/general symmetry beyond those candidates. Shared group geometry is audited as a whole so other meshes cannot double-count UV removal. No codec.')
(W/'actual_window_15_40_geometry_audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in out.items() if k!='actual_meshes'},indent=2))
for a in results: print(a['mesh'],a['optimistic_best_axis'])
