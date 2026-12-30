from pathlib import Path
import os,json,hashlib,sys
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import numpy as np,cv2
ROOT=Path(r'D:\oegproc'); W=ROOT/'artifacts/tmp_probes/k2_scene_mask_sparse_atlas_20261230'; S=ROOT/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source'; OLD=ROOT/'artifacts/tmp_probes/k2_scene_adaptive_ironwork_20261229'
cv2.setNumThreads(2)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def obj(p):return json.loads(p.read_text('utf8'))
def component(role,path):
 p=Path(path);return dict(role=role,path=str(p),B=p.stat().st_size,sha256=sha(p))
def main():
 raw=OLD/'source_transparent_direct';oldcat=obj(raw/'recipe_ironwork_raw.json')
 j=obj(ROOT/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/actual_late_competitive_evidence_catalog.json')
 oldrecipe=next(q for q in j['actual_alternatives'] if q['id']==oldcat['id'])
 refs=[x for x in oldrecipe['components'] if x['role'].startswith('reference_')]
 for x in refs:assert sha(Path(x['path']))==x['sha256'] and Path(x['path']).stat().st_size==x['B']
 refs.append(component('reference_sparse_mask_atlas.py',ROOT/'scripts/research/k2_scene_mask_sparse_atlas/actual_sparse_mask_atlas.py'))
 recipes=[]
 for cap in [120000,240000]:
  D=W/f'cap{cap}';r=obj(D/'receipt.json');d=obj(D/'decode_receipt.json');assert d['actual_packet_receipt_SHA']==sha(D/'receipt.json')
  c=[component(k,D/k) for k in ['exact_mask.oegirbt','group.oegirg','rough.oegirs','normal.oegirsa']]
  assert sum(x['B'] for x in c)==r['actual_private_B'];n=Path(d['native_paths']['15']);assert sha(n)==d['native_sha']
  recipes.append(dict(id=f'SC_AF_IRONWORK_15_40_MASK_SPARSE_NATIVE_ATLAS_{cap}',decoder='actual_sparse_mask_atlas.py:SparseReceiver(folder).page(mi,x,y)',groups=[15],materials=[15,40],slots=[79,81],components=c+refs,source_score=None,scope='Actual original exact binary mask-derived 512 independent sparse native block atlas; all required original runtime source references paid, complete native9 canonical u8, M0 only. No visual certification.',actual_private_B=r['actual_private_B'],actual_complete_recipe_B=sum(x['B'] for x in c+refs),actual_native_paths=d['native_paths'],actual_native_SHA=d['native_sha'],actual_packet_receipt_SHA=sha(D/'receipt.json'),actual_native_receipt_SHA=sha(D/'decode_receipt.json')))
 out=dict(status='ACTUAL_COMPLETE_TWO_NATIVE_MASK_ATLAS_COMPETITORS',actual_alternatives=recipes,scope='Exact real component accounting; original reference code shared by SHA and counted once only by scene container. No original input texture/geometry in decoder. Recipe candidates for source-only selector; no visual acceptance.')
 p=W/'actual_new_candidate_recipes.json';p.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8',newline='\n');print('RECIPES',sha(p),[(q['id'],q['actual_private_B'],q['actual_complete_recipe_B']) for q in recipes],flush=True)
 # Source-only explicit box filtering diagnostic on actual canonical source, not product Mip.
 def pyramid(a,n,levels=(1,2,3,4)):
  # Area-average alpha and weighted signed XY first and second moments; full actual native grid.
  out={};h,w=a.shape
  for lev in levels:
   f=1<<lev;size=(w//f,h//f);avg=lambda q:cv2.resize(q,size,interpolation=cv2.INTER_AREA)
   a0=avg(a);den=np.maximum(a0,1e-8)
   mean=np.stack([avg(a*n[:,:,k])/den for k in range(2)],-1)
   z=np.stack([avg(a*n[:,:,0]*n[:,:,0])/den,avg(a*n[:,:,0]*n[:,:,1])/den,avg(a*n[:,:,1]*n[:,:,1])/den],-1)
   v=z-np.stack([mean[:,:,0]**2,mean[:,:,0]*mean[:,:,1],mean[:,:,1]**2],-1)
   out[lev]=(a0,mean,v)
  return out
 ds=[]
 for mi in (15,40):
  s=np.load(S/f'mat_{mi:03}.npy',mmap_mode='r');assert s.dtype==np.float32 and s.shape==(4096,4096,9);ref=pyramid(np.ascontiguousarray(s[:,:,8]),np.ascontiguousarray(s[:,:,3:5]));refsha=sha(S/f'mat_{mi:03}.npy')
  for rec in recipes:
   p=Path(rec['actual_native_paths'][str(mi)]);n=np.load(p,mmap_mode='r');assert n.dtype==np.uint8 and n.shape==s.shape;v=pyramid(n[:,:,8].astype('f4')/255,n[:,:,3:5].astype('f4')*(2/255)-1);rows=[]
   for k,(a,mu,cov) in ref.items():
    b,x,y=v[k];den=max(1e-8,float(a.sum()))
    rows.append(dict(level=k,resolution=a.shape[0],alpha_mean_absolute=float(np.mean(np.abs(a-b))),alpha_source_mean=float(a.mean()),alpha_candidate_mean=float(b.mean()),source_alpha_weighted_mean_normal_xy_absolute=float((np.abs(mu-x)*a[:,:,None]).sum()/(2*den)),source_alpha_weighted_covariance_xy_absolute=float((np.abs(cov-y)*a[:,:,None]).sum()/(3*den))))
   ds.append(dict(mi=mi,source_sha=refsha,actual_native_sha=rec['actual_native_SHA'],candidate=rec['id'],actual_levels=rows))
   print('MIP SOURCE DIAGNOSTIC',mi,rec['actual_private_B'],rows[-1],flush=True)
 p=W/'actual_mip_source_diagnostic.json';p.write_text(json.dumps(dict(status='ACTUAL_NATIVE_ALPHA_AND_MOMENTS_BOX_DIAGNOSTIC',rows=ds,scope='Actual alpha-weighted NxNy first/second moment and source alpha area filter at Mip1-4; not product LEAN or BC or independent visual pass. Source is encoder-only physical reference. No visual threshold or independent coordinates.'),indent=2)+'\n',encoding='utf8',newline='\n');print('MIP_RECEIPT',sha(p),flush=True)
if __name__=='__main__':main()
