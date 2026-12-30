"""Actual author paired linear-RGB color field qualification on true raw DDS.
Balanced two-observation PCA/SVD as shared physical color layers; no independent visual feedback."""
from pathlib import Path
import sys,os,ctypes,json,hashlib
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
import numpy as np,cv2
from PIL import Image
R=Path(r'D:\oegproc');T=R/'artifacts/tmp_probes';W=T/'k2_scene_author_color_layers_20261230';BASE=T/'k2_scene_heterogeneous_basis_20261229/final_four_groups';N=4096;K=512
cv2.setNumThreads(2)
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def J(p):return json.loads(Path(p).read_text('utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False),'utf8')
def srgb(x):return np.where(x<=.0031308,x*12.92,1.055*np.maximum(x,0)**(1/2.4)-.055)
c=np.arange(256,dtype=np.float32)/255.;LUT=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4).astype('f4')
def get_raw():
 g=J(R/'datasets/bistro/bistro.gltf');a=[];refs=[]
 for i in (13,89):
  p=R/'datasets/bistro'/g['images'][i]['uri'];r=J(BASE/f'slots/im_{i:03d}.json');assert sha(p)==r['actual_original_source_SHA']
  with Image.open(p) as im:assert im.size==(N,N);x=np.asarray(im.convert('RGB')).copy()
  a.append(x);refs.append(dict(slot=i,path=str(p),sha256=sha(p),native_shape=list(x.shape),old_source_B=r['actual_old_slot_B'],current_packet_B=r['actual_total_B']))
 return a,refs
def tiles(a,split):
 for y in range(0,N,K):
  for x in range(0,N,K):
   if ((y//K+x//K)%2==0)!= (split=='train'):continue
   yield y,x,np.concatenate([LUT[z[y:y+K,x:x+K]] for z in a],-1)
def main():
 a,refs=get_raw();reg=dict(source_refs=refs,actual_current_group_private_B=257217,source_training='checkerboard 32 true512 tiles, other32 held source diagnostic',linear_domain='original sRGB transfer, no alpha or normal transformed',source_weighting='equalize each observation total variance',rank_candidates=[1,2],scope='Actual source only paired variant factor model, no pixel or visual acceptance gate. Fixed native tiles, no source-free texture candidate until true capacity signal. Source source-only whole paired images legal offline; decoder pays factors/matrix/headers.')
 dump(W/'preregister_geometry.json',reg)
 n=0;sumv=np.zeros(6,'f8');gram=np.zeros((6,6),'f8')
 for _,_,z in tiles(a,'train'):
  z=z.reshape(-1,6).astype('f8');sumv+=z.sum(0);gram+=z.T@z;n+=len(z)
 mu=sumv/n;cov=gram/n-np.outer(mu,mu);weight=np.repeat([1/np.sqrt(np.trace(cov[:3,:3])),1/np.sqrt(np.trace(cov[3:,3:]))],3);cw=cov*weight[:,None]*weight[None,:]
 eig,V=np.linalg.eigh(cw);ix=np.argsort(eig)[::-1];eig=eig[ix];V=V[:,ix];B=V/weight[:,None]
 out=[]
 for rank in (1,2):
  SSE=np.zeros(6,'f8');SST=np.zeros(6,'f8');MAE=np.zeros(6,'f8');sq=np.zeros((2,3),'f8');gs=np.zeros((2,3),'f8');cmin=np.full(rank,np.inf);cmax=np.full(rank,-np.inf);p99=[]
  for part in ('train','heldout'):
   for y,x,z in tiles(a,part):
    f=((z-mu)*weight)@V[:,:rank];cmin=np.minimum(cmin,f.min((0,1)));cmax=np.maximum(cmax,f.max((0,1)))
    if part!='heldout':continue
    p=np.clip(mu+f@B[:,:rank].T,0,1);e=z-p;SSE+=(e*e).sum((0,1));SST+=((z-mu)**2).sum((0,1));MAE+=np.abs(srgb(z)-srgb(p)).sum((0,1))
    for ax in (0,1):
     d=np.diff(z,axis=ax);g=np.diff(p,axis=ax);sq[ax]+=(d[:,:,:3]**2).sum((0,1));gs[ax]+=(g[:,:,:3]**2).sum((0,1))
  out.append(dict(rank=rank,heldout_R2=(1-SSE/np.maximum(1e-12,SST)).tolist(),heldout_R2_per_observation=[1-float(SSE[:3].sum()/SST[:3].sum()),1-float(SSE[3:].sum()/SST[3:].sum())],actual_heldout_srgb_MAE_code=(MAE/n*255).tolist(),latent_min=cmin.tolist(),latent_max=cmax.tolist(),basis=B[:,:rank].tolist(),encoder_basis=V[:,:rank].tolist()))
 rec=dict(preregister_SHA=sha(W/'preregister_geometry.json'),actual_train_pixels=n,actual_heldout_pixels=n,mean=mu.tolist(),weight=weight.tolist(),eig=eig.tolist(),balanced_explained_cumulative=(np.cumsum(eig)/eig.sum()).tolist(),actual_raw_linear_cross_correlation=(cov/np.sqrt(np.maximum(1e-20,np.diag(cov)[:,None]*np.diag(cov)[None,:]))).tolist(),rank_results=out)
 dump(W/'actual_author_color_capacity.json',rec);print(json.dumps(rec,indent=2),flush=True)
if __name__=='__main__':main()
