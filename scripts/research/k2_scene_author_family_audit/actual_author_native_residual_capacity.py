"""Actual native author-domain conditional residual byte capacities; no visual Judge.
Active raw slot pairs and true unused clean author variants are accounted separately.
"""
from pathlib import Path
import os,sys,json,hashlib,struct,io,time,ctypes
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1')
import numpy as np,cv2,zstandard as zstd
from PIL import Image,features
R=Path(r'D:\oegproc');W=R/'artifacts/tmp_probes/k2_scene_author_family_audit_20261230'
sys.path.insert(0,str(R/'artifacts/tmp_probes/k2_scene_adaptive_ironwork_20261229'));from independent_ironwork_receiver import encode_j2k,decode_j2k,cod_info
cv2.setNumThreads(2);ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
Z=zstd.ZstdCompressor(level=7);ZD=zstd.ZstdDecompressor()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,o):p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def read(r):
 assert sha(Path(r['path']))==r['source_file_SHA']
 with Image.open(r['path']) as im:a=np.asarray(im.convert('RGBA')).copy()
 return a[:,:,[0,1,3]] if r['role']=='normal' else a[:,:,:3] if r['role']=='specular' else a
def metadata(a,b,params,form):
 # Actual private binary header (no free binding/transform): these diagnostics use raw same-phase/identity only.
 return struct.pack('<8sHHBBii',b'OEGAUD01',a.shape[1],a.shape[0],a.shape[2],form,a.shape[2]*2,0)+np.asarray(params,dtype='<f4').tobytes()+struct.pack('<I',b.size)
def predict(a,params):return np.rint(np.clip(a.astype('f4')*params[:,0]+params[:,1],0,255)).astype('u1')
def fit(a,b):
 # fixed source-only affine fit on native grid, no independent truth.
 x=a[::16,::16].reshape(-1,a.shape[2]).astype('f4');y=b[::16,::16].reshape(-1,b.shape[2]).astype('f4');p=[]
 for c in range(a.shape[2]):
  if x[:,c].std()<=1e-6:z=[0,float(y[:,c].mean())]
  else:z=np.linalg.lstsq(np.stack([x[:,c],np.ones(len(x),np.float32)],1),y[:,c],rcond=None)[0].tolist()
  p.append(z)
 return np.asarray(p,np.float32)
def exact_pair(a,b):
 p=fit(a,b);pred=predict(a,p);diff=(b.astype('i2')-pred.astype('i2'));res=(b-pred).astype('u1');x=Z.compress(a.tobytes());y=Z.compress(b.tobytes());z=Z.compress(res.tobytes());direct=metadata(a,b,[],0)+struct.pack('<II',len(x),len(y))+x+y;joint=metadata(a,b,p,1)+struct.pack('<II',len(x),len(z))+x+z
 # Actual complete lossless reconstruction with independently parsed predictor and paid base, modulo arithmetic.
 aa=np.frombuffer(ZD.decompress(x),np.uint8).reshape(a.shape);dd=np.frombuffer(ZD.decompress(z),np.uint8).reshape(b.shape);out=(predict(aa,p)+dd).astype('u1');assert np.array_equal(out,b)
 absd=np.abs(diff.astype('f4'));std=b.astype('f4').std((0,1));cen=b.astype('f4')-b.astype('f4').mean((0,1));tot=np.sum(cen*cen,axis=(0,1),dtype='f8');vr=1-np.sum(diff.astype('f4')**2,axis=(0,1),dtype='f8')/np.maximum(tot,1e-8)
 return dict(direct_both_B=len(direct),joint_both_B=len(joint),anchor_exact_Zstd_B=len(x),target_exact_Zstd_B=len(y),target_conditional_exact_residual_Zstd_B=len(z),joint_extra_header_B=len(joint)-len(x)-len(z),actual_exact_joint_SHA=hashlib.sha256(joint).hexdigest(),actual_exact_independent_native_equal=True,params=p.tolist(),actual_raw_component_exact_equal_fraction=[float((a[:,:,i]==b[:,:,i]).mean()) for i in range(a.shape[2])],actual_predictor_residual_mean_abs=absd.mean((0,1)).tolist(),actual_predictor_residual_R2=vr.tolist(),raw_pixels_with_any_delta_gt_5=float((np.max(absd,axis=2)>5).mean()),raw_pixels_with_any_delta_gt_20=float((np.max(absd,axis=2)>20).mean()),source_actual_anchor_required_not_free=True)
def lossy_metal(a,b):
 # Fixed 25k target per raw normal XY source (two normals, not complete material), 12.5k residual.
 # Original exact gloss Zstd streams are accounted and reported, not free.
 xy=a[:,:,:2].copy();zt=b[:,:,:2].copy();ca=encode_j2k(xy,xy.nbytes/25000);cb=encode_j2k(zt,zt.nbytes/25000);ra=decode_j2k(ca,*xy.shape[:2]);rb=decode_j2k(cb,*zt.shape[:2]);p=fit(ra,zt);pred=predict(ra,p);res=(zt.astype('f4')-pred.astype('f4'));scale=np.maximum(np.max(np.abs(res),axis=(0,1)),1).astype('f4');u=np.rint(np.clip(res/scale,-1,1)*127+128).astype('u1');cr=encode_j2k(u,u.nbytes/12500);rr=decode_j2k(cr,*zt.shape[:2]);v=np.rint(np.clip(pred+(rr.astype('f4')-128)*scale/127,0,255)).astype('u1')
 ga=Z.compress(a[:,:,2].tobytes());gb=Z.compress(b[:,:,2].tobytes());gd=Z.compress((b[:,:,2]-a[:,:,2]).astype('u1').tobytes());assert np.array_equal((a[:,:,2]+np.frombuffer(ZD.decompress(gd),np.uint8).reshape(a.shape[:2])).astype('u1'),b[:,:,2]);h0=metadata(xy,zt,[],0);h1=metadata(xy,zt,p,1)+scale.tobytes()
 direct=h0+struct.pack('<IIII',len(ca),len(cb),len(ga),len(gb))+ca+cb+ga+gb;joint=h1+struct.pack('<IIII',len(ca),len(cr),len(ga),len(gd))+ca+cr+ga+gd
 e=lambda p:float(np.mean((p.astype('f4')-zt.astype('f4'))**2))
 return dict(actual_direct_B=len(direct),actual_joint_B=len(joint),actual_direct_XY_B=[len(ca),len(cb)],actual_joint_XY_B=[len(ca),len(cr)],actual_gloss_direct_exact_B=[len(ga),len(gb)],actual_gloss_joint_exact_B=[len(ga),len(gd)],actual_direct_target_source_XY_MSE_code=e(rb),actual_joint_target_source_XY_MSE_code=e(v),actual_anchor_XY_MSE_code=float(np.mean((ra.astype('f4')-xy.astype('f4'))**2)),actual_original_OpenJPEG_ratio_only_fixed=[xy.nbytes/25000,zt.nbytes/25000,u.nbytes/12500],actual_joint_source_stream_SHA=hashlib.sha256(joint).hexdigest(),actual_numeric_decode_shape=list(v.shape),scope='Actual two raw normal slots and exact raw gloss only; required bindings, diffuse and runtime not included. Source-side numerical capacity, not a visual or product pass.')
def main():
 a=json.loads((W/'actual_author_family_raw_audit.json').read_text('utf8'));idx={r['id']:r for r in a['source_rows']}
 def unused(slot):
  r=next(q for q in a['pairs'] if q['a']==slot and not q['b_active'] and q['status']=='ACTUAL_D4_PHASE_ALIGNMENT')
  return r['b']
 pairs=[('slot229','slot517'),('slot67','slot237'),('slot179','slot241'),('slot177','slot239'),('slot83','slot119'),('slot27','slot109'),('slot69','slot239')]
 # Real author clean source a -> active b or b -> active a, all actual counterpart DDS, never free.
 for s in ['slot571','slot573','slot567','slot569','slot191','slot193','slot195','slot197','slot31']:pairs.append((unused(s),s))
 pr=dict(raw_audit_SHA=sha(W/'actual_author_family_raw_audit.json'),fixed_pairs=pairs,method='Full native actual author raw used channels; direct exact Zstd7 vs conditional integer modulo residual Zstd7 using original source-only diagonal affine float32 params paid, no source alignment beyond actual same phase; exact joint inverse byte equality. For true active metal pair only, original OpenJPEG MCT0 two raw normal source slots fixed25k each vs residual12.5k and actual exact alpha Zstd/metadata. No evaluation or param scan. All unused bases must pay their bytes.')
 dump(W/'native_residual_preregister.json',pr);out=[];t=time.perf_counter()
 for x,y in pairs:
  ra,rb=idx[x],idx[y];a0,b0=read(ra),read(rb)
  if a0.shape!=b0.shape:
   out.append(dict(a=x,b=y,status='different_native_shape_no_joint',a_shape=list(a0.shape),b_shape=list(b0.shape)));continue
  e=exact_pair(a0,b0);q=dict(a=x,b=y,a_active=ra['active'],b_active=rb['active'],a_group=ra['group'],b_group=rb['group'],a_old_B=ra['actual_source_slot_old_B'],b_old_B=rb['actual_source_slot_old_B'],actual_native_shape=list(a0.shape),role=ra['role'],actual_a_raw_SHA=ra['source_file_SHA'],actual_b_raw_SHA=rb['source_file_SHA'],**e)
  if x=='slot229' and y=='slot517':q['actual_fixed_lossy_numeric_diagnostic']=lossy_metal(a0,b0)
  out.append(q);print('NATIVE EXACT',x,y,'direct target',e['target_exact_Zstd_B'],'base',e['anchor_exact_Zstd_B'],'resid',e['target_conditional_exact_residual_Zstd_B'],'active anchor',ra['active'],'R2',np.round(e['actual_predictor_residual_R2'],4).tolist(),flush=True)
  dump(W/'partial_actual_native_residual.json',out)
 dump(W/'actual_author_native_residual_capacity.json',dict(status='ACTUAL_NATIVE_RAW_AUTHOR_CONDITIONAL_CAPACITY',preregister_SHA=sha(W/'native_residual_preregister.json'),actual_rows=out,seconds=time.perf_counter()-t,scope='Actual whole raw native source numerical codec bytes and exact inverse. No visual pass, no candidate decoder, unused anchor always separately charged. Direct/predictor comparison is source diagnostic not target scene M0.'))
 print('DONE',sha(W/'actual_author_native_residual_capacity.json'),flush=True)
if __name__=='__main__':main()
