"""One fixed rank-4 PCA profile-only capacity probe; no source texture or native residual reads."""
from actual_variable_profile import *
from sklearn.decomposition import PCA
import sklearn
RANK=4;WIDTH=34;MAGIC=b"OEGPCA01";HEAD=struct.Struct("<8sII32sI")
def quantize_basis(pca):
 return pca.mean_.astype("<f2"),pca.components_.astype("<f2")
def encode(x,m,u,geometry):
 # Fit against actual quantized decoder basis, not high precision training basis.
 mf=m.astype("f4");uf=u.astype("f4")
 coeff=np.linalg.lstsq(uf.T,(x-mf).T,rcond=None)[0].T
 scale=np.maximum(np.max(np.abs(coeff),axis=0)/127,1e-8).astype("<f2")
 scale=np.maximum(scale,np.float16(2**-24))
 q=np.rint(np.clip(coeff/scale.astype("f4"),-127,127)).astype("i1")
 side=m.tobytes()+u.tobytes()+scale.tobytes()
 z=Z.compress(q.tobytes());body=HEAD.pack(MAGIC,len(x),RANK,hashlib.sha256(geometry).digest(),len(z))+side+z
 return body+struct.pack("<I",zlib.crc32(body)),dict(mean_B=m.nbytes,basis_B=u.nbytes,scales_B=scale.nbytes,coeff_B=len(z),header_crc_B=HEAD.size+4)
def decode(data,geometry):
 magic,n,k,g,z=HEAD.unpack_from(data);assert magic==MAGIC and k==RANK and g==hashlib.sha256(geometry).digest() and zlib.crc32(data[:-4])==struct.unpack_from("<I",data,len(data)-4)[0]
 paths=decode_packet(geometry);assert n==sum(len(knots(p)) for p in paths)
 off=HEAD.size;m=np.frombuffer(data,dtype="<f2",count=WIDTH,offset=off).astype("f4");off+=2*WIDTH
 u=np.frombuffer(data,dtype="<f2",count=WIDTH*k,offset=off).reshape(k,WIDTH).astype("f4");off+=2*WIDTH*k
 scale=np.frombuffer(data,dtype="<f2",count=k,offset=off).astype("f4");off+=2*k
 assert len(data)==off+z+4
 q=np.frombuffer(ZD.decompress(data[off:-4],max_output_size=n*k),dtype="i1").reshape(n,k)
 return q.astype("f4")*scale @ u+m
def metrics(x,y):
 e=x-y
 return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(np.abs(e))),max_abs=float(np.max(np.abs(e))),residual_energy_fraction=float(np.sum(e*e,dtype=np.float64)/max(np.sum(x*x,dtype=np.float64),1e-20)),within_original_q4_halfstep_fraction=float(np.mean(np.abs(e)<=1/32)),tangent_rmse=float(np.sqrt(np.mean(e[:,::2]**2))),transverse_rmse=float(np.sqrt(np.mean(e[:,1::2]**2))))
def main():
 dump(OUT/"fixed_profile_manifold_preregister.json",dict(source=[5,202],rank=RANK,method="One rank fixed before executing. Physical width/amplitude/offset/asymmetry motivate four latent degrees, not assumed PCA semantic axes. Original paid Q4 local cross-section coefficient matrices extracted from actual previous seam packet. Whole paths odd train/even holdout; heldout latents actually fitted and paid, not predicted from geometry; all-data fit only an optimistic capacity lower-error diagnostic. Original quantized coefficient exact reconstruction vs PCA deviation; unquantized target not stored, no total optical quality conclusion. One actual PCA packet per source uses train basis f16, mean f16, Q8 coefficients, all scale/CRC/geometry digest. No 4K residual rerun, no source read.",sklearn=sklearn.__version__))
 results={}
 for m in (5,202):
  dest=OUT/f"mat{m}";old=dest/"seam_variable.oegsp";data=old.read_bytes();oldr=json.loads((dest/"actual_variable_normal_capacity.json").read_text())["seam"];assert sha(old)==oldr["SHA"]
  magic,mid,n,*sizes=H.unpack_from(data);assert magic==b"OEGSPHY1" and mid==m and n==4096 and zlib.crc32(data[:-4])==struct.unpack_from("<I",data,len(data)-4)[0]
  off=H.size;parts=[]
  for size in sizes:parts.append(data[off:off+size]);off+=size
  cb,g,b,xb,yb=parts
  assert len(b)==oldr["profile_B"] and g==(dest/"actual_geometry.oegseam").read_bytes()
  paths=decode_packet(g);profiles=unpack_profiles(paths,b)
  original=np.concatenate(profiles).reshape(-1,WIDTH)
  path_ids=np.repeat(np.arange(len(paths)),[len(p) for p in profiles]);train=path_ids%2==1;hold=~train
  model=PCA(n_components=RANK,svd_solver="full").fit(original[train])
  mm,uu=quantize_basis(model)
  pkt,parts=encode(original,mm,uu,g)
  profilepath=dest/"actual_rank4_profile.oegpca";profilepath.write_bytes(pkt)
  rec=decode(profilepath.read_bytes(),g)
  # All-data optimum (unquantized, not paid result): science-only upper capacity benchmark.
  opt=PCA(n_components=RANK,svd_solver="full").fit(original);oracle=opt.inverse_transform(opt.transform(original))
  # One spectrum calculation as necessary capacity; no new codec rank sweep.
  eig=np.linalg.svd(original[train]-original[train].mean(0),compute_uv=False)**2
  outcome=dict(material=m,actual_seam_packet_SHA=sha(old),actual_geometry_SHA=hashlib.sha256(g).hexdigest(),old_profile_B=len(b),profile_rows=len(original),paths=len(paths),train_paths=int(np.unique(path_ids[train]).size),heldout_paths=int(np.unique(path_ids[hold]).size),train_rows=int(train.sum()),heldout_rows=int(hold.sum()),paid_rank4_profile_B=len(pkt),paid_rank4_profile_SHA=sha(profilepath),real_reduction_ratio=len(b)/len(pkt),parts=parts,rank4_explained_centered_train_fraction=float(eig[:4].sum()/eig.sum()),training_spectrum_first8_cumulative=(np.cumsum(eig[:8])/eig.sum()).tolist(),paid_train=metrics(original[train],rec[train]),paid_heldout=metrics(original[hold],rec[hold]),full_fit_float_oracle=metrics(original,oracle),original_profile_identity_error=0.0,scope="Original profile matrix is already actual Q4 quantized. PCA distortion measured against exact decoded paid matrix, not original unquantized source or visual difference. Decoder only reads packet and paid geometry. No full field/scene savings or product claims.")
  results[str(m)]=outcome;print(json.dumps(outcome),flush=True)
 dump(OUT/"actual_profile_manifold_capacity.json",results)
if __name__=="__main__":main()
