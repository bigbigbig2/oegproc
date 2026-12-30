"""Actual scene-source physical observability. Original OEG GGX unchanged; torch AD,
source-only fixed Sobol native samples and physical scales. This is not Judge/visual gate."""
from pathlib import Path
import os,sys,ctypes,hashlib,json,math,time
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32];k.SetPriorityClass(k.GetCurrentProcess(),0x4000)
import numpy as np,torch as t
from scipy.stats import qmc
from torch import nn
R=Path(r'D:\oegproc');T=R/'artifacts/tmp_probes';W=T/'k2_scene_physical_observability_20261230'
sys.path.insert(0,str(R/'src'));from oegproc.codec.gate2_ab_fitter import _PhysicalSvbrdfLoss
t.set_num_threads(2);t.set_num_interop_threads(1)
ROOT=T/'k2_heterogeneous_scene_compiler_20261230/full147_native_export';PAIR=ROOT/'actual_all254_native_pair_routes.json'
FEE=T/'k2_conditional_event_information_20261229/frozen_fee_weighted_event_sources.json';GL=T/'k2_scene_specialized_compiler_20261229/actual_scene_specialization_source_ledger.json'
MATS=[5,202,8,215,105,207];AZ=[0,math.pi/2,math.pi,3*math.pi/2];SCALE=.1;COUNT=2048;RAD=16;SIGMA=4
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def J(p):return json.loads(Path(p).read_text('utf-8-sig'))
def dump(p,x):
 p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False),'utf8');q.replace(p)
def vec(theta,phi):return (math.sin(theta)*math.cos(phi),math.sin(theta)*math.sin(phi),math.cos(theta))
def lights():
 # Fixed original ordinary and grazing source-only angle style. Four distinct
 # specular legs have varying half-vector orientation, not a free lighting fit.
 ordinary=[(*vec(math.asin(.15),a),*vec(math.asin(.55),a+math.pi),2.5) for a in AZ]
 spec=[(*vec(math.radians(40),a),*vec(math.radians(20),a),2.5) for a in AZ]
 grazing=[(*vec(math.radians(75),a),*vec(math.asin(.55),a+math.pi),3.) for a in AZ]
 return ordinary+spec+grazing
class Renderer(_PhysicalSvbrdfLoss):
 def __init__(self):nn.Module.__init__(self);self._lights=lights()
renderer=Renderer()
# Original source normal geometry preserved for legal source points. Neighbors
# projected to unit vector for physical filtering, unlike averaging encoded XY.
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def srgb(x):return np.where(x<=.0031308,x*12.92,1.055*np.maximum(x,0)**(1/2.4)-.055)
def npnormal(xy):
 z=np.sqrt(np.maximum(1e-6,1-(xy*xy).sum(-1,keepdims=True)));n=np.concatenate([xy,z],-1);return n/np.maximum(1e-8,np.linalg.norm(n,axis=-1,keepdims=True))
def sampling(src,alpha_mode,cutoff):
 h,w,_=src.shape;xy=(qmc.Sobol(d=2,scramble=True,seed=291230).random_base2(m=11)*np.array([w,h])).astype('i4')
 # Sort spatially for file I/O, points are unchanged.
 xy=xy[np.lexsort((xy[:,0],xy[:,1]))];data=np.array(src[xy[:,1],xy[:,0]])
 active=data[:,8]>=cutoff if alpha_mode=='MASK' else np.ones(len(data),bool)
 legal=(np.square(data[:,3:5]).sum(-1)<1-1e-5)
 use=active&legal;points=xy[use];native=data[use];low=[];lean=[];support=[]
 gi=np.arange(-RAD,RAD+1);gw=np.exp(-.5*(gi/SIGMA)**2);gw=gw[:,None]*gw[None,:]
 for i in range(0,len(points),64):
  p=points[i:i+64];yy=(p[:,1,None]+gi[None,:])%h;xx=(p[:,0,None]+gi[None,:])%w
  a=np.asarray(src[yy[:,:,None],xx[:,None,:]],np.float32);weights=np.broadcast_to(gw,(len(p),len(gi),len(gi))).copy()
  if alpha_mode=='MASK':weights*=a[...,8]>=cutoff
  den=weights.sum((1,2));assert np.all(den>0);support.extend((den/gw.sum()).tolist());weights/=den[:,None,None]
  avg=lambda z:np.einsum('bij,bijc->bc',weights,z)
  n=npnormal(a[...,3:5]);mean=avg(n);mean/=np.maximum(1e-8,np.linalg.norm(mean,axis=-1,keepdims=True))
  rgb=srgb(avg(lin(a[...,:3])));ar=avg(a[...,5:8]);base=np.concatenate((rgb,mean[:,:2],ar),-1);low.append(base)
  # Original LEAN moment convention and isotropic roughness trace reduction.
  sl=-n[...,:2]/np.maximum(n[...,2,None],.18);ms=avg(sl);mom=avg(np.square(sl).sum(-1,keepdims=True)+a[...,6,None]**4);trace=mom[:,0]-np.square(ms).sum(-1)
  rn=np.concatenate([-ms,np.ones((len(ms),1))],-1);rn/=np.linalg.norm(rn,axis=-1,keepdims=True)
  l=base.copy();l[:,3:5]=rn[:,:2];l[:,6]=np.clip(np.maximum(trace,.035**4)**.25,.035,1.);lean.append(l)
 return native[:,:8],np.concatenate(low).astype('f4'),np.concatenate(lean).astype('f4'),dict(all_source_points=len(xy),actual_alpha_active=int(active.sum()),actual_legal_active=int(use.sum()),active_invalid_normal_count=int((active&~legal).sum()),actual_alpha_aware_filter_support_mean=float(np.mean(support)),source_points_sha=hashlib.sha256(points.tobytes()).hexdigest())
def sheet(a):
 # Original GGX input encoded normal XY and source Aux; Aux handled separately.
 x=np.concatenate((a[:,:3],.5+.5*a[:,3:5],a[:,5:8],np.ones((len(a),1),'f4')),-1).astype('f4')
 return t.from_numpy(x)
def response(a):
 with t.no_grad():return renderer._ggx_render_flat(sheet(a)).numpy()
def tor_srgb(x):return t.where(x<=.0031308,x*12.92,1.055*x.clamp_min(1e-9)**(1/2.4)-.055)
def basis(a):
 b=npnormal(a[:,3:5]);axis=np.zeros_like(b);axis[:,0]=1.;e=axis-(axis*b).sum(-1,keepdims=True)*b;e/=np.maximum(1e-8,np.linalg.norm(e,axis=-1,keepdims=True));f=np.cross(b,e)
 return b,e,f
def jac(a):
 param=t.zeros((len(a),8),dtype=t.float32,requires_grad=True);c=t.from_numpy(lin(a[:,:3]));b,e,f=[t.from_numpy(v.astype('f4')) for v in basis(a)];others=t.from_numpy(a[:,5:8])
 # Normal two tangent-plane coordinates scaled 0.1 radians at zero. At a
 # physical boundary, infinitesimal clamp derivative is only local, not permission to leave domain.
 color=tor_srgb((c+SCALE*param[:,:3]).clamp(0,1));n=b+SCALE*(param[:,3,None]*e+param[:,4,None]*f);n=n/n.norm(dim=-1,keepdim=True)
 o=(others+SCALE*param[:,5:8]).clamp(0,1)
 x=t.cat((color,.5+.5*n[:,:2],o,t.ones((len(a),1))),-1);y=renderer._ggx_render_flat(x)
 j=[]
 for i in range(y.shape[1]):
  g=t.autograd.grad(y[:,i].sum(),param,retain_graph=i+1<y.shape[1])[0];j.append(g.detach().numpy())
 return np.stack(j,1).astype('f8')
def delta(native,low):
 b,e,f=basis(low);n=npnormal(native[:,3:5]);dot=np.clip((b*n).sum(-1),-1,1);an=np.arccos(dot);v=n-dot[:,None]*b
 v*= (an/np.maximum(np.linalg.norm(v,axis=-1),1e-8))[:,None]
 return np.concatenate((lin(native[:,:3])-lin(low[:,:3]),(v*e).sum(-1,keepdims=True),(v*f).sum(-1,keepdims=True),native[:,5:8]-low[:,5:8]),-1)/SCALE
def rms(x):return float(np.sqrt(np.mean(np.square(x))))
def energy(x):return float(np.square(x).sum())
def svdiag(j,d):
 # full_matrices required for true null directions even ordinary single 3x8.
 uu,s,vh=np.linalg.svd(j,full_matrices=True);out=np.zeros((len(j),8),'f8');out[:,:s.shape[1]]=s
 co=np.einsum('nij,nj->ni',vh,d);tot=energy(co);ratio=out/np.maximum(out[:,:1],1e-20)
 weak={str(k):energy(co*(ratio<=k))/max(tot,1e-20) for k in (.001,.01,.05,.1)}
 return dict(median_normalized_singular_values=np.median(ratio,axis=0).tolist(),median_absolute_singular_values=np.median(out,axis=0).tolist(),source_highfreq_energy_fraction_in_relative_weak_modes=weak,least_1_2_3_modes_source_energy_fraction=[energy(co[:,-k:])/max(tot,1e-20) for k in (1,2,3)],structural_exact_rank_quantiles=np.quantile((ratio>1e-6).sum(-1),[.1,.5,.9]).tolist())
def solve(j,d,cols):
 # Genuine batched least squares pseudoinverse, numerical conditioning cutoff
 # documented, not a quality threshold. Unconstrained local result may be nonphysical.
 a=j[:,:,cols];p=np.einsum('nij,nj->ni',np.linalg.pinv(a,rcond=1e-4),d);res=d-np.einsum('nij,nj->ni',a,p)
 return p,energy(res)/max(energy(d),1e-20)
def apply_correction(a,cols,p):
 out=a.copy();clipped=np.zeros(len(a),bool)
 for k,c in enumerate(cols):
  v=lin(out[:,c]) if c<3 else out[:,c]
  z=v+SCALE*p[:,k];lo=.035 if c==6 else 0.
  clipped|=(z<lo)|(z>1);z=np.clip(z,lo,1);out[:,c]=srgb(z) if c<3 else z
 return out,float(clipped.mean())
def analysis(mid,native,low,lean,sp):
 d=delta(native,low);denergy=np.square(d).sum(0)
 jl=jac(low);ys=response(native);yl=response(low);ylean=response(lean)
 # True native other fields held exactly; only smoothed normal is changed.
 nlow=native.copy();nlow[:,3:5]=low[:,3:5];j=jac(nlow);yn=response(nlow);diff=ys-yn
 # Local normal rotation delta at the actual only-normal-smoothed state.
 dn=delta(native,nlow)[:,3:5]
 idx={'ordinary_single':slice(0,3),'ordinary4':slice(0,12),'diverse12':slice(0,36)}
 out={}
 for tag,i in idx.items():
  ji=j[:,i];target=diff[:,i];jd=np.einsum('nij,nj->ni',ji[:,:,3:5],dn)
  q=dict(full_state_jacobian=svdiag(jl[:,i],d),normal_only_finite_response_RMS=rms(diff[:,i]),all_fields_mean_filtered_finite_response_RMS=rms((ys-yl)[:,i]),all_fields_LEAN_isotropic_finite_response_RMS=rms((ys-ylean)[:,i]),normal_linear_prediction_error_fraction=energy(jd-target)/max(energy(target),1e-20),normal_linear_response_RMS=rms(jd))
  # AO direct diffuse degeneracy is intentionally excluded from primary compensation.
  for kind,cols in [('rough_only',[6]),('except_AO',[0,1,2,6,7]),('incl_AO_diagnostic',[0,1,2,5,6,7])]:
   _,frac=solve(ji,jd,cols);p,fd=solve(ji,target,cols);c,clip=apply_correction(nlow,cols,p);y=response(c);err=ys-y
   q[kind]=dict(linear_normal_response_residual_energy_fraction=frac,unconstrained_linear_finite_target_residual_energy_fraction=fd,actual_finite_fit_angle_residual_energy_fraction=energy(err[:,i])/max(energy(target),1e-20),actual_finite_heldout_diverse_residual_energy_fraction=energy(err)/max(energy(diff),1e-20),actual_parameter_clip_any_fraction=clip,requested_unconstrained_parameter_delta_norm_quantiles=np.quantile(np.linalg.norm(p*SCALE,axis=-1),[.5,.9,.99]).tolist(),actual_finite_diverse_response_RMS=rms(err))
  out[tag]=q
 return dict(material=mid,source_sample_scope=sp,actual_highfreq_scaled_energy_per_field=denergy.tolist(),actual_highfreq_normal_fraction=float(denergy[3:5].sum()/max(denergy.sum(),1e-20)),actual_highfreq_normal_radians_RMS=float(np.sqrt(np.mean(np.square(d[:,3:5]*SCALE).sum(-1)))),angles=out)
def main():
 pr={r['material']:r for r in J(PAIR)['rows']};fees={r['seed_material']:r for r in J(FEE)['groups']};groups={r['group_id']:r for r in J(GL)['old_scene_groups_by_fee']}
 source_dirs=J(PAIR)['actual_source_only_directory'];assert sha(source_dirs['path'])==source_dirs['sha256'];reg=dict(actual_six_source_groups=MATS,actual_groups=[groups[i] for i in MATS],actual_ddna_fields=[dict(material=i,slots=[r for r in fees[i]['slots'] if r['role']=='ddna']) for i in MATS],actual_groups_old_B=sum(groups[i]['actual_old_source_B'] for i in MATS),actual_old_DDNA_B=sum(r['old_unique_B'] for i in MATS for r in fees[i]['slots'] if r['role']=='ddna'),actual_original_renderer_SHA=sha(R/'src/oegproc/codec/gate2_ab_fitter.py'),source_pair_receipt_SHA=sha(PAIR),fixed_sobol_seed=291230,fixed_native_samples=COUNT,physical_parameter_scale=dict(linearRGB=.1,normal_tangent_radians=.1,AO=.1,rough=.1,metal=.1),source_lowpass_sigma=SIGMA,source_lowpass_radius=RAD,fixed_lights=lights(),scope='Unchanged original GGX source-training renderer only; its AO multiplies direct diffuse, so algebraic AO/albedo null may be artificial vs real renderer. Primary normal compensation excludes AO; incl AO only diagnostic. No exposure/light optimization, no independent images or visual gate. Exact relative weakness ratios informational. Original GGX valid-source normal Jacobian excludes illegal unit-domain original points, records coverage; finite response comparison actual source sampled. Isotropic LEAN moment reduction not actual anisotropic equivalence. Source samples and all outputs M0 only.')
 dump(W/'preregistered_physical_observability.json',reg);rows=[]
 for mid in MATS:
  r=pr[mid]['source_reference'];p=Path(r['path']);assert p.stat().st_size==r['file_B']
  if p.stat().st_mtime_ns>Path(source_dirs['path']).stat().st_mtime_ns:assert sha(p)==r['file_sha256']
  src=np.load(p,mmap_mode='r');assert src.dtype==np.float32 and src.shape[-1]==9
  a,b,c,sp=sampling(src,r['alpha_mode'],r['original_alpha_cutoff']);del src
  res=analysis(mid,a,b,c,sp);res['source_file_SHA']=r['file_sha256'];rows.append(res);dump(W/f'mat_{mid:03d}_observability.json',res)
  print('PHYSICAL_OBSERVABILITY',mid,sp,'normal_frac',res['actual_highfreq_normal_fraction'],'ordinary',res['angles']['ordinary_single']['except_AO'],'diverse',res['angles']['diverse12']['except_AO'],flush=True)
 out=dict(preregister_SHA=sha(W/'preregistered_physical_observability.json'),rows=rows,scope='Actual source-only local angular observability and finite correction diagnostics. No claimed entropy bound, product equivalence, or compression candidate. Original DDNA bytes include gloss, not exact normal-only breakdown.')
 dump(W/'actual_scene_physical_observability.json',out);print('ACTUAL_COMPLETE',sha(W/'actual_scene_physical_observability.json'),flush=True)
if __name__=='__main__':main()
