"""C21 actual source-information audit, no candidate or perceptual threshold."""
from pathlib import Path
import sys,math,gc,time,json,subprocess,hashlib
import numpy as np,cv2
from scipy.ndimage import gaussian_filter,uniform_filter
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
import sklearn
import codec as c,micro_relief as mr,audit,source_correspondence as corr,texton_noise as tn
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=c.W;R=c.R;REG='8687346';LOCK='88cc4432caca20781b9641a93785b43329ba0ac0fe314a3f74b24d0c19bd9f55'
def setup():
    b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{audit.DOC}'],cwd=c.ROOT)
    assert hashlib.sha256(b).hexdigest()==LOCK and (c.ROOT/audit.DOC).read_bytes().startswith(b)
    (R/'radiometry_preregistration.md').write_bytes(b)
def fit(x,y,train,test):
    trans=StandardScaler();a=trans.fit_transform(x[train].astype(np.float64));b=trans.transform(x[test].astype(np.float64));poly=PolynomialFeatures(2,include_bias=True);a=poly.fit_transform(a);b=poly.transform(b)
    rr=Ridge(alpha=.1,fit_intercept=False,solver='cholesky');rr.fit(a,y[train]);q=rr.predict(b)
    ref=y[test];base=np.sum(ref.astype(np.float64)**2,axis=0);res=np.sum((ref-q).astype(np.float64)**2,axis=0)
    return dict(features=x.shape[1],coefficients=rr.coef_.size,heldout_samples=int(test.sum()),train_samples=int(train.sum()),heldout_source_residual_energy_reduced=float(1-res.sum()/max(1e-15,base.sum())),per_color=[float(a) for a in 1-res/np.maximum(base,1e-15)],residual_energy=base.tolist(),prediction_error_energy=res.tolist())
def run(mi):
    t=time.perf_counter();path=W/f'mat{mi}/micro';work=path/'radiometry_audit';work.mkdir(exist_ok=True);sc,md,src=canonical_source(mi);h,w=src['nx'].shape
    rec=np.load(path/'reconstructed_u8.npy',mmap_mode='r');assert rec.shape==(h,w,9)
    sr=tn.lin(src['albedo']);rgb=tn.lin(rec[:,:,:3].astype(np.float32)/255);res=sr-rgb;del sr
    direct=res[::8,::8].reshape(-1,3).copy();basefeat=[rgb[::8,::8,j].ravel() for j in range(3)];basefeat.extend(rec[::8,::8,k].astype(np.float32).ravel()/255 for k in (5,7));del rgb
    nx=rec[:,:,3].astype(np.float32)/127.5-1;ny=rec[:,:,4].astype(np.float32)/127.5-1;nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny));sx=nx/np.maximum(.1,nz);sy=ny/np.maximum(.1,nz);del nx,ny,nz
    mag=np.log1p(sx*sx+sy*sy);feat=list(basefeat)
    for q in (sx,sy,mag):feat.append(q[::8,::8].ravel().copy())
    for k in (3,5):
        for q in (sx,sy,mag):
            mu=uniform_filter(q,size=k,mode='wrap')
            feat.append(mu[::8,::8].ravel().copy())
            if q is mag:continue
            vs=np.maximum(0,uniform_filter(q*q,size=k,mode='wrap')-mu*mu)
            feat.append(vs[::8,::8].ravel().copy())
        del mu,vs
    curv=audit.deriv(sx,1)+audit.deriv(sy,0);feat.append(curv[::8,::8].ravel().copy());del sx,sy,mag,curv
    yy,xx=np.ogrid[:h:8,:w:8];tr=((yy//256+xx//256)%2==0).ravel();te=~tr
    a=np.stack(basefeat,axis=-1);b=np.stack(feat,axis=-1);del feat,basefeat
    pred=dict(base_only=fit(a,direct,tr,te),base_plus_actual_geometry=fit(b,direct,tr,te));del a,b
    if '--repair-f64' in sys.argv:
        f=R/f'mat{mi}/radiometry_audit.json';prev=json.loads(f.read_text('utf8'))
        prev['initial_float32_predictivity_with_ill_conditioned_warning']=prev['source_geometry_predictivity']
        prev['source_geometry_predictivity']=pred
        prev['numeric_repair']='Identical source observations, features, spatial split, model, alpha, solver; float64 normal equations after initial scikit-learn float32 conditioning warning; original initial results preserved.'
        write_json(f,prev);print('C21_F64',mi,pred,flush=True);return
    sx,sy,clip=audit.slope(src);sx-=sx.mean();sy-=sy.mean();z=audit.author_fft(sy,sx);z-=z.mean();del sx,sy
    ip=path/'inner.oegrlf';inner=c.Decoder(ip.read_bytes(),work);dz=z-inner.wave(0);del z,inner;gc.collect()
    stats=[];fullvar=float(np.mean(res*res,dtype=np.float64))
    for sig in (2,4,16):
        colorhp=res-gaussian_filter(res,(sig,sig,0),mode='wrap');hp=dz-gaussian_filter(dz,sig,mode='wrap')
        # Real high-frequency physical source residual and source color co-distribution (encoder only).
        hh=hp[::8,::8].ravel();rr=colorhp[::8,::8,:].reshape(-1,3);q=np.column_stack([hh,rr])
        cc=np.corrcoef(q,rowvar=False)[0,1:].tolist()
        g1=cv2.resize(audit.deriv(hp,0)**2+audit.deriv(hp,1)**2,(w//64,h//64),interpolation=cv2.INTER_AREA).ravel()
        g2=cv2.resize(np.mean(colorhp*colorhp,axis=2),(w//64,h//64),interpolation=cv2.INTER_AREA).ravel()
        row=dict(sigma=sig,source_color_residual_highpass_energy=float(np.mean(colorhp*colorhp,dtype=np.float64)),fraction_full_source_color_residual_energy=float(np.mean(colorhp*colorhp,dtype=np.float64)/max(1e-20,fullvar)),height_color_correlation=cc,local_gradient_variance_vs_color_residual_variance_corr=float(np.corrcoef(g1,g2)[0,1]))
        stats.append(row);del colorhp,hp,hh,rr,q,g1,g2
    report=dict(material=mi,native_wh=[w,h],actual_c19_packet_sha256=sha(path/'actual.oegmhr'),actual_decoded_sha256=sha(path/'reconstructed_u8.npy'),linear_color_residual_energy=fullvar,source_private_held_tiles='native256 checkerboard train/test, stride8, no Judge',source_geometry_predictivity=pred,source_joint_micro_capacity=stats,sklearn=sklearn.__version__,elapsed_seconds=time.perf_counter()-t,no_paid_candidate=True)
    write_json(R/f'mat{mi}/radiometry_audit.json',report);print('C21',mi,pred,stats,flush=True)
if __name__=='__main__':
    setup()
    for mi in c.IDS:run(mi)
