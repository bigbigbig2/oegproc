"""Actual authored geometry field normal-capacity audit; faithful original FFT_Poisson.m solver."""
from pathlib import Path
import sys,os,math,gc,time,subprocess,hashlib,json
import numpy as np,cv2
from scipy import fft
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_chart_fields')]
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu(); cv2.setNumThreads(2)
W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228'
AUTHOR=W/'normal_integration_author';REV='1f69b9f1f35bb79457f6a8af753a5d4978811b11';DOC='docs/research/20261228-k2-intrinsic-relief.md';REG='04dc3b8';LOCK='c31bdda0eea89b76b23624a91dfc1fc6cfe35f90f3116bdf7a1d851248aa914b'
IDS=(5,202,8,105,215,197,196,122)
def setup():
    R.mkdir(exist_ok=True)
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT)
    assert hashlib.sha256(old).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(old)
    assert subprocess.check_output(['git','-C',str(AUTHOR),'rev-parse','HEAD'],text=True).strip()==REV
    (R/'preregistered_protocol.md').write_bytes(old)
    f=next(AUTHOR.rglob('FFT_Poisson.m'))
    return dict(source_revision=REV,source_sha256=sha(f),license_sha256=sha(AUTHOR/'LICENSE'))
def author_fft(p,q):
    """Quéau FFT_Poisson.m Eq.42, rFFT storage and real inverse exactly equivalent.
    p is vertical/row gradient, q horizontal/column gradient."""
    assert p.shape==q.shape
    h,w=p.shape
    # Original uses full MATLAB fft2; half-Hermitian storage, broadcasting and SciPy preserve formula.
    fy=2*np.pi*np.arange(h,dtype=np.float32)/h
    fx=2*np.pi*np.arange(w//2+1,dtype=np.float32)/w
    sy=np.sin(fy)[:,None];sx=np.sin(fx)[None,:]
    ph=fft.rfft2(p,workers=2);ph*=sy
    qh=fft.rfft2(q,workers=2);qh*=sx
    ph+=qh;del qh
    den=4*(np.sin(fy/2)[:,None]**2+np.sin(fx/2)[None,:]**2)
    den[0,0]=1.
    ph/=den;ph*=np.complex64(-1j);ph[0,0]=0
    z=fft.irfft2(ph,s=p.shape,workers=2);z-=z.min()
    return z
def deriv(z,axis):return (np.roll(z,-1,axis=axis)-np.roll(z,1,axis=axis))*.5
def slope(src):
    nx,ny=src['nx'],src['ny'];nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny))
    nz0=np.maximum(.1,nz)
    return nx/nz0,ny/nz0,float(np.mean(nz<.1))
def calib():
    y,x=np.ogrid[:128,:128];z=np.sin(x*2*np.pi/128*3)+2*np.cos(y*2*np.pi/128*5)
    p=deriv(z,0).astype(np.float32);q=deriv(z,1).astype(np.float32);rec=author_fft(p,q)
    # Central derivative of a smooth low-band source has a known small discrete-consistency attenuation.
    corr=float(np.corrcoef(z.ravel(),rec.ravel())[0,1]);rel=float(np.sqrt(np.mean((rec-rec.mean()-z+z.mean())**2)/np.var(z)))
    assert corr>.999 and rel<.02
    return dict(correlation=corr,relative_height_RMSE=rel,original_central_difference_discrete_attenuation=True)
def stats(x,y,parity):
    t=time.perf_counter(); mx=float(x.mean());my=float(y.mean()); xx=x-mx;yy=(y-my)*parity
    z=author_fft(yy,xx)
    a=deriv(z,1);b=deriv(z,0)
    e=float(np.mean(xx*xx+yy*yy,dtype=np.float64));res=float(np.mean((xx-a)**2+(yy-b)**2,dtype=np.float64))
    row=dict(mean_slope_xy=[mx,my],slope_energy=e,residual_energy=res,captured_by_author_projection=1-res/max(1e-30,e),height_range=float(np.ptp(z)),height_std=float(z.std()),seconds=time.perf_counter()-t,source_image_y_parity=parity)
    return row,z
def run(mi,materials,author):
    t=time.perf_counter();sc,md,src=canonical_source(mi);h,w=src['nx'].shape
    info=next(m for m in materials if m['mat']==mi);slot_id=md['slots']['nm'];slot=next(s for s in info['slots'] if s['im_id']==slot_id)
    x,y,clip=slope(src)
    data=dict(mat=mi,native_wh=[w,h],source=slot,source_dds_sha256=sha(sc.base_dir/slot['uri']),normal_source_float32_sha256=[hashlib.sha256(src[k].tobytes()).hexdigest() for k in ('nx','ny')],finite_slope_denominator_floor=.1,affected_fraction=clip,author=author,scales=[])
    del src;gc.collect();best=None
    for factor in (1,4,16):
        # True block-averaged source slopes, not a demonstration crop.
        a=x if factor==1 else cv2.resize(x,(w//factor,h//factor),interpolation=cv2.INTER_AREA)
        b=y if factor==1 else cv2.resize(y,(w//factor,h//factor),interpolation=cv2.INTER_AREA)
        rows=[]
        for s in (-1,1):
            row,z=stats(a,b,s);rows.append(row)
            if factor==1 and (best is None or row['captured_by_author_projection']>best[0]):
                best=row['captured_by_author_projection'],s
            del z
        data['scales'].append(dict(native_factor=factor,height_wh=[w//factor,h//factor],parities=rows))
        print('C17',mi,factor,[(r['source_image_y_parity'],round(r['captured_by_author_projection'],5)) for r in rows],flush=True)
        del a,b;gc.collect()
    data.update(native_best_source_parity=best[1],native_capture=best[0],elapsed_seconds=time.perf_counter()-t)
    write_json(R/f'mat{mi}.json',data);return data
if __name__=='__main__':
    author=setup();items=json.loads((ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf-8'))['materials']
    calibration=calib(); print('C17_AUTHOR',author,calibration,flush=True)
    for mi in map(int,sys.argv[1:]):
        assert mi in IDS
        if not (R/f'mat{mi}.json').exists():run(mi,items,author)
    rows=[json.loads((R/f'mat{mi}.json').read_text('utf-8')) for mi in IDS if (R/f'mat{mi}.json').exists()]
    write_json(R/'audit.json',dict(author=author,calibration=calibration,rows=rows,paid_candidate=False,unique_normal_slot_bytes=sum(a['source']['bytes'] for a in rows),scope='Actual source capacity only; no paid packet or visual qualification'))
