"""C31 source-only true native frequency concentration, no visual criterion."""
from pathlib import Path
import json,sys,gc,time,subprocess,itertools
import numpy as np
from scipy import fft
import codec,audit
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu()
R=codec.R/'C31_coherent_carriers';IDS=(5,202,105,8,215,197,75,111,191,121,13,35,122,247,246)
def weights(h,w):
    yy=fft.fftfreq(h)[:,None];xx=fft.rfftfreq(w)[None,:]
    mask=(np.sqrt(yy*yy+xx*xx)>=1/32)&(np.sqrt(yy*yy+xx*xx)<=.5)
    # True unique Hermitian pairs: non-self both conjugate contributions.
    wt=np.full((h,w//2+1),2.,np.float32)
    for x in (0,w//2):
        wt[h//2+1:,x]=0;wt[0,x]=1;wt[h//2,x]=1
    return wt,mask
def capacity(v):
    h,w=v.shape[:2];wt,mask=weights(h,w);n=None
    for i in range(v.shape[-1]):
        a=fft.rfft2(v[:,:,i],workers=2);p=(a.real*a.real+a.imag*a.imag).astype(np.float32);del a
        if n is None:n=p
        else:n+=p
    n*=wt
    total=float(n.sum(dtype=np.float64));n[~mask]=0;flat=n.ravel();e=float(flat.sum(dtype=np.float64))
    if e<=1e-15:return dict(high_band_fraction=0,capacity=[0,0,0],strongest=[],local=None)
    ii=np.argpartition(flat,-256)[-256:];ii=ii[np.argsort(-flat[ii])]
    frac=[float(flat[ii[:k]].sum(dtype=np.float64)/e) for k in (16,64,256)]
    peak=[dict(freq_xy=[int(j%(w//2+1)),int(j//(w//2+1) if j//(w//2+1)<=h//2 else j//(w//2+1)-h)],energy_fraction=float(flat[j]/e)) for j in ii[:8]]
    ret=dict(high_band_fraction=e/max(total,1e-30),capacity=frac,strongest=peak,high_band_total_energy=e)
    del n,flat,wt,mask;return ret
def local_capacity(v):
    h,w,c=v.shape;size=256;axis=np.hanning(size).astype(np.float32);win=axis[:,None]*axis[None,:];wt,mask=weights(size,size);rows=[]
    for y in range(0,h,size):
        for x in range(0,w,size):
            V=v[y:y+size,x:x+size];assert V.shape[:2]==(size,size)
            z=fft.rfft2((V-V.mean(axis=(0,1),keepdims=True))*win[:,:,None],axes=(0,1),workers=2)
            p=(z.real*z.real+z.imag*z.imag).sum(2);p*=wt;p[~mask]=0;f=p.ravel();e=float(f.sum(dtype=np.float64))
            if e<=1e-15:continue
            k=np.argpartition(f,-64)[-64:];j=int(np.argmax(f));ky=j//(size//2+1);kx=j%(size//2+1);ky=ky if ky<=size//2 else ky-size
            rows.append(dict(origin=[x,y],fraction64=float(f[k].sum(dtype=np.float64)/e),dominant_xy=[kx,ky],energy=e))
    if not rows:return None
    weights0=np.array([r['energy'] for r in rows]);values=np.array([r['fraction64'] for r in rows]);pairs={}
    for r in rows:
        f=tuple(r['dominant_xy']);pairs[f]=pairs.get(f,0)+r['energy']
    peaks=sorted(pairs.items(),key=lambda x:-x[1])
    return dict(num_local_regions=len(rows),median_fraction64=float(np.median(values)),weighted_fraction64=float(np.average(values,weights=weights0)),top_dominant_bins=[dict(xy=list(q),weighted_region_energy_fraction=e/float(weights0.sum())) for q,e in peaks[:6]],rows=rows)
def main():
    R.mkdir(exist_ok=True);p=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show','5afb332:'+audit.DOC],cwd=codec.ROOT)
    assert (codec.ROOT/audit.DOC).read_bytes().startswith(p);(R/'preregistered_protocol.md').write_bytes(p)
    census={m['mat']:m for m in json.loads((codec.ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf8'))['materials']}
    for mi in IDS:
        fp=R/f'mat{mi}.json'
        if fp.exists():continue
        t=time.monotonic();sc,md,src=canonical_source(mi);x,y,_=audit.slope(src);v=np.stack([x,y],-1);del x,y;gc.collect()
        n=capacity(v);n['local']=local_capacity(v);del v;gc.collect()
        v=src['albedo'];a=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4).astype(np.float32)
        del src,v;gc.collect()
        b=capacity(a);b['local']=local_capacity(a);del a;gc.collect()
        nm=next(q for q in census[mi]['slots'] if q['im_id']==md['slots']['nm'])
        row=dict(material=mi,native_wh=census[mi]['native_hw'][::-1],normal_source_slot=nm,source_signed_slopes=n,source_linear_radiometry=b,source_scope='Only true source harmonic capacity, not rendered quality',elapsed_seconds=time.monotonic()-t)
        write_json(fp,row);print('C31_SOURCE',mi,n['capacity'],n['high_band_fraction'],n['local']['weighted_fraction64'] if n['local'] else None,b['capacity'],b['local']['weighted_fraction64'] if b['local'] else None,row['elapsed_seconds'],flush=True)
    rows=[json.loads((R/f'mat{i}.json').read_text('utf8')) for i in IDS]
    allslots={r['normal_source_slot']['im_id']:r['normal_source_slot']['bytes'] for r in rows}
    write_json(R/'census.json',dict(status='ACTUAL_SOURCE_HARMONIC_CAPACITY_ONLY',unique_original_normal_slots=len(allslots),unique_normal_B=sum(allslots.values()),rows=rows))
if __name__=='__main__':main()
