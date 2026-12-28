"""C26 actual source/decoded physical slope activity distribution; no source-fidelity gate."""
import gc,json,subprocess
import numpy as np,cv2
from scipy.ndimage import gaussian_filter
from PIL import Image
import codec as cc,audit,micro_relief as mr
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'mat5';R=cc.R/'mat5/source_weathering_diagnostic';REG='3f9701d'
def main():
    assert not (R/'summary.json').exists()
    R.mkdir(exist_ok=True)
    protocol=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{audit.DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/audit.DOC).read_bytes().startswith(protocol)
    (R/'preregistered_protocol.md').write_bytes(protocol)
    sc,md,src=canonical_source(5)
    actual=cc.c.to_maps(np.load(W/'state_micro/ratecontrol/reconstructed_u8.npy',mmap_mode='r'))
    rows={}
    def grid(a,g):return cv2.resize(a,(g,g),interpolation=cv2.INTER_AREA)
    fields={}
    for label,m in (('source',src),('actual_control',actual)):
        sx,sy,clip=audit.slope(m)
        hx=sx-gaussian_filter(sx,4,mode='wrap');hy=sy-gaussian_filter(sy,4,mode='wrap')
        mag=hx*hx+hy*hy;del hx,hy
        data={}
        for g in (32,128):
            e=grid(mag,g);k=grid(mag*mag,g)/np.maximum(e*e,1e-20)
            vx=grid(sx*sx,g)-grid(sx,g)**2;vy=grid(sy*sy,g)-grid(sy,g)**2
            data[g]=(e,k,np.maximum(vx+vy,0))
        fields[label]=data
        rows[label]=dict(slope_global_energy=float(np.mean(sx*sx+sy*sy)),source_slope_clip_fraction=clip,physical_attributes={k:[float(m[k].min()),float(m[k].max()),float(m[k].mean()),float(m[k].std())] for k in ('rough','metal','ao','aux')})
        del sx,sy,mag;gc.collect()
    d=W/'state_micro'/'ratecontrol'/'decoder';d.mkdir(exist_ok=True)
    dec=mr.Decoder((W/'state_micro/ratecontrol.oegmhr').read_bytes(),d)
    gain=dec.gain
    results={}
    for g in (32,128):
        a,k,v=fields['source'][g];b,j,u=fields['actual_control'][g]
        ps=np.log(np.maximum(a,1e-8));pr=np.log(np.maximum(b,1e-8))
        lo,hi=np.percentile(ps,(1,99))
        for name,m in [('source',ps),('control',pr)]:
            q=np.rint(np.clip((m-lo)/(hi-lo),0,1)*255).astype(np.uint8)
            # Matched grayscale diagnostic display, never a compressed source candidate.
            Image.fromarray(q).resize((1024,1024),Image.Resampling.NEAREST).save(R/f'g{g}_{name}_physical_activity.png')
        gg=np.log(np.maximum(grid(dec.gain,g),1e-8))
        results[g]=dict(source_log_activity_quantiles=np.percentile(ps,(1,5,25,50,75,95,99)).tolist(),actual_log_activity_quantiles=np.percentile(pr,(1,5,25,50,75,95,99)).tolist(),source_activity_actual_correlation=float(np.corrcoef(ps.ravel(),pr.ravel())[0,1]),source_activity_paid_gain_correlation=float(np.corrcoef(ps.ravel(),gg.ravel())[0,1]),source_intermit_quantile=np.percentile(k,(5,25,50,75,95)).tolist(),actual_intermit_quantile=np.percentile(j,(5,25,50,75,95)).tolist(),source_slope_total_variance_quantiles=np.percentile(v,(5,25,50,75,95)).tolist(),actual_slope_total_variance_quantiles=np.percentile(u,(5,25,50,75,95)).tolist())
        print('C26_ACTIVITY',g,results[g],flush=True)
    write_json(R/'summary.json',dict(status='SOURCE_CARRIER_DIAGNOSTIC_NOT_COMPRESSION',actual_ratecontrol_packet_sha256=sha(W/'state_micro/ratecontrol.oegmhr'),source_attribute_stats=rows,actual_physical_activity=results,scope='Actual source compared with decoded source control; no visual acceptance or paid new material. Spatial physical descriptors diagnostic only.'))
if __name__=='__main__':main()
