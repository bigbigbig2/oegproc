"""C24 full native encoder observation adapter + independent actual state field capacity."""
from pathlib import Path
import argparse, gc, hashlib, json, subprocess, sys
import cv2, numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
import label_state_capacity as ls
import codec as cc, audit, texton_noise as tn, source_correspondence as corr, micro_relief as mr
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W;R=cc.R;P=ls.P
REG='8998795';DOC=audit.DOC
SOURCE=P/'mat5_native_physical_observation.png'
AUTHOR=P/'mat5_native_author_state_physical.htex'
FEATURES=P/'mat5_native_physical_state_observations.npz'
REPORT=R/'C24_physical_state_capacity'
MI=5;SIZE=4096;GRID=128
def configure(mi):
    global MI,SIZE,GRID,SOURCE,AUTHOR,FEATURES,REPORT,REG
    MI=mi;SIZE={5:4096,105:2048}[mi];GRID=SIZE//32
    SOURCE=P/f'mat{mi}_native_physical_observation.png'
    AUTHOR=P/f'mat{mi}_native_author_state_physical.htex'
    FEATURES=P/f'mat{mi}_native_physical_state_observations.npz'
    if mi!=5:
        REPORT=R/f'C24_physical_state_capacity_mat{mi}'
        REG='07b843d'
def setup():
    raw=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/DOC).read_bytes().startswith(raw)
    REPORT.mkdir(exist_ok=True)
    (REPORT/'preregistered_protocol.md').write_bytes(raw)
def smooth(a):
    # Actual original OpenCV box filter; explicit periodic image-border extension.
    p=cv2.copyMakeBorder(a,16,16,16,16,cv2.BORDER_WRAP)
    return cv2.boxFilter(p,-1,(32,32),normalize=True)[16:-16,16:-16]
def grid(a):
    return cv2.resize(a,(GRID,GRID),interpolation=cv2.INTER_AREA)
def normalized_corr(a,axis,lag):
    q=np.roll(a,lag,axis=axis)
    den=np.sqrt(np.maximum(1e-20,grid(a*a)*grid(q*q)))
    return grid(a*q)/den
def prepare():
    assert not SOURCE.exists() and not FEATURES.exists()
    sc,md,src=canonical_source(MI)
    h,w=src['nx'].shape;assert (h,w)==(SIZE,SIZE)
    actual=np.load(W/f'mat{MI}/micro/reconstructed_u8.npy',mmap_mode='r')
    inner=W/f'mat{MI}/micro/inner.oegrlf'
    work=W/f'mat{MI}_state_audit';work.mkdir(exist_ok=True)
    d=cc.Decoder(inner.read_bytes(),work)
    sx,sy,_=audit.slope(src);sx-=sx.mean();sy-=sy.mean()
    z=audit.author_fft(sy,sx);z-=z.mean();del sx,sy
    residual=z-d.wave(0);del z,d;gc.collect()
    hp=residual-gaussian_filter(residual,8,mode='wrap')
    hp2=residual-gaussian_filter(residual,2,mode='wrap');del residual
    gx=audit.deriv(hp,1);gy=audit.deriv(hp,0)
    mag=gx*gx+gy*gy
    gm=smooth(mag)
    fine=smooth(audit.deriv(hp2,1)**2+audit.deriv(hp2,0)**2);del hp2
    ratio=np.log(np.maximum(1e-12,fine)/np.maximum(1e-12,gm));del fine
    ax=smooth(gx*gx-gy*gy)/np.maximum(gm,1e-12)
    cr=smooth(2*gx*gy)/np.maximum(gm,1e-12)
    lo,hi=np.percentile(ratio,(2,98));assert hi>lo
    inp=np.empty((h,w,3),np.uint8)
    inp[:,:,0]=np.rint(np.clip((ratio-lo)/(hi-lo),0,1)*255).astype(np.uint8)
    inp[:,:,1]=np.rint(np.clip(ax*.5+.5,0,1)*255).astype(np.uint8)
    inp[:,:,2]=np.rint(np.clip(cr*.5+.5,0,1)*255).astype(np.uint8)
    input_grid=np.stack([grid(ratio),grid(ax),grid(cr)],axis=2)
    del ratio,ax,cr,gm;gc.collect()
    # Hold-out source physical observations are deliberately not the input channels.
    names=[];fs=[]
    for lag in (2,4):
        for a,axis,n in ((gx,1,'gx_x'),(gx,0,'gx_y'),(gy,1,'gy_x'),(gy,0,'gy_y')):
            fs.append(normalized_corr(a,axis,lag));names.append(f'{n}_autocorr_{lag}')
    gm2=np.maximum(grid(mag),1e-12)
    fs.append(grid(mag*mag)/(gm2*gm2));names.append('slope_energy_kurtosis')
    del gx,gy,mag,hp,gm2;gc.collect()
    rgb=tn.lin(src['albedo'])-tn.lin(actual[:,:,:3].astype(np.float32)/255)
    rgb-=gaussian_filter(rgb,(8,8,0),mode='wrap')
    energy=np.mean(rgb*rgb,axis=2)
    ce=np.maximum(grid(energy),1e-12)
    fs+=[np.log(ce),grid(energy*energy)/(ce*ce)]
    names+=['log_color_residual_energy','color_energy_kurtosis']
    del src,rgb,energy;gc.collect()
    # The baseline is a genuinely paid C19 scalar gain field, not free source amplitude.
    micro=mr.Decoder((W/f'mat{MI}/micro/actual.oegmhr').read_bytes(),W/f'mat{MI}_state_audit')
    gain=np.log(np.maximum(grid(corr.grid_sample(micro.gain,(0,0,w,h),w,h)),1e-12))
    del micro
    Image.fromarray(inp).save(SOURCE)
    np.savez_compressed(FEATURES,input_features=input_grid,held_features=np.stack(fs,axis=2),held_names=np.asarray(names),paid_gain=gain)
    write_json(REPORT/'actual_source_observation.json',dict(status='ENCODER_ONLY_FULL_NATIVE',source_input=str(SOURCE),source_input_sha256=sha(SOURCE),actual_input_B=SOURCE.stat().st_size,source_shape=[h,w,3],source_C19_inner_sha256=sha(inner),source_C19_outer_sha256=sha(W/f'mat{MI}/micro/actual.oegmhr'),input_log_ratio_percentile=[float(lo),float(hi)],observation_sha256=sha(FEATURES),held_feature_names=names,scope='Full native source encoder-only descriptors; not free runtime data or material candidate.'))
    print('C24_NATIVE_SOURCE',SOURCE,sha(SOURCE),SOURCE.stat().st_size,flush=True)
def heldout(q,features,gain):
    f=features.reshape(-1,features.shape[-1]).astype(np.float64);a=gain.ravel().astype(np.float64);q=q.ravel()
    r,c=np.indices((GRID,GRID));train=((r//8+c//8)%2==0).ravel();test=~train
    mu=f[train].mean(0);base=((f[test]-mu)**2).mean(0)
    x=np.stack([np.ones_like(a),a],axis=1)
    pred=x@np.linalg.lstsq(x[train],f[train],rcond=None)[0]
    err=f-pred;g_err=(err[test]**2).mean(0)
    state=np.zeros_like(f);correction=np.zeros_like(f)
    for label in np.unique(q):
        use=train&(q==label)
        if use.any():
            state[q==label]=f[use].mean(0)-mu
            correction[q==label]=err[use].mean(0)
    def frac(m):return (1-m/np.maximum(base,1e-25)).tolist()
    return dict(gain_only=frac(g_err),state_only=frac(((f[test]-mu-state[test])**2).mean(0)),gain_plus_state=frac(((err[test]-correction[test])**2).mean(0)),train_blocks=int(train.sum()),held_blocks=int(test.sum()))
def inspect_labels(path,check,physical):
    f=loadmat(path,simplify_cells=True)
    h,w,*_=np.asarray(f['image_shape']).astype(np.int64).ravel();assert (h,w)==(SIZE,SIZE)
    runs=np.asarray(f['atomic_SLIC_rle']).astype(np.int64);atomic=np.repeat(runs[:,1],runs[:,0]).reshape(h,w)
    test=np.load(check,mmap_mode='r');assert np.array_equal(atomic,test)
    assert atomic.min()==0 and len(np.unique(atomic))==atomic.max()+1
    out=[]
    for i,layer in enumerate(ls.sequence(f['texture_lists'])):
        regs=ls.sequence(layer['label_map']);k=len(regs);scale=float(layer['scale'])
        if not 1<=k<=255:continue
        lookup=np.full(atomic.max()+1,-1,np.int32)
        for j,state in enumerate(regs):
            ids=np.asarray(state['list_of_atomic_superpixels'],np.int32).ravel()
            assert (lookup[ids]==-1).all();lookup[ids]=j
        assert (lookup[atomic]>=0).all()
        labels=lookup[atomic].astype(np.uint8)
        dense=ls.Z.compress(labels.tobytes())
        prob=np.stack([grid((labels==j).astype(np.float32)) for j in range(k)],axis=2)
        q=np.argmax(prob,axis=2).astype(np.uint8)
        packet=ls.state_packet(q,w,h,k,scale);_,_,q2=ls.unpack(packet);assert np.array_equal(q,q2)
        if physical:
            p=REPORT/f'physical_layer{i}_state128.oegstf';assert not p.exists();p.write_bytes(packet)
            pal=np.random.default_rng(2021).integers(32,232,size=(k,3),dtype=np.uint8)
            Image.fromarray(pal[labels[::4,::4]]).save(REPORT/f'physical_layer{i}_author_display.png')
            Image.fromarray(pal[q2]).resize((1024,1024),Image.Resampling.NEAREST).save(REPORT/f'physical_layer{i}_actual_paid_display.png')
        else:
            p=R/'C23_actual_label_capacity_corrected'/f'layer{i}_state128.oegstf'
            assert packet==p.read_bytes()
        data=np.load(FEATURES)
        rows=dict(layer=i,scale=scale,classes=k,author_regions=int(atomic.max()+1),actual_dense_Zstd_B=len(dense),actual_paid_map_B=len(packet),packet_sha256=sha(p),actual_coverage=float(prob.max(2).mean()),held_names=data['held_names'].tolist(),input_grouping=heldout(q2,data['input_features'],data['paid_gain']),independent_heldout=heldout(q2,data['held_features'],data['paid_gain']))
        print('C24_STATE',physical,i,k,len(packet),rows['independent_heldout'],flush=True)
        out.append(rows)
    return out
def evaluate():
    assert FEATURES.is_file() and AUTHOR.is_file()
    assert not (REPORT/'summary.json').exists()
    rgb=inspect_labels(ls.M,P/'mat5_actual_atomic_corrected.npy',False) if MI==5 else []
    physical=inspect_labels(AUTHOR,P/f'mat{MI}_actual_atomic_physical.npy',True)
    write_json(REPORT/'summary.json',dict(status='INDEPENDENT_SOURCE_PHYSICAL_STATE_CAPACITY_NOT_MATERIAL_PACKET',author_actual_output_B=AUTHOR.stat().st_size,author_actual_output_sha256=sha(AUTHOR),actual_observation_sha256=sha(FEATURES),rgb_states=rgb,physical_states=physical,scope='Paid source state maps; independent held-out physical features, no visual equivalence or material candidate.'))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['prepare','evaluate'])
    ap.add_argument('--mat',type=int,choices=[5,105],default=5)
    a=ap.parse_args();configure(a.mat);setup()
    (prepare if a.action=='prepare' else evaluate)()
