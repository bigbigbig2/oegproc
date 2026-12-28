"""Read actual original author NMF output, true paid label-field capacity, no reconstructed material claim."""
from pathlib import Path
import math,json,struct,zlib,sys
import numpy as np,cv2,zstandard as zstd
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from PIL import Image
import codec as cc,audit,texton_noise as tn
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2);W=cc.W;R=cc.R
P=W/'multiscale_label_map_port';M=P/'mat5_native_author_state_corrected.htex';H=struct.Struct('<8sHHHBBfI');MAGIC=b'OEGSTF01';Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
def sequence(v):
    if isinstance(v,dict):return [v]
    if isinstance(v,np.ndarray):return list(v.ravel())
    return list(v)
def unpack(blob):
    magic,w,h,g,k,ds,scale,n=H.unpack_from(blob);assert magic==MAGIC and ds in(1,2) and zlib.crc32(blob[:-4])&0xffffffff==struct.unpack_from('<I',blob,len(blob)-4)[0]
    assert len(blob)==H.size+n+4;raw=ZD.decompress(blob[H.size:-4],max_output_size=g*g*ds)
    q=np.frombuffer(raw,np.uint8 if ds==1 else '<u2').reshape(g,g);assert q.max()<k
    return w,h,q
def state_packet(q,w,h,k,scale):
    ds=1 if k<=256 else 2;v=np.ascontiguousarray(q,np.uint8 if ds==1 else '<u2');pay=Z.compress(v.tobytes())
    b=H.pack(MAGIC,w,h,v.shape[0],k,ds,float(scale),len(pay))+pay;b+=struct.pack('<I',zlib.crc32(b)&0xffffffff);return b
def box(a,g):return cv2.resize(a,(g,g),interpolation=cv2.INTER_AREA)
def main():
    assert M.is_file();r=R/'C23_actual_label_capacity_corrected';r.mkdir(exist_ok=True);f=loadmat(M,simplify_cells=True)
    h,w,*_=np.asarray(f['image_shape']).astype(np.int64).ravel();assert h==w==4096
    runs=np.asarray(f['atomic_SLIC_rle']).astype(np.int64);atomic=np.repeat(runs[:,1],runs[:,0]).reshape(h,w);check=np.load(P/'mat5_actual_atomic_corrected.npy',mmap_mode='r');assert np.array_equal(atomic,check); assert atomic.min()==0 and len(np.unique(atomic))==int(atomic.max())+1
    print('AUTHOR_RAW_ATOMIC',atomic.min(),atomic.max(),len(runs),M.stat().st_size,flush=True)
    sc,md,src=canonical_source(5);actual=np.load(W/'mat5/micro/reconstructed_u8.npy',mmap_mode='r');x,y,_=audit.slope(src);x-=x.mean();y-=y.mean()
    z=audit.author_fft(y,x);z-=z.mean();del x,y
    case=W/'mat5_state_audit';case.mkdir(exist_ok=True);dr=cc.Decoder((W/'mat5/micro/inner.oegrlf').read_bytes(),case);res=z-dr.wave(0);del z,dr
    hp=res-gaussian_filter(res,8,mode='wrap');hp2=res-gaussian_filter(res,2,mode='wrap');del res
    gx=audit.deriv(hp,1);gy=audit.deriv(hp,0);mag=gx*gx+gy*gy;g=128
    rgb=tn.lin(src['albedo'])-tn.lin(actual[:,:,:3].astype(np.float32)/255);rgbhp=rgb-gaussian_filter(rgb,(8,8,0),mode='wrap');energy=np.mean(rgbhp*rgbhp,axis=2)
    den=np.maximum(1e-8,box(mag,g));d2=box(audit.deriv(hp2,0)**2+audit.deriv(hp2,1)**2,g)
    cd=np.maximum(1e-12,box(energy,g))
    feature=np.stack([den,cd,box(gx*gx-gy*gy,g)/den,box(2*gx*gy,g)/den,d2/den,box(mag*mag,g)/(den*den),box(energy*energy,g)/(cd*cd),box(tn.lin(src['albedo']).mean(axis=2),g)],axis=2)
    names=['height_gradient_energy','color_residual_energy','normalized_anisotropy','normalized_cross_covariance','fine_to_total_height_energy','height_slope_energy_kurtosis','color_energy_kurtosis','source_mean_linear_color']
    del rgb,rgbhp,energy,src,hp,hp2,gx,gy,mag
    out=[]
    for i,layer in enumerate(sequence(f['texture_lists'])):
        scale=float(layer['scale']);regions=sequence(layer['label_map']);k=len(regions)
        if k<1 or k>255:continue
        lookup=np.full(int(atomic.max())+1,-1,np.int32)
        for j,state in enumerate(regions):
            ids=np.asarray(state['list_of_atomic_superpixels'],np.int32).ravel();assert (lookup[ids]==-1).all();lookup[ids]=j
        assert (lookup[atomic]>=0).all();labels=lookup[atomic].astype(np.uint8)
        exact=Z.compress(labels.tobytes());prob=np.stack([box((labels==j).astype(np.float32),g) for j in range(k)],axis=2)
        q=np.argmax(prob,axis=2).astype(np.uint8);blob=state_packet(q,w,h,k,scale);fp=r/f'layer{i}_state128.oegstf';fp.write_bytes(blob)
        _,_,decoded=unpack(fp.read_bytes());assert np.array_equal(decoded,q)
        pal=np.random.default_rng(2021).integers(32,232,size=(k,3),dtype=np.uint8);Image.fromarray(pal[labels[::4,::4]]).save(r/f'layer{i}_author_label_display.png');Image.fromarray(pal[decoded]).resize((1024,1024),Image.Resampling.NEAREST).save(r/f'layer{i}_actual_paid_state128_display.png')
        groups=[]
        for j in range(k):
            a=feature[q==j];groups.append(dict(label=j,block_count=len(a),source_area_fraction=float(np.mean(labels==j)),source_local_feature_means=a.mean(0).tolist() if len(a) else None,source_local_feature_stds=a.std(0).tolist() if len(a) else None))
        mean=feature.mean((0,1));total=np.mean((feature-mean)**2,axis=(0,1));between=sum((row['block_count']/q.size)*(np.array(row['source_local_feature_means'])-mean)**2 for row in groups if row['block_count'])
        row=dict(layer=i,author_scale=scale,states=k,actual_exact_dense_label_Zstd_B=len(exact),actual_state128_packet_B=len(blob),actual_packet_sha256=sha(fp),actual_packet=str(fp),source_label_majority_coverage=float(np.max(prob,axis=2).mean()),state_feature_names=names,source_between_state_fraction_of_feature_variance=(between/np.maximum(1e-30,total)).tolist(),groups=groups,author_label_display=str(r/f'layer{i}_author_label_display.png'),actual_paid_state_display=str(r/f'layer{i}_actual_paid_state128_display.png'))
        print('C23_STATE',i,scale,k,len(blob),row['source_label_majority_coverage'],row['source_between_state_fraction_of_feature_variance'],flush=True);out.append(row)
    write_json(r/'summary.json',dict(status='EXACT_ACTUAL_AUTHOR_LABEL_OUTPUT_STATE_ONLY_PAID_CAPACITY_NOT_MATERIAL_PACKET',author_output=str(M),author_output_sha256=sha(M),actual_author_full_output_B=M.stat().st_size,original_atomic_checkpoint_exact=True,actual_label_layers=out,scope='State-field actual paid representation only, no author physical near-lossless or nine-channel claim. Source descriptive variance, no visual hard threshold.'))
if __name__=='__main__':main()
