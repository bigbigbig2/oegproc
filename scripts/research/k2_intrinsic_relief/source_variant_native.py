"""C35 actual full-native registered source variant residual; not a material packet."""
from pathlib import Path
import time, json, struct, zlib, gc
import cv2, numpy as np, zstandard as zstd
from source_variant_capacity import ROOT,W,R,original,actual_data,linear,code,sha,write_json,UniversalGltfScene,paths,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
Z=zstd.ZstdCompressor(level=3);ZD=zstd.ZstdDecompressor()
H=struct.Struct('<8sHHIIiiB');MAGIC=b'OEGSRCV1'
def prediction(a,h,w,k,gain,offset,sy,sx):
    # Original source numeric semantics and mature OpenCV area/linear normalized resize.
    x=linear(a,k)
    if x.shape[:2]!=(h,w):
        x=cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA if x.shape[0]>=h and x.shape[1]>=w else cv2.INTER_LINEAR)
        if x.ndim==2:x=x[:,:,None]
    x=np.roll(x,(sy,sx),(0,1))
    if gain is None:return x
    return code(x*gain+offset,k)
def fit(a,b):
    assert a.shape==b.shape
    n=0;sx=sy=sxx=syy=sxy=0.
    # Ordinary full source least squares moments in stable float64 strips.
    for start in range(0,a.shape[0],128):
        u=a[start:start+128].reshape(-1,a.shape[-1]).astype(np.float64)
        v=b[start:start+128].reshape(-1,b.shape[-1]).astype(np.float64)
        n+=len(u);sx+=u.sum(0);sy+=v.sum(0);sxx+=(u*u).sum(0);syy+=(v*v).sum(0);sxy+=(u*v).sum(0)
    xx=np.maximum(sxx-sx*sx/n,0.);yy=np.maximum(syy-sy*sy/n,0.);xy=sxy-sx*sy/n
    g=np.divide(xy,xx,out=np.zeros_like(xy),where=xx>1e-8);o=sy/n-g*sx/n
    corr=np.divide(xy,np.sqrt(xx*yy),out=np.zeros_like(xy),where=xx*yy>1e-16)
    return g.astype('<f2'),o.astype('<f2'),corr.tolist()
def run():
    data=json.loads((R/'source_variant_capacity.json').read_text('utf8'))
    inv={x['im_id']:x for x in json.loads((R/'actual_source_slot_inventory.json').read_text('utf8'))['rows']}
    groups={tuple(sorted(x['ids'])) for x in data['exact_groups']}
    candidates=[];seen=set()
    for row in sorted(data['measured_pairs'],key=lambda r:-r['target_old_B']):
        a,b=row['donor'],row['target'];ka,kb=inv[a],inv[b]
        if min(row['low128'],row['high128'])<.7:continue
        if ka['actual_relevant_code_sha']==kb['actual_relevant_code_sha'] and ka['native_hw']==kb['native_hw']:continue
        pair=tuple(sorted([a,b]))
        if pair in seen:continue
        seen.add(pair);candidates.append(row)
        if len(candidates)==3:break
    scene=UniversalGltfScene(paths.BISTRO_GLTF_PATH);rows=[]
    for row in candidates:
        start=time.perf_counter();a,b=row['donor'],row['target'];ka,kb=inv[a],inv[b]
        donor=actual_data(scene,ka);target=actual_data(scene,kb)
        h,w,c=target.shape;k=kb['role'];sy,sx=row['shift128_yx']
        sy=round(sy*h/128);sx=round(sx*w/128)
        x=prediction(donor,h,w,k,None,None,sy,sx);y=linear(target,k)
        gain,offset,native_corr=fit(x,y);del y
        candidate=code(x*gain.astype(np.float32)+offset.astype(np.float32),k);del x
        residual=(target.astype(np.int16)-candidate.astype(np.int16)).astype('<i2')
        blob=H.pack(MAGIC,a,b,h,w,sy,sx,c)+gain.tobytes()+offset.tobytes()+Z.compress(residual.tobytes())
        blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
        p=W/f'DIAGNOSTIC_ONLY_lossless_source_slot_{a}_to_{b}.oegvar';p.write_bytes(blob)
        # Independently use serialized values and actual donor source, not encoder prediction.
        q=p.read_bytes();assert zlib.crc32(q[:-4])&0xffffffff==struct.unpack_from('<I',q,len(q)-4)[0]
        mm,aa,bb,hh,ww,dy,dx,cc=H.unpack_from(q);assert (mm,aa,bb,hh,ww,cc)==(MAGIC,a,b,h,w,c)
        g=np.frombuffer(q,dtype='<f2',count=c,offset=H.size).astype(np.float32)
        o=np.frombuffer(q,dtype='<f2',count=c,offset=H.size+2*c).astype(np.float32)
        packed_res=np.frombuffer(ZD.decompress(q[H.size+4*c:-4]),dtype='<i2').reshape(h,w,c)
        dec=prediction(donor,hh,ww,k,g,o,dy,dx).astype(np.int16)+packed_res
        assert np.array_equal(dec,target)
        rr=dict(donor=a,target=b,source_role=k,native_hw=[h,w],donor_hw=list(donor.shape[:2]),native_source_corr=native_corr,actual_source_shift_yx=[sy,sx],actual_paid_gain=g.tolist(),actual_paid_offset=o.tolist(),actual_mean_abs_code_residual=np.mean(np.abs(residual),axis=(0,1)).tolist(),actual_p95_abs_code_residual=np.quantile(np.abs(residual),.95,axis=(0,1)).tolist(),actual_residual_packet_B=len(blob),actual_packet_sha=sha(p),actual_source_code_reconstruction_exact=True,old_donor_B=ka['bytes'],old_target_B=kb['bytes'],scope='Actual serialized lossless relevant source-slot diagnostic with original donor raw source as causal reference. Not material packet, no free donor or product/scene credit.',seconds=time.perf_counter()-start)
        rows.append(rr);write_json(R/'actual_full_native_variant_diagnostics.json',dict(rows=rows))
        print('C35_NATIVE_VARIANT',a,b,native_corr,len(blob),kb['bytes'],flush=True)
        del donor,target,candidate,residual,dec,packed_res,blob,q;gc.collect()
if __name__=='__main__':run()
