"""Actual C33 source-free packet interface and full/local original author decoding.
Complete old C10 bytes retained; decoded non-normal fields and nonselected charts exact C10."""
import struct,zlib,sys,subprocess,os,json,time
from pathlib import Path
import numpy as np
from c33_pptbf_qualify import W,R,ROOT,AUTHOR,ENV,sha,save,gpu_state,idle
HEAD=struct.Struct('<8sIHH17fbfH');MAGIC=b'OEGPPT01'
N=394
PACKET=W/'actual.oegppt'
RECTS=[(2192,1696,288,288),(2400,736,288,288),(3060,1280,288,288)]
def pack():
    from c33_pptbf_source import BASE
    b=BASE.read_bytes();assert len(b)==51472
    fit=json.loads((R/'inverse_fit.json').read_text('utf-8'));source=json.loads((R/'source_capacity.json').read_text('utf-8'))
    assert fit['successful'] and len(fit['actual_candidate_parameters'])==17
    g=np.zeros(N,np.float32)
    for i in (350,217,316):
        vals=[p['native_slope_norm'] for p in source['selected_stationary_patches'] if p['chart']==i]
        assert vals;g[i-1]=float(np.median(vals))
    gt=g.astype('<f2').tobytes()
    h=HEAD.pack(MAGIC,len(b),4096,2048,*fit['actual_candidate_parameters'],fit['sign'],fit['raw_slope_norm'],N)
    body=h+b+gt;packet=body+struct.pack('<I',zlib.crc32(body)&0xffffffff)
    assert len(packet)<=52428;assert not PACKET.exists();PACKET.write_bytes(packet)
    save('packet_ledger.json',dict(status='ACTUAL_COMPLETE_C33_PBR_SOURCE_FREE_PACKET',packet=str(PACKET),packet_sha256=sha(PACKET),actual_bytes=len(packet),native_wh=[4096,2048],bpp=8*len(packet)/(4096*2048),baseline_byte_for_byte=len(b),incremental_bytes=len(packet)-len(b),all_header_B=len(h),all_paid_chart_gain_B=len(gt),crc_B=4,selected_charts=[350,217,316],float16_gain=[float(g[i-1]) for i in (350,217,316)],base_sha256=sha(BASE),all_other_C10_fields_retained=True,global_shared_author_source_code_B_no_weights=(AUTHOR/'pptbf_opencl.cl').stat().st_size+(AUTHOR/'noise.h').stat().st_size))
def unpack(p):
    body=p[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',p[-4:])[0]
    mg,n,w,h,*tail=HEAD.unpack_from(body);assert mg==MAGIC and n==51472 and (w,h)==(4096,2048)
    args=np.asarray(tail[:17],np.float32);sign,norm,ng=tail[17:];assert sign in (-1,1) and norm>1e-6 and ng==N
    base=body[HEAD.size:HEAD.size+n];g=np.frombuffer(body[HEAD.size+n:],dtype='<f2').astype(np.float32);assert len(g)==ng and np.isfinite(g).all()
    return base,w,h,args,int(sign),float(norm),g
def worker():
    from c33_pptbf_fit import Author
    raw=PACKET.read_bytes();base,w,h,args,sign,norm,g=unpack(raw);a=Author()
    t=time.monotonic();rows=[]
    # Decode actual paid parameters from final byte packet. Separate process and no encoder state.
    for y in range(0,h,256):
        z=a.height((-1,y-1,w+2,min(256,h-y)+2),args);assert np.isfinite(z).all()
        p=W/f'packet_height_y{y:04d}.npy';np.save(p,z)
        rows.append(dict(y=y,sha256=sha(p),actual_native_shape=list(z.shape)))
    loc=[]
    for i,(x,y,w0,h0) in enumerate(RECTS):
        z=a.height((x-1,y-1,w0+2,h0+2),args);assert np.isfinite(z).all()
        p=W/f'packet_local{i}.npy';np.save(p,z);loc.append(dict(rect=[x,y,w0,h0],sha256=sha(p)))
    save('packet_original_author_decode.json',dict(status='SOURCE_FREE_ORIGINAL_NATIVE_FORWARD_FROM_SERIALIZED_PACKET',packet_sha256=sha(PACKET),rows=rows,local=loc,seconds=time.monotonic()-t,device=a.device))
    return 0
def launch():
    if not PACKET.exists():pack()
    sys.path.insert(0,str(ROOT/'src'));from oegproc.bc_tail import gpu_lock
    a=gpu_state();print('BEFORE',a,flush=True)
    if not idle(a):return 100
    with gpu_lock('oegproc-c33-source-free-packet',timeout_sec=5):
        a=gpu_state();print('LOCKED',a,flush=True)
        if not idle(a):return 100
        with (R/'source_free_decode.log').open('wb') as f:
            z=subprocess.run([str(ENV),'-B',str(Path(__file__).resolve()),'worker'],cwd=AUTHOR,stdout=f,stderr=subprocess.STDOUT,timeout=120,env=dict(os.environ,PYOPENCL_NO_CACHE='1',PYTHONDONTWRITEBYTECODE='1'))
    return z.returncode
def synthesize():
    from c33_pptbf_source import chart_ownership
    import chart_codec as c,chart_data_fix as f
    from common import restrict_cpu,save_ab,canonical_source,write_json
    restrict_cpu();import cv2;cv2.setNumThreads(2)
    c.MAGIC=f.MAGIC;c.jxl_decode=f.new_decode
    base,w,h,args,sign,norm,g=unpack(PACKET.read_bytes());dd=W/'independent_decode';dd.mkdir(exist_ok=True)
    _,_,_,regions,pv,grid,stats=c.parse(base,dd)
    def compose(rect,raw):
        out,levels,st=c.decode_region(base,rect,dd)
        owners,lev=chart_ownership(regions,rect);assert np.array_equal(levels,lev)
        gn=np.r_[np.float32(0),g][owners]*np.float32(sign/norm)
        k=gn!=0
        dx=(raw[1:-1,2:]-raw[1:-1,:-2])*.5;dy=(raw[2:,1:-1]-raw[:-2,1:-1])*.5
        nx=out[:,:,3].astype(np.float32)/127.5-1;ny=out[:,:,4].astype(np.float32)/127.5-1
        nz=np.maximum(np.sqrt(np.maximum(0.,1-nx*nx-ny*ny)),.1)
        px=nx/nz+gn*dx;py=ny/nz+gn*dy;ll=np.sqrt(1+px*px+py*py)
        nnx=np.rint(np.clip(px/ll*.5+.5,0,1)*255).astype(np.uint8)
        nny=np.rint(np.clip(py/ll*.5+.5,0,1)*255).astype(np.uint8)
        out[:,:,3][k]=nnx[k];out[:,:,4][k]=nny[k]
        st.update(rect=list(rect),active_micro_pixels=int(np.count_nonzero(k)),kernel_output_bytes=raw.nbytes,paid_read_B=PACKET.stat().st_size,max_original_forward_halo=1)
        return out,st
    raw=np.empty((h+2,w+2),np.float32)
    for y in range(0,h,256):
        z=np.load(W/f'packet_height_y{y:04d}.npy')
        if y:assert np.array_equal(raw[y:y+2],z[:2])
        raw[y:y+z.shape[0]]=z
    rec,full=compose((0,0,w,h),raw)
    initial=np.load(f.W/'mat215/reconstructed_u8.npy',mmap_mode='r')
    changed=[int(np.count_nonzero(rec[:,:,j]!=initial[:,:,j])) for j in range(9)]
    assert all(v==0 for i,v in enumerate(changed) if i not in (3,4))
    loc=[]
    for i,(x,y,w0,h0) in enumerate(RECTS):
        rr=np.load(W/f'packet_local{i}.npy');assert np.array_equal(rr,raw[y:y+h0+2,x:x+w0+2])
        v,st=compose((x,y,x+w0,y+h0),rr);st.update(max_code_difference=int(np.max(np.abs(v.astype(np.int16)-rec[y:y+h0,x:x+w0].astype(np.int16)))),exact=bool(np.array_equal(v,rec[y:y+h0,x:x+w0])));assert st['exact'];loc.append(st)
    p=W/'reconstructed_u8.npy';np.save(p,rec)
    _,_,src=canonical_source(215);vis=save_ab(src,c.to_maps(rec),R/'native')
    write_json(R/'summary.json',dict(status='FULL_ACTUAL_NATIVE_INDEPENDENT_C33_MATERIAL_NOT_PRODUCT_CERTIFIED',packet=str(PACKET),packet_bytes=PACKET.stat().st_size,packet_sha=sha(PACKET),source_free_author_receipt=sha(R/'packet_original_author_decode.json'),full_native_shape=list(rec.shape),reconstruction=str(p),reconstruction_sha=sha(p),changed_codes=changed,full_decode=full,local=loc,native_ab=vis,scope='Original actual PPTBF source-free scalar and actual original corrected C10 full material, exactly three source-qualified paid chart gains, 1-pixel stencil. No new Mip/BC/GTX product qualification.'))
    print('C33_FULL',changed,full,loc,flush=True)
if __name__=='__main__':
    raise SystemExit(worker() if len(sys.argv)>1 and sys.argv[1]=='worker' else (synthesize() or 0) if len(sys.argv)>1 and sys.argv[1]=='synthesize' else launch())
