"""C36 paid full-native original artist graph, actual independent original CLI decoder.
Original tool full material generation is explicitly NOT an independently random-access runtime.
"""
from pathlib import Path
import argparse,sys,time,json,struct,zlib,subprocess,math,os
import cv2,numpy as np,zstandard as zstd
import codec as cc,source_correspondence as corr,prepare_mesh as pm
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
from oegproc.bc_tail import gpu_lock
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C36_artist_graph';R=cc.R/'C36_artist_graph'
AUTHOR=cc.W/'C35_material_maker';PORT=AUTHOR/'portable/material_maker_1_8_windows';EXE=PORT/'material_maker.exe'
EXESHA='db80a31620e44c25c1c590c58766ed12bc3efe9ee47bbc6029bc11b6e7789871'
OVERSHA='a606c9e67948f0514f311b4800f71af39bc8a00dc0cb991db028fae2891f3bb8'
WAITSHA='556835a43ae8248035b6fcaa83fd231f2938e0ad334cafda5dee398973b3d827'
MAGIC=b'OEGAUT36';H=struct.Struct('<8sHHHii4fB');Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
def idle():
    rows=[]
    for _ in range(4):
        try:
            q=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip().split(',')
            rows.append((int(q[0]),int(q[1]),float(q[2])));time.sleep(.5)
        except Exception:return False,rows
    proc=subprocess.check_output(['tasklist','/FO','CSV','/NH'],text=True,errors='replace').lower()
    busy=any(k in proc for k in ('funsim','blender.exe','unity.exe','unrealeditor.exe','material_maker.exe'))
    return not busy and all(u<=25 and m<2500 and p<=35 for u,m,p in rows),rows
def graph_refs(x):
    # Inspect actual serialized graph type/filename fields; any external asset must be explicitly paid.
    out=[]
    def visit(a):
        if isinstance(a,dict):
            for k,v in a.items():
                if isinstance(v,str) and k.lower() in ('filename','file_name','path','image_path','resource_path','source_file','image') and '$(' not in v and v.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tga','.exr','.tiff','.ptex','.dds','.webp')):
                    out.append(dict(key=k,value=v))
                visit(v)
        elif isinstance(a,list):
            for v in a:visit(v)
    visit(x);return out
def pack(mi,graph,shift,gain,offset,flip_y,graph_preview_color,graph_raw_color):
    assert not (graph_preview_color and graph_raw_color)
    w=W/f'mat{mi}';r=R/f'mat{mi}';s=json.loads((r/'actual_paid_sevenfield_base.json').read_text('utf8'))
    h,ww=s['native_hw'];cap=math.floor(h*ww*.05/8)
    g=Path(graph).read_bytes();refs=graph_refs(json.loads(g))
    assert not refs,('Graph external assets need explicit paid data',refs)
    encoded=Z.compress(g);assert ZD.decompress(encoded)==g
    blob=H.pack(MAGIC,mi,h,ww,*shift,*gain,*offset,int(flip_y)|(int(graph_preview_color)<<1)|(int(graph_raw_color)<<2));led={}
    blob=cc.partpack(blob,'original_complete_author_graph_zstd',led,encoded)
    for a in s['actual_fields']:
        p=Path(a['path']);assert sha(p)==a['sha'];blob=cc.partpack(blob,a['name'],led,p.read_bytes())
    blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
    file=w/'actual.oegaut';file.write_bytes(blob)
    receipt=dict(material=mi,native_wh=[ww,h],actual_budget=cap,actual_bytes=len(blob),actual_bpp=len(blob)*8/(h*ww),actual_packet_sha=sha(file),sections_B=led,header_crc_B=len(blob)-sum(led.values()),actual_graph_source_sha=sha(Path(graph)),actual_graph_raw_B=len(g),external_graph_file_refs=refs,source_normal_transform=dict(shift_yx=list(shift),gain_xy=list(gain),offset_xy=list(offset),flip_y=bool(flip_y)),source_color_mode='ACTUAL_AUTHOR_PREVIEW_TINT' if graph_preview_color else ('ACTUAL_AUTHOR_RAW_ALBEDO' if graph_raw_color else 'PAID_SOURCE_BASE'),source_reference_code_read_by_decoder=False,status='ACTUAL_COMPLETE_PACKET_WITHIN_CAP' if len(blob)<=cap else 'ACTUAL_PACKET_OVER_CAP_NO_RENDER')
    write_json(r/'actual_packet_ledger.json',receipt);print('C36_PACKET',mi,len(blob),cap,led,flush=True)
    return file,receipt
def unpack(data):
    assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
    magic,mi,h,w,dy,dx,gx,gy,ox,oy,flip=H.unpack_from(data);assert magic==MAGIC and flip in (0,1,2,3,4,5)
    off=H.size;parts=[]
    for _ in range(4):
        n=struct.unpack_from('<I',data,off)[0];off+=4
        assert n>0 and off+n<=len(data)-4;parts.append(data[off:off+n]);off+=n
    assert off==len(data)-4
    graph=ZD.decompress(parts[0]);assert not graph_refs(json.loads(graph))
    return mi,h,w,(dy,dx),(gx,gy),(ox,oy),flip,graph,parts[1:]
def preview_color(graph,work,shift,h,w):
    # Literal original #2086 material_export.preview_shader color expression, not generic synthesis.
    m=next(n for n in json.loads(graph)['nodes'] if n['type']=='material_export')
    formula='mix(mix(mix($albedo_color.rgb, $second_tint.rgb, mask.g), $moss_tint.rgb, mask.b), $joint_tint.rgb, mask.r)'
    assert formula in m['shader_model']['preview_shader']
    assert m['shader_model']['outputs'][0]['rgba']=='vec4($albedo_tex($uv), $opacity_tex($uv))'
    assert m['shader_model']['outputs'][14]['rgba']=='$mask_tex($uv)'
    def read(name):
        a=cv2.imread(str(work/f'decoded_{name}.png'),cv2.IMREAD_UNCHANGED)
        assert a.shape[:2]==(h,w) and a.shape[-1]>=3 and a.dtype in (np.uint8,np.uint16)
        return a[:,:,:3][:,:,::-1].astype(np.float32)/np.iinfo(a.dtype).max
    def tint(k):
        x=m['parameters'][k];return np.array([x['r'],x['g'],x['b']],np.float32)
    def mix(a,b,t):return a*(1-t)+b*t
    raw=read('albedo');mask=read('mask')
    a=np.where(raw<=.04045,raw/12.92,((raw+.055)/1.055)**2.4)
    b=mix(tint('albedo_color'),tint('second_tint'),mask[:,:,1:2])
    b=mix(b,tint('moss_tint'),mask[:,:,2:3]);b=mix(b,tint('joint_tint'),mask[:,:,0:1])
    v=np.clip(a*b,0,1)
    srgb=np.where(v<=.0031308,v*12.92,1.055*np.power(v,1/2.4)-.055)
    return cc.c.rgb8(np.roll(srgb,shift,axis=(0,1)))
def raw_color(work,shift,h,w):
    # Actual original native author albedo (all source-directed graph color node parameters paid).
    a=cv2.imread(str(work/'decoded_albedo.png'),cv2.IMREAD_UNCHANGED)
    assert a.shape[:2]==(h,w) and a.shape[-1]>=3 and a.dtype in (np.uint8,np.uint16)
    a=a[:,:,:3][:,:,::-1].astype(np.float32)/np.iinfo(a.dtype).max
    return cc.c.rgb8(np.roll(a,shift,axis=(0,1)))
def decode(file):
    start=time.perf_counter();data=Path(file).read_bytes();mi,h,w,shift,gain,offset,flip,graph,parts=unpack(data)
    assert len(data)<=math.floor(h*w*.05/8)
    work=W/f'mat{mi}/actual_independent_graph_decode';work.mkdir(exist_ok=True)
    normal=work/'decoded_normal.png';graph_path=work/'decoded.ptex'
    graph_path.write_bytes(graph)
    assert sha(EXE)==EXESHA and sha(PORT/'override.cfg')==OVERSHA and sha(PORT/'c35_wait_device.gd')==WAITSHA
    assert h==w # Original CLI requested native square dimension, never resize author normal.
    ready,samples=idle()
    if not ready:raise RuntimeError(('GPU busy; source-free author decoder deferred',samples))
    cmd=[str(EXE),'--export-material','--target','Blender','--size',str(h),'-o',str(work),str(graph_path)]
    # Independent actual original EXE reads only unpacked paid graph, no original source asset paths.
    with gpu_lock('oegproc-c36-actual-source-free-author-graph',timeout_sec=5):
        t=time.perf_counter()
        run=subprocess.run(cmd,cwd=PORT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=160,creationflags=subprocess.CREATE_NO_WINDOW)
        dt=time.perf_counter()-t
    (work/'actual_independent_cli.log').write_bytes(run.stdout)
    actual_outputs=[dict(name=p.name,B=p.stat().st_size,sha=sha(p)) for p in sorted(work.glob('decoded_*')) if p.is_file()]
    receipt=dict(command=cmd,returncode=run.returncode,actual_native_author_seconds=dt,actual_gpu_idle_samples=samples,actual_complete_author_outputs=actual_outputs,actual_exe_sha=sha(EXE),actual_override_sha=sha(PORT/'override.cfg'),actual_startup_sync_sha=sha(PORT/'c35_wait_device.gd'))
    write_json(R/f'mat{mi}/actual_source_free_original_cli.json',receipt)
    assert run.returncode==0 and normal.is_file()
    a=cv2.imread(str(normal),cv2.IMREAD_UNCHANGED)
    assert a.shape[:2]==(h,w) and a.shape[-1]>=3 and a.dtype in (np.uint8,np.uint16)
    v=a[:,:,:3][:,:,::-1].astype(np.float32)/np.iinfo(a.dtype).max*2-1
    v/=np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-8)
    # Original Blender output is normal OpenGL convention, any explicit correction is paid.
    z=np.maximum(v[:,:,2],.1);s=v[:,:,:2]/z[:,:,None]
    if flip&1:s[:,:,1]*=-1.
    s=s*np.asarray(gain,np.float32)+np.asarray(offset,np.float32);s=np.roll(s,shift,axis=(0,1))
    n=np.sqrt(1+np.sum(s*s,axis=-1))
    base=cc.decode_base(parts,w,h,work);lo=corr.grid_sample(base,(0,0,w,h),w,h)
    out=np.empty((h,w,9),np.uint8);out[:,:,:3]=preview_color(graph,work,shift,h,w) if flip&2 else (raw_color(work,shift,h,w) if flip&4 else lo[:,:,:3]);out[:,:,3:5]=cc.c.rgb8(s/n[:,:,None]*.5+.5);out[:,:,5:]=lo[:,:,3:]
    p=W/f'mat{mi}/reconstructed_u8.npy';np.save(p,out)
    shared=[dict(name=p.name,actual_B=p.stat().st_size,sha=sha(p)) for p in (EXE,PORT/'override.cfg',PORT/'c35_wait_device.gd')]
    result=dict(status='ACTUAL_COMPLETE_FULL_NATIVE_ORIGINAL_GRAPH_RESEARCH_NO_RANDOM_ACCESS_QUALIFICATION',actual_packet_sha=sha(file),actual_B=len(data),actual_native_hw=[h,w],actual_complete_native_nine_sha=sha(p),actual_complete_nine_B=out.nbytes,actual_source_independent_graph_only=True,actual_paid_source_other_seven_fields_exact=not bool(flip&6),actual_paid_source_last_four_numeric_fields_exact=True,source_color_mode='ACTUAL_AUTHOR_PREVIEW_TINT' if flip&2 else ('ACTUAL_AUTHOR_RAW_ALBEDO' if flip&4 else 'PAID_SOURCE_BASE'),actual_full_generation_seconds=time.perf_counter()-start,actual_shared_original_research_runtime_B=sum(q['actual_B'] for q in shared),actual_shared_runtime_files=shared,product_static_pack_not_built=True,local_random_access='NOT_QUALIFIED: original whole graph CLI renders full materials with global intermediate buffers, no local crop called independent.',scope='Offline original author reference only, no BC/Mip/GTX target or global static runtime certification.')
    write_json(R/f'mat{mi}/actual_decode.json',result)
    print('C36_REAL_COMPLETE_DECODE',mi,len(data),out.nbytes,dt,flush=True)
    return out
def references(mi):
    w=W/f'mat{mi}';r=R/f'mat{mi}';p=w/'reconstructed_u8.npy'
    data=np.load(p,mmap_mode='r');sc,md,src=canonical_source(mi)
    native=save_ab(src,cc.c.to_maps(data),r)
    export=pm.export(cc.c.to_maps(data),w/'mesh_render','reconstruction')
    write_json(r/'actual_native_and_mesh_reference.json',dict(native_ab=native,actual_reconstruction_sha=sha(p),actual_packet_sha=sha(w/'actual.oegaut'),mesh_texture_exports=export))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pack','decode','reference']);p.add_argument('material',type=int);p.add_argument('--graph');p.add_argument('--shift',nargs=2,type=int,default=[0,0]);p.add_argument('--gain',nargs=2,type=float,default=[1.,1.]);p.add_argument('--offset',nargs=2,type=float,default=[0.,0.]);p.add_argument('--flip-y',action='store_true');p.add_argument('--graph-preview-color',action='store_true');p.add_argument('--graph-raw-color',action='store_true');args=p.parse_args()
    if args.mode=='pack':pack(args.material,args.graph,args.shift,args.gain,args.offset,args.flip_y,args.graph_preview_color,args.graph_raw_color)
    elif args.mode=='decode':decode(W/f'mat{args.material}/actual.oegaut')
    else:references(args.material)
if __name__=='__main__':main()
