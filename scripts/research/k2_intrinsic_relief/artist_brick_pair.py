"""C44 true paid original shared manufactured brick artist graph + two physical source aliases."""
from pathlib import Path
import sys,json,struct,zlib,time,subprocess,argparse
import numpy as np,cv2,zstandard as zstd
import codec as cc,source_correspondence as corr,chart_data_fix as fix,prepare_mesh as pm
from material_graph_packet import EXE,PORT,EXESHA,OVERSHA,WAITSHA,idle,graph_refs
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
from oegproc.bc_tail import gpu_lock
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C44_artist_brick/pair_package';R=cc.R/'C44_artist_brick'
MAGIC=b'OEGBRK44';H=struct.Struct('<8sHHHHii4fB');Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
ALIASES=(5,87);CAP=104857;NAMES=('albedo_color','second_tint','third_tint','mortar_tint')
def pack(graph,palette,shift,flip_y,gain,offset):
    p=Path(graph);g=p.read_bytes();src=json.loads(g);assert not graph_refs(src)
    m=next(n for n in src['nodes'] if n['type']=='material_export')
    expr='mix(mix(mix($albedo_color.rgb, $second_tint.rgb, mask.g), $third_tint.rgb, mask.b), $mortar_tint.rgb, mask.r)'
    assert expr in m['shader_model']['preview_shader'];assert m['parameters']['size']==12
    assert next(n for n in src['nodes'] if n['type']=='normal_map2')['parameters']['size']==12
    pal=json.loads(Path(palette).read_text('utf8'))
    a=np.array([[pal[str(mi)][key] for key in NAMES] for mi in ALIASES],dtype='<f4')
    assert a.shape==(2,4,3) and np.all(np.isfinite(a)) and np.all(a>=0) and np.all(a<=1)
    b=H.pack(MAGIC,4096,4096,*ALIASES,*shift,*gain,*offset,int(flip_y));led={}
    b=cc.partpack(b,'original_full_artist_graph',led,Z.compress(g));b=cc.partpack(b,'actual_alias_palettes_linf32',led,a.tobytes())
    for mi in ALIASES:
        r=json.loads((R/f'mat{mi}/physical_alias_base.json').read_text('utf8'))
        for v in r['actual_paid_numeric_fields']:
            p1=Path(v['path']);assert sha(p1)==v['sha'];b=cc.partpack(b,f'mat{mi}_{v["name"]}',led,p1.read_bytes())
    b+=struct.pack('<I',zlib.crc32(b)&0xffffffff)
    file=W/'actual.oegbrk';file.write_bytes(b)
    receipt=dict(actual_bytes=len(b),actual_bpp=len(b)*8/4096**2,actual_group_budget=CAP,actual_old_closed_B=2505495,actual_packet_sha=sha(file),actual_graph_sha=sha(p),actual_raw_original_graph_B=len(g),actual_ledger=led,header_crc_B=len(b)-sum(led.values()),actual_alias_palette_linear_order=NAMES,actual_source_normal_transform=dict(shift_yx=shift,flip_y=flip_y,gain=gain,offset=offset),source_shape_graph_runtime_separately_charged=True,scope='Complete paid research pair packet; original author raw graph plus two palettes and independent real source physical fields, only shared original normal source texel denominator.')
    write_json(R/'actual_pair_packet_ledger.json',receipt);print('C44_ACTUAL_PAIR',len(b),led,flush=True)
    assert len(b)<=CAP
def unpack(file):
    b=Path(file).read_bytes();assert zlib.crc32(b[:-4])&0xffffffff==struct.unpack_from('<I',b,len(b)-4)[0]
    magic,h,w,a,bb,dy,dx,gx,gy,ox,oy,flip=H.unpack_from(b);assert (magic,h,w,a,bb)==(MAGIC,4096,4096,*ALIASES) and flip in (0,1)
    off=H.size;parts=[]
    for _ in range(6):
        n=struct.unpack_from('<I',b,off)[0];off+=4;assert n>0 and off+n<=len(b)-4
        parts.append(b[off:off+n]);off+=n
    assert off==len(b)-4
    return b, ZD.decompress(parts[0]), np.frombuffer(parts[1],'<f4').reshape(2,4,3),parts[2:],(dy,dx),(gx,gy),(ox,oy),flip
def linear(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4).astype(np.float32)
def srgb(x):
    c=np.clip(x,0,1);return np.where(c<=.0031308,12.92*c,1.055*np.power(c,1/2.4)-.055)
def read_png(work,name):
    a=cv2.imread(str(work/f'decoded_{name}.png'),cv2.IMREAD_UNCHANGED)
    assert a.shape[:2]==(4096,4096) and a.shape[2]>=3 and a.dtype in (np.uint8,np.uint16)
    return a[:,:,:3][:,:,::-1].astype(np.float32)/np.iinfo(a.dtype).max
def decode():
    file=W/'actual.oegbrk';start=time.perf_counter();data,g,p,parts,shift,gain,offset,flip=unpack(file);assert len(data)<=CAP
    work=W/'actual_independent_cli';work.mkdir(exist_ok=True);src=work/'decoded.ptex';src.write_bytes(g)
    assert not graph_refs(json.loads(g))
    assert sha(EXE)==EXESHA and sha(PORT/'override.cfg')==OVERSHA and sha(PORT/'c35_wait_device.gd')==WAITSHA
    ok,samples=idle()
    if not ok:raise RuntimeError(('GPU occupied, author original decode deferred',samples))
    args=[str(EXE),'--export-material','--target','Blender','--size','4096','-o',str(work),str(src)]
    with gpu_lock('oegproc-c42-original-source-free-shared-brick',timeout_sec=5):
        t=time.perf_counter();run=subprocess.run(args,cwd=PORT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=280,creationflags=subprocess.CREATE_NO_WINDOW);seconds=time.perf_counter()-t
    (work/'actual_independent_cli.log').write_bytes(run.stdout)
    files=[dict(name=x.name,actual_B=x.stat().st_size,sha=sha(x)) for x in sorted(work.glob('decoded_*')) if x.is_file()]
    write_json(R/'actual_source_free_original_cli.json',dict(actual_command=args,returncode=run.returncode,actual_author_export_seconds=seconds,actual_idle_samples=samples,actual_raw_author_outputs=files,actual_exe_sha=sha(EXE)))
    assert run.returncode==0
    v=read_png(work,'normal')*2-1;v/=np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-8)
    if flip:v[:,:,1]*=-1
    if gain!=(1.,1.) or offset!=(0.,0.):
        slope=v[:,:,:2]/np.maximum(v[:,:,2],.1)[:,:,None]
        slope=slope*np.array(gain,np.float32)+np.array(offset,np.float32)
        vxy=slope/np.sqrt(1+np.sum(slope*slope,axis=2,keepdims=True))
    else:vxy=v[:,:,:2]
    n=cc.c.rgb8(np.roll(vxy,shift,axis=(0,1))*.5+.5)
    raw=linear(read_png(work,'albedo'));mask=read_png(work,'mask')
    # Literal #2077 author preview ALBEDO mask mapping: base->second.g->third.b->mortar.r.
    def mix(a,b,t):return a*(1-t)+b*t
    rows=[]
    for i,mi in enumerate(ALIASES):
        a=p[i];t=mix(a[0],a[1],mask[:,:,1:2]);t=mix(t,a[2],mask[:,:,2:3]);t=mix(t,a[3],mask[:,:,0:1])
        color=cc.c.rgb8(np.roll(srgb(raw*t),shift,axis=(0,1)))
        ph=np.concatenate([fix.group_decode(parts[2*i],work/f'numeric{mi}'),corr.unpack_scalar(parts[2*i+1],256,256,work/f'aux{mi}')[:,:,None]],axis=-1)
        lo=corr.grid_sample(ph,(0,0,4096,4096),4096,4096);u=np.empty((4096,4096,9),np.uint8)
        u[:,:,:3]=color;u[:,:,3:5]=n;u[:,:,5:]=lo
        fn=W/f'mat{mi}/reconstructed_u8.npy';np.save(fn,u);rows.append(dict(material=mi,actual_output_B=u.nbytes,actual_native_nine_sha=sha(fn),actual_paid_numeric_reduced_grid_decode=True,actual_graph_shared_normal_sha=__import__('hashlib').sha256(memoryview(np.ascontiguousarray(n))).hexdigest()))
    shared=[dict(name=x.name,actual_B=x.stat().st_size,sha=sha(x)) for x in (EXE,PORT/'override.cfg',PORT/'c35_wait_device.gd')]
    res=dict(status='ACTUAL_COMPLETE_SHARED_ORIGINAL_GRAPH_SOURCE_INDEPENDENT_NO_CERTIFICATION',actual_packet_sha=sha(file),actual_material_group_B=len(data),actual_shared_native_texels=4096**2,actual_aliases=rows,actual_full_pair_seconds=time.perf_counter()-start,actual_shared_original_research_tool_dependencies=shared,actual_shared_research_tool_B=sum(v['actual_B'] for v in shared),bounded_local_random_access='NOT_QUALIFIED original whole author graph intermediate buffers/full output; no crop presented as independent',scope='Complete actual original program and source aliases; no product runtime, BC/Mip or static pack claim.')
    write_json(R/'actual_independent_full_pair_decode.json',res);print('C44_COMPLETE_SOURCE_FREE_PAIR',len(data),seconds,flush=True)
def references():
    for mi in ALIASES:
        r=R/f'mat{mi}';w=W/f'mat{mi}';u=np.load(w/'reconstructed_u8.npy',mmap_mode='r')
        sc,md,src=canonical_source(mi);a=save_ab(src,cc.c.to_maps(u),r)
        h=pm.export(cc.c.to_maps(u),w/'mesh_render','reconstruction')
        write_json(r/'actual_native_and_mesh_reference.json',dict(actual_native_AB=a,actual_reconstruction_sha=sha(w/'reconstructed_u8.npy'),actual_texture_sha=h))
def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['pack','decode','reference']);a.add_argument('--graph');a.add_argument('--palette');a.add_argument('--shift',nargs=2,type=int,default=[0,0]);a.add_argument('--gain',nargs=2,type=float,default=[1.,1.]);a.add_argument('--offset',nargs=2,type=float,default=[0.,0.]);a.add_argument('--flip-y',action='store_true');q=a.parse_args()
    if q.mode=='pack':pack(q.graph,q.palette,q.shift,q.flip_y,q.gain,q.offset)
    elif q.mode=='decode':decode()
    else:references()
if __name__=='__main__':main()
