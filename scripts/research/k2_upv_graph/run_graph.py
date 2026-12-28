"""Paid graph pack and independent source-free native Cycles reference decode."""
import argparse,struct,zlib,subprocess,sys,time,hashlib,json
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import zstandard as zstd
from graph_common import setup,ROOT,WORK,REPORT,BLENDER,canonical_source,save_ab,sha,restrict_cpu,write_json
from run_a0 import paid_channel,parse_channel
from oegproc.gltf_io import _linear_to_srgb
MAGIC=b'UPVGRPH1';FMT='<8sHHIII';MAX_DSL=65536

def compile_author(dsl,out):
    from shader_agent.tools import validate_dsl
    from shader_agent.dsl.graph import ShaderGraph,ShaderGraphParser
    check=validate_dsl(dsl)
    if not check['ok']:raise ValueError(check)
    graph=ShaderGraph.from_dsl(dsl)
    forbidden={'ShaderNodeTexImage','ShaderNodeTexEnvironment','ShaderNodeScript','ShaderNodeGroup','ShaderNodeDisplacement','ShaderNodeAmbientOcclusion','ShaderNodeBevel','ShaderNodeGeometry'}
    if any(v.node_type in forbidden for v in graph.nodes.values()):raise ValueError('Nonlocal/reference-dependent or unsupported nodes')
    # Source-free graph is a textual declarative DSL parsed/compiled by unmodified author tools.
    code=ShaderGraphParser.to_bpy(graph);out.write_text(code,'utf-8',newline='\n')
    return check,code

def encode(mi,dsl_path,packet):
    dsl=dsl_path.read_bytes();dsl.decode('utf-8')
    if len(dsl)>MAX_DSL:raise ValueError('DSL length')
    _,_,maps=canonical_source(mi);w,h=maps['nx'].shape[::-1]
    sections=[zstd.ZstdCompressor(level=19).compress(dsl),paid_channel(maps['ao']),paid_channel(maps['aux'])]
    body=struct.pack(FMT,MAGIC,w,h,*map(len,sections))+b''.join(sections);blob=body+struct.pack('<I',zlib.crc32(body)&0xffffffff);packet.write_bytes(blob)
    return {'packet':str(packet),'packet_bytes':len(blob),'bpp':8*len(blob)/(w*h),'sha256':sha(packet),'raw_graph_bytes':len(dsl),'paid_graph_bytes':len(sections[0]),'paid_AO_bytes':len(sections[1]),'paid_Aux_bytes':len(sections[2]),'header_crc_bytes':struct.calcsize(FMT)+4,'native_wh':[w,h],'material':mi,'raw_dsl_sha256':sha(dsl_path)}

def parse_packet(packet):
    b=packet.read_bytes();sz=struct.calcsize(FMT)
    if len(b)<sz+4 or (zlib.crc32(b[:-4])&0xffffffff)!=struct.unpack('<I',b[-4:])[0]:raise ValueError('Bad CRC')
    m,w,h,*lens=struct.unpack(FMT,b[:sz])
    if m!=MAGIC or w!=h or not 1<=w<=4096 or sz+sum(lens)+4!=len(b):raise ValueError('Invalid packet')
    sec=[];ptr=sz
    for l in lens:sec.append(b[ptr:ptr+l]);ptr+=l
    dsl=zstd.ZstdDecompressor().decompress(sec[0],max_output_size=MAX_DSL).decode('utf-8');return w,dsl,sec[1:]

def funsim_active():
    if sys.platform!='win32':return False
    result=subprocess.run(['tasklist','/FI','IMAGENAME eq funsim-viewer.exe','/FO','CSV','/NH'],capture_output=True,text=True,errors='replace')
    if result.returncode==0:return 'funsim-viewer.exe' in result.stdout.lower()
    fallback=subprocess.check_output(['powershell.exe','-NoProfile','-Command',"if (Get-Process -Name funsim-viewer -ErrorAction SilentlyContinue) { 'ACTIVE' } else { 'IDLE' }"],text=True,errors='replace')
    return 'ACTIVE' in fallback

def decode_bake(packet,out,device,region=None):
    # Decoder accepts only the packet, the pinned global author compiler/Blender, and optional explicit coordinate region.
    n,dsl,extra=parse_packet(packet);out.mkdir(exist_ok=True,parents=True);script=out/'compiled_from_paid_graph.py'
    check,code=compile_author(dsl,script)
    cmd=[str(BLENDER),'-b','--factory-startup','--threads','2','--python-exit-code','1','--python',str(Path(__file__).with_name('blender_bake.py')),'--',str(script),str(out),str(n),'--device',device,'--threads','2']
    if region:cmd+=['--region',*map(str,region)]
    if device=='cuda':
        from oegproc.bc_tail import gpu_lock
        lock=gpu_lock()
    else:lock=nullcontext()
    start=time.perf_counter()
    with lock, (out/'blender_bake.log').open('w',encoding='utf-8') as log:
        if device=='cuda':
            if funsim_active():raise RuntimeError('FunSim active before GPU: use CPU')
            # Recheck immediate device availability before a CUDA child; do not rely on a stale outer status.
            for _ in range(2):
                stat=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).splitlines()[0]
                util,used,total=map(int,stat.split(','))
                if util>15 or total-used<4000 or funsim_active():raise RuntimeError('User GPU presently occupied; use CPU')
                time.sleep(.25)
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=out)
            try:
                while proc.poll() is None:
                    if funsim_active():
                        # Cancel only our own Blender task, never an external process.
                        proc.terminate();proc.wait(timeout=10)
                        raise RuntimeError('GPU preempted by user FunSim; resume CPU')
                    time.sleep(.4)
                if proc.returncode:raise subprocess.CalledProcessError(proc.returncode,cmd)
            finally:
                if proc.poll() is None:proc.terminate();proc.wait(timeout=10)
        else:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=out)
    receipt=json.loads((out/'bake_receipt.json').read_text('utf-8'));receipt['independent_total_seconds']=time.perf_counter()-start;receipt['compiler_node_count']=check['node_count'];receipt['compiled_sha256']=sha(script);write_json(out/'bake_receipt.json',receipt)
    normal=np.load(out/'normal.npy',allow_pickle=False)*2-1
    norm=np.linalg.norm(normal,axis=-1);norm_err=float(np.max(np.abs(norm-1)))
    if float(norm.min())<.1:raise RuntimeError('Invalid baked tangent normals')
    normal/=norm[...,None]
    albedo=np.clip(_linear_to_srgb(np.load(out/'basecolor.npy',allow_pickle=False)),0,1).astype(np.float32)
    result={'albedo':albedo,'nx':normal[...,0].copy(),'ny':normal[...,1].copy(),'rough':np.clip(np.load(out/'roughness.npy',allow_pickle=False),0,1),'metal':np.clip(np.load(out/'metallic.npy',allow_pickle=False),0,1)}
    # Extras actual paid U8/constant channels, physically identical to encoder in scope of selected precision.
    for k,b in zip(('ao','aux'),extra):
        if region and b[:1]==b'\x00' and len(b)==5:
            x,y,w,h=region;arr=np.full((h,w),struct.unpack('<f',b[1:])[0],np.float32)
        else:
            arr=parse_channel(b,n)
            if region:
                x,y,w,h=region;arr=arr[y:y+h,x:x+w].copy()
        result[k]=arr
    receipt['normal_unity_before_normalize_max_abs']=norm_err;write_json(out/'bake_receipt.json',receipt)
    return result,receipt

def main():
    p=argparse.ArgumentParser();p.add_argument('material',type=int,choices=[105,189]);p.add_argument('--variant',default='initial');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--region',nargs=4,type=int);p.add_argument('--decode-only',action='store_true');a=p.parse_args();setup();restrict_cpu()
    if not a.variant.isalnum():raise ValueError('Variant name')
    case=WORK/f'mat{a.material:03d}';packet=case/(a.variant+'.oegupvg');dsl=Path(__file__).parent/'candidates'/f'mat{a.material:03d}_{a.variant}.dsl'
    if not a.decode_only:
        ledger=encode(a.material,dsl,packet);write_json(case/f'{a.variant}_packet_ledger.json',ledger);print('ACTUAL_PAID_PACKET',ledger,flush=True)
    dest=case/(a.variant+'_region' if a.region else a.variant+'_native');rec,receipt=decode_bake(packet,dest,a.device,a.region)
    print('ACTUAL_INDEPENDENT_BAKE',a.material,a.variant,receipt['independent_total_seconds'],flush=True)
    if not a.region:
        _,_,reference=canonical_source(a.material)
        visual=REPORT/f'mat{a.material:03d}_{a.variant}';evidence=save_ab(reference,rec,visual);write_json(case/f'{a.variant}_ab.json',evidence)
        print('NATIVE_A_B',visual,flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
