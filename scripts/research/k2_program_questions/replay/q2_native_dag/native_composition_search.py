import argparse, hashlib, itertools, json, math, os, pathlib, subprocess, time, zlib
import networkx as nx, numpy as np, zstandard as zstd
from PIL import Image
import sys
P=pathlib.Path(__file__).resolve().parent
ROOT=pathlib.Path(r'D:\oegproc')
B=ROOT/'artifacts'/'tmp_probes'/'k2_intrinsic_relief_20261228'/'C35_material_maker'
EXE=B/'portable'/'material_maker_1_8_windows'/'material_maker.exe'
ICD=pathlib.Path(r'C:\Program Files\Google\Chrome\Application\159.0.8154.113\vk_swiftshader_icd.json')
NODE_DIR=B/'author'/'addons'/'material_maker'/'nodes'
sys.path.insert(0,str(B/'exr_reader'))
import OpenEXR
def canon(x): return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def sha(p): return hashlib.file_digest(pathlib.Path(p).open('rb'),'sha256').hexdigest()
def node(name,kind,params,**kw):return dict(name=name,type=kind,seed_int=0,parameters=params,node_position=dict(x=0.,y=0.),**kw)
def connect(frm,to,port=0,src=0):return {'from':frm,'from_port':src,'to':to,'to_port':port}
def color(v):return dict(r=v,g=v,b=v,a=1.,type='Color')
def build(rows,cols,scale,topology,amount=.15,warp_amount=.015):
    nodes=[node('Material','material',dict(albedo_color=color(1.),ao=1.,depth_scale=.05,emission_energy=1.,flags_transparent=True,metallic=0.,normal=1.,roughness=1.,size=11,sss=1.),export_paths={}),
           node('B','bricks3',dict(bevel=.1,columns=cols,corner=.3,mortar=.08,pattern=0,repeat=1.,round=.1,row_offset=.5,rows=rows)),
           node('N','fbm2',dict(folds=0.,iterations=5.,noise=0.,offset=0.,persistence=.5,scale_x=scale,scale_y=scale))]
    edges=[]; h='B'
    if topology in ('warp','warp_blend'):
        nodes.append(node('W','warp',dict(amount=warp_amount,eps=.065,mode=1)))
        edges += [connect(h,'W'),connect('N','W',1)];h='W'
    if topology in ('blend','warp_blend'):
        nodes.append(node('L','blend2',dict(amount1=amount,blend_type1=0),generic_size=1))
        edges += [connect(h,'L'),connect('N','L',1)];h='L'
    nodes += [node('Normal','normal_map2',dict(buffer=1.,param2=0.,size=11,strength=1.)),
              node('Rough','invert',{}),
              node('Color','colorize',dict(gradient=dict(type='Gradient',interpolation=1,points=[dict(r=v,g=v,b=v,a=1.,pos=p) for p,v in ((0.,.15),(1.,.65))])))]
    edges += [connect(h,'Normal'),connect('Normal','Material',4),connect(h,'Rough'),connect('Rough','Material',2),connect(h,'Color'),connect('Color','Material',0)]
    graph=dict(type='graph',name='Graph',label='Graph',parameters={},seed_int=0,node_position=dict(x=0.,y=0.),nodes=nodes,connections=edges)
    G=nx.DiGraph();G.add_nodes_from(n['name'] for n in nodes);G.add_edges_from((e['from'],e['to']) for e in edges)
    assert nx.is_directed_acyclic_graph(G)
    assert len({(e['to'],e['to_port']) for e in edges})==len(edges)
    for n in nodes:
        assert n['type']=='material' or (NODE_DIR/(n['type']+'.mmg')).is_file()
    return graph
def run_graph(graph,out,N):
    out.mkdir(parents=True,exist_ok=False);g=out/'candidate.ptex'
    graph=json.loads(canon(graph))
    for n in graph['nodes']:
        if n['type'] in ('material','normal_map2'):n['parameters']['size']=int(math.log2(N))
    g.write_bytes(canon(graph))
    env=os.environ.copy();env.update(VK_DRIVER_FILES=str(ICD),VK_ICD_FILENAMES=str(ICD))
    cmd=[str(EXE),'--export-material','--target','Blender','--size',str(N),'-o',str(out),str(g)]
    t=time.monotonic()
    with (out/'actual_native.log').open('wb') as f:
        try:r=subprocess.run(cmd,env=env,cwd=EXE.parent,stdout=f,stderr=subprocess.STDOUT,timeout=240,creationflags=subprocess.CREATE_NO_WINDOW)
        except subprocess.TimeoutExpired:raise RuntimeError('actual CPU native timeout')
    log=(out/'actual_native.log').read_text('utf8',errors='replace')
    assert r.returncode==0 and 'SwiftShader Device (Subzero)' in log and 'Files succesfully exported' in log,log
    fields={}
    def png(s):return np.asarray(Image.open(out/f'candidate_{s}.png'),dtype=np.float32)/255
    a=png('albedo');n=png('normal')[:,:,:3]*2-1;n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-8)
    fields.update(albedo=a[:,:,:3],nx=n[:,:,0],ny=-n[:,:,1],aux=a[:,:,3] if a.shape[-1]>3 else np.ones((N,N),np.float32))
    for k,s,default in [('rough','rough',1),('ao','occlusion',1),('metal','metal',0)]:
        p=out/f'candidate_{s}.exr'
        fields[k]=np.clip(OpenEXR.File(str(p),separate_channels=True).channels()['R'].pixels,0,1).astype(np.float32) if p.exists() else np.full((N,N),default,np.float32)
    assert all(v.shape[:2]==(N,N) and np.isfinite(v).all() for v in fields.values())
    return fields,dict(seconds=time.monotonic()-t,native_size=N,original_compiler=str(EXE),original_exe_sha256=sha(EXE),log_sha256=sha(out/'actual_native.log'),graph_sha256=sha(g),output_file_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file()})
def fit_score(a,b):
    return float(np.mean((a['albedo']-b['albedo'])**2)+.5*np.mean((a['rough']-b['rough'])**2)+.25*np.mean((a['nx']-b['nx'])**2)+.25*np.mean((a['ny']-b['ny'])**2))
def period_pairs(source):
    x=source['rough'];x=x-x.mean()
    f=np.abs(np.fft.rfft2(x))**2
    def energy(r,c):
        # Native staggered bricks may express vertical and horizontal harmonics jointly.
        return float(sum(f[i,c] for i in (0,r//2,r,2*r,(-r)%x.shape[0]))+sum(f[i,0] for i in (r,2*r)))
    return sorted(itertools.product((4,6,8),(3,5,7)),key=lambda t:energy(*t),reverse=True)
def packet(graph,out):
    raw=canon(graph); payload=zstd.ZstdCompressor(level=19).compress(raw)
    blob=b'OTG1'+len(raw).to_bytes(4,'little')+zlib.crc32(raw).to_bytes(4,'little')+payload
    out.write_bytes(blob)
    return len(blob)
def decode_packet(p):
    b=p.read_bytes();assert b[:4]==b'OTG1'
    raw=zstd.ZstdDecompressor().decompress(b[12:]);assert len(raw)==int.from_bytes(b[4:8],'little') and zlib.crc32(raw)==int.from_bytes(b[8:12],'little')
    return json.loads(raw)
def main():
    p=argparse.ArgumentParser();p.add_argument('observation',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    src=dict(np.load(a.observation));assert src['rough'].shape==(256,256)
    pairs=period_pairs(src);history=[]
    def evaluate(rows,cols,scale,topology,amount,warp):
        desc=dict(rows=rows,cols=cols,scale=scale,topology=topology,amount=amount,warp_amount=warp)
        if any(h['params']==desc for h in history):return
        assert len(history)<24
        g=build(**desc);out=a.out/f'candidate_{len(history):02d}'
        fields,receipt=run_graph(g,out,256)
        score=fit_score(src,fields);history.append(dict(params=desc,score=score,native=receipt))
        (a.out/'search_frozen_incremental.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        print(len(history),desc,score,flush=True)
    for r,c in pairs[:3]:
        for t in ('blend','warp','warp_blend'):
            evaluate(r,c,8,t,.15,.015)
    selected=sorted(history,key=lambda h:h['score'])[:3]
    for h in selected:
        q=h['params']
        for sc,am,wa in [(16,.15,.015),(8,.35,.015),(8,.15,.04),(16,.35,.04)]:
            evaluate(q['rows'],q['cols'],sc,q['topology'],am,wa)
    best=min(history,key=lambda h:h['score']);q=best['params']
    for sc,am,wa in [(16,.35,.015),(16,.15,.04),(8,.35,.04)]:
        if len(history)<24:evaluate(q['rows'],q['cols'],sc,q['topology'],am,wa)
    best=min(history,key=lambda h:h['score']);g=build(**best['params'])
    blob=a.out/'actual_program.otg';n=packet(g,blob)
    rec,receipt=run_graph(decode_packet(blob),a.out/'independent_native_2048',2048)
    native=a.out/'actual_decoded_2048.npz';np.savez(native,**rec)
    report=dict(scope='bounded grammar topology composition; not unbounded native author graph inverse; no user visual acceptance, GPU or product Mip/Halo certification',observation_sha=sha(a.observation),ranked_period_pairs=pairs,actual_forward_count=len(history),candidates=history,best=best,actual_packet_bytes=n,standalone_graph_bpp=n*8/2048**2,packet_sha256=sha(blob),actual_native_reconstruction_sha256=sha(native),native=receipt)
    (a.out/'candidate_frozen_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()
