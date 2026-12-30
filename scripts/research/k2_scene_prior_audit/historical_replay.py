"""Versioned historical prior replay. No production ABI or codec claim."""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, os, runpy, struct, sys, tempfile, zlib
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[3]
T=ROOT/'artifacts/tmp_probes'
M=T/'k2_scene_matfusion_ddcm_20261230'
C=T/'k2_scene_specialized_compiler_20261229/actual_internal_material_diffusion_qualification'
B=C.parent/'actual_ornament_optical_allocation'
W=T/'k2_scene_wave_atom_capacity_20261230'
PIN=Path(__file__).with_name('historical_replay_lineage.json')

def require(ok, message):
    if not ok: raise ValueError(message)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def load(p): return json.loads(Path(p).read_text('utf-8-sig'))

def check(p, expected):
    require(sha(p)==expected, 'SHA mismatch: '+str(p))

def verify(scope):
    entries=load(PIN)['scopes'][scope]
    for rel, expected in entries.items(): check(ROOT/rel, expected)
    return len(entries)

def module(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

def verify_teacher(base=None, image_root=None):
    """Must run BEFORE legacy assembly consumes any cache. Check bytes and pixel lineage."""
    import numpy as np
    from PIL import Image
    base=Path(base) if base else B/'native_u8.npy'
    image_root=Path(image_root) if image_root else C
    r=load(B/'decode_receipt.json'); t=load(C/'teacher_inference_receipt.json')
    check(base,r['actual_native_npy_SHA'])
    check(B/'actual_ornament_optical_reallocated.oegorw',r['actual_packet_SHA'])
    check(C/'teacher_FINAL_weights.pt',t['teacher_SHA'])
    a=np.load(base,mmap_mode='r',allow_pickle=False)
    require(a.dtype==np.uint8 and list(a.shape)==r['actual_native_hw9'],'base shape or dtype')
    rows={q['condition']:q for q in t['rows']}
    require(set(rows)=={'matched','mismatched'},'teacher arm set')
    for arm,row in rows.items():
        fields=[]
        for name in ('normal','diffuse','roughness','specular'):
            with Image.open(image_root/('inferred_'+arm)/(name+'.png')) as im:
                require(im.mode=='RGB','teacher RGB format')
                fields.append(np.asarray(im).copy())
        a=np.concatenate(fields,axis=-1)
        require(list(a.shape)==row['native_shape'] and a.dtype==np.uint8,'teacher shape')
        require(hashlib.sha256(a.tobytes()).hexdigest()==row['actual_output_SHA'],'teacher output SHA mismatch: '+arm)
    return {'base_file_SHA_verified':True,'both_12_field_outputs_verified':True,
            'base_condition_and_private_teacher_B':(B/'actual_ornament_optical_reallocated.oegorw').stat().st_size+(C/'known_source_condition.oeginp').stat().st_size+(C/'teacher_FINAL_weights.pt').stat().st_size,
            'offline_diagnostic_not_codec':True}

def verify_matfusion():
    n=verify('matfusion')
    meta=load(M/'model_manifest.json')
    check(M/meta['config_path'],meta['config_sha'])
    check(M/meta['weight_path'],meta['weight_sha'])
    cfg=load(M/meta['config_path'])
    require(cfg['in_channels']==cfg['out_channels']==10 and cfg['sample_size']==256 and cfg['wrong_heads'] is True,'wrong model config')
    return {'pinned_files':n,'weight_B':meta['weight_B'],'config_B':(M/meta['config_path']).stat().st_size,
            'scope':'adapted corrected V1 fork DDPM 300-step + original DDCM; not original Euler equivalence'}

def audit_cache(candidate, cache=None):
    """Called only AFTER output exists. No cache read without explicit request."""
    if cache is None: return {'encoded_cache_comparison':'not_requested'}
    import numpy as np
    x=np.load(cache,allow_pickle=False); y=np.load(candidate,allow_pickle=False)
    require(x.shape==y.shape and x.dtype==y.dtype,'incompatible audit cache')
    return {'encoded_cache_comparison':'requested_after_output','independent_repeat_max':float(np.abs(x-y).max())}

def replay_matfusion(out, cache=None):
    # Historical packet and mathematical receiver untouched; explicit sidecar binding.
    info=verify_matfusion()
    x=module(M/'actual_matfusion_ddcm.py','historical_matfusion')
    import numpy as np, torch
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    x.env()
    with x.gpu_lock('oegproc-matfusion-ddcm-lineage-replay',timeout_sec=2):
        free,total=torch.cuda.mem_get_info()
        require(free>=3000*2**20 and x.psutil.virtual_memory().available>=3*2**30,'resource guard')
        torch.cuda.set_per_process_memory_fraction((free-640*2**20)/total,device=0)
        model,meta=x.model_load(); w=x.Wrapper(model); compress,_,runner=x.original_runner()
        results={}
        with torch.inference_mode():
            for arm in ('candidate','control'):
                p=M/(arm+'.oegmfd'); b=p.read_bytes(); h=x.HEAD.unpack_from(b)
                require(h[:8]==(x.MAGIC,bytes.fromhex(meta['weight_sha']),x.N,x.N,10,x.T,x.K,x.COUNT)
                        and h[9:]==(255,255,1,1024,1024) and x.CRC.unpack_from(b,len(b)-4)[0]==zlib.crc32(b[:-4]),'invalid packet')
                payload=b[x.HEAD.size:-4]
                if h[8]==1:
                    require(not payload,'invalid zero control')
                    idx=dict(noise_indices=torch.zeros(x.COUNT,1,dtype=torch.int32),coeff_indices=torch.empty(x.COUNT,0,dtype=torch.int32))
                else:
                    require(h[8]==0 and len(payload)==225,'invalid selected packet')
                    with tempfile.TemporaryDirectory(dir=out) as td:
                        q=Path(td)/'original.bit';q.write_bytes(payload)
                        idx=x.bitwise_functions()['load_from_binary_bitwise'](str(q),x.K,1,3,x.T)
                    require(idx['noise_indices'].shape==(x.COUNT,1),'invalid parsed indices')
                q,_,_=compress(w,None,x.K,torch.device('cuda'),t_range=(999,0),decompress_indices=idx)
                require(bool(torch.isfinite(q).all()),'nonfinite output')
                actual=q.cpu().numpy(); np.save(out/(arm+'_actual.npy'),actual);np.savez(out/(arm+'_native.npz'),**x.canon(q))
                results[arm]={'packet_sha':sha(p),'actual_ten_field_sha':x.arrsha(actual),'native_npz_sha':sha(out/(arm+'_native.npz'))}
    results.update(audit_cache(out/'candidate_actual.npy',cache))
    results.update(info,lineage_SHA=sha(PIN),runner=runner,torch_version=torch.__version__)
    (out/'replay_receipt.json').write_text(json.dumps(results,indent=2))
    return results

def replay_wave(cohort,out):
    verify('wave')
    x=module(W/'wave_atom_native_capacity.py','historical_wave')
    import numpy as np
    c=W/cohort; r=load(c/'actual_wave_atom_capacity_receipt.json')
    p=c/'normal.oegwat';check(p,r['actual_paid_sparse_packet_sha'])
    exe=W/'actual_author_binaries/WA_iwa.exe';check(exe,r['actual_author_inverse_executable_SHA'])
    n,z=x.unpack(p.read_bytes());out=Path(out);out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env['PATH']=str(W/'fftw335')+os.pathsep+env.get('PATH','')
    rec=np.empty((n,n,2),np.float32)
    with tempfile.TemporaryDirectory(dir=out) as td:
        td=Path(td)
        for j in range(2):
            cp=td/f'coef{j}.dat';rp=td/f'out{j}.dat'
            x.author_write(cp,z[j*n*n:(j+1)*n*n].reshape(n,n),n)
            x.invoke(exe,'iwa',cp,rp,out/f'inverse{j}.log',env)
            rec[...,j]=x.author_read(rp,n).astype(np.float32)
    rec=x.project(rec);decoded=out/'normal.npz';np.savez(decoded,nx=rec[...,0],ny=rec[...,1])
    check(decoded,r['actual_paid_reconstructed_normal_sha'])
    result={'reconstructed_SHA':sha(decoded),'packet_SHA':sha(p),'packet_B':p.stat().st_size,
            'scope':'normal-only, independent source-free whole-plane original inverse; own sparse packing K heuristic, not original author compressor'}
    (out/'replay_receipt.json').write_text(json.dumps(result,indent=2))
    return result

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True)
    s.add_parser('verify-matfusion');s.add_parser('verify-teacher')
    m=s.add_parser('replay-matfusion');m.add_argument('--out',type=Path,required=True);m.add_argument('--audit-cache',type=Path)
    a=s.add_parser('assemble-teacher');a.add_argument('--out',type=Path,required=True)
    w=s.add_parser('replay-wave');w.add_argument('cohort',choices=['cloth191','bark105']);w.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.command=='verify-matfusion': r=verify_matfusion()
    elif a.command=='verify-teacher': verify('teacher');r=verify_teacher()
    elif a.command=='assemble-teacher':
        verify('teacher');verify_teacher()
        # Exact historic assembly except two output path relocations; no historic overwrite.
        out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
        original=C/'actual_teacher_diagnostic_assembly.py'
        tree=ast.parse(original.read_text('utf-8-sig'));count=0
        for node in ast.walk(tree):
            if isinstance(node,ast.BinOp) and ast.unparse(node) in ("D / n", "D / ('full_diagnostic_' + which)"):
                node.left=ast.Name(id='REPLAY_OUT',ctx=ast.Load());count+=1
        require(count==2,'unexpected legacy output sites')
        ast.fix_missing_locations(tree);sys.path.insert(0,str(C))
        exec(compile(tree,str(original),'exec'),{'__name__':'__main__','__file__':str(original),'REPLAY_OUT':out});return
    elif a.command=='replay-matfusion':r=replay_matfusion(a.out,a.audit_cache)
    else:r=replay_wave(a.cohort,a.out)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
