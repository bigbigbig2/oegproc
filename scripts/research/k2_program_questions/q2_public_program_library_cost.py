"""Actual static public author-program library cost and exact parameter-instance replay.

Research only: do not infer coverage, visual success, or shipped executable size.
Uses complete original publicly sourced graphs, not scene-specific fitted graph data.
The restored instance graph is required to be byte-identical to its previously
frozen actual Q2 candidate graph. No author runtime is executed or altered.
"""
from pathlib import Path
import argparse,hashlib,json,struct,zlib
import zstandard as zstd
ROOT=Path(__file__).resolve().parents[3]
CORPUS=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus'
Q=ROOT/'artifacts/tmp_probes/k2_blind_program_20261229/encoder'
Z=zstd.ZstdCompressor(level=19);D=zstd.ZstdDecompressor()
LH=struct.Struct('<8sH');LE=struct.Struct('<HIII');IH=struct.Struct('<8sHHI')
def sha(b):return hashlib.sha256(b).hexdigest()
def compact(d):return json.dumps(d,separators=(',',':'),ensure_ascii=False).encode('utf8')
def finish(b):return b+struct.pack('<I',zlib.crc32(b)&0xffffffff)
def check(b):assert struct.unpack_from('<I',b,len(b)-4)[0]==zlib.crc32(b[:-4])&0xffffffff
def load_lib(b,i):
    check(b);m,n=LH.unpack_from(b);assert m==b'OEGPG001';found=None
    for k in range(n):
        j,off,L,raw=LE.unpack_from(b,LH.size+k*LE.size)
        assert off>=LH.size+n*LE.size and off+L<=len(b)-4
        if j==i:
            assert found is None
            found=D.decompress(b[off:off+L],max_output_size=raw);assert len(found)==raw
    if found is None:raise KeyError(i)
    return json.loads(found)
def restore(lib,inst):
    check(inst);m,sz,i,u=IH.unpack_from(inst);assert m==b'OEGPI001'
    raw=D.decompress(inst[IH.size:-4],max_output_size=u);assert len(raw)==u
    patch=json.loads(raw);d=load_lib(lib,i)
    q=d['nodes'][patch['node']]['parameters']
    for name,value in patch['values']:
        assert name in q and isinstance(value,(int,float))
        q[name]=value
    return sz,i,compact(d)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();out=a.out.resolve()
    assert out.is_relative_to((ROOT/'artifacts/tmp_probes').resolve())
    out.mkdir(parents=True,exist_ok=False)
    src=[]
    for f in sorted(CORPUS.glob('author_graph_*.ptex')):
        i=int(f.stem.rsplit('_',1)[1]);raw=compact(json.loads(f.read_bytes()))
        src.append((i,f,raw,Z.compress(raw)))
    assert len(src)==18 and len({q[0] for q in src})==18
    h=LH.pack(b'OEGPG001',len(src));off=len(h)+len(src)*LE.size;directory=b'';payload=b'';rows=[]
    for i,f,raw,c in src:
        directory+=LE.pack(i,off,len(c),len(raw));payload+=c;off+=len(c)
        rows.append(dict(id=i,source=str(f),actual_original_source_sha=sha(f.read_bytes()),canonical_sha=sha(raw),actual_raw_B=len(raw),actual_independent_zstd_B=len(c)))
    lib=finish(h+directory+payload);lp=out/'actual_public_program_library.oegpg';lp.write_bytes(lib)
    assert all(compact(load_lib(lp.read_bytes(),i))==raw for i,f,raw,c in src)
    insts=[]
    for tag in 'ABC':
        f=Q/tag/'frozen_candidate.oegblind';b=f.read_bytes();check(b)
        m,sz,i,L=struct.unpack_from('<8sHHI',b);assert m==b'OEGBLIND'
        cand=D.decompress(b[16:-4],max_output_size=L);assert len(cand)==L
        original=load_lib(lp.read_bytes(),i);target=json.loads(cand)
        idx=next(k for k,n in enumerate(original['nodes']) if n.get('type')=='shader' and len(n['shader_model'].get('instance',''))>1000)
        a0=original['nodes'][idx]['parameters'];b0=target['nodes'][idx]['parameters']
        assert set(a0)==set(b0)
        changes=[]
        for k,v in b0.items():
            # Compare JSON spelling (1 vs 1.0 are semantically equal but source bytes differ).
            if compact(a0[k])!=compact(v):changes.append([k,v])
        patch=compact(dict(node=idx,values=changes))
        instance=finish(IH.pack(b'OEGPI001',sz,i,len(patch))+Z.compress(patch))
        ip=out/f'actual_{tag}.oegpi';ip.write_bytes(instance)
        actual_n,j,raw=restore(lp.read_bytes(),ip.read_bytes());assert (actual_n,j)==(sz,i)
        assert raw==cand
        (out/f'{tag}_restored_exact_frozen_graph.ptex').write_bytes(raw)
        insts.append(dict(tag=tag,public_base_program_id=i,actual_previous_paid_candidate_B=len(b),old_candidate_packet_sha=sha(b),actual_instance_B=len(instance),actual_instance_sha=sha(instance),restored_frozen_graph_sha=sha(raw),actual_modified_param_count=len(changes),actual_byte_exact_restore=True,actual_instance_bpp=len(instance)*8/sz**2,actual_per_instance_if_entire_library_charged_B=len(instance)+len(lib),scope='Frozen graph bytes restored exactly; does not rerun or recertify previous visual quality, which is strong only for B. C remains wrong.'))
    r=dict(status='ACTUAL_PUBLIC_PROGRAM_LIBRARY_AND_PATCH_COST_NOT_SCENE_ACCEPTANCE',actual_public_graph_count=len(src),actual_library_B=len(lib),actual_library_sha=sha(lib),actual_header_directory_crc_B=len(h)+len(directory)+4,actual_graph_payload_rows=rows,actual_instance_rows=insts,actual_combined_three_instances_with_library_B=len(lib)+sum(x['actual_instance_B'] for x in insts),actual_library_bpp_if_whole_Bistro_amortized=len(lib)*8/1050988544,scope='Complete known public author source graph library, explicit directory/lengths/CRC, exact candidate full graph byte replay. Not a shipped executable/global decoder source closure or per-material source weight. No scene visual coverage or savings; no invented free prior. Original author licenses and sources in C41 source receipts.')
    (out/'actual_library_cost_receipt.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n','utf8',newline='\n')
    print('ACTUAL_LIB',len(lib),sha(lib),flush=True)
    for q in insts:print(q['tag'],q['actual_previous_paid_candidate_B'],q['actual_instance_B'],q['actual_modified_param_count'],q['actual_byte_exact_restore'],flush=True)
if __name__=='__main__':main()
