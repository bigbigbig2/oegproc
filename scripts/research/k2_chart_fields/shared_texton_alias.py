"""Mechanical source-identity alias wrapper: exact already verified C13 inner stream, real 2-material binding charged."""
from pathlib import Path
import sys,json,struct,zlib,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_chart_fields'))
import texton_noise as t
from common import sha,write_json
W=ROOT/'artifacts/tmp_probes/k2_texton_20261228';R=ROOT/'artifacts/gate_reports/k2_texton_20261228'
HEAD=struct.Struct('<8s5HI');MAGIC=b'OEGSHX01';a=46;b=66;im=145;h=w=2048
def parse(blob,mi,work):
    magic,H,W,slot,a,b,ln=HEAD.unpack_from(blob);assert (magic,H,W,slot,a,b)==(MAGIC,2048,2048,145,46,66) and mi in (a,b)
    assert len(blob)==HEAD.size+ln+4 and zlib.crc32(blob[:-4])&0xffffffff==struct.unpack_from('<I',blob,len(blob)-4)[0]
    return t.parse(blob[HEAD.size:-4],work)
def main():
    j=json.loads((R/'mat66/shared_source_identity.json').read_text('utf8'));p=Path(j['actual_packet']);inner=p.read_bytes();assert sha(p)==j['actual_packet_sha256'] and len(inner)==4866
    payload=HEAD.pack(MAGIC,h,w,im,a,b,len(inner))+inner;blob=payload+struct.pack('<I',zlib.crc32(payload)&0xffffffff)
    f=W/'shared_mat46_mat66.oegshx';f.write_bytes(blob);assert f.read_bytes()[HEAD.size:-4]==inner
    dd=W/'shared_alias_decode';dd.mkdir(exist_ok=True);full=np.load(W/'mat46/reconstructed_u8.npy',mmap_mode='r');loc=[]
    for mi,x,y in ((a,887,903),(b,387,395)):
        ctx=parse(f.read_bytes(),mi,dd);q,st=t.decode_region(ctx,(x,y,x+288,y+288));d=int(np.abs(q.astype(np.int16)-full[y:y+288,x:x+288].astype(np.int16)).max());assert d==0
        loc.append(dict(material=mi,max_code_delta=d,rect=[x,y,x+288,y+288]))
    write_json(R/'actual_shared_identity_packet.json',dict(status='MECHANICAL_REAL_TWO_MATERIAL_ALIAS_OF_BYTE_IDENTICAL_ACTUAL_C13',packet=str(f),sha256=sha(f),actual_bytes=len(blob),inner_exact_bytes=len(inner),binding_header_crc_B=HEAD.size+4,actual_logical_texels=2048**2,bpp=len(blob)*8/2048**2,source_slot=145,referencing_materials=[a,b],old_independent_shared_colour_B=254160,conditional_net_B=254160-len(blob),other_shared_original_nm_mr_retained=True,source_identity=j,actual_alias_local=loc,no_new_quality_claim=True))
    print('Actual shared C13 payload',len(blob),loc)
if __name__=='__main__':main()
