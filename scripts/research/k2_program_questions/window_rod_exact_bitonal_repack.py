"""Lossless storage-only alternative for frozen actual rod skeleton; no rendering."""
from pathlib import Path
import argparse,hashlib,struct,zlib,io,json
import numpy as np,zstandard as zstd
from PIL import Image,features,__version__ as PIL_VERSION
ROOT=Path(__file__).resolve().parents[3]
W=ROOT/'artifacts/tmp_probes/k2_physical_semantic_regions_20261229/window_rod'
R=ROOT/'artifacts/gate_reports/k2_physical_semantic_regions_20261229/window_rod'
def sha(b):return hashlib.sha256(b).hexdigest()
H=struct.Struct('<8sHHI')
OLD=b'OEGROD01';NEW=b'OEGROD02'
def unpack(b,magic):
    assert zlib.crc32(b[:-4])&0xffffffff==struct.unpack_from('<I',b,len(b)-4)[0]
    m,w,h,n=H.unpack_from(b);assert (m,w,h,n)==(magic,4096,4096,4);o=H.size;p=[]
    for _ in range(n):
        k=struct.unpack_from('<I',b,o)[0];o+=4;p.append(b[o:o+k]);o+=k
    assert o==len(b)-4;return p
def pack(parts,magic):
    b=H.pack(magic,4096,4096,4)+b''.join(struct.pack('<I',len(p))+p for p in parts)
    return b+struct.pack('<I',zlib.crc32(b)&0xffffffff)
def decode_bits(blob):
    fmt=blob[0]
    assert fmt in (1,2)
    with Image.open(io.BytesIO(blob[1:])) as im:
        assert im.size==(4096,4096) and im.mode=='1'
        return im.tobytes()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();o=a.out.resolve()
    assert o.is_relative_to((ROOT/'artifacts/tmp_probes').resolve());o.mkdir(parents=True,exist_ok=False)
    orig=(W/'actual.oegrod').read_bytes();led=json.loads((R/'actual_packet.json').read_text('utf8'));assert sha(orig)==led['actual_packet_sha'] and len(orig)==104216
    p=unpack(orig,OLD);bits=zstd.ZstdDecompressor().decompress(p[2]);assert len(bits)==4096*512
    im=Image.frombytes('1',(4096,4096),bits);assert im.tobytes()==bits
    rows=[];best=None
    for label,flag,kw in [('original_libtiff_group4',1,dict(format='TIFF',compression='group4')),('original_pillow_png1',2,dict(format='PNG'))]:
        b=io.BytesIO();im.save(b,**kw);d=bytes([flag])+b.getvalue();assert decode_bits(d)==bits
        full=pack([p[0],p[1],d,p[3]],NEW)
        f=o/f'{label}.oegrod2';f.write_bytes(full)
        q=unpack(f.read_bytes(),NEW);r=decode_bits(q[2]);assert r==bits
        z=zstd.ZstdCompressor(level=12).compress(r)
        old=pack([q[0],q[1],z,q[3]],OLD);assert old==orig, 'exact previous full validated packet must be recovered'
        row=dict(codec=label,actual_bitonal_payload_B=len(d),actual_overall_B=len(full),actual_overall_bpp=len(full)*8/4096**2,actual_new_packet_sha=sha(full),actual_prior_frozen_packet_restored_byte_exact=True,restored_original_full_packet_sha=sha(old),actual_path=str(f))
        rows.append(row)
        if best is None or len(full)<best['actual_overall_B']:best=row
    data=dict(status='ACTUAL_BITONAL_CONTAINER_REPACK_EXACT_PREVIOUS_FROZEN_PROGRAM',old_actual_B=len(orig),old_actual_sha=sha(orig),old_skeleton_zstd_B=len(p[2]),actual_skeleton_bits_sha=sha(bits),actual_Pillow_version=PIL_VERSION,actual_libtiff_version=features.version('libtiff'),actual_frozen_native9_sha=json.loads((R/'actual_independent_decode.json').read_text('utf8'))['actual_full_sha'],actual_alternatives=rows,actual_smaller_candidate=best if best['actual_overall_B']<len(orig) else None,scope='Frozen original geometry/medial skeleton/physical residual and metadata unchanged; each complete actual new container restores previous full packet byte-exact independently. Original already evaluated source-independent native9 and optics; no new rendering or product local/GPU acceptance. Bitonal codec/runtime costs separately qualify; all container headers and codec flag included.')
    (o/'actual_exact_bitonal_receipt.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8',newline='\n')
    print('ORIGINAL',len(orig),len(p[2]),flush=True)
    for r in rows:print(r,flush=True)
if __name__=='__main__':main()
