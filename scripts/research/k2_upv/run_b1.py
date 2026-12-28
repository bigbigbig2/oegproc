"""K2-UPV B1: actual paid polygon layout from unmodified GDAL + original atlas eval.

No source data retained in decoder. The raster fallback (if chosen) is explicitly
paid with one mode byte; exact region proof isolates representation from appearance.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import functools
import hashlib
from pathlib import Path
import struct
import time
import zlib
import numpy as np
import rasterio
from rasterio import features
import zstandard as zstd

from common import ROOT,WORK,REPORT,ORDER,setup,canonical_source,save_ab,write_json,sha,restrict_cpu
from vector_cells import encode_poly,decode_vector

import torch
import skimage_2k_rag_planar_atlas as old

MAGIC=b"UPVB1P01"
FMT="<8sBBHHHI"
DIRFMT="<H256H"
DIRSIZE=struct.calcsize(DIRFMT)
N=128
MAX_VECTOR_RAW=524288
OLD_DIR=ROOT/"artifacts/tmp_probes/k2_r2_ms2_20261228"
OLD=OLD_DIR/"mat019_paris_doors_atlas_4K.oegms2"
PRIOR=OLD_DIR/"r2_micro_filter_bank_v1.oegprior"
OUT=WORK/"mat019_b1"


def sections(blob,magic):
    sz=struct.calcsize(FMT)
    if len(blob)<sz+4 or (zlib.crc32(blob[:-4])&0xffffffff)!=struct.unpack("<I",blob[-4:])[0]:
        raise ValueError("CRC/layout")
    m,v,fam,h,w,nsec,flags=struct.unpack(FMT,blob[:sz])
    if m!=magic or fam!=old.FAMILY_ATLAS_PROP or (h,w)!=(4096,4096) or nsec!=4 or flags!=0:
        raise ValueError("Unexpected atlas family packet")
    lens=struct.unpack("<4I",blob[sz:sz+16])
    if sz+16+sum(lens)+4!=len(blob):raise ValueError("Section size")
    out=[];off=sz+16
    for n in lens:out.append(blob[off:off+n]);off+=n
    return out,sz+16+4


def encode_container(secs):
    body=struct.pack(FMT,MAGIC,1,old.FAMILY_ATLAS_PROP,4096,4096,4,0)+struct.pack("<4I",*map(len,secs))+b"".join(secs)
    return body+struct.pack("<I",zlib.crc32(body)&0xffffffff)






class VectorReader(old._TiledRegionMap2KReader):
    """Reuse original bounded tile address/copy and background parsing verbatim."""
    def decode_single_tile_128(self,ty,tx):
        b=self.tiles_bytes[(ty%16)*16+(tx%16)]
        if not b:raise ValueError("Empty tile")
        if b[0]==2:
            # Original tile decoder, paid fallback bytes in THIS packet only.
            raw_reader=object.__new__(old._TiledRegionMap2KReader)
            raw_reader.tiles_bytes=[b[1:]]*256;raw_reader._dctx=self._dctx
            a,_=raw_reader.decode_single_tile_128(0,0)
        else:a=decode_vector(b)
        return a,len(b)


class IndependentVectorContext(old.IndependentOegms2Context):
    """New packet parser for the atlas; execute original independent macroblock kernel."""
    def __init__(self,blob,prior,device):
        self.device=device
        self.bank_16=torch.from_numpy(old.parse_static_micro_filter_bank(prior)).to(device=device,dtype=torch.float32)
        secs,header=sections(blob,MAGIC)
        self.family=old.FAMILY_ATLAS_PROP;self.full_h=4096;self.full_w=4096;self.header_bytes=header
        if len(secs[0])!=12:raise ValueError("Bristle params")
        self.br_param_t=torch.from_numpy(np.frombuffer(secs[0],dtype=np.float16).astype(np.float32)).to(device)
        self.reg_table_t=torch.from_numpy(old._unpack_2k_planar_regions_table(secs[1])).to(device=device,dtype=torch.float32)
        self.reg_map_reader=VectorReader(secs[2])
        self.bg_table_t=torch.from_numpy(self.reg_map_reader.bg_table).to(device=device,dtype=torch.float32)
        br=zstd.ZstdDecompressor().decompress(secs[3],max_output_size=65536)
        if len(br)!=4096:raise ValueError("Bristle grid")
        self.bristle_u8_t=torch.from_numpy(np.frombuffer(br,dtype=np.uint8).reshape(64,64).copy()).to(device=device,dtype=torch.int64)
        self.fixed_cold_bytes=header+len(secs[0])+len(secs[1])+len(secs[3])+self.reg_map_reader.dir_and_bg_bytes


def repack(tiles,bg):
    if any(len(b)>65535 for b in tiles):raise ValueError("Tile directory bound")
    return struct.pack(DIRFMT,len(bg),*map(len,tiles))+bg+b"".join(tiles)


def construct():
    OUT.mkdir(parents=True,exist_ok=True)
    ledger0=__import__("json").loads((ROOT/"artifacts/gate_reports/k2_r2_ms2_20261228/final_decision.json").read_text("utf-8"))
    m=next(x for x in ledger0["materials"] if x["mat_index"]==19)
    if sha(OLD)!=m["packet_sha256"] or sha(PRIOR)!=ledger0["shared_static_prior"]["sha256"]:
        raise RuntimeError("Archived real packet mismatch")
    secs,header=sections(OLD.read_bytes(),old.MAGIC_MS2)
    source_reader=old._TiledRegionMap2KReader(secs[2])
    bglen=struct.unpack_from("<H",secs[2])[0];bg=secs[2][DIRSIZE:DIRSIZE+bglen]
    vector=[];mixed=[];rows=[];nvec=0;npoly=0;nvert=0;t0=time.perf_counter()
    for y in range(16):
        for x in range(16):
            lab,_=source_reader.decode_single_tile_128(y,x)
            old_tile=source_reader.tiles_bytes[y*16+x]
            new_tile,polys,verts=encode_poly(lab)
            if not np.array_equal(decode_vector(new_tile),lab):
                raise RuntimeError(f"GDAL categorical contour parity {y},{x}")
            vector.append(new_tile)
            fallback=b"\x02"+old_tile
            selected=new_tile if len(new_tile)<=len(fallback) else fallback
            mixed.append(selected);nvec+=selected[0]!=2;npoly+=polys;nvert+=verts
            rows.append({"ty":y,"tx":x,"old":len(old_tile),"vector":len(new_tile),
                         "selected":len(selected),"selected_mode":int(selected[0]),"polygons":polys,"vertices":verts})
        print("B1 actual decoded/serialized vector tile row",y,flush=True)
    results={}
    for label,tiles in (("vector",vector),("selected",mixed)):
        sec=secs.copy();sec[2]=repack(tiles,bg)
        blob=encode_container(sec);path=OUT/(label+".oegupvb")
        path.write_bytes(blob)
        check=VectorReader(sec[2])
        # Verify from real independent serialized bytes across every tile.
        for y in range(16):
            for x in range(16):
                expected,_=source_reader.decode_single_tile_128(y,x);actual,_=check.decode_single_tile_128(y,x)
                if not np.array_equal(expected,actual):raise RuntimeError("Independent B1 serialized parity")
        results[label]={"path":str(path),"packet_bytes":len(blob),"sha256":sha(path),
                        "layout_bytes":len(sec[2]),"private_bpp":8*len(blob)/(4096**2),
                        "paid_sections":[len(s) for s in sec],"complete_base_not_product":True}
    out={"rasterio":rasterio.__version__,"gdal":rasterio.__gdal_version__,"source":str(OLD),
         "source_sha256":sha(OLD),"source_packet_bytes":OLD.stat().st_size,"source_layout_bytes":len(secs[2]),
         "prior_bytes":PRIOR.stat().st_size,"prior_sha256":sha(PRIOR),"results":results,
         "exact_label_tiles":256,"total_polygons":npoly,"total_vertices":nvert,"selected_vector_tiles":int(nvec),
         "seconds":time.perf_counter()-t0,"tile_ledger":rows,
         "scope":"Actual vector structure encoding only, original PBR appearance evaluator unchanged; no Mip/product certification"}
    write_json(REPORT/"b1_packet_ledger.json",out)
    print("B1 paid packet bytes",results["vector"]["packet_bytes"],results["selected"]["packet_bytes"],"old",OLD.stat().st_size,flush=True)
    return results


def render(path,device):
    torch.set_num_threads(2)
    lock=nullcontext()
    if device=="cuda":
        from oegproc.bc_tail import gpu_lock
        lock=gpu_lock()
    with lock:
        ctx=IndependentVectorContext(Path(path).read_bytes(),PRIOR.read_bytes(),torch.device(device))
        # Compare actual old vs new decoder for one prereg corner block; every region tile already exact.
        prev=old.IndependentOegms2Context(OLD.read_bytes(),PRIOR.read_bytes(),torch.device(device))
        a,acold=prev.decode_macroblock_288(0,0);b,bcold=ctx.decode_macroblock_288(0,0)
        parity=max(float(np.max(np.abs(a[k]-b[k]))) for k in ORDER)
        if parity!=0:raise RuntimeError("Independent R2 atlas evaluator mismatch")
        del prev,a,b
        h=w=4096;rec={k:np.empty((h,w,3) if k=="albedo" else (h,w),np.float32) for k in ORDER}
        colds=[];t0=time.perf_counter()
        for y in range(16):
            for x in range(16):
                m,c=ctx.decode_macroblock_288(y,x);colds.append(c)
                for k in ORDER:rec[k][y*256:(y+1)*256,x*256:(x+1)*256]=m[k][16:272,16:272]
            print("B1 native independent decode row",y,flush=True)
        del ctx
    decode_s=time.perf_counter()-t0
    _,_,ref=canonical_source(19)
    evidence=save_ab(ref,rec,REPORT/"b1_visual")
    write_json(REPORT/"b1_ab.json",{"evidence":evidence,"direct_evaluator_parity_max":parity,
        "actual_base_decode_seconds":decode_s,"device":device,"macroblocks":len(colds),
        "cold_read_p50":float(np.median(colds)),"cold_read_max":int(max(colds)),
        "scope":"Independent native all-nine Pre-BC reconstruction; prior separately counted, Mip/product unverified"})
    print("B1 actual full A/B completed",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render",action="store_true")
    ap.add_argument("--render-only",action="store_true")
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=ap.parse_args()
    setup();restrict_cpu()
    if not args.render_only:construct()
    if args.render or args.render_only:render(OUT/"selected.oegupvb",args.device)
    return 0


if __name__=="__main__":raise SystemExit(main())
