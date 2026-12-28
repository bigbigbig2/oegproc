"""K2-UPV B2: real native MASK geometry capacity and source component census."""
from __future__ import annotations
from pathlib import Path
import json,struct,zlib,time
import cv2
import numpy as np
from PIL import Image
from common import ROOT,WORK,REPORT,setup,write_json,sha,restrict_cpu
from vector_cells import encode_poly,decode_vector,N

MAGIC=b"UPVMASK1"
FMT="<8sHHfH"


def parse_mask(blob):
    body=blob[:-4]
    if (zlib.crc32(body)&0xffffffff)!=struct.unpack("<I",blob[-4:])[0]:
        raise ValueError("Mask CRC")
    magic,h,w,cut,tile=struct.unpack_from(FMT,body)
    if magic!=MAGIC or (h,w)!=(4096,4096) or tile!=N:raise ValueError("Mask header")
    n=(h//N)*(w//N);off=struct.calcsize(FMT)
    lens=struct.unpack_from(f"<{n}H",body,off);off+=2*n
    if off+sum(lens)!=len(body):raise ValueError("Mask directory")
    decoded=np.empty((h,w),bool)
    for i,l in enumerate(lens):
        y,x=divmod(i,w//N);v=decode_vector(body[off:off+l]);off+=l
        if v.min()<0 or v.max()>1:raise ValueError("Invalid binary mask")
        decoded[y*N:(y+1)*N,x*N:(x+1)*N]=v>0
    return decoded


def main():
    setup();restrict_cpu();cv2.setNumThreads(2)
    gltf=json.loads((ROOT/"datasets/bistro/bistro.gltf").read_text("utf-8"))
    mat=gltf["materials"][207];ext=mat["extensions"]["KHR_materials_pbrSpecularGlossiness"]
    assert mat["alphaMode"]=="MASK"
    factor=float(ext.get("diffuseFactor",[1,1,1,1])[3])
    cut=float(mat.get("alphaCutoff",.5))
    source=ROOT/"datasets/bistro"/gltf["images"][581]["uri"]
    with Image.open(source) as im: alpha=np.asarray(im.convert("RGBA"))[...,3].copy()
    if alpha.shape!=(4096,4096):raise ValueError("Preregistered native image shape changed")
    mask=alpha.astype(np.float32)*(factor/255)>=cut
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    del labels
    areas=stats[1:,cv2.CC_STAT_AREA]
    large=sorted((int(v) for v in areas),reverse=True)
    mass=int(mask.sum())
    print("B2 alpha foreground",mass,"components",n-1,"largest",large[:5],flush=True)
    tiles=[];counts=verts=0;t=time.perf_counter()
    for y in range(0,4096,N):
        for x in range(0,4096,N):
            part=mask[y:y+N,x:x+N].astype(np.int32)
            b,np_,nv=encode_poly(part)
            tiles.append(b);counts+=np_;verts+=nv
        if (y//N)%8==7:print("B2 native mask tile rows",y//N+1,flush=True)
    if any(len(b)>65535 for b in tiles):raise ValueError("Mask tile length")
    body=struct.pack(FMT,MAGIC,4096,4096,cut,N)+struct.pack(f"<{len(tiles)}H",*map(len,tiles))+b"".join(tiles)
    blob=body+struct.pack("<I",zlib.crc32(body)&0xffffffff)
    out=WORK/"mat207_mask_structure_only.oegupvm";out.write_bytes(blob)
    dec=parse_mask(out.read_bytes())
    if not np.array_equal(mask,dec):raise RuntimeError("Independent mask mismatch")
    sub=REPORT/"b2_mask";sub.mkdir(exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)*255).save(sub/"original_native_mask.png",compress_level=1)
    Image.fromarray(dec.astype(np.uint8)*255).save(sub/"reconstructed_native_mask.png",compress_level=1)
    r={"material":mat["name"],"alpha_cutoff":cut,"alpha_factor":factor,
       "source":str(source),"source_sha256":sha(source),"mask_size_wh":[4096,4096],
       "foreground_texels":mass,"foreground_fraction":mass/(4096**2),
       "components":n-1,"components_ge_64":int((areas>=64).sum()),
       "top5_area_fraction":sum(large[:5])/mass if mass else 0,
       "top20_area_fraction":sum(large[:20])/mass if mass else 0,
       "largest_components":large[:20],"paid_structure_only_bytes":len(blob),"bpp_mask_only":len(blob)*8/4096**2,
       "packet":str(out),"packet_sha256":sha(out),"polygons":counts,"vertices":verts,
       "exact_native_mask":True,"seconds":time.perf_counter()-t,
       "scope":"Structure capacity diagnostic only; NOT nine-channel packet, NOT Mip/alpha coverage product proof",
       "texture_budget_4k_0p05_bytes":4096**2*.05/8,
       "texture_budget_4k_0p025_bytes":4096**2*.025/8,
       "status":"MASK_ONLY_EXCEEDS_UPPER_TARGET_IF_TRUE" if len(blob)>4096**2*.05/8 else "MASK_ONLY_WITHIN_UPPER_TARGET"}
    write_json(REPORT/"b2_structure_ledger.json",r)
    print("B2 actual silhouette packet bytes",len(blob),"bpp only mask",r["bpp_mask_only"],"components top20",r["top20_area_fraction"],flush=True)
    return 0


if __name__=="__main__":raise SystemExit(main())
