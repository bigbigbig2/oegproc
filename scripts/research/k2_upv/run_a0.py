"""Exact author MapSynth auto-fit baseline; independent paid program replay."""
from __future__ import annotations
import argparse
import gc
import math
from pathlib import Path
import struct
import subprocess
import time
import zlib
import numpy as np
import zstandard as zstd

from common import ROOT,WORK,REPORT,ORDER,setup,canonical_source,estimate_uv_scale,author_inputs,save_ab,write_json,sha,restrict_cpu

MAGIC=b"UPVA0P01"
FMT="<8sHf4I"
AUTHOR=WORK/"mapsynth_target/release/mapsynth.exe"
ADAPTER=WORK/"mapsynth_target/release/upv_adapter.exe"
CASE=WORK/"mat105_bark"
MAX_N=4096
EXTRA=("ao","metal","aux")


def paid_channel(a):
    # Constant iff actually constant. Otherwise retain actual independently decoded U8 map.
    if float(a.min())==float(a.max()): return b"\x00"+struct.pack("<f",float(a.flat[0]))
    u=np.rint(np.clip(a,0,1)*255).astype(np.uint8)
    return b"\x01"+zstd.ZstdCompressor(level=19).compress(u.tobytes())


def parse_channel(blob,n):
    if blob[:1]==b"\x00" and len(blob)==5:
        return np.full((n,n),struct.unpack("<f",blob[1:])[0],np.float32)
    if blob[:1]!=b"\x01": raise ValueError("Unknown paid attribute mode")
    raw=zstd.ZstdDecompressor().decompress(blob[1:],max_output_size=n*n)
    if len(raw)!=n*n: raise ValueError("Invalid paid attribute size")
    return np.frombuffer(raw,dtype=np.uint8).reshape(n,n).astype(np.float32)/255.


def pack(n,angle,preset,extras):
    sections=[preset,*extras];b=struct.pack(FMT,MAGIC,n,angle,*map(len,sections))+b"".join(sections)
    return b+struct.pack("<I",zlib.crc32(b)&0xffffffff)


def decode(packet:Path,outdir:Path):
    # Decoder cannot accept a source path. Only embedded preset and companion data.
    from oegproc.gltf_io import _linear_to_srgb
    blob=packet.read_bytes();body=blob[:-4]
    if len(body)<struct.calcsize(FMT) or (zlib.crc32(body)&0xffffffff)!=struct.unpack("<I",blob[-4:])[0]:
        raise ValueError("Invalid A0 CRC")
    magic,n,angle,*lens=struct.unpack(FMT,body[:struct.calcsize(FMT)])
    if magic!=MAGIC or not 1<=n<=MAX_N or not math.isfinite(angle) or len(body)!=struct.calcsize(FMT)+sum(lens):
        raise ValueError("Invalid A0 directory")
    sec=[];off=struct.calcsize(FMT)
    for l in lens: sec.append(body[off:off+l]);off+=l
    outdir.mkdir(parents=True,exist_ok=True)
    pr=outdir/"paid.preset";pr.write_bytes(sec[0])
    raw=outdir/"decoded_program_f32.bin"
    subprocess.run([str(ADAPTER),"decode",str(pr),str(n),str(angle),str(raw)],check=True,cwd=outdir)
    if raw.stat().st_size!=n*n*6*4:raise RuntimeError("Author decode size mismatch")
    a=np.memmap(raw,dtype="<f4",mode="r",shape=(n,n,6))
    out={"albedo":np.clip(_linear_to_srgb(a[...,:3]),0,1).astype(np.float32),
         "nx":a[...,3].copy(),"ny":a[...,4].copy(),"rough":a[...,5].copy()}
    for k,b in zip(EXTRA,sec[1:]):out[k]=parse_channel(b,n)
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--decode-only",action="store_true")
    args=ap.parse_args()
    setup();restrict_cpu();CASE.mkdir(exist_ok=True)
    packet=CASE/"mat105.oegupva"
    if not args.decode_only:
        scene,md,source=canonical_source(105)
        h,w=source["nx"].shape
        if h!=w or h!=2048: raise ValueError("Preregistered source resolution changed")
        size,scale_report=estimate_uv_scale(scene,105)
        ref=CASE/"author_inputs";stem="upv_linden_bark"
        author_inputs(ref,stem,source)
        source_paths=[scene.base_dir/scene.gltf["images"][i]["uri"] for i in set(md["slots"].values())]
        angle,coh=map(float,subprocess.check_output([str(ADAPTER),"angle",str(ref),stem],text=True).split())
        extras=[paid_channel(source[k]) for k in EXTRA]
        ledger={"material":md["name"],"native_size":[h,w],"source":["%s %s"%(p,sha(p)) for p in source_paths],
                "measured_scale":scale_report,"author_grain_angle_rad":angle,"author_grain_coherence":coh,
                "extra_channel_bytes":dict(zip(EXTRA,map(len,extras)))}
        write_json(REPORT/"a0_input_ledger.json",ledger)
        print("A0 measured physical scale",size,"paid other channels",dict(zip(EXTRA,map(len,extras))),flush=True)
        out=CASE/"author_fit";out.mkdir(exist_ok=True);start=time.perf_counter()
        command=[str(AUTHOR),"fit","--refs",str(ref),"--scan",stem,"--engine","bark",
                 "--size-m",str(size),"--name",stem,"--out",str(out)]
        with (REPORT/"a0_author_fit.log").open("w",encoding="utf-8") as f:
            subprocess.run(command,cwd=CASE,stdout=f,stderr=subprocess.STDOUT,check=True)
        preset=WORK/"upstream_mapsynth/presets"/(stem+".preset")
        p=pack(h,angle,preset.read_bytes(),extras);packet.write_bytes(p)
        ledger.update(preset_bytes=preset.stat().st_size,packet_bytes=len(p),
                      bpp=8*len(p)/(h*w),seconds=time.perf_counter()-start,packet_sha256=sha(packet),
                      runtime_original_bin_bytes=AUTHOR.stat().st_size,scope="A0 source-free author whole bake, full native; product bounded access/Mip NOT VERIFIED")
        write_json(REPORT/"a0_packet_ledger.json",ledger)
        print("A0 actual packet",len(p),ledger["bpp"],"bytes, fit",ledger["seconds"],"s",flush=True)
    else:
        _,_,source=canonical_source(105)
    rec=decode(packet,CASE/"independent_decode")
    evidence=save_ab(source,rec,REPORT/"a0_visual")
    write_json(REPORT/"a0_ab.json",evidence)
    print("A0 rendered full native paired evidence",flush=True)
    return 0


if __name__=="__main__":raise SystemExit(main())
