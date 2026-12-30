import argparse, hashlib, io, json, os, struct, zlib
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image, features
import zstandard as zs
ROOT=Path(r"D:\oegproc")
SOURCE=ROOT/"artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source"
OUT=ROOT/"artifacts/tmp_probes/k2_scene_manufactured_profile_20261230"
HDR=struct.Struct("<8sIIII")
def digest(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def quant(x):return np.rint(np.clip(x,-1,1)*16383).astype(np.int32)
def pack_j2k(x,target):
 b=io.BytesIO()
 Image.fromarray((x+32768).astype(np.uint16)).save(b,format="JPEG2000",no_jp2=True,quality_mode="rates",quality_layers=[x.size*2/target],irreversible=False,num_resolutions=6)
 return b.getvalue()
def unpack_j2k(b):return np.asarray(Image.open(io.BytesIO(b)),dtype=np.int32)-32768
def decode(packet):
 magic,n,pb,xb,yb=HDR.unpack_from(packet)
 assert magic in (b"OEGMP001",b"OEGMP000") and len(packet)==HDR.size+pb+xb+yb+4
 assert zlib.crc32(packet[:-4])==struct.unpack_from("<I",packet,len(packet)-4)[0]
 off=HDR.size
 p=np.zeros(n,np.int32) if not pb else np.frombuffer(zs.ZstdDecompressor().decompress(packet[off:off+pb],max_output_size=n*2),dtype="<i2").astype(np.int32)
 off+=pb
 x=unpack_j2k(packet[off:off+xb]);off+=xb
 y=unpack_j2k(packet[off:off+yb])+p[:,None]
 assert x.shape==y.shape==(n,n)
 return np.clip(np.stack([x,y],axis=-1)/16383,-1,1).astype(np.float32)
def cross_audit(a):
 out={}
 for c in [3,4]:
  x=np.array(a[:,:,c],dtype=np.float32)
  for axis in [0,1]:
   p=x.mean(axis=axis); xx=x if axis==1 else x.T
   train=xx[:,:xx.shape[1]//2].mean(1);test=xx[:,xx.shape[1]//2:]
   out[f"{c}_{axis}"]={"profile_variance_fraction":float(np.var(p)/np.var(x)),"hp_sigma2_variance_fraction":float(np.var(p-nd.gaussian_filter1d(p,2))/np.var(x-nd.gaussian_filter(x,2))),"heldout_half_explained":float(1-((test-train[:,None])**2).mean()/((test-train.mean())**2).mean())}
 return out
def main():
 assert features.check("jpg_2000")
 plan={"scope":"Normal only full native, scientific capacity. One fixed reference source slot cost 104901B, equal target for direct vs paid 1D profile and actual residual. No visual verdict or final complete nine field package. Same reversible OpenJPEG 16bit mono transform; actual sizes may vary. Whole image JPEG2000 only, local random access not proven; no production certification.","source":[21,4],"source_axes":"full147 canonical signed XY. Horizontal rows from initial actual source-only heldout audit; no profile on mat4.","cost":104901,"profile":"one quantized Ny mean per native row int16, Zstd with actual CRC framing. No free source during decode. Both arms same 16383 fixed normal code scale and coefficient transform. No sweep.","pillow":features.version("jpg_2000")}
 (OUT/"fixed_preregister.json").write_text(json.dumps(plan,indent=2))
 audit={str(m):{"sha":sha_file(SOURCE/f"mat_{m:03}.npy"),"actual":cross_audit(np.load(SOURCE/f"mat_{m:03}.npy",mmap_mode="r"))} for m in [21,4]}
 (OUT/"actual_profile_audit.json").write_text(json.dumps(audit,indent=2))
 a=np.load(SOURCE/"mat_021.npy",mmap_mode="r"); q=quant(a[:,:,3:5]); n=q.shape[0]; ref=q.astype(np.float32)/16383
 results={}
 for use_profile in [False,True]:
  name="profile" if use_profile else "direct"; p=np.rint(q[:,:,1].mean(1)).astype("<i2") if use_profile else np.zeros(n,"<i2")
  pb=zs.ZstdCompressor(level=9).compress(p.tobytes()) if use_profile else b""
  target=(104901-HDR.size-4-len(pb))//2
  xb=pack_j2k(q[:,:,0],target); yb=pack_j2k(q[:,:,1]-p[:,None],target)
  packet=HDR.pack(b"OEGMP001" if use_profile else b"OEGMP000",n,len(pb),len(xb),len(yb))+pb+xb+yb
  packet+=struct.pack("<I",zlib.crc32(packet))
  path=OUT/(name+".oegmp");path.write_bytes(packet)
  rec=decode(path.read_bytes());np.save(OUT/(name+"_normal.npy"),rec)
  row={"B":len(packet),"SHA":digest(packet),"profile_B":len(pb),"x_B":len(xb),"y_B":len(yb),"normal_out_SHA":sha_file(OUT/(name+"_normal.npy")),"mse":np.mean((rec-ref)**2,axis=(0,1)).tolist(),"hp_mse":[float(np.mean(((rec[:,:,c]-nd.gaussian_filter(rec[:,:,c],2))-(ref[:,:,c]-nd.gaussian_filter(ref[:,:,c],2)))**2)) for c in range(2)]}
  results[name]=row
  print(name,row,flush=True)
 (OUT/"actual_normal_capacity_receipt.json").write_text(json.dumps(results,indent=2))
if __name__=="__main__":
 ap=argparse.ArgumentParser();ap.add_argument("--decode",nargs=2); args=ap.parse_args()
 if args.decode:np.save(args.decode[1],decode(Path(args.decode[0]).read_bytes()))
 else:main()
