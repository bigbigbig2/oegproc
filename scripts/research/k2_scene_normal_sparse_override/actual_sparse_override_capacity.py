"""Exact selected source normal XY Q8 + lossless support independent tiled cost; no synthesis."""
import os
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="-1")
import ctypes,json,hashlib,time,struct,zlib,io,sys
from pathlib import Path
import cv2,numpy as np,zstandard as zstd
from PIL import Image,features
ROOT=Path(r"D:\oegproc")
OLD=ROOT/"artifacts/tmp_probes/k2_scene_normal_stochastic_eligibility_20261230/actual_top10_source_stationarity_receipt.json"
SRC=ROOT/"artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source"
OUT=ROOT/"artifacts/tmp_probes/k2_scene_normal_sparse_override_20261230"
C13=ROOT/"artifacts/tmp_probes/k2_scene_texton_shared_normal_20261230/actual_texton_group4_cold_receipt.json"
OLD_SRC=ROOT/"scripts/research/k2_scene_normal_stochastic_eligibility/actual_normal_stationarity.py"
T=256;G=32;K=T*T//10
CV=0;Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
H=struct.Struct("<8sHHHHI32s");E=struct.Struct("<IIIB3xI");MAGIC=b"OEGSPV01"
cv2.setNumThreads(2);ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8")
def pick(a,y,x,wrap):
 h,w=a.shape[:2];yy=np.arange(y-G,y+T+G);xx=np.arange(x-G,x+T+G)
 yy=yy%h if wrap else np.clip(yy,0,h-1);xx=xx%w if wrap else np.clip(xx,0,w-1)
 xy=np.asarray(a[np.ix_(yy,xx)][:,:,3:5]);nx=xy[:,:,0];ny=xy[:,:,1];nz=np.sqrt(np.maximum(1-nx*nx-ny*ny,0))
 floor=np.maximum(nz,.1);p=np.stack([-nx/floor,ny/floor],-1)
 lo=cv2.GaussianBlur(p,(0,0),8);r=(p-lo)[G:G+T,G:G+T];rsq=np.sum(r*r,axis=-1)
 # Same top-decile mass as prior source audit; stable raster tie ordering.
 order=np.argsort(-rsq.ravel(),kind="stable")[:K];mask=np.zeros(T*T,bool);mask[order]=True;mask=mask.reshape(T,T)
 vals=np.rint(np.clip(xy[G:G+T,G:G+T][mask]*.5+.5,0,1)*255).astype("u1")
 err=np.abs(vals.astype("f4")*(2/255)-1-xy[G:G+T,G:G+T][mask])
 return mask,vals,float(np.sum(rsq[mask],dtype=np.float64)),float(np.sum(rsq,dtype=np.float64)),float(err.max())
def shape_pack(a):
 raw=np.packbits(a.ravel(),bitorder="little").tobytes()
 z=Z.compress(raw)
 f=io.BytesIO()
 Image.fromarray(a).save(f,format="TIFF",compression="group4")
 g=f.getvalue()
 return (0,z,len(g),len(z)) if len(z)<=len(g) else (1,g,len(g),len(z))
def shape_decode(b,mode):
 if mode==0:return np.unpackbits(np.frombuffer(ZD.decompress(b,max_output_size=T*T//8),dtype="u1"),bitorder="little").reshape(T,T).astype(bool)
 assert mode==1
 with Image.open(io.BytesIO(b)) as im:
  assert im.mode=="1" and im.size==(T,T);return np.asarray(im).copy()
def parse(path):
 with path.open("rb") as f:
  h=f.read(H.size);m,w,ht,t,k,n,source_sha=H.unpack(h);assert m==MAGIC and t==T and k==K and n==(w//T)*(ht//T)
  table=f.read(n*E.size);assert zlib.crc32(h+table)==struct.unpack("<I",f.read(4))[0]
  rows=list(E.iter_unpack(table));idx=H.size+n*E.size+4;off=idx
  assert all(e[0]>=idx for e in rows)
  mask=np.zeros((ht,w),bool);hs=hashlib.sha256();hv=hashlib.sha256();maxread=0
  for i,(o,lb,lv,mode,crc) in enumerate(rows):
   assert o==off and lb>0 and lv>0 and mode in (0,1)
   data=f.read(lb+lv);assert len(data)==lb+lv and zlib.crc32(data)==crc
   a=shape_decode(data[:lb],mode);v=ZD.decompress(data[lb:],max_output_size=K*2);assert a.sum()==K and len(v)==K*2
   y=(i//(w//T))*T;x=(i%(w//T))*T;mask[y:y+T,x:x+T]=a
   hs.update(np.packbits(a.ravel(),bitorder="little").tobytes());hv.update(v)
   off+=len(data);maxread=max(maxread,len(data))
  assert f.tell()==off==path.stat().st_size
 return mask,hs.hexdigest(),hv.hexdigest(),maxread,idx
def run(row,choice):
 mi=row["representative"];slot=row["slot"];a=np.load(SRC/f"mat_{mi:03}.npy",mmap_mode="r");h,w=a.shape[:2]
 assert [h,w]==row["source_native_hw"];path=SRC/f"mat_{mi:03}.npy";assert sha(path)==row["actual_source_native_SHA"]
 wrap=row["uri"].startswith("textures/shared/tiling/");records=[];streams=[];hs=hashlib.sha256();hv=hashlib.sha256();selected_energy=total_energy=0.;qt=0.;g4=zz=selected_shape=valb=0;gcount=0
 for y in range(0,h,T):
  for x in range(0,w,T):
   mask,vals,e,t,q=pick(a,y,x,wrap);selected_energy+=e;total_energy+=t;qt=max(qt,q)
   mode,sh,g,z=shape_pack(mask);vb=Z.compress(vals.tobytes());data=sh+vb
   g4+=g;zz+=z;selected_shape+=len(sh);gcount+=mode;valb+=len(vb);streams.append(data)
   records.append((len(sh),len(vb),mode,zlib.crc32(data)))
   hs.update(np.packbits(mask.ravel(),bitorder="little").tobytes());hv.update(vals.tobytes())
 header=H.pack(MAGIC,w,h,T,K,len(records),bytes.fromhex(row["actual_source_native_SHA"]))
 table=bytearray();off=H.size+len(records)*E.size+4
 for lb,lv,mode,crc in records:table.extend(E.pack(off,lb,lv,mode,crc));off+=lb+lv
 dest=OUT/f"slot{slot}.oegspv";dest.write_bytes(header+table+struct.pack("<I",zlib.crc32(header+table))+b"".join(streams))
 m,sh,vh,mr,idx=parse(dest);assert sh==hs.hexdigest() and vh==hv.hexdigest()
 n,l,stats,c=cv2.connectedComponentsWithStats(m.astype("u1"),8);areas=stats[1:,cv2.CC_STAT_AREA];total=int(m.sum());top=int(areas.max()) if len(areas) else 0
 rec=dict(slot=slot,group=row["group"],representative=mi,actual_native_hw=[h,w],actual_source_native_SHA=row["actual_source_native_SHA"],existing_normal_B=row["actual_paid_normal_B"],actual_paid_B=dest.stat().st_size,actual_paid_SHA=sha(dest),packet_parts=dict(mask_B=selected_shape,values_B=valb,header_index_CRC_B=idx),mask_all_TIFF_G4_B=g4,mask_all_packed_Zstd_B=zz,actual_group4_selected_tiles=gcount,total_tiles=len(records),actual_selected_pixels=total,source_area= h*w,selected_energy_fraction=selected_energy/max(total_energy,1e-20),exact_paid_mask_SHA=sh,exact_paid_selected_Q8_XY_SHA=vh,actual_independent_parse_exact=True,actual_max_per_tile_read_B=mr,source_float_to_Q8_max_abs=qt,exact_support_components_8connect=n-1,singleton_components=int(np.sum(areas==1)),largest_component_px=top,largest_fraction_of_support=top/max(total,1),components_le8_fraction=float(np.sum(areas[areas<=8])/max(total,1)),optimistic_net_without_any_generator_B=row["actual_paid_normal_B"]-dest.stat().st_size,scope="Only the selected exact-bit mask and exact selected canonical Q8 signed-XY values; entire remainder unrepresented, no 9-field candidate. Q8 is quantized from actual float (rounding max reported). Independent parse exact values and mask, tile restart each with CRC. No visibility or required-information guarantee.")
 if slot==23:rec["actual_G4_scene_saving_after_original_C13_and_override_B"]=choice["actual_full_scene_net_saving_B"]-rec["actual_paid_B"]
 dump(OUT/f"slot{slot}_receipt.json",rec);print(json.dumps(rec),flush=True);return rec
def main():
 old=json.loads(OLD.read_text());c=json.loads(C13.read_text());rows={r["slot"]:r for r in old["source_rows"]};ids=[23,97,191,195,209]
 dump(OUT/"fixed_preregister.json",dict(source_audit_SHA=sha(OLD),actual_old_method_source_SHA=sha(OLD_SRC),actual_C13_cold_receipt_SHA=sha(C13),source_slots=ids,selection="Original source GL XY→image slope (-nx/z,+ny/z), z floor .1, native256+32 halo sigma8 residual exactly prior. Stable descending top floor10% pixels per tile, no threshold sweep; support exact; original canonical signed XY Q8 values in raster selected order, exact Zstd12. Choose smaller actual lossless packed-mask Zstd12 or mature libtiff Group4 complete TIFF each tile. Every index/CRC/header charged. No synthesis or decoder source reads.",original_C13_actual_packet_B=c["actual_original_C13_packet_B"],actual_G4_C13_true_scene_saving_B=c["actual_full_scene_net_saving_B"],versions={"cv2":cv2.__version__,"libtiff":features.version("libtiff"),"zstd":zstd.__version__}))
 re=[run(rows[j],c) for j in ids]
 dump(OUT/"actual_sparse_override_capacity.json",dict(rows=re,actual_total_B=sum(v["actual_paid_B"] for v in re),actual_direct_normal_total_B=sum(v["existing_normal_B"] for v in re),status="ACTUAL_EXACT_PHASE_SUPPORT_SELECTED_XY_PAID_CAPACITY",scope="No visual or scientific lower-bound guarantee; the selected decile is diagnostic and could be replaced by other perceptual representation. No new full candidate or product."))
if __name__=="__main__":
 if len(sys.argv)==3 and sys.argv[1]=="--parse":
  p=Path(sys.argv[2]);_,s,v,m,i=parse(p);print(json.dumps(dict(mask_SHA=s,values_SHA=v,max_read_B=m,index_B=i)))
 else:main()
