"""Source-only capacity test, fixed glyph opacity law, actual paid streams."""
from pathlib import Path
import sys,json,hashlib,io,ctypes
import numpy as np,cv2,zstandard as zstd
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent));from opacity_codec import *
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';W=T/'k2_scene_semantic_graphics_20261230';W.mkdir(exist_ok=True)
try:ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception:pass
cv2.setNumThreads(2)
def sha(x):return hashlib.sha256(x).hexdigest()
def fs(p):return sha(p.read_bytes())
def j(p):return json.loads(p.read_text('utf-8-sig'))
def avg(a,k):return a.reshape(a.shape[0]//k,k,a.shape[1]//k,k).mean((1,3),dtype=np.float64)
def diag(a,b):
 out=[]
 for k in (1,2,4,8,16,32,64):
  aa,bb=avg(a,k),avg(b,k);out.append({'scale':k,'mean_abs_opacity':float(np.abs(aa-bb).mean()/255),'max_abs_opacity':float(np.abs(aa-bb).max()/255),'source_mean':float(aa.mean()/255),'decoded_mean':float(bb.mean()/255),'cutoff_disagree':float(((aa>=128)!=(bb>=128)).mean())})
 return out
I=j(R/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C35_source_variants/actual_source_slot_inventory.json')['rows'];src=next(x for x in I if x['im_id']==187);p=R/'datasets/bistro'/src['uri'];assert fs(p)==src['source_file_sha'];a=np.asarray(Image.open(p).convert('RGBA'))[...,3].copy();assert a.shape==(512,2048)
m=a>=128;e=edge(m);gb=io.BytesIO();Image.fromarray(m).save(gb,format='TIFF',compression='group4');shape=gb.getvalue()
# Every non-edge 8x8 conditional interior/exterior mean is actual source opacity.
# Quantized box means conserve larger mip area to within one raw code, not source pixel equality.
means=np.empty((a.shape[0]//BLOCK,a.shape[1]//BLOCK,2),'u1')
for c in (0,1):
 v=(m==bool(c))&~e;cnt=blocks(v).sum((2,3));sm=blocks(a.astype('u2')*v).sum((2,3));k=np.rint(np.divide(sm,cnt,where=cnt>0,out=np.full(cnt.shape,224. if c else 0.))).clip(c*128,c*128+127).astype('u1');means[...,c]=k
x=predict(m,e,means,a[e]);assert np.array_equal(x>=128,m)
# Frozen deterministic repairs of true source cutoff classes at exact box Mip scales 2/4/8.
# An offending block stores all original native alpha of that block. No borrowed source.
flags=np.zeros(means.shape[:2],bool)
for k in (2,4,8):
 mismatch=(avg(a,k)>=128)!=(avg(x,k)>=128);flags|=mismatch.reshape(flags.shape[0],BLOCK//k,flags.shape[1],BLOCK//k).any((1,3))
Z=zstd.ZstdCompressor(level=12);parts=[shape,Z.compress(a[e].tobytes()),Z.compress(means.tobytes()),Z.compress(np.packbits(flags.ravel(),bitorder='little').tobytes()),Z.compress(blocks(a)[flags].tobytes())]
payload=pack_packet(*a.shape,parts);out=decode(payload);assert np.array_equal(out>=128,m)
for k in (2,4,8):assert np.array_equal(avg(a,k)>=128,avg(out,k)>=128)
oldreceipt=j(T/'k2_scene_dominance_repair_20261230/actual_group_12_encode_receipt.json');assert oldreceipt['source_alpha_SHA']==sha(a.tobytes())
# Source raw mask and true opacity diagnostic only, not independent visual or production approval.
r={'status':'ACTUAL_PAID_NATIVE_GLYPH_SOURCE_OPACITY_CAPACITY','source_slot':187,'source_file_SHA':src['source_file_sha'],'source_alpha_SHA':sha(a.tobytes()),'native_shape':list(a.shape),'codec_source_SHA':fs(Path(__file__).with_name('opacity_codec.py')),'new_paid_alpha_B':len(payload),'actual_alpha_payload_SHA':sha(payload),'old_actual_alpha_B':oldreceipt['new_alpha_B'],'actual_private_saving_B':oldreceipt['new_alpha_B']-len(payload),'actual_field_payload_B':dict(zip(('exact_G4_support','exact_edge_alpha_zstd','conditional_opacity_means_zstd','repair_block_flags_zstd','exact_repair_blocks_zstd'),map(len,parts))),'header_directory_crc_B':len(payload)-sum(map(len,parts)),'exact_source_support':True,'edge_alpha_exact':bool(np.array_equal(out[e],a[e])),'actual_edge_pixels':int(e.sum()),'actual_repair_blocks':int(flags.sum()),'actual_decoded_alpha_SHA':sha(out.tobytes()),'raw_native_mip_diagnostic':diag(a,out),'raw_before_repair_mip_diagnostic':diag(a,x),'old_palette_mip_diagnostic':oldreceipt['opacity_mips'],'scope':'Actual source-independent alpha-only stream; other material fields, original binding, canonical resampling, complete group receiver, independent real 3D vision and production runtime NOT certified yet.'}
(W/'actual_slot187_glyph_opacity.oeggly').write_bytes(payload);(W/'actual_slot187_opacity_capacity.json').write_text(json.dumps(r,indent=2,allow_nan=False),'utf8');print(json.dumps(r,indent=2,allow_nan=False))
