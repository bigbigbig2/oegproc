"""Actual native author DDS mip semantics vs existing physical MapSynth M0 reduction.
Source-only byte-offset reads of original BC7 mip blocks, CPU Pillow. No render, Judge,
training, codec changes, or source mutation. Raw packet estimates are not encoded mips.
"""
from pathlib import Path
import os,sys,json,struct,io,ast,hashlib,math
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];ART=ROOT/'artifacts';G=ART/'gate_reports'
OUT=G/'k2_hierarchical_tokens_20261229/mip_source_semantics_audit.json'
sys.path.insert(0,str(Path(__file__).parent))
from packet import HEADER,ENTRY,CRC,MACRO,COARSE_BYTES,MASK_BYTES,QP_RATES,MAX_RECORD
GROUPS=(('brick',(5,87),(29,31,33),(4096,4096)),('cobble',(202,203),(571,573),(4096,4096)),('bark',(105,106),(325,327),(2048,2048)),('hammered',(215,),(599,601,603),(2048,4096)),('ironwork',(15,40),(79,81),(4096,4096)),('foliage',(207,),(579,581),(4096,4096)),('ornament',(8,),(47,49,51),(4096,4096)))
INV=G/'k2_intrinsic_relief_20261228/C35_source_variants/actual_source_slot_inventory.json'
GLTF=ROOT/'datasets/bistro/bistro.gltf'
S2A=ART/'tmp_probes/step2a_uv_cov2x2_bistro_20261227/codec_s2a.py'
MAPSYNTH=ROOT/'open_source_refs/Mapsynth/src/shaders/trace_mips.wgsl'
MAPSYNTH_GPU=ROOT/'open_source_refs/Mapsynth/src/trace_gpu.rs'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha_bytes(x):return hashlib.sha256(x).hexdigest()
def dims(h,w,m):
 off=148
 for _ in range(m):
  size=((h+3)//4)*((w+3)//4)*16
  yield h,w,off,size
  off+=size;h=max(h//2,1);w=max(w//2,1)
def header(f):
 a=f.read(148);h,w=struct.unpack_from('<II',a,12);m=struct.unpack_from('<I',a,28)[0]
 assert a[:4]==b'DDS ' and a[84:88]==b'DX10' and struct.unpack_from('<I',a,128)[0] in (98,99)
 return a,h,w,m
def patch(path,mip,x,y,wh):
 """Extract exact complete 4x4 BC7 blocks from authored DDS level; Pillow decodes standalone headered region."""
 with path.open('rb') as f:
  a,h,w,m=header(f);d=list(dims(h,w,m));assert d[-1][2]+d[-1][3]==path.stat().st_size
  hh,ww,off,_=d[mip];assert x%4==y%4==wh%4==0 and x+wh<=ww and y+wh<=hh
  stride=((ww+3)//4)*16;blockx=x//4;blocky=y//4;nb=wh//4;out=bytearray()
  for yy in range(blocky,blocky+nb):
   f.seek(off+yy*stride+blockx*16);out+=f.read(nb*16)
  h1=bytearray(a);struct.pack_into('<II',h1,12,wh,wh);struct.pack_into('<I',h1,20,len(out));struct.pack_into('<I',h1,28,1)
  return np.asarray(Image.open(io.BytesIO(h1+out)).convert('RGBA')).copy()
def nr(q,gf):
 n=np.clip(q[:,:,:2].astype('f4')/255*2-1,-.98,.98);r=np.clip(1-q[:,:,3].astype('f4')/255*gf,.04,1)
 return .5*n+.5,r
def vec(q):
 n=q*2-1;z=np.sqrt(np.maximum(1e-8,1-(n*n).sum(-1)));v=np.concatenate((n,z[:,:,None]),-1);return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)
def levels_for(h,w):
 while 1:
  yield h,w
  if max(h,w)==1:return
  h=max(h//2,1);w=max(w//2,1)
def cost():
 head=HEADER.size+CRC.size;per_macro=ENTRY.size+1+CRC.size+COARSE_BYTES+MASK_BYTES
 assert (head,per_macro,MACRO,QP_RATES)==(71,129,256,(0,64,192))
 rows=[]
 for label,mi,ids,(h,w) in GROUPS:
  ls=list(levels_for(h,w));pp=[math.ceil(y/MACRO)*math.ceil(x/MACRO) for y,x in ls]
  regular=sum(z for z,(y,x) in zip(pp,ls) if min(y,x)>=MACRO);tail=len(ls)-sum(min(y,x)>=MACRO for y,x in ls);tailtex=sum(y*x for y,x in ls if min(y,x)<MACRO)
  raw=[]
  for k in QP_RATES:
   m0=pp[0]*(per_macro+k)+head;total=sum(pp)*(per_macro+k)+head*len(ls);tail_pad=tail*(per_macro+k+head)
   raw.append(dict(active_fine_per_256=k,raw_M0_B=m0,raw_all_independent_level_padded_tail_B=total,raw_padding_tail_B=tail_pad,M0_denominator_bpp=8*total/(h*w)))
  rows.append(dict(group=label,materials=list(mi),logical_M0_texels=h*w,full_logical_Mip_texels=sum(y*x for y,x in ls),M0_macros=pp[0],regular_macros=regular,padded_small_tail_levels=tail,small_tail_actual_texels=tailtex,all_padded_macros=sum(pp),num_levels=len(ls),actual_level_hw=ls,raw_estimates=raw,uncompressed_nine_u8_all_tail_B=9*tailtex))
 allrows=[]
 for count_alias in (False,True):
  n=lambda r:len(r['materials']) if count_alias else 1
  a=sum(r['logical_M0_texels']*n(r) for r in rows)
  vals={key:sum(r[key]*n(r) for r in rows) for key in ('full_logical_Mip_texels','M0_macros','regular_macros','padded_small_tail_levels','small_tail_actual_texels','all_padded_macros','num_levels')}
  mcount=sum(n(r) for r in rows)
  q=[]
  for k in QP_RATES:
   m0=vals['M0_macros']*(per_macro+k)+mcount*head
   full=vals['all_padded_macros']*(per_macro+k)+vals['num_levels']*head
   tail=vals['padded_small_tail_levels']*(per_macro+k+head)
   q.append(dict(active_fine_per_256=k,raw_M0_B=m0,raw_M0_bpp=8*m0/a,raw_all_level_padded_tail_B=full,raw_all_level_M0_denominator_bpp=8*full/a,raw_padded_tail_B=tail,ratio_full_over_M0=full/m0))
  allrows.append(dict(denominator='each alias separately' if count_alias else 'seven conservatively shared logical groups; not a proven sharing mechanism',logical_M0_texels=a,**vals,raw_estimates=q))
 return dict(actual_packet_source_sha=sha(Path(__file__).parent/'packet.py'),actual_header_crc_B=head,actual_raw_record_directory_mode_crc_B=per_macro,actual_QP_rates=list(QP_RATES),actual_MAX_RECORD=MAX_RECORD,per_group=rows,aggregates=allrows,scope='Analytical raw upper before per-record optional Zstd, NOT actual complete Mip packets. Every small level padded to 256 as cost-only hypothetical because current OEGHTK01 disallows <256 dimensions; independent alias sharing not demonstrated. Excludes new enclosing level-directory metadata and static model (must actually account), includes all existing per-level headers/CRC and per-macro directory/record overhead. Actual denominators remain M0 logical texels.')
def main():
 assert not OUT.exists(),'Preserve previous actual source evidence; explicit new report needed if methodology changes.'
 g=json.loads(GLTF.read_bytes());inv={x['im_id']:x for x in json.loads(INV.read_bytes())['rows']}
 tr=ast.parse(S2A.read_text('utf8'));fn=next(x for x in tr.body if isinstance(x,ast.FunctionDef) and x.name=='halve_maps_trace_mips_wgsl')
 original_function=ast.get_source_segment(S2A.read_text('utf8'),fn)
 ns={'np':np,'MAPSYNTH_NZ2_FLOOR':np.float32(.02)};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(S2A),'exec'),ns);halve=ns[fn.name]
 slots=[]
 for label,mis,ids,hw in GROUPS:
  for j in ids:
   it=inv[j];path=ROOT/'datasets/bistro'/it['uri']
   with path.open('rb') as f:a,h,w,m=header(f)
   d=list(dims(h,w,m));assert d[-1][2]+d[-1][3]==path.stat().st_size and d[-1][:2]==(1,1)
   slots.append(dict(source_group=label,source_slot=j,role=it['role'],path=str(path),actual_file_sha=sha(path),actual_file_B=path.stat().st_size,actual_DXGI_format=struct.unpack_from('<I',a,128)[0],actual_native_hw=[h,w],actual_mipcount=m,actual_levels=[dict(mip=k,hw=[hh,ww],offset=off,actual_source_B=size) for k,(hh,ww,off,size) in enumerate(d)],old_actual_inventory_B=it['bytes']))
 test=ROOT/'datasets/bistro'/inv[29]['uri'];q=patch(test,0,64,64,64)
 with Image.open(test) as im:src=np.asarray(im.convert('RGBA').crop((64,64,128,128)))
 assert np.array_equal(q,src)
 checks=[]
 for j in [29,571,325,599,79,579,47]:
  it=inv[j];path=ROOT/'datasets/bistro'/it['uri']
  with path.open('rb') as f:_,h,w,m=header(f)
  starts=[(min(w-64,(int(w*fx)//8)*8),min(h-64,(int(h*fy)//8)*8)) for fx in [.125,.5,.875] for fy in [.125,.5,.875]]
  pairs=[(patch(path,0,x,y,64),patch(path,1,x//2,y//2,32)) for x,y in starts]
  for mi in it['referencing_materials']:
   gf=g['materials'][mi]['extensions']['KHR_materials_pbrSpecularGlossiness'].get('glossinessFactor',1)
   assert g['materials'][mi]['normalTexture'].get('scale',1)==1
   A=[];E=[];V=[];B=[]
   for a,b in pairs:
    n,r=nr(a,gf);n1,r1=nr(b,gf);nn,rr=halve(n,r);A.append((r1-rr).ravel());E.append(np.rad2deg(np.arccos(np.clip((vec(n1)*vec(nn)).sum(-1),-1,1))).ravel());V.append(r1.ravel());B.append(rr.ravel())
   a=np.concatenate(A);e=np.concatenate(E)
   row=dict(DDNA_slot=j,material=mi,actual_gloss_factor=gf,normal_scale=1,source_M0_patch_xywh=[[x,y,64,64] for x,y in starts],source_M1_patch_xywh=[[x//2,y//2,32,32] for x,y in starts],actual_source_top_patch_RGA_SHA=[sha_bytes(a0.tobytes()) for a0,b0 in pairs],actual_author_M1_patch_RGBA_SHA=[sha_bytes(b0.tobytes()) for a0,b0 in pairs],actual_M1_sample_texels=len(a),actual_author_mip_rough_mean=float(np.concatenate(V).mean()),actual_physical_rough_mean=float(np.concatenate(B).mean()),actual_author_minus_physical_rough_bias=float(a.mean()),actual_rough_MAE=float(abs(a).mean()),actual_normal_angle_deg_median_p95=np.quantile(e,[.5,.95]).tolist())
   checks.append(row)
   print('DDNA',j,'mat',mi,'M1',row['actual_M1_sample_texels'],'rough author/physical',row['actual_author_mip_rough_mean'],row['actual_physical_rough_mean'],'normal angle',row['actual_normal_angle_deg_median_p95'],flush=True)
 links=['csrc/material_halo_s3.cpp','runtime_wgsl/material_halo_s3.wgsl','src/oegproc/material.py','artifacts/tmp_probes/step2a_uv_cov2x2_bistro_20261227/run_step2a_bistro.py','docs/ARCHITECTURE_AND_ABI_CONTRACT.md','docs/research/20261226-k3-geom554-uv-gutter-padding.md','artifacts/gate_reports/k3_uv_gutter_20261226/final_decision.json']
 out=dict(actual_original_source_gltf_sha=sha(GLTF),actual_inventory_sha=sha(INV),actual_source_DDS_slots=slots,actual_Pillow_version=Image.__version__,actual_region_decode_control=dict(slot=29,mip=0,xywh=[64,64,64,64],patch_sha=sha_bytes(q.tobytes()),actual_all_source_RGBA_equal=True),actual_original_filter=dict(source_path=str(MAPSYNTH),source_sha=sha(MAPSYNTH),source_gpu_texture_format_path=str(MAPSYNTH_GPU),source_gpu_texture_format_sha=sha(MAPSYNTH_GPU),actual_S2A_port_path=str(S2A),actual_S2A_file_SHA=sha(S2A),actual_S2A_unchanged_function_SHA=sha_bytes(original_function.encode('utf8')),MAPSYNTH_NZ2_FLOOR=.02,notes='Call unchanged original repository 1:1 port of MapSynth trace_mips.wgsl. DDNA original normal XY/gloss alpha are canonical material factors applied same semantic mapping/clip as archived S2A loader. This is DDNA sampled normal/rough, not full scene PBR render. No Judge samples or geometry mask; deterministic independent coordinate grid includes dead UV. M0 top original physical source unchanged; original authored DDS M1 compared as separate diagnostic, not declared normative reference.'),actual_source_Mip_semantics=checks,actual_related_repository_source_SHA={s:sha(ROOT/s) for s in links},raw_packet_estimates=cost(),scope='Source-only BC7 author mip-chain/header/data/physical M0→M1 reference comparison; no encoded candidate, product visual judgement, Mip acceptance, or measured GPU. M0 original canonical nine-channel reference must remain fixed. All original source files remain unchanged.')
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n','utf8',newline='\n')
 print('ACTUAL_REPORT_SHA',sha(OUT),flush=True)
if __name__=='__main__':main()
