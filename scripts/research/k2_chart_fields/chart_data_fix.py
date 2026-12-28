"""C10 mechanical scalar physical codec correction. C6 geometry/layout/decoder unchanged; RGB and data explicitly separate."""
import sys,struct,zlib,hashlib,time,math,subprocess,json,gc
from pathlib import Path
import numpy as np,cv2,zstandard as zstd
from PIL import Image
import chart_codec as c
ROOT=c.ROOT;W=ROOT/'artifacts/tmp_probes/k2_chart_data_fix_20261228';R=ROOT/'artifacts/gate_reports/k2_chart_data_fix_20261228';REG='8bb7b16';DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';LOCK='19600d78316df1da3b8d2bdb8bbdc9086c9d38dc8ffee64f1b0b8eeef55f50e7';MAGIC=b'OEGCHRT2';GROUP=b'OEGPHY01';PH=struct.Struct('<8sHH');PHR=struct.Struct('<BBI');Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor();STEPS={'normal_rough':(4,4,1),'other':(1,2,1)}
old_jxl_encode=c.jxl_encode;old_jxl_decode=c.jxl_decode;sha=c.sha;row_records=[]

def setup():
 original=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(original).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(original);W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(original);c.setup()

def fixed_scalar(im,step,path):
 # Explicit independent numeric quantization. No colour perceptual metric or transform on physical samples.
 q=((im.astype(np.uint16)+step//2)//step).astype(np.uint8);target=np.minimum(q.astype(np.uint16)*step,255).astype(np.uint8);h,w=q.shape;raw=q.tobytes();err=np.abs(im.astype(np.int16)-target.astype(np.int16));assert int(err.max())<=step//2
 if np.all(q==q[0,0]):mode=0;payload=bytes([q[0,0]]);jxl_B=None;zstd_B=None
 else:
  z=Z.compress(raw);inp=path.with_suffix('.png');out=path.with_suffix('.jxl');Image.fromarray(q).save(inp);subprocess.run([str(c.CJ),str(inp),str(out),'-d','0','-m','1','-C','0','--disable_perceptual_optimizations','-e','7','--num_threads=2'],check=True,capture_output=True,timeout=120)
  jb=out.read_bytes(); # independently verify author numeric grayscale roundtrip before selection.
  decoded=decode_scalar(2,jb,h,w,path.with_name(path.name+'_verify'));assert np.array_equal(q,decoded),'Lossless physical scalar decoder did not preserve actual quantized code values'
  if len(z)<=len(jb):mode=1;payload=z
  else:mode=2;payload=jb
  jxl_B=len(jb);zstd_B=len(z)
 decoded=decode_scalar(mode,payload,h,w,path.with_name(path.name+'_chosen'));assert np.array_equal(q,decoded)
 stats=dict(step=step,input_min=int(im.min()),input_max=int(im.max()),input_std=float(im.std()),recovered_min=int(target.min()),recovered_max=int(target.max()),recovered_std=float(target.std()),quantization_max_codes=int(err.max()),quantization_MAE_codes=float(err.mean()),mode=['paid_constant','exact_Zstd_quantized_codes','exact_grayscale_JXL_quantized_codes'][mode],actual_payload_B=len(payload),actual_scalar_header_B=PHR.size,grayscale_jxl_B=jxl_B,zstd_B=zstd_B,exact_quantized_code_roundtrip=True)
 return PHR.pack(step,mode,len(payload))+payload,stats

def decode_scalar(mode,payload,h,w,path):
 if mode==0:assert len(payload)==1;return np.full((h,w),payload[0],np.uint8)
 if mode==1:return np.frombuffer(ZD.decompress(payload,max_output_size=h*w),np.uint8).reshape(h,w).copy()
 assert mode==2;j=path.with_suffix('.jxl');p=path.with_suffix('.png');j.write_bytes(payload);subprocess.run([str(c.DJ),str(j),str(p),'--num_threads=2'],check=True,capture_output=True,timeout=60)
 with Image.open(p) as im:q=np.asarray(im.convert('L')).copy();assert q.shape==(h,w);return q

def fixed_group(im,path,steps):
 h,w=im.shape[:2];out=PH.pack(GROUP,w,h);rows=[]
 for j,step in enumerate(steps):
  data,s=fixed_scalar(im[:,:,j],step,path.with_name(path.name+f'_scalar{j}'));out+=data;rows.append(s)
 row_records.append(dict(group=path.name,actual_group_B=len(out),source_shape=list(im.shape),scalars=rows));return out

def group_decode(data,path):
 magic,w,h=PH.unpack_from(data);assert magic==GROUP;off=PH.size;planes=[]
 for i in range(3):
  step,mode,n=PHR.unpack_from(data,off);off+=PHR.size;payload=data[off:off+n];off+=n;assert step in (1,2,4);q=decode_scalar(mode,payload,h,w,path.with_name(path.name+f'_scalar{i}'));planes.append(np.minimum(q.astype(np.uint16)*step,255).astype(np.uint8))
 assert off==len(data);return np.stack(planes,axis=2)

def new_encode(im,path,d,modular):
 if modular:return fixed_group(im,path,STEPS[path.name])
 return old_jxl_encode(im,path,d,modular)

def new_decode(data,path):
 if data.startswith(GROUP):return group_decode(data,path)
 return old_jxl_decode(data,path)

def fixed_magic(blob):
 body=MAGIC+blob[8:-4];return body+struct.pack('<I',zlib.crc32(body)&0xffffffff)

def same_grid(old,work):
 source=Path(old['ledger']['packet']);data=source.read_bytes();assert sha(source)==old['ledger']['sha256'];off=c.HEAD.size;parts=[]
 for i in range(5):ln=struct.unpack_from('<I',data,off)[0];off+=4;parts.append(data[off:off+ln]);off+=ln
 assert off==len(data)-4;attempt=next(k for k,row in enumerate(old['actual_rate_attempts']) if row['grid_target']==old['ledger']['grid_target'] and row['actual_bytes']==old['ledger']['actual_bytes']);basework=source.parent/f'attempt{attempt}';assert (basework/'normal_rough.png').is_file();work.mkdir(exist_ok=True);new=parts[:3];start=len(row_records)
 for name,steps in STEPS.items():
  with Image.open(basework/f'{name}.png') as im:src=np.asarray(im.convert('RGB')).copy()
  new.append(fixed_group(src,work/name,steps))
 body=MAGIC+data[8:c.HEAD.size];cost={}
 for name,p in zip(('region_geometry_grid_mapping','page_index','rgb','normal_rough_scalar','ao_metal_aux_scalar'),new):body+=struct.pack('<I',len(p))+p;cost[name]=len(p)+4
 blob=body+struct.pack('<I',zlib.crc32(body)&0xffffffff);row=dict(grid_target=old['ledger']['grid_target'],actual_chart_grid_texels=old['ledger']['actual_chart_grid_texels'],packed_grid_wh=old['ledger']['packed_grid_wh'],area_count=old['ledger']['area_count'],page_refs=old['ledger']['page_refs'],max_chart_candidates_per_page=old['ledger']['max_chart_candidates_per_page'],actual_bytes=len(blob),sections_B=cost,header_B=len(blob)-sum(cost.values()),same_grid=True,old_color_geometry_page_bytes_identical=True,old_material_packet_sha256=sha(source),fixed_group_details=row_records[start:]);return blob,row

def run(mi):
 setup();work=W/f'mat{mi}';rep=R/f'mat{mi}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True);assert not (work/'actual.oegchart2').exists();old=json.loads((c.R/f'mat{mi}/summary.json').read_text('utf-8'));w,h=old['native_wh'];budget=math.floor(w*h*.05/8);c.MAGIC=MAGIC;c.jxl_encode=new_encode;c.jxl_decode=new_decode
 blob,row=same_grid(old,work/'same_grid');p=work/'same_grid.oegchart2';p.write_bytes(blob);row.update(packet=str(p),sha256=sha(p),bpp=8*len(blob)/(w*h),budget=budget,total_real_same_grid_B=len(blob));attempts=[row];print('FIXED SAME GRID', {k:v for k,v in row.items() if k!='fixed_group_details'},flush=True);scene,md,src=c.canonical_source(mi);active,geom=c.geometry_mask(scene,md);assert active.shape==(h,w)
 if len(blob)<=budget:chosen=(blob,row)
 else:
  source=c.to_u8(src);default=np.median(source[active],axis=0).astype(np.uint8);areas=c.charts(source,active);del source;gc.collect();target=round(row['grid_target']*budget/len(blob)*.96);chosen=None;hi=row['grid_target'];lo=0
  for k in range(5):
   target=max(4*len(areas),target);q=work/f'actual_budget{k}';q.mkdir(exist_ok=True);start=len(row_records);d,r=c.pack_one(areas,(h,w),target,default,q);d=fixed_magic(d);r.update(same_grid=False,old_color_geometry_page_bytes_identical=False,fixed_group_details=row_records[start:],budget=budget,bpp=8*len(d)/(w*h));attempts.append(r);print('FIXED REAL RATE', {k:v for k,v in r.items() if k!='fixed_group_details'},flush=True)
   if len(d)<=budget:
    if chosen is None or r['actual_chart_grid_texels']>chosen[1]['actual_chart_grid_texels']:chosen=d,r
    lo=target
    if len(d)>.95*budget:break
   else:hi=target
   target=round((lo+hi)/2) if lo else round(target*budget/max(1,len(d))*.96)
   if any(r['grid_target']==target for r in attempts):break
  del areas;gc.collect()
 if chosen is None:
  c.write_json(rep/'no_budget.json',dict(status='ACTUAL_CORRECTED_GRID_DID_NOT_FIT',same_grid=row,attempts=attempts,old_packet=old['ledger']));return
 blob,led=chosen;p=work/'actual.oegchart2';p.write_bytes(blob);led=dict(led,packet=str(p),sha256=sha(p),actual_bytes=len(blob),bpp=8*len(blob)/(w*h),budget=budget);assert len(blob)<=budget;dd=work/'decode';dd.mkdir(exist_ok=True);out,own,full=c.decode_region(p.read_bytes(),(0,0,w,h),dd);np.save(work/'reconstructed_u8.npy',out);actual_visible={}
 for j,key in enumerate(('nx','ny','rough','ao','metal','aux'),3):
  v=out[:,:,j][active];oldv=np.load(Path(old['ledger']['packet']).parent/'reconstructed_u8.npy',mmap_mode='r')[:,:,j][active];actual_visible[key]=dict(old_min=int(oldv.min()),old_max=int(oldv.max()),old_std=float(oldv.std()),corrected_min=int(v.min()),corrected_max=int(v.max()),corrected_std=float(v.std()))
 geom['active_missing_in_paid_guard']=int((active&(own==0)).sum());loc=[]
 for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117)):
  rec,mask,st=c.decode_region(p.read_bytes(),(x,y,x+288,y+288),dd);d=np.abs(rec.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16));st.update(rect=[x,y,x+288,y+288],max_code_delta=int(d.max()),exact=bool((d==0).all()));assert st['exact'];loc.append(st)
 vis=c.save_ab(src,c.to_maps(out),rep)
 for item in vis:
  q=item['view'];images=[]
  for tag in ('original','reconstruction'):
   with Image.open(item[tag]) as im:a=np.array(im);a[~active]=48;img=Image.fromarray(a);fp=rep/f'{q}_{tag}_geometry_visible_native.png';img.save(fp,compress_level=1);disp=img.resize(tuple(item['display_wh']),Image.Resampling.LANCZOS);dp=rep/f'{q}_{tag}_geometry_visible_display.png';disp.save(dp);item[f'{tag}_geometry_visible_display']=str(dp);images.append(disp)
  X,Y=images[0].size;sheet=Image.new('RGB',(2*X,Y));sheet.paste(images[0],(0,0));sheet.paste(images[1],(X,0));sheet.save(rep/f'{q}_geometry_visible_AB.png');item['geometry_visible_AB']=str(rep/f'{q}_geometry_visible_AB.png')
 c.write_json(rep/'summary.json',dict(status='ACTUAL_PHYSICAL_SCALAR_CORRECTED_CHART_NOT_PRODUCT_CERTIFIED',material=md['name'],native_wh=[w,h],same_grid_diagnostic=row,ledger=led,rate_attempts=attempts,actual_source_geometry=geom,actual_visible_physical_scalar_statistics=actual_visible,full_decode=full,independent_local=loc,native_ab=vis,prior_old_packet=old['ledger'],scope='Original entire C6 chart packing/geometry/affine decoder reused, actual scalar numerical quantization and independent exact grayscale JXL/Zstd. Not a product or near-lossless certificate.'));print('FIXED FINISHED', {k:v for k,v in led.items() if k!='fixed_group_details'},actual_visible,loc,flush=True)

if __name__=='__main__':run(int(sys.argv[1]))
