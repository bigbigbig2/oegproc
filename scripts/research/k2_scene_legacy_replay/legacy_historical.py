"""Cold replay of historical chart/crack and ironwork families using exact paid ASTs.
The original historical CPU decoder may decode whole atlas/global image; no
production random-access/performance certification. No original source/cache.
"""
from __future__ import annotations
import hashlib,io,json,math,struct,sys,time,types,zlib,subprocess,os,ast
from pathlib import Path
import numpy as np,cv2,zstandard as zstd,scipy
from scipy.ndimage import distance_transform_edt
from PIL import Image
from bundle import Bundle,require
from basis_replay import selected,sha_file
from legacy_replay import SCENE_SHA,SCENE_B,namespace,role
CH='8f12cc07399d027ca350ed65d3d880f57a2c3991b4254d3382df83e4efa6557b'
FIX='6f4d9a0b8681eab1330ab9269e7aff1318d307c09eff73e60d36b69e76ff2d6f'
DISP='efcd8f3b1a0be9f767af7f384fa9e82aed64c783c3103559a1a549e2d6e52b2f'
CRACK='16dd911392d888698653373c61ad0c4eb5579ca7268f22a0889f41a8074aaa70'
CELL='0ca2f520da68aed78db21892857de0a6d717cf2d23edfe6cb442739eaa5f715c'
CORR='57c952d8c504e12bb1abe0fbf86f320095481f5465545b6671817bfbe077df77'
COMMON='c2e3b8ee8b080a3424b53ff2cedf5c4e606d35b3bd6d975fba271c41875e4a91'
IRON='a18383cff316a5a0d81369d25f42ce03709b7e9864ec9b7b2fc254d462c1055d'
ROD='c62e101f99c522495a443180a44ee31ef48cdec50d478fde8204d6e317c68cfc'
J2='aa8df1fcf1b603e5b6f9ecc18f5a7be5073a86b2d01f81d280194e2003cc847a'
DJXL_SHA='81795e834bad0c17db5d707fde1f72520834b36788ea46b54269f3469bc85a5c'
DJXL_B=4199936
CHART_IDS={51,111,246,247}
NAMES={'group_index_complete_binding_physical_profiles':'group_index.oegirgd','native_exact_source_binary_MASK_G4':'exact_mask.oegirbt','exact_paid_source_mask_medial_skeleton_G4':'exact_skeleton.oegirbt','actual_original_rod_coarse_numeric_normal_residual':'coarse_normal.j2k','selective_actual_native_source_normal_residual_64_patches':'native_corrections.oegirpt'}

def crc_packet(data):require(len(data)>12 and zlib.crc32(data[:-4])==struct.unpack_from('<I',data,len(data)-4)[0],'Historical packet CRC before native')

def negative_crc(data):
 n=0
 for x in (data[:-1],bytes([data[0]^1])+data[1:]):
  try:crc_packet(x)
  except ValueError:n+=1
  else:raise ValueError('Malformed historical CRC accepted')
 return n

class JxlRuntime:
 def __init__(self,exe,work):
  self.exe=Path(exe).resolve();self.work=Path(work).resolve()
  require(self.exe.stat().st_size==DJXL_B and sha_file(self.exe)==DJXL_SHA,'Unapproved original djxl executable')
  self.flags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 0
 def run(self,args,**kw):
  require(len(args)==4 and Path(args[0]).resolve()==self.exe and args[3]=='--num_threads=2','Unapproved djxl native command')
  a,b=map(lambda s:Path(s).resolve(),args[1:3]);require(a.parent==self.work and b.parent==self.work and a.suffix=='.jxl' and b.suffix=='.png','JXL scratch outside isolated work')
  require(a.stat().st_size<=8<<20 and kw==dict(check=True,capture_output=True,timeout=60),'Unexpected JXL call/extent')
  return subprocess.run(args,**kw,executable=str(self.exe),creationflags=self.flags)

class Historical:
 def __init__(self,b,djxl=None):
  require(b.size==SCENE_B and sha_file(b.path)==SCENE_SHA,'Untrusted fixed scene; no native called')
  self.b=b;self.djxl=djxl;self.code_used=set()
  require(np.__version__=='2.5.5' and cv2.__version__=='5.1.0' and zstd.__version__=='0.26.0','Unqualified numeric runtime')
 def chart_deps(self,mi,w):
  b=self.b;c=b.components(mi);role(c,'reference_original_chart.py',CH);role(c,'reference_original_corrected_physical.py',FIX);role(c,'reference_historical_dispatch.py',DISP)
  runtime=JxlRuntime(self.djxl,w);ns=namespace();ns.update(time=time,subprocess=runtime,DJ=runtime.exe)
  selected(b,CH,{CH},{'PAGE','GUARD','MAGIC','HEAD','RECT','ZD','KERNEL','jxl_decode','parse','decode_region'},ns)
  fn=namespace();fn.update(c=types.SimpleNamespace(DJ=runtime.exe),subprocess=runtime,old_jxl_decode=ns['jxl_decode']);selected(b,FIX,{FIX},{'MAGIC','GROUP','PH','PHR','ZD','decode_scalar','group_decode','new_decode'},fn);ns['MAGIC']=fn['MAGIC'];ns['jxl_decode']=fn['new_decode']
  ds=namespace();selected(b,DISP,{DISP},{'canonical_old'},ds);self.code_used.update((CH,FIX,DISP))
  return ns,fn,ds['canonical_old']
 def chart(self,mi,w):
  t=time.perf_counter();c=self.b.components(mi);r=c[f'mat:{mi}:chart2'];data=self.b.blob(r['sha256']);crc_packet(data);neg=negative_crc(data);n,_,canon=self.chart_deps(mi,w);h=n['HEAD'].unpack_from(data);require(h[0]==n['MAGIC'] and h[1]>0 and h[2]>0 and h[1]*h[2]<=16777216 and h[4]*h[5]<=16777216,'Historical chart dimension')
  W,H=h[1:3];u,owner,st=n['decode_region'](data,(0,0,W,H),w);require(u.shape==(H,W,9),'Historical native shape');p,_,ps=n['decode_region'](data,(0,0,min(W,288),min(H,288)),w);require(np.array_equal(p,u[:p.shape[0],:p.shape[1]]),'Historical local/full mismatch')
  digest=hashlib.sha256();
  for y in range(0,H,128):digest.update(canon(u[y:y+128]).tobytes())
  return dict(status='ACTUAL_COLD_HISTORICAL_UINT8_NATIVE_HASH',material=mi,native_shape=[H,W,9],native_code_sha256=digest.hexdigest(),packet_B=r['B'],packet_SHA=r['sha256'],actual_negative_crc_controls=neg,actual_local_unwrapped_288_vs_native_max=0,actual_local_stats=ps,actual_full_atlas_stats=st,actual_decode_s=time.perf_counter()-t,scope='Original historical chart decoder whole paid atlas; local rectangle diagnostic only, no periodic production random-access claim.')
 def crack(self,mi,w):
  t=time.perf_counter();b=self.b;c=b.components(mi);role(c,'reference_crack_profile.py',CRACK);role(c,'reference_source_cell.py',CELL);r=c['mat:35:crack_profile'];data=b.blob(r['sha256']);crc_packet(data);neg=negative_crc(data);_,fn,canon=self.chart_deps(mi,w)
  cx=namespace();selected(b,COMMON,{COMMON},{'rgb8'},cx);corr=namespace();corr.update(f=types.SimpleNamespace(PHR=fn['PHR'],decode_scalar=fn['decode_scalar']));selected(b,CORR,{CORR},{'grid_sample','unpack_scalar'},corr)
  base=namespace();base.update(fix=types.SimpleNamespace(group_decode=fn['group_decode']),corr=types.SimpleNamespace(grid_sample=corr['grid_sample'],unpack_scalar=corr['unpack_scalar']),cc=types.SimpleNamespace(c=types.SimpleNamespace(rgb8=cx['rgb8'])));selected(b,CELL,{CELL},{'MAGIC','H','ENT','STAG','NSTEP','CSTEP','ZD','lin','srgb','Decoder'},base)
  # Exact original tuple assignment (shared AST helper deliberately only selects simple names).
  tree=ast.parse(b.blob(CELL));tuples=[x for x in tree.body if isinstance(x,ast.Assign) and len(x.targets)==1 and isinstance(x.targets[0],ast.Tuple) and [v.id for v in x.targets[0].elts]==['ROWS','COLS','P','Q']];require(len(tuples)==1,'Missing original cell shape assignment');vals=ast.literal_eval(tuples[0].value);require(vals==(14,7,128,64),'Unqualified original shape tuple');base.update(zip(('ROWS','COLS','P','Q'),vals))
  ns=namespace();ns.update(base=types.SimpleNamespace(Decoder=base['Decoder'],lin=base['lin'],srgb=base['srgb']),cc=base['cc']);selected(b,CRACK,{CRACK},{'MAGIC','H','ENT','COMP','COUNT','KNOTS','SCALE','ZD','slope','phys','geom','reconstruct','parse_component','Decoder'},ns);self.code_used.update((COMMON,CORR,CELL,CRACK))
  h=ns['H'].unpack_from(data);require(h[0]==ns['MAGIC'] and h[1]==35 and h[2]>0 and h[3]>0 and h[2]*h[3]<=16777216,'Historical crack dimension');d=ns['Decoder'](data,w);u,st=d.decode();p,ps=ns['Decoder'](data,w).decode((-16,-16,272,272));require(np.array_equal(p,u[np.ix_(np.arange(-16,272)%d.h,np.arange(-16,272)%d.w)]),'Crack wrap local mismatch');hh=hashlib.sha256()
  for y in range(0,d.h,128):hh.update(canon(u[y:y+128]).tobytes())
  return dict(status='ACTUAL_COLD_HISTORICAL_UINT8_NATIVE_HASH',material=mi,native_shape=[d.h,d.w,9],native_code_sha256=hh.hexdigest(),packet_B=r['B'],packet_SHA=r['sha256'],actual_negative_crc_controls=neg,actual_wrap_288_vs_native_max=0,actual_local_stats=ps,actual_full_stats=st,actual_decode_s=time.perf_counter()-t,scope='Original source-free historical crack profile and paid cell codec; complete Python blob, no production claim.')
 def iron(self,mi,w):
  t=time.perf_counter();b=self.b;c=b.components(mi);role(c,'reference_ironwork.py',IRON);role(c,'reference_original_rod.py',ROD);role(c,'reference_source_correspondence.py',CORR);role(c,'reference_original_j2k.py',J2);refs={}
  for k,n in NAMES.items():
   r=c[k];v=b.blob(r['sha256']);f=w/n
   with f.open('xb') as out:out.write(v)
   refs[k]=r
  # Validate both index types and all exact payload CRCs before constructing RodReceiver (which decodes coarse J2K).
  ns=namespace();ns.update(distance_transform_edt=distance_transform_edt,raster=lambda c,r:c.cut(r).astype(np.uint8),skeleton_get=lambda c,r:c.cut(r));selected(b,ROD,{ROD},{'geometry','normal_base'},ns);selected(b,CORR,{CORR},{'grid_sample'},ns);j=namespace();selected(b,J2,{J2},{'cod_info','decode'},j);ns['decode_j2k']=j['decode'];selected(b,IRON,{IRON},{'N','BT','CT','AP','PT','BITMAG','BH','BE','PMAG','PH','PE','GMAG','project','unpack_meta','Bitonal','Patches','RodReceiver'},ns);self.code_used.update((IRON,ROD,CORR,J2))
  meta=(w/'group_index.oegirgd').read_bytes();ns['unpack_meta'](meta);require(ns['N']==4096,'Ironwork dimension')
  count=0
  for n in ('exact_mask.oegirbt','exact_skeleton.oegirbt','native_corrections.oegirpt'):
   p=w/n;obj=ns['Patches'](p) if n.endswith('.oegirpt') else ns['Bitonal'](p)
   with p.open('rb') as f:
    for e in obj.d:
     off,ln,crc=(e[2],e[3],e[6]) if n.endswith('.oegirpt') else e
     require(0<ln<=8<<20,'Ironwork payload extent');f.seek(off);a=f.read(ln);require(len(a)==ln and zlib.crc32(a)==crc,'Ironwork tile CRC before native');count+=1
  j['cod_info']((w/'coarse_normal.j2k').read_bytes())
  neg=negative_crc(meta);rr=ns['RodReceiver'](w);N=ns['N'];out,st=rr.decode((0,0,N,N));require(set(out)=={'albedo','nx','ny','rough','ao','metal','aux'},'Ironwork native fields');hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in out.items()};p,ps=rr.page(mi,0,0);maxd=max(float(np.max(np.abs(v-out[k][np.ix_(np.arange(-16,272)%N,np.arange(-16,272)%N)]))) for k,v in p.items());require(maxd==0,'Ironwork periodic page/full mismatch')
  return dict(status='ACTUAL_COLD_HISTORICAL_FLOAT_NATIVE_HASH',material=mi,native_shape=[N,N,9],actual_native_fields_SHA=hashes,actual_packet_roles=refs,actual_crc_count=count,actual_negative_crc_controls=neg,actual_wrap_288_vs_native_max=maxd,actual_local_stats=ps,actual_decode_s=time.perf_counter()-t,scope='Original paid rod/skeleton/residual source-free f32 native; no product claim.')
 def run(self,mi,w):
  q=self.b.routes[mi];kind=q['decoder'];require((mi in CHART_IDS and kind=='original_chart2_corrected_rgb_xy_rough_ao_swap') or (mi==35 and kind=='original_source_cell_native_crack_events') or (mi in (15,40) and kind=='original_ironwork_rod_native_residual_v1'),'Unregistered historical route')
  return self.chart(mi,w) if mi in CHART_IDS else self.crack(mi,w) if mi==35 else self.iron(mi,w)
