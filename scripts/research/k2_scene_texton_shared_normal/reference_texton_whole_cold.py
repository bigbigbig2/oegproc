"""Exact original C13 Texton normal-only composition in G72 whole-slot route.
No new kernel, no raw source or old reconstruction. Existing source-slot SG2MR
uses exact paid gloss with neutral normal placeholders, then canonical XY alone
is replaced by original C13. Whole-slot route has no bounded page API.
"""
from pathlib import Path
import copy,struct,zlib,types,math,subprocess,os
import numpy as np,cv2,zstandard as zstd
from PIL import Image
from bundle import require
from basis_replay import BasisReplay,selected,sha_file,FAMILIES
DEC='oeg_hbs_shared_texton_whole_normal_v1';ALIAS=(72,243);NATIVE=2048
TEX='f791070e715b1d487d4fee917c9388a642cac75a69efd45edefce344471dac59';TXPACK='de14872bff6b905ea84da47f0d9735d0857f491969d1500e9c49dc8266e7a15e'
CH='8f12cc07399d027ca350ed65d3d880f57a2c3991b4254d3382df83e4efa6557b';FIX='6f4d9a0b8681eab1330ab9269e7aff1318d307c09eff73e60d36b69e76ff2d6f';CORR='57c952d8c504e12bb1abe0fbf86f320095481f5465545b6671817bfbe077df77';COMMON='c2e3b8ee8b080a3424b53ff2cedf5c4e606d35b3bd6d975fba271c41875e4a91';JXR='e6043b6d51f8b6ea5ef2e3cf3dc54405405270fd4d16b11a9c082855d37bff84'
class WholeTextonReplay(BasisReplay):
 def __init__(self,bundle,lerc_folder,expected_sha,djxl,work):
  q=bundle.routes[72];require(q['decoder']==DEC and q['groups']==[72] and q['materials']==list(ALIAS) and q['slots']==[209,211],'wrong group72 closure');c=bundle.components(72);require(c['reference_texton_whole_cold.py']['sha256']==sha_file(__file__),'unapproved adapter identity')
  view=copy.copy(bundle);view.routes=dict(bundle.routes);qr=copy.copy(q);qr['decoder']=FAMILIES[0]
  for mi in ALIAS:view.routes[mi]=qr
  super().__init__(view,lerc_folder,expected_sha)
  for mi in ALIAS:
   m=self.md[mi];require(m['workflow']=='ddna' and m['alpha_mode']=='OPAQUE' and m['slots']=={'bc':211,'nm':209} and m['display_hw_svbrdf']==[NATIVE,NATIVE] and m['normal_scale']==1. and not m['tex_transforms'] and all(not x for x in m['samplers'].values()),'alias paid normal contract')
  self.work=Path(work).resolve();require(self.work.is_dir(),'isolated scratch must exist')
  shared=dict(np=np,cv2=cv2,zstd=zstd,struct=struct,zlib=zlib,Path=Path,Image=Image,math=math)
  jn=dict(Path=Path,subprocess=subprocess,os=os,sha_file=sha_file,require=require)
  selected(bundle,self._role(c,'reference_original_jxl_runtime.py',{JXR}),{JXR},{'DJXL_SHA','DJXL_B','JxlRuntime'},jn);runtime=jn['JxlRuntime'](djxl,self.work)
  cn=shared.copy();cn.update(subprocess=runtime,DJ=runtime.exe);selected(bundle,self._role(c,'reference_original_chart.py',{CH}),{CH},{'jxl_decode'},cn)
  cm=shared.copy();selected(bundle,self._role(c,'reference_common_texton.py',{COMMON}),{COMMON},{'rgb8'},cm)
  fn=shared.copy();fn.update(c=types.SimpleNamespace(DJ=runtime.exe),subprocess=runtime);selected(bundle,self._role(c,'reference_original_corrected_physical.py',{FIX}),{FIX},{'GROUP','PH','PHR','ZD','decode_scalar','group_decode'},fn)
  rn=shared.copy();rn.update(f=types.SimpleNamespace(PHR=fn['PHR'],decode_scalar=fn['decode_scalar']));selected(bundle,self._role(c,'reference_source_correspondence.py',{CORR}),{CORR},{'grid_sample','unpack_scalar'},rn)
  tn=shared.copy();tn.update(c=types.SimpleNamespace(jxl_decode=cn['jxl_decode'],rgb8=cm['rgb8']),f=types.SimpleNamespace(group_decode=fn['group_decode']),corr=types.SimpleNamespace(grid_sample=rn['grid_sample'],unpack_scalar=rn['unpack_scalar']))
  selected(bundle,self._role(c,'reference_original_texton.py',{TEX}),{TEX},{'MAGIC','HEAD','SEED','S','N','DIV','MASK','wang','rng_next','cell_points','synth','lin','srgb','parse','decode_region'},tn)
  data=bundle.blob(self._role(c,'texton_normal:209',{TXPACK}));require(len(data)==5645 and zlib.crc32(data[:-4])==struct.unpack_from('<I',data,len(data)-4)[0],'C13 packet CRC');hdr=tn['HEAD'].unpack_from(data);require(hdr[:8]==(b'OEGTXN01',NATIVE,NATIVE,64,32,32,0,2021) and all(np.isfinite(hdr[8:])) and hdr[8]>0 and hdr[9]>0 and hdr[10]==0,'C13 exact native shape and mode')
  # Preflight paid part bounds before the original parse invokes native JXL.
  at=tn['HEAD'].size
  for k in range(6):
   sz=struct.unpack_from('<I',data,at)[0];at+=4;require(0<sz<=4096 and at+sz<=len(data)-4,'C13 component extent');at+=sz
  require(at==len(data)-4,'C13 exact parts');self.ctx=tn['parse'](data,self.work);require(self.ctx[:4]==(NATIVE,NATIVE,0,2021) and self.ctx[4].shape==(64,64,9) and self.ctx[5].shape==(32,32,2) and self.ctx[6].shape==(32,32),'C13 original parse output')
  self.decode_texton=tn['decode_region'];self._offline_xy=None;self.code_used.update((TEX,JXR,CH,FIX,CORR,COMMON));self.texton_runtime={'djxl_SHA':jn['DJXL_SHA'],'djxl_B':jn['DJXL_B'],'runtime_scope':'fixed generic CPU codec, not scene-specific data or GPU/product runtime'}
 def original_full_xy(self):
  # Offline all-native output only. Independent page() below never reads this cache.
  if self._offline_xy is None:
   a,st=self.decode_texton(self.ctx,(0,0,NATIVE,NATIVE));require(a.shape==(NATIVE,NATIVE,9) and a.dtype==np.uint8,'full C13 normal output');self._offline_xy=np.ascontiguousarray(a[:,:,3:5]);self.texton_full_stats=st
  return self._offline_xy
 def stripes(self,mi):
  at=0
  for a in super().stripes(mi):
   if mi in ALIAS:a[:,:,3:5]=self.original_full_xy()[at:at+len(a)]
   at+=len(a);yield a
 def page(self,mi,x,y):
  raise ValueError("Whole-slot family has no bounded page API")
