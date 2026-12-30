"""Exact original C13 Texton normal-only composition in the paid G4 tiled route.
No new kernel, no raw source or old reconstruction. Existing source-slot SG2MR
uses exact paid gloss with neutral normal placeholders, then canonical XY alone
is replaced by original C13. Periodic page wraps split at real native period.
"""
from pathlib import Path
import copy,struct,zlib,types,math,subprocess,os
import numpy as np,cv2,zstandard as zstd
from PIL import Image
from bundle import require
from basis_replay import BasisReplay,selected,sha_file,FAMILIES
DEC='oeg_hbs_shared_texton_normal_v1';ALIAS=(4,23,236,239,252);REST=(11,16,32,34,39,65,205);NATIVE=2048
TEX='f791070e715b1d487d4fee917c9388a642cac75a69efd45edefce344471dac59';TXPACK='18490f59ece70e7b2f96e5cb5474c888bf4692d3c37bd18cf865e9d7a30693f2'
CH='8f12cc07399d027ca350ed65d3d880f57a2c3991b4254d3382df83e4efa6557b';FIX='6f4d9a0b8681eab1330ab9269e7aff1318d307c09eff73e60d36b69e76ff2d6f';CORR='57c952d8c504e12bb1abe0fbf86f320095481f5465545b6671817bfbe077df77';COMMON='c2e3b8ee8b080a3424b53ff2cedf5c4e606d35b3bd6d975fba271c41875e4a91';JXR='e6043b6d51f8b6ea5ef2e3cf3dc54405405270fd4d16b11a9c082855d37bff84'
class GlossOnly:
 def __init__(self,slot):
  self.slot=slot;self.im=slot.im;self.w=slot.w;self.h=slot.h;self.var=slot.var;self.stats={};require((self.im,self.w,self.h,slot.live,slot.const)==(23,NATIVE,NATIVE,8,0),'gloss source slot identity')
 def window(self,x,y,w,h):
  q=self.slot.window(x,y,w,h);require(set(q)=={3},'exact original gloss only');q[0]=np.full((h,w),128,np.uint8);q[1]=np.full((h,w),128,np.uint8);self.stats=dict(self.slot.stats);self.stats['actual_neutral_xy_workspace_B']=2*w*h;self.stats['actual_output_source_field_B']+=2*w*h;return q
 def full(self):return self.window(0,0,self.w,self.h)

def segments(a,b,n):
 require(a<b and b-a<=n,'bounded split extent');out=[];at=a
 while at<b:
  lo=at%n;stop=min(b,at+n-lo);out.append((at-a,stop-a,lo,lo+stop-at));at=stop
 return out

class TextonReplay(BasisReplay):
 def __init__(self,bundle,lerc_folder,expected_sha,djxl,work):
  q=bundle.routes[4];require(q['decoder']==DEC and q['groups']==[4] and q['materials']==sorted((*ALIAS,*REST)) and q['slots']==[23,25,27,63,65,83],'wrong group4 closure');c=bundle.components(4);require(c['reference_texton_cold.py']['sha256']==sha_file(__file__),'unapproved adapter identity')
  view=copy.copy(bundle);view.routes=dict(bundle.routes);qr=copy.copy(q);qr['decoder']=FAMILIES[1]
  for mi in q['materials']:view.routes[mi]=qr
  super().__init__(view,lerc_folder,expected_sha)
  for mi in ALIAS:
   m=self.md[mi];require(m['workflow']=='ddna' and m['alpha_mode']=='OPAQUE' and m['slots']['nm']==23 and m['display_hw_svbrdf']==[NATIVE,NATIVE] and m['normal_scale']==1. and all(not x for x in m['samplers'].values()),'alias paid normal contract')
  for mi in REST:require(self.md[mi]['slots']['nm'] in (63,83),'untouched alias identity')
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
  data=bundle.blob(self._role(c,'texton_normal:23',{TXPACK}));require(len(data)==7542 and zlib.crc32(data[:-4])==struct.unpack_from('<I',data,len(data)-4)[0],'C13 packet CRC');hdr=tn['HEAD'].unpack_from(data);require(hdr[:8]==(b'OEGTXN01',NATIVE,NATIVE,64,32,32,0,2021) and all(np.isfinite(hdr[8:])) and hdr[8]>0 and hdr[9]>0 and hdr[10]==0,'C13 exact native shape and mode')
  # Preflight paid part bounds before the original parse invokes native JXL.
  at=tn['HEAD'].size
  for k in range(6):
   sz=struct.unpack_from('<I',data,at)[0];at+=4;require(0<sz<=4096 and at+sz<=len(data)-4,'C13 component extent');at+=sz
  require(at==len(data)-4,'C13 exact parts');self.ctx=tn['parse'](data,self.work);require(self.ctx[:4]==(NATIVE,NATIVE,0,2021) and self.ctx[4].shape==(64,64,9) and self.ctx[5].shape==(32,32,2) and self.ctx[6].shape==(32,32),'C13 original parse output')
  self.decode_texton=tn['decode_region'];self._offline_xy=None;self.code_used.update((TEX,JXR,CH,FIX,CORR,COMMON));self.texton_runtime={'djxl_SHA':jn['DJXL_SHA'],'djxl_B':jn['DJXL_B'],'runtime_scope':'fixed generic CPU codec, not scene-specific data or GPU/product runtime'}
 def _slots(self,mi,tiled=False):
  s=super()._slots(mi,tiled)
  if 23 in s:require(mi in ALIAS and tiled,'unexpected original gloss consumer');s[23]=GlossOnly(s[23])
  return s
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
  a,st=super().page(mi,x,y)
  if mi not in ALIAS:return a,st
  pieces=[]
  for ys,ye,y0,y1 in segments(y-16,y+272,NATIVE):
   for xs,xe,x0,x1 in segments(x-16,x+272,NATIVE):
    z,s=self.decode_texton(self.ctx,(x0,y0,x1,y1));require(z.shape==(ye-ys,xe-xs,9),'C13 wrapped page part');a[ys:ye,xs:xe,3:5]=z[:,:,3:5];pieces.append({'rect':[x0,y0,x1,y1],'original_texton_stats':s})
  st['texton_paid_packet_B']=7542;st['actual_periodic_texton_pieces']=pieces;return a,st

