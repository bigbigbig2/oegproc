"""Paid cold source-free adapter for the exact original shared color factor route.
No scene source/cache, no new color transform. Numeric factor RGB uses the paid
original Shared.rgb/FactorSlot and original bounded tiled SG2MR evaluator.
"""
import copy,struct,zlib
import numpy as np
from basis_replay import BasisReplay,selected,sha_file,FAMILIES
from bundle import require
DEC='oeg_hbs_joint_color_layers_v1'
CODE='0f77b8cb59415463f69bf2be86bffe28233b4c2962a0ae560b120d51c3567921'
MATRIX='74cd1f2f0ea032ea6c27ed0c7f8c55f44bf81618a9b9c32931aa2698d1f41e9f'
FACTOR='be910557b68c695ae4ad2e261e876fe86895d9602ba41ce4c394483b71cd52e8'
class ColorReplay(BasisReplay):
 def __init__(self,bundle,lerc_folder,expected_sha):
  q=bundle.routes[2];require(q['decoder']==DEC and q['groups']==[2] and q['materials']==[2,18,71] and q['slots']==[11,13,15,89],'wrong shared color closure')
  c=bundle.components(2);require(c['reference_joint_color_layers.py']['sha256']==CODE and c['reference_joint_color_cold.py']['sha256']==sha_file(__file__),'unapproved color adapter source')
  view=copy.copy(bundle);view.routes=dict(bundle.routes);qr=copy.copy(q);qr['decoder']=FAMILIES[1]
  for mi in q['materials']:view.routes[mi]=qr
  super().__init__(view,lerc_folder,expected_sha)
  _,ts,_=self._decoders(2);ns=dict(np=np,struct=struct,zlib=zlib,TiledSlot=ts['TiledSlot'],ns=self.physical)
  selected(bundle,CODE,{CODE},{'M','MAGIC','Shared','FactorSlot'},ns)
  raw=bundle.blob(self._role(c,'joint_color_matrix',{MATRIX}));m=ns['M'];require(len(raw)==140==m.size+30*4+4 and zlib.crc32(raw[:-4])==struct.unpack('<I',raw[-4:])[0],'matrix extent/CRC')
  magic,k,i,j,latent=m.unpack_from(raw);require((magic,k,i,j,latent)==(ns['MAGIC'],3,13,89,65534),'matrix identity')
  z=np.frombuffer(raw,dtype='<f4',count=30,offset=m.size);s=ns['Shared'].__new__(ns['Shared']);s.mu=z[:6];s.basis=z[6:24].reshape(6,3);s.lo=z[24:27];s.hi=z[27:30];require(np.isfinite(z).all() and np.all(np.abs(z)<=1e6) and np.all(s.lo<s.hi),'finite matrix bounds')
  h=self._role(c,'joint_color_factors',{FACTOR});bundle.verify_blob(h);off,n,_=bundle.blobs[h];s.slot=ts['TiledSlot'](bundle.path,off,n);require(s.slot.im==latent and s.slot.live==7 and s.slot.w==s.slot.h==4096,'factor slot header');s.matrix_B=len(raw);self.shared=s;self.factor_class=ns['FactorSlot'];self.code_used.add(CODE)
 def _slots(self,mi,tiled=False):
  require(tiled and mi in (2,18,71),'only original color tiled consumer')
  c=self.bundle.components(mi);ids={int(k.split(':')[1]):v for k,v in c.items() if k.startswith('slot:')};require(set(ids)=={11,15},'fixed physical slots');expected={int(v) for k,v in self.md[mi]['slots'].items() if k in ('bc','nm','mr','oc')};require(expected<={11,13,15,89},'binding slots')
  _,ts,_=self._decoders(mi);out={}
  for i in expected:
   if i in (13,89):out[i]=self.factor_class(self.shared,i)
   else:
    h=ids[i]['sha256'];self.bundle.verify_blob(h);o,n,_=self.bundle.blobs[h];out[i]=ts['TiledSlot'](self.bundle.path,o,n);require(out[i].im==i,'physical slot identity')
  return out
