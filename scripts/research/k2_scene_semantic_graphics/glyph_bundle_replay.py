"""Cold source-free group12 physical glyph replay from OEGHSC01 paid blobs.
Existing verified basis/SG2MR implementation is reused unchanged. The new
packet carries exact original RGB field + separate paid source opacity law.
Only actual allowlisted paid opacity source functions are loaded; no old source,
raw DDS, prior output, untrusted code execution, or source scoring.
"""
from pathlib import Path
import io,struct,zlib,copy,hashlib
import numpy as np,cv2,zstandard as zstd
from PIL import Image
from basis_replay import BasisReplay,selected,sha_file,FAMILIES
from bundle import require
DEC='source_glyph_opacity_basis_v1';CODE='1a0c3253ade9d0afa8bd981564db59947b8a24b8978b8feccc435547f31e1f13'
H=struct.Struct('<8sHHHBB');E=struct.Struct('<BBI');CRC=struct.Struct('<I')

def restore(rgb,a):
 require(len(rgb)>=H.size+E.size+4 and zlib.crc32(rgb[:-4])==CRC.unpack_from(rgb,len(rgb)-4)[0],'RGB packet CRC')
 mg,w,h,mi,mask,count=H.unpack_from(rgb);fm,mode,n=E.unpack_from(rgb,H.size)
 require((mg,w,h,mi,mask,count,fm,mode)==(b'OEGHBS01',2048,512,187,7,1,7,4) and H.size+E.size+n+4==len(rgb),'RGB slot shape')
 require(a.shape==(h,w) and a.dtype==np.uint8,'alpha shape')
 p=zstd.ZstdCompressor(level=1).compress(a.tobytes());body=H.pack(mg,w,h,mi,15,2)+rgb[H.size:-4]+E.pack(8,1,len(p))+p
 return body+CRC.pack(zlib.crc32(body))

class GlyphReplay(BasisReplay):
 def __init__(self,bundle,lerc_folder,expected_sha):
  q=bundle.routes[60];require(q['decoder']==DEC and q['groups']==[12] and len(q['materials'])==13 and q['slots']==[67,69,177,179,187,189],'wrong closed glyph recipe')
  roles=bundle.components(60);require(roles['reference_glyph_opacity.py']['sha256']==CODE and roles['reference_glyph_cold.py']['sha256']==sha_file(__file__),'unapproved code identity')
  namespace=dict(io=io,struct=struct,zlib=zlib,hashlib=hashlib,np=np,cv2=cv2,zstd=zstd,Image=Image)
  wanted={'H','ENTRY','CRC','MAG','BLOCK','RADIUS','STREAMS','require','edge','blocks','unblocks','unpack_packet','decompress','predict','decode'}
  selected(bundle,CODE,{CODE},wanted,namespace)
  self.alpha=namespace['decode'](bundle.blob(roles['glyph_alpha:187']['sha256']))
  # Mechanical in-memory view: reuse original exact slot SG2MR parser, not new physical math.
  view=copy.copy(bundle);view.routes=dict(bundle.routes);qr=copy.copy(q);qr['decoder']=FAMILIES[0]
  for mi in q['materials']:view.routes[mi]=qr
  super().__init__(view,lerc_folder,expected_sha)
 def _slots(self,mi,tiled=False):
  require(not tiled,'glyph only whole-slot basis');s=super()._slots(mi,False)
  if 187 in s:s[187]=restore(s[187],self.alpha)
  return s
