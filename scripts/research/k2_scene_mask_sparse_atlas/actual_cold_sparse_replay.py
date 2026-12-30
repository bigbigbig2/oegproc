"""Cold source-free OEGHSC01 replay for exact paid sparse mask atlas study.
Only paid SHA-approved ASTs, no imports/paths from paid source, no source or old caches.
"""
from __future__ import annotations
from pathlib import Path
import os,sys,hashlib,json,time,struct,zlib,math,argparse
import numpy as np,cv2,zstandard as zstd
from scipy.ndimage import distance_transform_edt
from PIL import features
GO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(GO/'k2_scene_bundle_replay'),str(GO/'k2_scene_legacy_replay')]
from bundle import Bundle,require
from basis_replay import selected,sha_file
from legacy_replay import namespace,role
DECODER='actual_sparse_mask_atlas.py:SparseReceiver(folder).page(mi,x,y)'
ALLOWED={
 'reference_guarded_raw.py':'5e3e412cf1ff0672ecfc1f7c9d5a661fa617810ec7128f4535d7a120007ca031',
 'reference_ironwork.py':'a18383cff316a5a0d81369d25f42ce03709b7e9864ec9b7b2fc254d462c1055d',
 'reference_original_rod.py':'c62e101f99c522495a443180a44ee31ef48cdec50d478fde8204d6e317c68cfc',
 'reference_source_correspondence.py':'57c952d8c504e12bb1abe0fbf86f320095481f5465545b6671817bfbe077df77',
 'reference_original_j2k.py':'aa8df1fcf1b603e5b6f9ecc18f5a7be5073a86b2d01f81d280194e2003cc847a',
 'reference_sparse_mask_atlas.py':'3a4db6468b5b063e43e57fa19f8f5f3858ed2c1a01e0f3b45818acba29603a90',
}
DATA=('exact_mask.oegirbt','group.oegirg','rough.oegirs','normal.oegirsa')
IDBASE='SC_AF_IRONWORK_15_40_MASK_SPARSE_NATIVE_ATLAS_'
def replay_sparse_from_bundle(pack,mi,work,expected_native_sha=None):
 t=time.perf_counter();b=Bundle(pack);q=b.routes[mi];require(mi in (15,40) and q['groups']==[15] and q['materials']==[15,40] and q['slots']==[79,81] and q['decoder']==DECODER and q['id'] in (IDBASE+'120000',IDBASE+'240000'),'Unapproved sparse atlas route')
 c=b.components(mi);require(set(c)==set(ALLOWED)|set(DATA)|{'reference_sparse_cold_adapter.py'},'Unexpected/omitted paid sparse atlas roles')
 for k,h in ALLOWED.items():role(c,k,h);b.verify_blob(h)
 role(c,'reference_sparse_cold_adapter.py',sha_file(Path(__file__)));b.verify_blob(c['reference_sparse_cold_adapter.py']['sha256'])
 b.verify_blob(b.metadata['binding_sha'])
 require(features.version('jpg_2000')=='2.5.4' and cv2.__version__=='5.1.0' and np.__version__=='2.5.5' and zstd.__version__=='0.26.0','Unqualified native runtimes')
 cv2.setNumThreads(2)
 w=Path(work).resolve();w.mkdir(exist_ok=False)
 for k in DATA:
  data=b.blob(c[k]['sha256']);p=w/k
  with p.open('xb') as f:f.write(data)
 # ASTs only, known source identities. Never import arbitrary paid code or execute
 # top-level original path assignments, CLI, encoders, or source verification calls.
 a=namespace();a.update(distance_transform_edt=distance_transform_edt,raster=lambda c,r:c.cut(r).astype(np.uint8),skeleton_get=lambda s,r:s.cut(r))
 def use(k,names,ns):return selected(b,ALLOWED[k],{ALLOWED[k]},set(names),ns)
 use('reference_original_rod.py',['geometry','normal_base'],a)
 use('reference_source_correspondence.py',['grid_sample'],a)
 j=namespace();use('reference_original_j2k.py',['cod_info','decode'],j);a['decode_j2k']=j['decode']
 use('reference_ironwork.py',['N','BT','CT','AP','PT','BITMAG','BH','BE','PMAG','PH','PE','GMAG','project','unpack_meta','Bitonal','Patches','RodReceiver'],a)
 r=namespace();r.update(N=a['N'],BT=a['BT'],Bitonal=a['Bitonal'],RodReceiver=a['RodReceiver'],decode_j2k=j['decode'],cod_info=j['cod_info'],project=a['project'],zs=zstd)
 use('reference_guarded_raw.py',['T','MAGIC','HH','EE','G','unpackmeta','Stream','RawReceiver'],r)
 s=namespace();s.update(N=a['N'],RawReceiver=r['RawReceiver'],Stream=r['Stream'],unpackmeta=r['unpackmeta'],Bitonal=a['Bitonal'],decode_j2k=j['decode'],cod_info=j['cod_info'])
 use('reference_sparse_mask_atlas.py',['T','BLOCK','GUARD','MAG','HEAD','ENTRY','KERNEL','shape_blocks','atlas_shape','unpack_atlas','SparseStream','SparseReceiver','u8'],s)
 g=s['SparseReceiver'](w);N=a['N'];require(N==4096 and g.meta['bindings'].keys()=={'15','40'},'Paid alias bindings absent')
 x,y=g.meta['bindings']['15'],g.meta['bindings']['40'];require({k:v for k,v in x.items() if k not in ('name','mat_index')}=={k:v for k,v in y.items() if k not in ('name','mat_index')} and x['mat_index']==15 and y['mat_index']==40 and x['slots']=={'bc':81,'nm':79},'Paid alias semantics mismatch')
 # Every actual payload CRC before calling native image codec, bounds and exact role.
 checked=0
 for obj,entries,name in [(g.mask,g.mask.d,'exact_mask.oegirbt'),(g.rough,g.rough.rows,'rough.oegirs'),(g.normal,g.normal.rows,'normal.oegirsa')]:
  with (w/name).open('rb') as f:
   for off,n,crc in entries:
    require(0<=n<=8<<20,'Payload exceeds bound')
    if n:
     f.seek(off);data=f.read(n);require(len(data)==n and zlib.crc32(data)==crc,'Payload CRC');checked+=1
 native=w/'native_u8.npy';u=np.lib.format.open_memmap(native,mode='w+',dtype='u1',shape=(N,N,9));T=s['T']
 for y in range(0,N,T):
  for x in range(0,N,T):
   m,st=g.decode((x,y,x+T,y+T));u[y:y+T,x:x+T]=s['u8'](m)
  print('COLD NATIVE',q['id'],y+T,flush=True)
 u.flush();checks=[]
 for mid,x,y in [(15,0,0),(40,0,0),(15,N-256,0),(40,0,N-256),(15,2048,2048),(40,N-256,N-256)]:
  m,st=g.page(mid,x,y);v=s['u8'](m);xx=np.arange(x-16,x+272)%N;yy=np.arange(y-16,y+272)%N;require(np.array_equal(v,u[np.ix_(yy,xx)]),'Cold page vs native disagreement');checks.append(dict(alias=mid,origin=[x,y],actual_native_max_u8_delta=0,**st))
 h=sha_file(native);require(expected_native_sha is None or h==expected_native_sha,'Cold independent native SHA mismatch')
 return dict(status='ACTUAL_COLD_OEGHSC01_SPARSE_ATLAS_SOURCE_FREE',scene_packet_sha=sha_file(b.path),actual_scene_packet_B=b.size,route=q['id'],actual_native_path=str(native),native_SHA=h,native_dims=[N,N,9],real_paid_sources=ALLOWED|{'reference_sparse_cold_adapter.py':sha_file(Path(__file__))},real_data_components={k:c[k] for k in DATA},actual_crc_items=checked,actual_pages=checks,actual_decode_s=time.perf_counter()-t,scope='Only explicit OEGHSC01 and trusted numeric runtime; exact paid AST functions, no original source, historic native or artifact read. Existing common bundle parser/AST-loader runtime role distinct from per-scene decoder adapter. M0 research only.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('pack');p.add_argument('scratch');p.add_argument('--expected-native-sha');a=p.parse_args();q=replay_sparse_from_bundle(a.pack,15,a.scratch,a.expected_native_sha);out=Path(a.scratch)/'actual_cold_receipt.json';out.write_text(json.dumps(q,indent=2)+'\n',encoding='utf8',newline='\n');print('COLD SUCCESS',q['native_SHA'],sha_file(out),flush=True)
