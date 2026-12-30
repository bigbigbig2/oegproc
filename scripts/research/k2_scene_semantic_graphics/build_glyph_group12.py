from pathlib import Path
import sys,json,hashlib,zlib,struct,runpy,copy,ctypes,collections,gc
import numpy as np,cv2
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';W=T/'k2_scene_semantic_graphics_20261230';D=Path(__file__).parent
sys.path[:0]=[str(R/'scripts/research/k2_scene_bundle_replay'),str(R/'scripts/research/k2_scene_source_selector'),str(D)]
from bundle import Bundle,HEAD,ENTRY
from select_catalog import meta,meta_bytes,unique_blobs,jbytes
from actual_scene_quality_compiler import load_scene,descriptor
from basis_replay import GLTF_CODE,DDNA_CODE
from glyph_bundle_replay import GlyphReplay,DEC,CODE
try:ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception:pass
cv2.setNumThreads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(Path(p).read_text('utf-8-sig'))
def ref(role,p):return {'role':role,'path':str(p),'B':p.stat().st_size,'sha256':sha(p)}
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),'utf8')
C=T/'k2_scene_ai_joint_compile_20261230/catalog_stage4_cold/actual_merged_candidate_catalog.json';_,pool,bd,g,N=load_scene(C)
S=T/'k2_scene_source_selector_full147_20261230/actual_scene_candidate_source_score_table.json';sr=rd(S);ss={(x['recipe_id'],x['recipe_descriptor_SHA'],x['material_id']):x for x in sr['rows']}
old=next(q for q in pool if q['id']=='native_slot_mixed_012_mask187_alpha4');oldslot=next(x for x in old['components'] if x['role']=='slot:187');p=Path(oldslot['path']);assert sha(p)==oldslot['sha256'];bb=p.read_bytes();H=struct.Struct('<8sHHHBB');E=struct.Struct('<BBI');CRC=struct.Struct('<I');assert zlib.crc32(bb[:-4])==CRC.unpack_from(bb,len(bb)-4)[0]
mg,w,h,mi,mask,c=H.unpack_from(bb);fm,mode,n=E.unpack_from(bb,H.size);assert (mg,w,h,mi,mask,c,fm,mode,n)==(b'OEGHBS01',2048,512,187,15,2,7,4,19903);stop=H.size+E.size+n;f2,m2,n2=E.unpack_from(bb,stop);assert (f2,m2,n2)==(8,6,105143) and stop+E.size+n2+4==len(bb)
rb=H.pack(mg,w,h,mi,7,1)+bb[H.size:stop];rp=W/'im187_rgb_unchanged.oegslot';rp.write_bytes(rb+CRC.pack(zlib.crc32(rb)))
alpha=W/'actual_slot187_glyph_opacity.oeggly';receipt=rd(W/'actual_slot187_opacity_capacity.json');assert sha(alpha)==receipt['actual_alpha_payload_SHA']
q=copy.deepcopy(old);q['id']='native_slot_mixed_012_source_glyph_opacity';q['decoder']=DEC;q['components']=[ref('slot:187',rp) if x['role']=='slot:187' else x for x in old['components']];q['components']+=[ref('glyph_alpha:187',alpha),ref('reference_glyph_opacity.py',D/'opacity_codec.py'),ref('reference_glyph_cold.py',D/'glyph_bundle_replay.py')]
assert q['components'][-2]['sha256']==CODE
# Generic paid conversion functions are present elsewhere in the original full scene;
# partial standalone candidate must explicitly include their exact shared cost.
original=T/'k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/actual_primary_source_quality_0050.oegsc';bp=Bundle(original);allrefs={x['sha256']:x for r in pool for x in r['components']}
for h0,role in [(GLTF_CODE,'reference_original_gltf.py'),(DDNA_CODE,'reference_original_ddna.py')]:
 # Original conversion code is explicitly charged; actual prior pack may omit it.
 if h0 in allrefs:comp=copy.deepcopy(allrefs[h0]);comp['role']=role
 else:
  t=R/"src/oegproc"/("gltf_io.py" if h0==GLTF_CODE else "legacy_ddna.py");comp=ref(role,t)
 assert comp['sha256']==h0;q['components'].append(comp)
q['scope']='Actual preserved paid original raw RGB/spec/all other closed-group slots, exact source cutoff + conditional glyph opacity law. Whole-slot M0 native cold research. No visual/production acceptance.'
writer=T/'k2_heterogeneous_scene_compiler_20261230/actual_heterogeneous_scene_compiler.py';assert sha(writer)=='f576a32fce054e1a524b3de978da556f65fbec9ccf00d0dc2667e0a55e609985';ns=runpy.run_path(str(writer),run_name='glyph_reuse_paid_writer')
pack=W/'actual_closed_group12_glyph_opacity.oegsc';assert not pack.exists();pr=ns['emit'](pack,[q],bd,g,N);b=Bundle(pack);assert b.groups=={12} and len(b.routes)==13
for z in b.blobs:b.verify_blob(z)
# Cold reader takes actual paid package, no original DDS/cache.
lerc=T/'k2_intrinsic_relief_20261228/C32b_effective_surface/original_lerc/lerc';rx=GlyphReplay(b,lerc,sha(pack));rows=[]
for mi in q['materials']:
 h,w=rx.md[mi]['display_hw_svbrdf'];at=0;hsh=hashlib.sha256();f=None
 if mi==60:f=np.lib.format.open_memmap(W/'mat_060_native_u8.npy',mode='w+',dtype='u1',shape=(h,w,9))
 for v1 in rx.stripes(mi):
  assert v1.dtype==np.uint8 and v1.shape[1:]==(w,9);hsh.update(v1.tobytes());
  if f is not None:f[at:at+len(v1)]=v1
  at+=len(v1)
 assert at==h;native=hsh.hexdigest();prior=ss[(old['id'],descriptor(old),mi)]
 if mi!=60:assert native==prior['decoded_array_SHA'],(mi,native,prior['decoded_array_SHA'])
 if f is not None:f.flush();del f
 rows.append({'material':mi,'actual_native_shape':[h,w,9],'actual_native_array_SHA':native,'prior_native_array_SHA':prior['decoded_array_SHA'],'unchanged':native==prior['decoded_array_SHA']})
 print('COLD_NATIVE',mi,native,flush=True)
# Source-side offline comparison after decoding. Canonical alpha interpolation is the original physical converter.
prior=ss[(old['id'],descriptor(old),60)];a=np.load(prior['source_path'],mmap_mode='r');v0=np.load(prior['native_path'],mmap_mode='r');v=np.load(W/'mat_060_native_u8.npy',mmap_mode='r');assert a.shape==v.shape==v0.shape and sha(prior['native_path'])==prior['native_SHA'] and sha(prior['source_path'])==prior['source_SHA']
assert np.array_equal(v[:,:,:8],v0[:,:,:8]);alpha_src=a[:,:,8].astype('f4');alpha_old=v0[:,:,8].astype('f4')/255;alpha_new=v[:,:,8].astype('f4')/255
mips=[]
for k in (1,2,4,8,16,32,64):
 def box(x):return x.reshape(x.shape[0]//k,k,x.shape[1]//k,k).mean((1,3),dtype='f8')
 x,y,z=map(box,(alpha_src,alpha_old,alpha_new));mips.append({'scale':k,'old_mean_abs':float(np.abs(x-y).mean()),'new_mean_abs':float(np.abs(x-z).mean()),'old_cutoff_disagree':float(((x>=.5)!=(y>=.5)).mean()),'new_cutoff_disagree':float(((x>=.5)!=(z>=.5)).mean()),'source_mean':float(x.mean()),'old_mean':float(y.mean()),'new_mean':float(z.mean())})
# Exact accounting for a different whole-scene serialization, no frozen candidate overwritten.
oldmeta=bp.routes[60];assert oldmeta==meta(old);routes=[r for r in bp.metadata['recipes'] if r['id']!=old['id']]+[meta(q)];hset={c['sha256']:c['B'] for r in routes for c in r['components']};hset[bp.metadata['binding_sha']]=bp.blobs[bp.metadata['binding_sha']][1];size=HEAD.size+ENTRY.size*len(hset)+len(meta_bytes(routes,bd,True,N))+sum(hset.values())
q['actual_independent_native_materials']=rows;q['actual_native_u8_file_mat60']=str(W/'mat_060_native_u8.npy');q['actual_native_u8_file_SHA_mat60']=sha(W/'mat_060_native_u8.npy');dump(W/'actual_glyph_group12_candidate_recipe.json',q)
res={'status':'ACTUAL_COMPLETE_CLOSED_GROUP12_SOURCE_FREE_GLYPH','actual_partial_group_pack':pr,'candidate_descriptor_SHA':descriptor(q),'actual_full_scene_replacement_exact_B':size,'actual_full_scene_prior_B':bp.size,'actual_replacement_net_saving_B':bp.size-size,'scope':'Exact full-scene byte calculation (not a second whole-scene serialized pack), full group actual package and cold source-free 13 consumers; M0/CPU only. Source canonical Mip diagnostics not independent visual evaluation.','actual_native_all_materials':rows,'actual_mat60_npy_SHA':q['actual_native_u8_file_SHA_mat60'],'actual_mat60_other_eight_channels_exact_prior':True,'source_mat60_native_SHA':prior['source_SHA'],'actual_canonical_alpha_mip_diagnostic':mips,'actual_private_opacity_receipt_SHA':sha(W/'actual_slot187_opacity_capacity.json'),'actual_replay_code_SHA':sha(D/'glyph_bundle_replay.py'),'actual_codec_SHA':sha(D/'opacity_codec.py')};dump(W/'actual_glyph_group12_cold_receipt.json',res);print(json.dumps(res,indent=2))
