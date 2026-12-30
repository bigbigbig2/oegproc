"""Actual G72 paid closed group C13 normal-only composition and cold native proof."""
from pathlib import Path
import sys,json,hashlib,copy,runpy,ctypes,struct,zlib,collections,gc
import numpy as np,cv2
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';D=Path(__file__).parent;W=T/'k2_scene_texton_shared_normal_20261230/mat72_source_fit/cold_group72';W.mkdir(exist_ok=True)
sys.path[:0]=[str(R/'scripts/research/k2_scene_bundle_replay'),str(R/'scripts/research/k2_scene_source_selector'),str(D)]
from bundle import Bundle,HEAD,ENTRY
from basis_replay import GLTF_CODE,DDNA_CODE
from actual_scene_quality_compiler import load_scene,descriptor,meta,meta_bytes
from reference_texton_whole_cold import WholeTextonReplay,DEC,ALIAS,NATIVE,TEX,TXPACK,CH,FIX,CORR,COMMON,JXR
try:ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception:pass
cv2.setNumThreads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(Path(p).read_text('utf-8-sig'))
def dump(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False),'utf8')
def ref(role,p,exp=None):
 p=Path(p);r=dict(role=role,path=str(p),B=p.stat().st_size,sha256=sha(p));assert exp is None or r['sha256']==exp;return r
S=T/'k2_scene_incremental_source_merge_20261230';C=S/'actual_catalog_171_fixed_dependencies_and_cold_color_glyph.json';_,pool,bd,g,N=load_scene(C);assert sha(C)=='63084eaedb1baa67baf404e6653baa9c8df7b77531c2305ca850c6f133350083'
Q=S/'actual_fixed_171_compilation/actual_primary_source_quality_0050.oegsc';assert sha(Q)=='783f16d124036c0bacc262a37a129681bb9400dd0e323a580e824c0299354378';base=Bundle(Q);old=next(q for q in pool if q['id']=='native_slot_mixed_072');assert meta(old)==base.routes[72];q=copy.deepcopy(old);q['id']='native_slot_mixed_072_shared_texton_c13_normals';q['decoder']=DEC
# Preserve exact original gloss, replace only paid raw normal payloads with explicit constant neutral placeholders (2 bytes).
c=base.components(72)['slot:209'];z=base.blob(c['sha256']);assert c['sha256']=='a69f547549bc03d48ea71098e8bfd9fe8dc450775523fcbc7e63f48386281298'
H=struct.Struct('<8sHHHBB');F=struct.Struct('<BBI');CRC=struct.Struct('<I');mg,w,h,im,live,n=H.unpack_from(z);assert (mg,w,h,im,live,n)==(b'OEGHBS01',2048,2048,209,11,3) and zlib.crc32(z[:-4])==CRC.unpack_from(z,len(z)-4)[0]
at=H.size; parts=[];tot={};audit=[]
for _ in range(n):
 fm,mode,l=F.unpack_from(z,at);at+=F.size;r=z[at:at+l];at+=l;tot[fm,mode]=l
 if fm==8:
  assert mode==1;parts.append(F.pack(fm,mode,l)+r);audit.append(dict(field=fm,actual_original_gloss_payload_B=l,actual_original_gloss_payload_SHA=hashlib.sha256(r).hexdigest(),retained_original_gloss_payload_identical=True))
 else:
  assert fm in (1,2) and mode==4;parts.append(F.pack(fm,0,1)+bytes([128]))
assert at==len(z)-4 and tot=={(1,4):39282,(2,4):39036,(8,1):305}
body=H.pack(mg,w,h,im,live,n)+b''.join(parts);rep=body+CRC.pack(zlib.crc32(body));assert len(rep)==345
rp=W/'slot209_original_exact_gloss_neutral_XY.oegslot';rp.write_bytes(rep);q['components']=[ref('slot:209',rp) if x['role']=='slot:209' else x for x in q['components']]
chart=R/'scripts/research/k2_chart_fields';deps=[('texton_normal:209',W.parent/'mat72/actual.oegtxn',TXPACK),('reference_original_texton.py',chart/'texton_noise.py',TEX),('reference_original_chart.py',chart/'chart_codec.py',CH),('reference_original_corrected_physical.py',chart/'chart_data_fix.py',FIX),('reference_source_correspondence.py',chart/'source_correspondence.py',CORR),('reference_common_texton.py',R/'scripts/research/k2_upv/common.py',COMMON),('reference_original_jxl_runtime.py',R/'scripts/research/k2_scene_legacy_replay/legacy_historical.py',JXR),('reference_texton_whole_cold.py',D/'reference_texton_whole_cold.py',None),('fixed_global_basis_gltf.py',R/'src/oegproc/gltf_io.py',GLTF_CODE),('fixed_global_basis_ddna.py',R/'src/oegproc/legacy_ddna.py',DDNA_CODE)]
q['components'] += [ref(k,p,e) for k,p,e in deps];assert len({x['role']for x in q['components']})==len(q['components']);q['scope']='Exact C13 original shared normal-only for two actual source aliases, original raw gloss bytes and remaining seven canonical fields retained. Whole group cold M0 research, no visual/production approval.'
# All four fixed basis source dependencies are explicit or shared by exact SHA.
writer=T/'k2_heterogeneous_scene_compiler_20261230/actual_heterogeneous_scene_compiler.py';assert sha(writer)=='f576a32fce054e1a524b3de978da556f65fbec9ccf00d0dc2667e0a55e609985';ns=runpy.run_path(str(writer),run_name='original_scene_writer')
pack=W/'actual_group72_shared_texton_normals.oegsc';assert not pack.exists();rc=ns['emit'](pack,[q],bd,g,N);b=Bundle(pack)
for x in b.blobs:b.verify_blob(x)
work=W/'cold_jxl_scratch';work.mkdir(exist_ok=True);dj=T/'k2_perceptual_20261226/conventional/vendor/libjxl/extracted/x64-windows-static/bin/djxl.exe';lerc=T/'k2_intrinsic_relief_20261228/C32b_effective_surface/original_lerc/lerc';rx=WholeTextonReplay(b,lerc,sha(pack),dj,work)
# Actual cold contextual decoder before any historical native query; compare original C13 after native output exists.
xy=rx.original_full_xy();oldc13=np.load(W.parent/'mat72/reconstructed_u8.npy',mmap_mode='r');assert np.array_equal(xy,oldc13[:,:,3:5]);xsha=hashlib.sha256(xy.tobytes()).hexdigest();del oldc13
rows=[];table=rd(S/'actual_source_score_table_171_321_cold_color_glyph.json');ix={(x['recipe_id'],x['recipe_descriptor_SHA'],x['material_id']):x for x in table['rows']};oldD=descriptor(old)
for mi in q['materials']:
 prior=ix[(old['id'],oldD,mi)];p0=Path(prior['native_path']);assert sha(p0)==prior['native_SHA'];oldarr=np.load(p0,mmap_mode='r');shape=prior['native_shape'];ah=hashlib.sha256();at=0;changed=mi in ALIAS;outp=W/f'mat_{mi:03d}_native_u8.npy';f=np.lib.format.open_memmap(outp,mode='w+',dtype='u1',shape=tuple(shape)) if changed else None
 for a in rx.stripes(mi):
  olda=oldarr[at:at+len(a)];assert a.dtype==np.uint8 and a.shape[1:]==tuple(shape[1:]);ah.update(a.tobytes())
  if changed:
   assert np.array_equal(a[:,:,:3],olda[:,:,:3]) and np.array_equal(a[:,:,5:],olda[:,:,5:]) and np.array_equal(a[:,:,3:5],xy[at:at+len(a)]);f[at:at+len(a)]=a
  else:assert np.array_equal(a,olda)
  at+=len(a)
 assert at==shape[0];array_sha=ah.hexdigest()
 if f is not None:f.flush();del f;arr=np.load(outp,mmap_mode='r');path=str(outp);file_sha=sha(outp)
 else:
  assert array_sha==prior['decoded_array_SHA'];arr=oldarr;path=str(p0);file_sha=prior['native_SHA']
 pages=[] # Whole-slot receiver explicitly has no bounded page API.
 row={'mi':mi,'actual_native_shape':shape,'native_path':path,'file_sha256':file_sha,'actual_native_u8_SHA':array_sha,'previous_direct_native_SHA':prior['native_SHA'],'previous_direct_array_SHA':prior['decoded_array_SHA'],'source_SHA':prior['source_SHA'],'only_canonical_normal_XY_changed':changed,'all_other_fields_exact_previous_direct':True,'unchanged_full_nine':not changed,'actual_local_page_checks':pages};rows.append(row);print('TEXTON_COLD_NATIVE',mi,array_sha,flush=True);del arr,oldarr;gc.collect()
q['actual_independent_native_materials']=rows;q['actual_paid_cold_packet']=rc;q['actual_private_source_gloss_payload_B']=305
# Exact full-scene shared SHA replacement arithmetic; do not actually reselect or alter frozen scene.
rs=[r for r in base.metadata['recipes'] if r['id']!=old['id']]+[meta(q)];hs={v['sha256']:v['B'] for r in rs for v in r['components']};hs[base.metadata['binding_sha']]=base.blobs[base.metadata['binding_sha']][1];size=HEAD.size+ENTRY.size*len(hs)+len(meta_bytes(rs,bd,True,N))+sum(hs.values());new={'candidate_recipes':[q],'actual_prior_recipe_descriptor_SHA':oldD,'actual_candidate_descriptor_SHA':descriptor(q)};p=W/'actual_scene_candidate_recipe_directory_cold.json';dump(p,new)
res={'status':'ACTUAL_G72_SHARED_TEXTON_NORMAL_COMPOSITION_COLD','scope':'Actual full 2 native nine-field cold closed group. Same original paid C13 source generator and exact raw gloss. Both aliases differ in XY only; other fields exact. Whole-slot, no bounded page API. No visual/Mip/BC/GPU/product assertion and no whole-scene selection.', 'actual_partial_group_pack':rc,'actual_candidate_descriptor_SHA':descriptor(q),'actual_candidate_directory_SHA':sha(p),'actual_prior_group_descriptor_SHA':oldD,'original_slot209_B':len(z),'repacked_slot209_B':len(rep),'actual_repacked_original_gloss_B':305,'actual_removed_slot_bytes_B':len(z)-len(rep),'actual_gloss_exact_payload_tiles':audit,'actual_original_C13_packet_B':5645,'actual_original_C13_packet_SHA':TXPACK,'actual_original_C13_full_XY_SHA':xsha,'actual_original_C13_XY_equal_historical_array':True,'actual_native_receipts':rows,'actual_full_scene_prior_B':base.size,'actual_full_scene_replacement_exact_B':size,'actual_full_scene_net_saving_B':base.size-size,'actual_all_paid_code_SHA':sorted(rx.code_used),'actual_generic_JXL_runtime':rx.texton_runtime,'actual_offline_texton_full_stats':rx.texton_full_stats};dump(W/'actual_texton_group72_cold_receipt.json',res);print(json.dumps(res,indent=2))
