"""Additional existing paid candidates, exact same frozen source-only uniform scorer.
No training, no independent evaluator, no final labels, no scene source in candidate decode.
"""
from pathlib import Path
# Import the exact existing scoring definitions and frozen proof validation, not its scoring loop.
this=Path(__file__).resolve();p=this.with_name('actual_all147_source_score.py');_own_file=__file__;exec(compile(p.read_text('utf-8-sig').split("out=W/'material_rows';out.mkdir",1)[0],str(p),'exec'));__file__=_own_file
import importlib.util
A=W/'alternate_scored';A.mkdir(exist_ok=True);out=W/'material_rows';Adec=W/'alternate_A_native'
JBYTES=lambda x:json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf8')
def meta(q):return {k:q[k] for k in ('id','decoder','groups','materials','slots')}|{'components':[{k:c[k] for k in ('role','sha256','B')} for c in q['components']]}
def dh(q):return hashlib.sha256(JBYTES(meta(q))).hexdigest()
def score_alt(q,mid,d,proof,base_reuse=False):
 p=A/f"{q['id']}_{mid:03d}.json";sr=pr[mid]['source_reference'];comp={c['role']:c['sha256'] for c in q['components']};assert mid in q['materials'];
 if p.exists():r=J(p);assert r['recipe_descriptor_SHA']==dh(q) and r['native_SHA']==d['file_sha256'];return r
 if base_reuse:
  cr=pr[mid]['candidate'];assert cr['file_sha256']==d['file_sha256'] and cr['native_code_sha256']==d.get('native_code_sha256');cp=out/f'mat_{mid:03d}.json';
  if not cp.exists():return None
  row=J(cp);assert row['native_SHA']==cr['file_sha256'] and row['preregistration_SHA']==SHA(proto);sc=row['uniform']
 else:
  dpath=Path(d['path']);assert SHA(dpath)==d['file_sha256'];src=load_native(sr);arr=load_native(d);sc=score(mid,src,arr,d['dtype']=='float32');del src,arr;gc.collect()
 r=dict(recipe=q['id'],recipe_descriptor_SHA=dh(q),material=mid,source_SHA=sr['file_sha256'],native_SHA=d['file_sha256'],decoded_array_SHA=d.get('native_code_sha256'),component_SHA=comp,texels=pr[mid]['native_shape'][0]*pr[mid]['native_shape'][1],shape=pr[mid]['native_shape'],uniform=sc,base_reuse_exact=base_reuse,actual_source_free_proof=proof,preregistration_SHA=SHA(proto));dump(p,r);print('ALT_SCORABLE',q['id'],mid,sc['mean']['existing_PhysicalTraining_total'],flush=True);return r

def dfile(path,sha,dt,mid,code=None):
 p=Path(path);return dict(path=str(p),file_sha256=sha,file_B=p.stat().st_size,shape=pr[mid]['native_shape'],dtype=dt,native_code_sha256=code)
# New dominance repairs: changed native arrays directly verified; unchanged aliases reuse strictly exact current input score, not visual result.
newp=T/'k2_scene_dominance_repair_20261230/actual_scene_candidate_recipe_directory.json';new=J(newp)['candidate_recipes'];new_missing=[]
for q in new:
 parts=recipe_cost(q);assert len(q['actual_independent_native_materials'])==len(q['materials'])
 for v in q['actual_independent_native_materials']:
  mi=v['mi'];d=dfile(v['native_path'],v['file_sha256'],'uint8',mi,v['actual_native_u8_SHA']);assert v['actual_native_shape']==pr[mi]['native_shape']
  row=score_alt(q,mi,d,dict(type='actual independently decoded new complete closure',directory_SHA=SHA(newp)),v.get('reused_exact_paid_dependencies',False))
  if row is None:new_missing.append((q['id'],mi,'waiting exact current material checkpoint, no re-score'))
print('NEW_DOMINANCE_COMPLETE_OR_WAITING',new_missing,flush=True)
if '--new-only' in sys.argv:sys.exit(0)
# Source-free established alternatives, exact native and full packet lineages.
current=set(q['id'] for q in bundle.metadata['recipes']);alt=[q for q in catalog['candidate_recipes'] if q['id'] not in current];assert len(alt)==15
missing=[]
for q in alt:
 rid=q['id'];parts=recipe_cost(q);roles={c['role']:c for c in q['components']};d={};proof={}
 if q['decoder']=='original_group4_pulse9':
  for mi in q['materials']:
   p=Adec/f'mat_{mi:03d}.json';
   if not p.exists():missing.append((rid,mi,'waiting original full source-free A decode'));continue
   v=J(p);assert v['model_SHA']==roles['shared_receiver_F16']['sha256'] and v['packet_SHA']==roles[f'material:{mi}:oeghtg']['sha256'];d[mi]=v;proof[mi]=dict(type='actual original GroupPacket full native decode',receipt_SHA=SHA(p))
 elif rid=='B-shared-formation-six':
  p=T/'k2_scene_symbolic_program_20261229/actual_joint6_native_receipt.json';r=J(p);assert r['actual_paid_outer_SHA']==roles['program_and_context']['sha256'];
  for a in r['actual_rows']:
   if a['arm']!='shared':continue
   mi=a['material'];d[mi]=dfile(a['actual_native_path'],a['actual_native_sha'],'float32',mi);proof[mi]=dict(type='previous original symbolic source-free native all fields',receipt_SHA=SHA(p))
 elif rid=='C-buxus-explicit-shape':
  p=T/'k2_scene_specialized_compiler_20261229/actual_composite_buxus';r=J(p/'decode_receipt.json');z=J(p/'paid_receipt.json');assert z['model_sha']==roles['shared_receiver_F16']['sha256'] and z['appearance_sha']==roles['appearance']['sha256'] and z['shape_sha']==roles['shape']['sha256'] and z['route_sha']==roles['route']['sha256'];a=np.load(p/'native_composite_u8.npy',mmap_mode='r');hh=hashlib.sha256()
  for y in range(0,a.shape[0],128):hh.update(np.ascontiguousarray(a[y:y+128]).tobytes())
  assert SHA(p/'native_composite_u8.npy')==r['actual_native_array_sha'];d[207]=dfile(p/'native_composite_u8.npy',r['actual_native_array_sha'],'uint8',207,hh.hexdigest());proof[207]=dict(type='previous source-free complete composite M0',receipt_SHA=SHA(p/'decode_receipt.json'))
 elif rid=='D-buxus-native-selective-high-budget':
  r=oldrows[207,'buxus_highbudget'];assert r['actual_packet_SHA']==roles['buxus.oegadp']['sha256'];p=A/f'{rid}_207.json';row=dict(recipe=rid,recipe_descriptor_SHA=dh(q),material=207,source_SHA=r['source_native_file_SHA'],native_SHA=r['native_file_SHA'],component_SHA={c['role']:c['sha256'] for c in parts},texels=pr[207]['native_shape'][0]*pr[207]['native_shape'][1],shape=pr[207]['native_shape'],uniform=r['strata']['uniform'],base_reuse_exact=True,actual_source_free_proof=dict(type='exact prior 11-source score',receipt_SHA=SHA(oldrec)),preregistration_SHA=SHA(proto));dump(p,row);print('ALT_SCORABLE',rid,207,r['strata']['uniform']['mean']['existing_PhysicalTraining_total'],flush=True)
 elif rid=='E-brick-alias-residual':
  p=T/'k2_scene_adaptive_native_normal_20261229';r=J(p/'actual_group_independent_native_receipt.json');k=J(p/'actual_group_packet_receipt.json');assert SHA(p/'actual_group_packet_receipt.json')==r['actual_packet_receipt_SHA'];a=next(x for x in k['actual_arms'] if x['arm']=='residual');assert all(roles[n]['sha256']==c['SHA'] for n,c in a['actual_files'].items());assert roles['shared_prior.oeghtprior']['sha256']==k['actual_shared_prior_SHA'];
  for v in next(x for x in r['actual_arms'] if x['arm']=='residual')['actual_aliases']:
   mi=v['material'];d[mi]=dfile(v['actual_full_native_path'],v['actual_full_native_SHA'],'float32',mi);proof[mi]=dict(type='previous actual source-free full alias nine fields',receipt_SHA=SHA(p/'actual_group_independent_native_receipt.json'))
 elif q['decoder']=='oeg_hbs_source_slot_v1':
  # Actual original basis receiver and original charged slot packets only.
  def load(n,p):
   sp=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(sp);sys.modules[n]=m;sp.loader.exec_module(m);return m
  sys.modules['slot_packet']=load('slot_packet',roles['reference_slot_decoder.py']['path']);rc=load('basis_receiver',roles['reference_basis_decoder.py']['path']);bb=Path(roles['shared_sg2mr_binding']['path']).read_bytes();slots={int(k.split(':')[1]):Path(c['path']).read_bytes() for k,c in roles.items() if k.startswith('slot:')}
  for mi in q['materials']:
   p=A/f'{rid}_{mi:03d}_native.npy';j=A/f'{rid}_{mi:03d}_native_receipt.json';exp=q['expected_native_SHA'][str(mi)] if isinstance(q['expected_native_SHA'],dict) else q['expected_native_SHA'];
   if j.exists():v=J(j);assert SHA(v['path'])==v['file_sha256'] and v['native_code_sha256']==exp;d[mi]=v
   else:
    shape=pr[mi]['native_shape'];tmp=p.with_suffix('.tmp.npy');v=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=tuple(shape));at=0;h=hashlib.sha256()
    for a in rc.material_strips(mi,bb,slots):v[at:at+len(a)]=a;at+=len(a);h.update(np.ascontiguousarray(a).tobytes())
    assert at==shape[0] and h.hexdigest()==exp;v.flush();del v;os.replace(tmp,p);d[mi]=dfile(p,SHA(p),'uint8',mi,exp);dump(j,d[mi]);
   proof[mi]=dict(type='actual exact paid basis full native decode',receipt_SHA=SHA(j))
 else:missing.extend((rid,mi,'no admitted source-free complete native adapter') for mi in q['materials'])
 for mi,v in d.items():score_alt(q,mi,v,proof[mi])
# A and large unchanged aliases may still be in-progress; preserve real missing, call again only after actual files arrive. No guessed score.
dump(W/'alternate_source_score_progress.json',dict(actual_new_waiting=new_missing,actual_alternate_waiting=missing,actual_scored_files=len([p for p in A.glob('*.json') if '_native_receipt' not in p.name])));print('ALTERNATE_PASS_DONE',len(missing),len(new_missing),flush=True)
