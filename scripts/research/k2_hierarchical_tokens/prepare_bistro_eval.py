"""Independent fixed Bistro holdout evaluation for hierarchical material coding.

Default --list is metadata-only. prepare reads true source and complete candidate native
maps, creates labelled full-native flat comparison and actual authored mesh/renderer
inputs, but never runs Blender. render explicitly launches the established Blender CPU
consumer in background mode only; score uses frozen DISTS as an auxiliary, no threshold.
No source/Judge sample-mask access, no encoder/training access to these sources.
Actual compressed bytes only from explicitly supplied payload paths, never native NPZ.
"""
from __future__ import annotations
from pathlib import Path
import argparse,ast,hashlib,json,os,shutil,subprocess,sys,math
ROOT=Path(__file__).resolve().parents[3]
ART=ROOT/'artifacts';T=ART/'tmp_probes';G=ART/'gate_reports'
BASE=T/'k2_hierarchical_tokens_20261229';EVAL=BASE/'eval'
CENSUS=G/'k2_chart_coverage_20261228/scene_census.json'
SOURCE_INVENTORY=G/'k2_intrinsic_relief_20261228/C35_source_variants/actual_source_slot_inventory.json'
GLTF=ROOT/'datasets/bistro/bistro.gltf'
TEMPLATE=ROOT/'scripts/research/k2_chart_3d/render_curtain.py'
VIEW_SOURCE=ROOT/'scripts/research/k2_chart_3d/prepare_r2_real_mesh.py'
BLENDER=T/'k2_upv_graph_20261228/blender_portable/blender-4.5.3-windows-x64/blender.exe'
KEYS=('albedo','nx','ny','rough','ao','metal','aux')
GROUPS=(
 ('brick',(5,87),(29,31,33),2505495,(4096,4096)),
 ('cobblestone',(202,203),(571,573),1046719,(4096,4096)),
 ('bark',(105,106),(325,327),773606,(2048,2048)),
 ('hammered_metal',(215,),(599,601,603),783426,(2048,4096)),
 ('ironwork_atlas',(15,40),(79,81),755886,(4096,4096)),
 ('foliage_mask',(207,),(579,581),4603772,(4096,4096)),
 ('ornament_atlas',(8,),(47,49,51),1007389,(4096,4096)),
)
def item(mid,work=None,report=None,key_target=False,masked=False,config_names=('render_config.json',)):
 return dict(mesh=mid,work=work,report=report,key_target=key_target,masked=masked,config_names=config_names)
MESHES={
 5:[item(16,'k2_intrinsic_relief_20261228/C44_artist_brick/pair_package/mat5/mesh_render','k2_intrinsic_relief_20261228/C44_artist_brick/mat5/mesh_render',True,config_names=('render_config_both.json',))],
 87:[item(224,'k2_intrinsic_relief_20261228/C44_artist_brick/pair_package/mat87/mesh_render','k2_intrinsic_relief_20261228/C44_artist_brick/mat87/mesh_render',True,config_names=('render_config_both.json',))],
 202:[item(459,'k2_intrinsic_relief_20261228/mat202/mesh_render','k2_intrinsic_relief_20261228/mat202/mesh_render',True)],
 203:[item(460,'k2_intrinsic_relief_20261228/shared_202_203/mesh_render','k2_intrinsic_relief_20261228/shared_202_203/mesh_render',True)],
 105:[item(245,'k2_intrinsic_relief_20261228/C42_artist_bark/pair_package/mat105/mesh_render','k2_intrinsic_relief_20261228/C42_artist_bark/mat105/mesh_render',True,config_names=('render_config_both.json',))],
 106:[item(246,'k2_intrinsic_relief_20261228/C42_artist_bark/pair_package/mat106/mesh_render','k2_intrinsic_relief_20261228/C42_artist_bark/mat106/mesh_render',True,config_names=('render_config_both.json',))],
 215:[item(mid,'k2_chart_3d_20261228/mat215',f'k2_chart_3d_20261228/mat215/mesh{mid}') for mid in (485,486)],
 15:[item(71,key_target=True,masked=True)],
 40:[item(146,key_target=True,masked=True)],
 207:[item(464,'k2_leaf_pose_20261228/mesh_v2','k2_leaf_pose_20261228/mesh_v2',masked=True)],
 8:[item(20,'k2_chart_3d_20261228/mat8','k2_chart_3d_20261228/mat8',config_names=('render_config.json','render_config_detail.json'))],
}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_text('utf8'))
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n','utf8',newline='\n')
def actual_file(p):p=Path(p);return dict(path=str(p),actual_B=p.stat().st_size,sha256=sha(p))
def group(mi):return next(g for g in GROUPS if mi in g[1])
def cohort():
 c=load(CENSUS);i=load(SOURCE_INVENTORY);by={r['im_id']:r for r in i['rows']};assert len(by)==329
 assert sum(r['bytes'] for r in by.values())==c['unique_slot_bytes']
 used=set();rows=[]
 for label,mats,slots,expected,hw in GROUPS:
  assert not used.intersection(slots);used.update(slots)
  assert all(set(by[i]['referencing_materials'])<=set(mats) for i in slots)
  assert sum(by[i]['bytes'] for i in slots)==expected
  per=[]
  for m in mats:
   r=next(x for x in c['materials'] if x['mat']==m);assert tuple(r['native_hw'])==hw
   per.append(dict(material=m,actual_native_hw=list(hw),material_name=r['name'],actual_source_alpha=r['alpha'],actual_source_meshes=MESHES[m],source_slots=[x['im_id'] for x in r['slots']]))
  rows.append(dict(label=label,members=per,closed_source_slots=[by[k] for k in slots],old_actual_unique_B=expected,conservative_group_texels=math.prod(hw),group_budget_B=[math.floor(math.prod(hw)*r/8) for r in (.025,.050)],scope='Holdout-only; shared closed original slots counted once; all alias native outputs separately qualified. No claim accepted savings.'))
 return dict(groups=rows,actual_unique_old_B=sum(x['old_actual_unique_B'] for x in rows),conservative_unique_texels=sum(x['conservative_group_texels'] for x in rows),actual_source_census_sha=sha(CENSUS),source_inventory_sha=sha(SOURCE_INVENTORY),scope='Fixed before training; only for independent evaluation. No frozen Judge mask, score, or sample coordinates.')
def prior_mesh_identity(spec):
 if spec['report'] is None:return None
 rep=G/spec['report']
 candidates=(rep/'inputs.json',rep.parent/'inputs.json')
 for f in candidates:
  if not f.is_file():continue
  q=load(f)
  if 'meshes' in q:
   q=next((x for x in q['meshes'] if x['mesh']==spec['mesh']),{})
  if q.get('mesh')!=spec['mesh']:continue
  h=q.get('source_mesh_sha256',q.get('source_geometry_sha256',q.get('mesh_sha256')))
  if h:return dict(actual_old_source_mesh_sha=h,actual_old_inputs=actual_file(f))
 raise AssertionError(('missing recorded original mesh identity',spec['report'],spec['mesh']))
def validate_mesh_spec(spec):
 if spec['work'] is None:
  assert spec['report'] is None;return dict(fresh_source_mesh_from_original_gltf=True)
 w=T/spec['work'];r=G/spec['report'];p=w/f"source_mesh{spec['mesh']}.npz"
 assert p.is_file()
 old_mesh=prior_mesh_identity(spec);assert sha(p)==old_mesh['actual_old_source_mesh_sha']
 files=[actual_file(w/f'source_{s}.png') for s in ('color','normal','arm')]
 if spec['masked']:files.append(actual_file(w/'source_alpha.png'))
 cfg=[actual_file(r/n) for n in spec['config_names']]
 return dict(mesh_file=actual_file(p),source_texture_files=files,actual_prior_configs=cfg)
def static_check():
 c=cohort()
 for m,specs in MESHES.items():
  for spec in specs:validate_mesh_spec(spec)
 assert TEMPLATE.is_file() and VIEW_SOURCE.is_file() and BLENDER.is_file() and GLTF.is_file()
 s=TEMPLATE.read_text('utf8')
 for needle in ("""W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'""",'mid=544;', 'detail_only=False','for arm in (\'source\',\'reconstruction\'):',"ob.data.materials[0]=mats[arm];out=R/f'{name}_{arm}.png';scene.render.filepath","lk.new(norm,p.inputs['Normal']);return m","key.location=v['key'];look(key);"):
  assert s.count(needle)==1,(needle,s.count(needle))
 assert "scene.cycles.device='CPU'" in s
 assert c['actual_unique_old_B']==11476293 and c['conservative_unique_texels']==96468992
 count=0
 for mi,specs in MESHES.items():
  for spec in specs:
   prior=prior_config(spec)
   views=prior['views'] if prior else {'ordinary':{'cam':[1,1,1],'scale':1.,'key':[1,2,3],'key_power':100,'key_size':1.,'key_y':1.,'fill_power':30,'rim_power':30}}
   # Compile both reuse/no-reuse branches without importing Blender or reading any candidate.
   for threads in (2,4):
    for reuse in ({},{next(iter(views)):None}):
     code=build_adapter(spec,spec['mesh'],BASE/'static_only_never_written',views,.5 if spec['masked'] else None,reuse,threads)
     compile(code,'<static original renderer adapter>','exec');count+=1
 print('STATIC_PASS source geometry/config/texture references exist; fresh mesh15/40 explicitly scoped; compiled',count,'actual adapter branch variants; no Blender opened.')
def runtime_imports():
 os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief')]
 import numpy as np,cv2
 from common import canonical_source,save_ab,restrict_cpu
 # Extract the exact established 16-bit physical export function rather than importing
 # old research driver modules (which have unrelated dependency/workflow setup).
 tr=ast.parse(VIEW_SOURCE.read_text('utf8'));fn=next(x for x in tr.body if isinstance(x,ast.FunctionDef) and x.name=='export')
 ns={'np':np,'cv2':cv2,'sha':sha}
 exec(compile(ast.Module(body=[fn],type_ignores=[]),str(VIEW_SOURCE),'exec'),ns);export=ns['export']
 restrict_cpu();cv2.setNumThreads(2)
 return np,cv2,canonical_source,save_ab,export
def check_native(m,hw,name,np):
 assert set(m)==set(KEYS),(name,set(m),KEYS)
 for k,a in m.items():
  assert a.shape==(*hw,3) if k=='albedo' else a.shape==hw,(name,k,a.shape,hw)
  assert np.issubdtype(a.dtype,np.floating),(name,k,a.dtype)
  assert np.all(np.isfinite(a)),(name,k,'nonfinite')
  lo=-1. if k in ('nx','ny') else 0.
  assert a.min()>=lo-1.e-6 and a.max()<=1.+1.e-6,(name,k,float(a.min()),float(a.max()))
def new_run(mi,threads,candidate=None):
 root=(EVAL/str(mi)).resolve()
 cand=(Path(candidate).resolve() if candidate is not None else root/'candidate_native.npz')
 cand.relative_to(root)
 assert cand.name=='candidate_native.npz'
 assert cand.is_file(),str(cand)
 h=sha(cand);w=EVAL/str(mi)/'independent_eval'/f'{h[:16]}_t{threads}'
 return cand,h,w
def replace_exact(s,a,b):
 assert s.count(a)==1,(a,s.count(a))
 return s.replace(a,b)
def prior_config(spec):
 if spec['report'] is None:return None
 p=G/spec['report'];rows=[load(p/n) for n in spec['config_names']]
 fixed=('blender','device','engine','samples','denoise','seed','resolution','threads','view_transform','lights','geometry')
 for r in rows[1:]:
  for k in fixed:assert r.get(k)==rows[0].get(k),(spec['mesh'],k)
 views={};actually_rendered=set()
 for r in rows:
  views.update(r['camera_views'])
  actually_rendered.update(t['view'] for t in r['renders'] if t['arm']=='source')
 return dict(config=rows[0],views=views,actually_rendered=actually_rendered,all_config_shas={n:sha(p/n) for n in spec['config_names']})
def source_views(p,np):
 # Original source-geometry-only camera selection extracted verbatim, as existing prepare_mesh.py.
 from scipy.sparse import coo_matrix
 from scipy.sparse.csgraph import connected_components
 tr=ast.parse(VIEW_SOURCE.read_text('utf8'));fn=next(x for x in tr.body if isinstance(x,ast.FunctionDef) and x.name=='views_for')
 ns={'np':np,'coo_matrix':coo_matrix,'connected_components':connected_components}
 exec(compile(ast.Module(body=[fn],type_ignores=[]),str(VIEW_SOURCE),'exec'),ns)
 views=ns['views_for'](np.load(p))['views']
 # Same source-only real alternate illumination rule as established prepare_mesh.py.
 detail=views['detail'];target=np.array(detail.get('target',[0,0,0]));cam=np.array(detail['cam']);delta=cam-target
 axis=np.cross(delta,[0.,0.,1.])
 if np.linalg.norm(axis)<.001:axis=np.cross(delta,[1.,0.,0.])
 axis/=np.linalg.norm(axis)
 views['challenge']=dict(detail,key=(target+delta*.32+2.3*axis).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25)
 return views
def build_adapter(spec,mid,r,fixed_views,cutoff,reuse,threads):
 code=TEMPLATE.read_text('utf8')
 code=replace_exact(code,"W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=Path({str(r)!r});R=W")
 code=replace_exact(code,'mid=544;',f'mid={mid};')
 code=replace_exact(code,'detail_only=False',f'views={fixed_views!r};detail_only=False')
 code=code.replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
 code=replace_exact(code,"scene.render.threads=4;",f"scene.render.threads={threads};")
 code=replace_exact(code,"threads=4,view_transform=",f"threads={threads},view_transform=")
 if spec['key_target']:code=replace_exact(code,"key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
 if cutoff is not None:
  # Literal established foliage MASK adaptation to actual independent source/candidate.
  assert spec['masked']
  code=replace_exact(code,"lk.new(norm,p.inputs['Normal']);return m",f"lk.new(norm,p.inputs['Normal']);a=sep(tex('alpha',True))[0];lk.new(mathop('GREATER_THAN',a,{cutoff!r}),p.inputs['Alpha']);return m")
  code=replace_exact(code,"scene.cycles.max_bounces=4;","scene.cycles.max_bounces=4;scene.cycles.transparent_max_bounces=16;")
  code=code.replace('OPAQUE Aux not shading',f'authored MASK Aux cutoff {cutoff:g}')
 if reuse:
  a="ob.data.materials[0]=mats[arm];out=R/f'{name}_{arm}.png';scene.render.filepath"
  b=f"ob.data.materials[0]=mats[arm];out=R/f'{{name}}_{{arm}}.png';\n  if arm=='source' and name in {sorted(reuse)!r}:continue\n  scene.render.filepath"
  code=replace_exact(code,a,b)
 code=code.replace('actual C10 corrected','actual hierarchical heldout candidate')
 assert "scene.cycles.device='CPU'" in code
 return code

def reuse_verified_flat(mi,cand,source,hw,out,np):
 # Existing full native A/B from the exact same held-out source/paid candidate;
 # never regenerate an identical GGX arm solely because mesh evaluation starts.
 f=cand.parent/'flat_eval'/'actual_flat_eval.json'
 if not f.is_file():return None
 q=load(f);assert q['material']==mi and q['actual_native_sha']==sha(cand) and tuple(q['native_hw'])==tuple(hw)
 adapter=ROOT/'scripts/research/k2_hierarchical_tokens/encode_native.py'
 assert q['original_encoder_adapter_sha']==sha(adapter)
 tree=ast.parse(adapter.read_text('utf8'));node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='canonical_u8')
 ns={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),str(adapter),'exec'),ns)
 u=ns['canonical_u8'](source);assert hashlib.sha256(memoryview(u)).hexdigest()==q['actual_source_canonical_u8_sha'];del u
 assert [r['view'] for r in q['views']]==['ordinary','grazing82']
 out.mkdir(exist_ok=False);res=[]
 for row in q['views']:
  rec={k:row[k] for k in ('view','native_wh','display_wh')};assert tuple(row['native_wh'])==tuple(reversed(hw))
  for key,x in row['files'].items():
   p=Path(x['path']);assert p.resolve().is_relative_to(f.parent.resolve()) and p.is_file() and sha(p)==x['sha']
   dst=out/p.name
   try:os.link(p,dst)
   except OSError:shutil.copyfile(p,dst)
   assert sha(dst)==x['sha'];rec[key]=str(dst)
  res.append(rec)
 return res,actual_file(f)

def prepare(mi,threads,candidate=None):
 np,cv2,canonical_source,save_ab,export=runtime_imports()
 cand,h,w=new_run(mi,threads,candidate)
 assert not (w/'prepare_receipt.json').exists(),'Already prepared; preserve existing audit and use render/score.'
 w.mkdir(parents=True,exist_ok=True)
 _,mats,slots,old,hw=group(mi)
 scene,md,source=canonical_source(mi)
 with np.load(cand,allow_pickle=False) as a:reconstruction={k:a[k] for k in a.files}
 check_native(source,hw,'canonical source',np);check_native(reconstruction,hw,'candidate',np)
 source_hash={k:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for k,a in source.items()}
 candidate_hash={k:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for k,a in reconstruction.items()}
 reused=reuse_verified_flat(mi,cand,source,hw,w/'visual',np)
 if reused: native,flat_reuse=reused
 else: native=save_ab(source,reconstruction,w/'visual');flat_reuse=None
 # One actual physical texture export per material, reused by all authored meshes.
 texture=w/'textures';texture.mkdir(exist_ok=False)
 source_tex=export(source,texture,'source');candidate_tex=export(reconstruction,texture,'reconstruction')
 cutoff=None
 if md['alpha_mode']=='MASK':
  cutoff=float(md['alpha_cutoff'])
  for label,m in [('source',source),('reconstruction',reconstruction)]:
   p=texture/f'{label}_alpha.png';value=np.rint(np.clip(m['aux'],0.,1.)*65535).astype(np.uint16)
   assert cv2.imwrite(str(p),value,[cv2.IMWRITE_PNG_COMPRESSION,1]);(source_tex if label=='source' else candidate_tex)['alpha']=actual_file(p)
 refs=[]
 for spec in MESHES[mi]:
  mid=spec['mesh'];r=w/f'mesh{mid}';r.mkdir(exist_ok=False);prior=prior_config(spec)
  # The unchanged base renderer uses one W path for input mesh and canonical PBR textures.
  # Make new copies via hardlinks only to our new research output, never historical source files.
  for label in ('source','reconstruction'):
   for field in ('color','normal','arm')+ (('alpha',) if cutoff is not None else ()):
    src=texture/f'{label}_{field}.png';dst=r/src.name
    try:os.link(src,dst)
    except OSError:shutil.copyfile(src,dst)
  mesh=r/f'source_mesh{mid}.npz'
  if spec['work']:
   existing=T/spec['work']/mesh.name;shutil.copyfile(existing,mesh)
   assert sha(existing)==sha(mesh)==prior_mesh_identity(spec)['actual_old_source_mesh_sha']
  else:
   # No historical real mesh/reference exists for this heldout group.
   node=next(i for i,n in enumerate(scene.gltf['nodes']) if n.get('mesh')==mid)
   p=scene.read_primitive(mid,tangents=True);uv=scene.material(mi).bindings['nm'].sampled_uv(p.uv_sets)
   assert p.material==mi and p.authored
   assert all(np.array_equal(b.sampled_uv(p.uv_sets),uv) for b in scene.material(mi).bindings.values())
   np.savez(mesh,position=p.position,normal=p.normal,tangent=p.tangent,uv=uv,triangles=p.triangles,world=scene.world_mat(node))
  with np.load(mesh,allow_pickle=False) as m:
   for k in ('position','normal','tangent','uv','triangles','world'):assert k in m.files
   vertex_count=len(m['position']);triangle_count=len(m['triangles'])
   assert m['normal'].shape==(vertex_count,3) and m['tangent'].shape==(vertex_count,4) and m['uv'].shape==(vertex_count,2)
  fixed_views=prior['views'] if prior else source_views(mesh,np)
  reuse={}
  if prior:
   oldw=T/spec['work'];oldr=G/spec['report']
   same_texture=all(sha(texture/f'source_{field}.png')==sha(oldw/f'source_{field}.png') for field in ('color','normal','arm'))
   # Old MASK source used native 8-bit source alpha, same normalized value required.
   if cutoff is not None:
    a=cv2.imread(str(oldw/'source_alpha.png'),cv2.IMREAD_UNCHANGED);b=cv2.imread(str(texture/'source_alpha.png'),cv2.IMREAD_UNCHANGED)
    same_texture=bool(same_texture and a.shape==b.shape and np.array_equal(a.astype('u4')*(65535//np.iinfo(a.dtype).max),b.astype('u4')))
    alpha_contract=oldr/'alpha_contract.json'
    same_texture=bool(same_texture and alpha_contract.is_file() and float(load(alpha_contract)['alpha_cutoff'])==cutoff)
   # Reuse only source views actually rendered by this recorded configuration.
   # Copied historical references (potential differing light target) are rerendered.
   if same_texture and prior['config']['threads']==threads:
    for view in sorted(prior['actually_rendered']):
     p=oldr/f'{view}_source.png'
     if p.is_file():
      shutil.copyfile(p,r/p.name);assert sha(p)==sha(r/p.name);reuse[view]=actual_file(p)
  # A second actual paid candidate can reuse a source arm just rendered in
  # this same frozen evaluation. Match source float-array identity, actual
  # authored geometry, full camera/light config, source template and threads.
  # Reconstructed candidate images are never shared between variant runs.
  for other in sorted(w.parent.iterdir()):
   if other==w or not (other/'prepare_receipt.json').is_file() or not (other/'render_receipt.json').is_file():continue
   oldp=load(other/'prepare_receipt.json');oldr=load(other/'render_receipt.json')
   if (oldr['actual_prepare_receipt_sha']!=sha(other/'prepare_receipt.json') or oldp['actual_canonical_source_array_sha']!=source_hash or oldp['actual_renderer_template_sha']!=sha(TEMPLATE) or oldp['actual_camera_source_sha']!=sha(VIEW_SOURCE)):continue
   op=next((a for a in oldp['actual_source_meshes'] if a['mesh']==mid),None);rr=next((a for a in oldr['meshes'] if a['mesh']==mid),None)
   if op is None or rr is None or op['mesh_file']['sha256']!=sha(mesh) or op['camera_views']!=fixed_views or op['actual_alpha_cutoff']!=cutoff:continue
   conf=Path(rr['actual_render_config']['path']);assert sha(conf)==rr['actual_render_config']['sha256']
   settings=load(conf)
   if settings['device']!='CPU' or settings['engine']!='CYCLES' or settings['threads']!=threads or settings['camera_views']!=fixed_views:continue
   for view in sorted(set(fixed_views)-set(reuse)):
    a=rr['actual_outputs'][view]['source'];p=Path(a['path']);assert p.resolve().is_relative_to(other.resolve()) and sha(p)==a['sha256']
    shutil.copyfile(p,r/p.name);assert sha(p)==sha(r/p.name);reuse[view]=actual_file(p)
   if len(reuse)==len(fixed_views):break
  code=build_adapter(spec,mid,r,fixed_views,cutoff,reuse,threads)
  wrapper=r/'actual_renderer.py';wrapper.write_text(code,'utf8',newline='\n');compile(code,str(wrapper),'exec')
  refs.append(dict(mesh=mid,mesh_file=actual_file(mesh),vertices=vertex_count,triangles=triangle_count,actual_source_prior_config=prior['all_config_shas'] if prior else None,actual_reused_source_views=reuse,actual_source_views_to_render=sorted(set(fixed_views)-set(reuse)),camera_views=fixed_views,actual_alpha_cutoff=cutoff,key_targets_source_detail=spec['key_target'],actual_adapter=actual_file(wrapper),scope='Actual original mesh and TBN, no synthetic substitute. Prior source views reused only when exact source textures+actual original source render+same threads validated.'))
 r=dict(material=mi,group=group(mi)[0],actual_candidate_native=actual_file(cand),actual_original_gltf_sha=sha(GLTF),actual_source_dds={str(scene.gltf['images'][i]['uri']):sha(scene.base_dir/scene.gltf['images'][i]['uri']) for i in md['slots'].values()},actual_canonical_source_array_sha=source_hash,actual_candidate_array_sha=candidate_hash,actual_native_hw=list(hw),actual_source_texture_exports=source_tex,actual_candidate_texture_exports=candidate_tex,actual_flat_native_AB=native,actual_verified_flat_reuse=flat_reuse,actual_alpha_mode=md['alpha_mode'],actual_alpha_cutoff=cutoff,actual_source_meshes=refs,actual_renderer_template_sha=sha(TEMPLATE),actual_camera_source_sha=sha(VIEW_SOURCE),actual_source_and_candidate_full_native=True,scope='Independent heldout visual evaluation only. PREPARE_ONLY; no Blender was started; no product certification.')
 write(w/'prepare_receipt.json',r);print(w/'prepare_receipt.json',flush=True)
def render(mi,threads,candidate=None):
 cand,h,w=new_run(mi,threads,candidate);p=load(w/'prepare_receipt.json');assert p['actual_candidate_native']['sha256']==h
 assert not (w/'render_receipt.json').exists(),'Render already completed; preserve original output.'
 rows=[]
 for m in p['actual_source_meshes']:
  r=w/f"mesh{m['mesh']}";wrapper=Path(m['actual_adapter']['path']);assert sha(wrapper)==m['actual_adapter']['sha256']
  assert "scene.cycles.device='CPU'" in wrapper.read_text('utf8')
  for view,data in m['actual_reused_source_views'].items():assert sha(r/f'{view}_source.png')==data['sha256']
  cmd=[str(BLENDER),'-b','-t',str(threads),'--python',str(wrapper)]
  log=r/'actual_blender.log'
  with log.open('wb') as f:
   z=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=300,creationflags=subprocess.CREATE_NO_WINDOW)
  assert z.returncode==0 and 'ALL_DONE' in log.read_text('utf8',errors='replace'),str(log)
  cfg=load(r/'render_config.json');assert cfg['device']=='CPU' and cfg['engine']=='CYCLES' and cfg['threads']==threads and cfg['camera_views']==m['camera_views']
  out={}
  for view in m['camera_views']:
   a=r/f'{view}_source.png';b=r/f'{view}_reconstruction.png';out[view]={'source':actual_file(a),'candidate':actual_file(b)}
  rows.append(dict(mesh=m['mesh'],blender=actual_file(BLENDER),actual_render_config=actual_file(r/'render_config.json'),actual_log=actual_file(log),actual_outputs=out))
 write(w/'render_receipt.json',dict(material=mi,actual_prepare_receipt_sha=sha(w/'prepare_receipt.json'),actual_candidate_sha=h,actual_cpu_only=True,meshes=rows));print(w/'render_receipt.json',flush=True)
def charge(files):
 paths=[];seen=set()
 for p in files:
  q=Path(p).resolve();q.relative_to(BASE.resolve())
  assert q.is_file() and q not in seen,(q,'duplicated exact path or missing file')
  assert q.suffix.lower() not in ('.npz','.npy','.png','.exr','.jpg','.jpeg','.json','.txt','.md'),(q,'source outputs/receipts are not actual compressed packets')
  seen.add(q);paths.append(actual_file(q))
 return paths
def score(mi,threads,packets,shared,candidate=None):
 from PIL import Image,ImageDraw
 sys.path.insert(0,str(ROOT/'src'))
 from oegproc.judge.dists_metric import dists_evaluator
 cand,h,w=new_run(mi,threads,candidate);p=load(w/'prepare_receipt.json');rr=load(w/'render_receipt.json')
 assert p['actual_candidate_native']['sha256']==h and rr['actual_candidate_sha']==h
 assert sha(w/'prepare_receipt.json')==rr['actual_prepare_receipt_sha']
 assert not (w/'independent_eval_receipt.json').exists(),'Already scored; preserve prior results.'
 rows=[]
 def pair(model,a,b,scope,view,output):
  with Image.open(a) as x,Image.open(b) as y:
   assert x.size==y.size
   q=model.compare(x,y,view=view,display_scale='Complete same native material displayed at fixed 1024 long edge' if scope=='flat' else 'Same actual authored mesh, fixed 768 Cycles CPU view')
   ww,hh=x.size;s=Image.new('RGB',(2*ww,hh+24),(18,20,24));dr=ImageDraw.Draw(s);dr.text((10,6),'A: Original authored source',fill='white');dr.text((ww+10,6),'B: Actual decoded candidate',fill='white');s.paste(x.convert('RGB'),(0,24));s.paste(y.convert('RGB'),(ww,24));s.save(output)
  return dict(scope=scope,source=actual_file(a),candidate=actual_file(b),comparison=actual_file(output),**q)
 os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 with dists_evaluator(device='cpu',cpu_threads=2) as model:
  for v in ('ordinary','grazing82'):
   x=w/'visual'/f'{v}_original_display.png';y=w/'visual'/f'{v}_reconstruction_display.png'
   rows.append(pair(model,x,y,'flat',v,w/'visual'/f'{v}_labelled_AB.png'))
  for m in rr['meshes']:
   r=w/f"mesh{m['mesh']}"
   for view,t in m['actual_outputs'].items():
    a=Path(t['source']['path']);b=Path(t['candidate']['path']);assert sha(a)==t['source']['sha256'] and sha(b)==t['candidate']['sha256']
    q=pair(model,a,b,'actual_authored_mesh',view,r/f'{view}_labelled_AB.png');q['mesh']=m['mesh'];rows.append(q);print(mi,m['mesh'],view,q['score'],flush=True)
 pp=charge(packets);ss=charge(shared);assert not set(x['path'] for x in pp)&set(x['path'] for x in ss)
 label,mats,slots,old,hw=group(mi)
 cost=dict(status='ACTUAL_EXPLICIT_PACKET_BYTES' if pp else 'UNVERIFIED_NO_ACTUAL_PACKET_SUPPLIED',packet_files=pp,shared_static_files=ss,actual_local_packet_B=sum(a['actual_B'] for a in pp) if pp else None,actual_shared_static_B=sum(a['actual_B'] for a in ss),actual_group_closed_old_B=old,actual_group_closed_old_slots=list(slots),material_native_texels=math.prod(hw),cohort_alias_group=list(mats),scope='All supplied actual files SHA/size; no dedup of distinct files. Local bytes may cover alias group or single material; no assumed group bpp. No runtime dependency declared free. Shared/global costs separately tracked, not necessarily complete production package.')
 write(w/'independent_eval_receipt.json',dict(material=mi,actual_candidate_sha=h,actual_prepare_sha=sha(w/'prepare_receipt.json'),actual_render_sha=sha(w/'render_receipt.json'),actual_visual_rows=rows,actual_native_AB=p['actual_flat_native_AB'],actual_storage=cost,scope='DISTS auxiliary only; actual source and candidate same native dimensions and fixed authored 3D. No user visual verdict, product/BC/GPU/Mip gate.'))
 print(w/'independent_eval_receipt.json',flush=True)
def main():
 p=argparse.ArgumentParser()
 m=p.add_mutually_exclusive_group(required=True)
 m.add_argument('--list',action='store_true');m.add_argument('--verify-static',action='store_true')
 m.add_argument('--prepare',type=int,choices=sorted(MESHES));m.add_argument('--render',type=int,choices=sorted(MESHES));m.add_argument('--score',type=int,choices=sorted(MESHES))
 p.add_argument('--threads',type=int,choices=(2,4),default=4,help='Match original fixed 4-thread source render for maximal valid source reuse; 2 requires same-setting fresh source.')
 p.add_argument('--candidate-native',type=Path);p.add_argument('--packet-file',type=Path,action='append',default=[]);p.add_argument('--shared-file',type=Path,action='append',default=[])
 a=p.parse_args()
 if a.list:print(json.dumps(cohort(),indent=2,ensure_ascii=False))
 elif a.verify_static:static_check()
 elif a.prepare is not None:prepare(a.prepare,a.threads,a.candidate_native)
 elif a.render is not None:render(a.render,a.threads,a.candidate_native)
 elif a.score is not None:score(a.score,a.threads,a.packet_file,a.shared_file,a.candidate_native)
if __name__=='__main__':main()
