"""Prepare actual paid standalone color closure and prove cold native identity."""
from pathlib import Path
import sys,json,hashlib,copy,runpy,ctypes
import numpy as np,cv2
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';W=T/'k2_scene_author_color_layers_20261230';D=Path(__file__).parent
sys.path[:0]=[str(R/'scripts/research/k2_scene_bundle_replay'),str(R/'scripts/research/k2_scene_source_selector'),str(D)]
from bundle import Bundle
from basis_replay import GLTF_CODE,DDNA_CODE
from actual_scene_quality_compiler import load_scene,descriptor
from fixed_basis_dependency_guard import require_bundle_paid_basis_global_resources
from reference_joint_color_cold import ColorReplay,DEC
try:ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception:pass
cv2.setNumThreads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(Path(p).read_text('utf-8-sig'))
def ref(role,p):return dict(role=role,path=str(p),B=p.stat().st_size,sha256=sha(p))
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),'utf8')
C=T/'k2_scene_fixed_dependency_audit_20261230/actual_catalog_fixed_global_basis_dependencies.json';_,pool,bd,g,N=load_scene(C)
p=W/'actual_scene_candidate_recipe_directory.json';assert sha(p)=='e0dd5db280ec8cb2ef16cef16572d31a87d2a361f160abe28c9140ee3ba06199';old=rd(p)['candidate_recipes'][0];q=copy.deepcopy(old);assert q['decoder']==DEC and q['groups']==[2]
prior=W/'actual_native_receipt.json';assert sha(prior)=='7d179c5cdbcc5e165e2caa547e50ac2320eecbd0f6c76c573793b29fe5bafbd8';assert descriptor(rd(prior)['recipe'])==descriptor(old)
q['components'].append(ref('reference_joint_color_cold.py',D/'reference_joint_color_cold.py'))
for h0,role,p0 in ((GLTF_CODE,'fixed_global_basis_gltf.py',R/'src/oegproc/gltf_io.py'),(DDNA_CODE,'fixed_global_basis_ddna.py',R/'src/oegproc/legacy_ddna.py')):
 c=ref(role,p0);assert c['sha256']==h0;q['components'].append(c)
assert q['materials']==[2,18,71] and q['slots']==[11,13,15,89]
writer=T/'k2_heterogeneous_scene_compiler_20261230/actual_heterogeneous_scene_compiler.py';assert sha(writer)=='f576a32fce054e1a524b3de978da556f65fbec9ccf00d0dc2667e0a55e609985';ns=runpy.run_path(str(writer),run_name='existing_scene_writer')
pack=W/'actual_group2_shared_color_cold_v2.oegsc';assert not pack.exists();pr=ns['emit'](pack,[q],bd,g,N);b=Bundle(pack);require_bundle_paid_basis_global_resources(b)
for h in b.blobs:b.verify_blob(h)
rx=ColorReplay(b,T/'k2_intrinsic_relief_20261228/C32b_effective_surface/original_lerc/lerc',sha(pack));rows=[]
for a in q['actual_independent_native_materials']:
 mi=a['mi'];row=rx.native_hash(mi);assert row['actual_native_code_SHA']==a['actual_native_u8_SHA'] and row['actual_native_shape']==a['actual_native_shape'];p0=Path(a['native_path']);assert sha(p0)==a['file_sha256'];oldarr=np.load(p0,mmap_mode='r');pages=[]
 for x,y in ((0,0),(1024,1024),(3840,3840)):
  pg,stats=rx.page(mi,x,y);yy=np.arange(y-16,y+272)%4096;xx=np.arange(x-16,x+272)%4096;assert np.array_equal(pg,oldarr[np.ix_(yy,xx)]);pages.append(dict(origin=[x,y],actual_page_SHA=hashlib.sha256(pg.tobytes()).hexdigest(),max_code_delta=0,stats=stats))
 rows.append({**row,'native_path':a['native_path'],'native_file_SHA':a['file_sha256'],'actual_cold_pages':pages});print('ACTUAL_COLOR_COLD',mi,row['actual_native_code_SHA'],flush=True)
q['scope']+=' Explicit actual paid OEGHSC01 cold adapter, exact original all M0/native and bounded pages reverified; no production/visual claim.'
q['actual_paid_cold_packet']=pr;q['actual_cold_native_receipts']=rows;out=W/'actual_scene_candidate_recipe_directory_cold_v2.json';dump(out,{'candidate_recipes':[q],'old_directory_SHA':sha(p),'new_descriptor_SHA':descriptor(q)})
r={'status':'ACTUAL_SOURCE_FREE_PAID_SHARED_COLOR_GROUP2','actual_partial_group_pack':pr,'old_descriptor_SHA':descriptor(old),'new_descriptor_SHA':descriptor(q),'old_directory_SHA':sha(p),'new_directory_SHA':sha(out),'adapter_B':(D/'reference_joint_color_cold.py').stat().st_size,'actual_paid_cold_native':rows,'actual_source_free_code_SHA':sorted(rx.code_used),'scope':'Actual cold source-free unchanged 3 full native hashes and 9 independent 288 page/periodic origin comparisons from paid bundle. Source-only research, no production/Mip/BC/visual claim.'};dump(W/'actual_group2_cold_v2_receipt.json',r);print(json.dumps(r,indent=2,allow_nan=False))
