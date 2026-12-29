"""C45 unchanged established authored source Cycles/TBN, no synthetic plane substitute."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[3]
name=sys.argv[sys.argv.index('--')+1];mi=int(sys.argv[sys.argv.index('--')+2]);mode='reconstruction';assert name in ('lower','upper','smooth_lower','smooth_upper')
assert mode in ('source','reconstruction','both')
R=ROOT/f'artifacts/gate_reports/k2_three_questions_20261229/C45_capacity_tin/{name}/mat{mi}/mesh_render'
W=ROOT/f'artifacts/tmp_probes/k2_three_questions_20261229/C45_capacity_tin/{name}/mat{mi}/mesh_render'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];views=info['views']
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/{str(W.relative_to(ROOT)).replace(chr(92),'/')!r};R=ROOT/{str(R.relative_to(ROOT)).replace(chr(92),'/')!r}")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace('detail_only=False',f'views={views!r};detail_only=False')
# Only source references whose original bytes and fixed prior views were verified may be reused.
names=set(info['actual_source_reused_hashes'])
import hashlib
for nm,d in info['actual_source_reused_hashes'].items():
    with (R/f'{nm}_source.png').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==d
needle="ob.data.materials[0]=mats[arm];out=R/f'{name}_{arm}.png';scene.render.filepath"
assert code.count(needle)==1
code=code.replace(needle,f"ob.data.materials[0]=mats[arm];out=R/f'{{name}}_{{arm}}.png';\n  if arm=='source' and name in {names!r}:continue\n  scene.render.filepath")

code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
if mode!='both':
    code=code.replace("for arm in ('source','reconstruction'):",f'for arm in ({mode!r},):')
    if mode=='source':code=code.replace("('source','reconstruction')","('source',)",1)
    else:code=code.replace("('source','reconstruction')","('reconstruction',)",1).replace("mats['source']","mats['reconstruction']")
code=code.replace("'render_config.json'",f"'render_config_{mode}.json'").replace('actual C10 corrected','actual C45 source geometric height program with original shared author microstructure')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
