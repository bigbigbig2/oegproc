"""C36 unchanged established authored source Cycles/TBN, no synthetic plane substitute."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[3]
mi=int(sys.argv[sys.argv.index('--')+1]);mode=sys.argv[sys.argv.index('--')+2] if len(sys.argv)>sys.argv.index('--')+2 else 'both'
assert mode in ('source','reconstruction','both')
R=ROOT/f'artifacts/gate_reports/k2_intrinsic_relief_20261228/C36_artist_graph/mat{mi}/mesh_render'
W=ROOT/f'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C36_artist_graph/mat{mi}/mesh_render'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];views=info['views']
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/{str(W.relative_to(ROOT)).replace(chr(92),'/')!r};R=ROOT/{str(R.relative_to(ROOT)).replace(chr(92),'/')!r}")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace('detail_only=False',f'views={views!r};detail_only=False')
reuse=R/'exact_reused_source_views.json'
if reuse.is_file():
    previous=json.loads(reuse.read_text('utf8'));assert previous['actual_identical_existing_source_verified']
    names=set(previous['actual_source_SHA'])
    import hashlib
    for nm,d in previous['actual_source_SHA'].items():
        assert hashlib.file_digest((R/f'{nm}_source.png').open('rb'),'sha256').hexdigest()==d['sha256']
    needle="ob.data.materials[0]=mats[arm];out=R/f'{name}_{arm}.png';scene.render.filepath"
    assert code.count(needle)==1
    code=code.replace(needle,f"ob.data.materials[0]=mats[arm];out=R/f'{{name}}_{{arm}}.png';\n  if arm=='source' and name in {names!r}:continue\n  scene.render.filepath")

code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
if mode!='both':
    code=code.replace("for arm in ('source','reconstruction'):",f'for arm in ({mode!r},):')
    if mode=='source':code=code.replace("('source','reconstruction')","('source',)",1)
    else:code=code.replace("('source','reconstruction')","('reconstruction',)",1).replace("mats['source']","mats['reconstruction']")
code=code.replace("'render_config.json'",f"'render_config_{mode}.json'").replace('actual C10 corrected','actual C36 original graph paid native reconstruction')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
