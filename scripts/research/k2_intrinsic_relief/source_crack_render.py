"""C38 original fully unchanged actual Cycles renderer, source already exact reused."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3];mi=35
R=ROOT/f'artifacts/gate_reports/k2_intrinsic_relief_20261228/C38_source_crack_profiles/mat{mi}/mesh_render'
W=ROOT/f'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C38_source_crack_profiles/mat{mi}/mesh_render'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];views=info['views']
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/{str(W.relative_to(ROOT)).replace(chr(92),'/')!r};R=ROOT/{str(R.relative_to(ROOT)).replace(chr(92),'/')!r}")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("('source','reconstruction')","('reconstruction',)").replace("mats['source']","mats['reconstruction']")
code=code.replace('detail_only=False',f'views={views!r};detail_only=False').replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));").replace('actual C10 corrected','actual C38 native source crack profile')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
