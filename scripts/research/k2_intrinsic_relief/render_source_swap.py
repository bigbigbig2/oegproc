"""C26 diagnostic only: exact original input-field crossover, no material bitrate candidate."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat5/mesh_render'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];views={k:info['views'][k] for k in ('detail','challenge')}
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'","W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/mat5/mesh_render';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat5/mesh_render'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("('source','reconstruction')","('source','diag_source_normal','diag_source_other')",1).replace("for arm in ('source','reconstruction'):","for arm in ('diag_source_normal','diag_source_other'):")
old="W/f'{which}_{s}.png'"
new="W/f'{( \"source\" if which==\"source\" or (which==\"diag_source_normal\" and s==\"normal\") or (which==\"diag_source_other\" and s!=\"normal\") else (\"ratecontrol\" if s==\"normal\" else \"micro\"))}_{s}.png'"
assert old in code;code=code.replace(old,new)
code=code.replace('detail_only=False',f'views={views!r};detail_only=False')
code=code.replace("'render_config.json'","'source_swap_DIAGNOSTIC_ONLY_config.json'").replace('source/actual C10 corrected physical textures','exact raw source field crossover diagnostic only, not a material representation')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
