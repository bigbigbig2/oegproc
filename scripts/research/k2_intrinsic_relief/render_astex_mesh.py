"""Unchanged original actual source TBN shader and fixed Cycles cameras for C28 paid structure plus one raw filtered structure diagnostic."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat5/mesh_render'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];views=info['views']
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'","W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/mat5/mesh_render';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat5/mesh_render'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("('source','reconstruction')","('source','astex_structure','diag_astex_raw_structure')",1).replace("for arm in ('source','reconstruction'):","for arm in (('astex_structure','diag_astex_raw_structure') if name=='detail' else ('astex_structure',)):")
code=code.replace("W/f'{which}_{s}.png'","W/f'{(which if s==\"normal\" or which==\"source\" else \"micro\")}_{s}.png'")
code=code.replace('detail_only=False',f'views={views!r};detail_only=False')
code=code.replace("'render_config.json'","'astex_structure_render_config.json'").replace('actual C10 corrected','actual C28 paid structural direct physical normal; raw S detail diagnostic separate')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
