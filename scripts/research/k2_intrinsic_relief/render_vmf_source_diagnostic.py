"""Raw diagnostic only, original C32 source moments, no actual material packet or fee credit."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3];R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat5/mesh_render'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];views=info['views']
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'","W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/mat5/mesh_render';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat5/mesh_render'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("('source','reconstruction')","('source','diag_vmf_mean','diag_vmf_compensated')",1).replace("for arm in ('source','reconstruction'):","for arm in ('diag_vmf_mean','diag_vmf_compensated'):")
code=code.replace("W/f'{which}_{s}.png'","W/f'{(which if which==\"source\" else (\"source\" if s==\"color\" or (which==\"diag_vmf_mean\" and s==\"arm\") else (\"diag_vmf_mean\" if s==\"normal\" else \"diag_vmf_compensated\")))}_{s}.png'")
code=code.replace('detail_only=False',f'views={views!r};detail_only=False').replace("'render_config.json'","'vmf_SOURCE_DIAGNOSTIC_ONLY_render_config.json'").replace('actual C10 corrected','RAW C32 SOURCE DIAGNOSTIC ONLY not actual compressed material')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
