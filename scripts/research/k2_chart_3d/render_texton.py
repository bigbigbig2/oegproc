"""Reuse unchanged authored TBN material shader for C13 actual source meshes."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[3];mi=int(sys.argv[sys.argv.index('--')+1]);R=ROOT/f'artifacts/gate_reports/k2_texton_20261228/mat{mi}'
mid=json.loads((R/'inputs.json').read_text('utf8'))['mesh'];src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/'artifacts/tmp_probes/k2_texton_20261228/mat{mi}';R=ROOT/'artifacts/gate_reports/k2_texton_20261228/mat{mi}'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("target=(0,.16,.07)","target=(0,0,0)").replace("detail_only=False","views={'ordinary':views['ordinary'],'detail':views['detail']};detail_only=False")
code=code.replace("actual C10 corrected","actual C13 texton")
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
