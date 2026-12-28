"""C11 render adapter: reuse original C10 actual authored-TBN shading; replace only selected source mesh/config and paths."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];mi=int(sys.argv[sys.argv.index('--')+1])
W=ROOT/f'artifacts/tmp_probes/k2_chart_coverage_20261228/mat{mi}'
R=ROOT/f'artifacts/gate_reports/k2_chart_coverage_20261228/mat{mi}'
inp=json.loads((R/'inputs.json').read_text('utf-8'));mid=inp['mesh']
# Fixed source-only geometry orientations, preserving whole-asset display and native close observation.
camera={246:((2.5,-2.4,1.2),(3.1,-.25,.6)),18:((1.4,-3,1.4),(.3,-3,1.2)),113:((2.5,-2.4,1.2),(3.1,-.25,.6)),51:((-2.6,-2.2,1.0),(-3.1,-.25,.6))}[mi]
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf-8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/'artifacts/tmp_probes/k2_chart_coverage_20261228/mat{mi}';R=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/mat{mi}'")
code=code.replace('mid=544;',f'mid={mid};')
code=code.replace("actual_Bistro_curtain_mesh","actual_Bistro_mesh")
code=code.replace("target=(0,.16,.07)",f"views['ordinary']['cam']={camera[0]!r};views['challenge']['cam']={camera[1]!r};target=(0,0,0)")
code=code.replace("cam=(3.1+target[0],-.25+target[1],.6+target[2])","cam=views['challenge']['cam']")
code=code.replace("actual C10 corrected","actual C11 corrected")
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
