"""Exact former C10 real consumer script with output/input path-only adaptation."""
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'k2_chart_3d/render_corrected.py'
s=p.read_text('utf-8-sig')
old="W=ROOT/f'artifacts/tmp_probes/k2_chart_3d_20261228/mat{mi}_scalar';R=ROOT/f'artifacts/gate_reports/k2_chart_3d_20261228/mat{mi}_scalar';BW=W.with_name(f'mat{mi}');BR=R.with_name(f'mat{mi}')"
new="W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C33_pptbf';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C33_pptbf';BW=ROOT/f'artifacts/tmp_probes/k2_chart_3d_20261228/mat{mi}';BR=ROOT/f'artifacts/gate_reports/k2_chart_3d_20261228/mat{mi}'"
assert s.count(old)==1
exec(compile(s.replace(old,new).replace('actual C10 corrected full decoded textures','actual C33 complete decoded textures'),'C33_reused_render_corrected.py','exec'))
