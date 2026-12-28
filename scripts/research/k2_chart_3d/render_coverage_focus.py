"""Reuse original C10 authored-TBN renderer, source-only focus on a real connected component."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[3];mi=int(sys.argv[sys.argv.index('--')+1])
W=ROOT/f'artifacts/tmp_probes/k2_chart_coverage_20261228/mat{mi}';R=ROOT/f'artifacts/gate_reports/k2_chart_coverage_20261228/mat{mi}'
inp=json.loads((R/'inputs.json').read_text('utf-8'));mid=inp['mesh'];v=json.loads((R/'focus_source_config.json').read_text('utf-8'))['view']
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf-8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/'artifacts/tmp_probes/k2_chart_coverage_20261228/mat{mi}';R=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/mat{mi}'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace('detail_only=False',f"views={{'focus':{v!r}}};detail_only=False")
code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
code=code.replace("else 'render_config.json'", "else 'render_config_focus.json'")
code=code.replace('actual C10 corrected','actual C11 corrected')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
