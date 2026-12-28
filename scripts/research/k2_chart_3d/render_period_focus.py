"""Reuse original same mesh shader and source component view, source/C13/C14 three arms."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[3];mi=int(sys.argv[sys.argv.index('--')+1]);R=ROOT/f'artifacts/gate_reports/k2_period_fold_20261228/mat{mi}'
mid=json.loads((R/'inputs.json').read_text('utf8'))['mesh'];v=json.loads((R/'focus_source_config.json').read_text('utf8'))['view']
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/'artifacts/tmp_probes/k2_period_fold_20261228/mat{mi}';R=ROOT/'artifacts/gate_reports/k2_period_fold_20261228/mat{mi}'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("('source','reconstruction')","('source','c13','reconstruction')")
code=code.replace('detail_only=False',f"views={{'focus':{v!r}}};detail_only=False")
code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
code=code.replace('actual C10 corrected','actual separate C13 and C14')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
