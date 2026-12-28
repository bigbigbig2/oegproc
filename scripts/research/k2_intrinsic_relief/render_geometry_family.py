"""C29 same original source authored TBN path with source-only actual geometry cameras."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[3];mi=int(sys.argv[sys.argv.index('--')+1])
W=ROOT/f'artifacts/tmp_probes/k2_geometry_family_20261229/mat{mi}'
R=ROOT/f'artifacts/gate_reports/k2_geometry_family_20261229/mat{mi}'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];views=json.loads((R/'views_source.json').read_text('utf8'))['views']
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/'artifacts/tmp_probes/k2_geometry_family_20261229/mat{mi}';R=ROOT/'artifacts/gate_reports/k2_geometry_family_20261229/mat{mi}'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace('detail_only=False',f'views={views!r};detail_only=False')
code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
code=code.replace('actual C10 corrected','actual C29 corrected')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
