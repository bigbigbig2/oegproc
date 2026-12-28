"""C32c exact original real source TBN and source cameras, actual paid material only."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[3];mi=int(sys.argv[sys.argv.index('--')+1]);R=ROOT/f'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat{mi}/mesh_render'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];views=info['views']
if mi==105:views.update(json.loads((R/'focus_render_config.json').read_text('utf8'))['camera_views'])
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/mat{mi}/mesh_render';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/mat{mi}/mesh_render'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("('source','reconstruction')","('source','effective_mean')",1).replace("for arm in ('source','reconstruction'):","for arm in ('effective_mean',):").replace('detail_only=False',f'views={views!r};detail_only=False')
if mi!=5:code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
code=code.replace("'render_config.json'","'effective_mean_render_config.json'").replace('actual C10 corrected','actual C32c paid factor4 effective normal mean')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
