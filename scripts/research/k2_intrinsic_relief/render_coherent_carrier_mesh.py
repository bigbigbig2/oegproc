"""C31 complete real source original authored-TBN source vs two actual paid material arms."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[3];mi=int(sys.argv[sys.argv.index('--')+1])
R=ROOT/f'artifacts/gate_reports/k2_intrinsic_relief_20261228/C31_coherent_carriers/mat{mi}/mesh_render'
info=json.loads((R/'inputs.json').read_text('utf8'));mid=info['mesh'];views=info['views']
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C31_coherent_carriers/mat{mi}/mesh_render';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C31_coherent_carriers/mat{mi}/mesh_render'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_mesh')
code=code.replace("('source','reconstruction')","('source','control','harmonic')").replace('detail_only=False',f'views={views!r};detail_only=False')
code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
code=code.replace('actual C10 corrected','actual C31 true original direct wavelet and source harmonic carriers')
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
