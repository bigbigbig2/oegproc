"""Same untouched actual mesh source alpha/render configuration as prior V2 witness; only render new paid reconstruction."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3];R=ROOT/'artifacts/gate_reports/k2_leaf_pose_20261228/mesh_pose';mid=json.loads((R/'inputs.json').read_text('utf8'))['mesh'];src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'","W=ROOT/'artifacts/tmp_probes/k2_leaf_pose_20261228/mesh_pose';R=ROOT/'artifacts/gate_reports/k2_leaf_pose_20261228/mesh_pose'")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_foliage_mesh')
code=code.replace("lk.new(norm,p.inputs['Normal']);return m","lk.new(norm,p.inputs['Normal']);a=sep(tex('alpha',True))[0];lk.new(mathop('GREATER_THAN',a,.5),p.inputs['Alpha']);return m")
code=code.replace("scene.cycles.max_bounces=4;","scene.cycles.max_bounces=4;scene.cycles.transparent_max_bounces=16;").replace("target=(0,.16,.07)","target=(0,0,0)")
code=code.replace("for arm in ('source','reconstruction'):","for arm in ('reconstruction',):").replace("actual C10 corrected","actual C15 source pose paid foliage and explicit alpha MASK")
exec(compile(code,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
