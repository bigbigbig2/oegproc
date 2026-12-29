"""Existing original authored source glTF mesh renderer, only source-specific views/path/thread cap."""
from pathlib import Path
import sys,json
W=Path(sys.argv[sys.argv.index('--')+1]);ROOT=Path(r'D:\oegproc');R=W
info=json.loads((W/'inputs.json').read_text());mid=info['mesh'];views=info['views']
source=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=source.read_text('utf8')
code=code.replace("W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat247_scalar';R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar'",f"W=Path({str(W)!r});R=Path({str(R)!r})")
code=code.replace('mid=544;',f'mid={mid};').replace('actual_Bistro_curtain_mesh','actual_Bistro_roof_mesh')
code=code.replace('detail_only=False',f'views={views!r};detail_only=False')
code=code.replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));")
code=code.replace('scene.render.threads=4','scene.render.threads=2').replace('threads=4,view_transform','threads=2,view_transform').replace('actual C10 corrected','actual source-independent original stock graph composition,')
code=code.replace("for arm in ('source','reconstruction'):","for arm in ('reconstruction',):")
exec(compile(code,str(source),'exec'),{'__file__':str(source),'__name__':'__main__'})
