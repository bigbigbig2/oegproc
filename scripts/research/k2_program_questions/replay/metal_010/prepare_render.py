from pathlib import Path
import sys,numpy as np,cv2,json
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_program_capacity_20261229/mat215_capacity10';R=ROOT/'artifacts/gate_reports/k2_program_capacity_20261229/mat215_capacity10'
sys.path[:0]=[str(ROOT/'scripts/research/k2_intrinsic_relief'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_chart_fields')]
from common import sha,write_json,restrict_cpu
from prepare_mesh import export
import chart_codec as c
restrict_cpu();cv2.setNumThreads(2)
u=np.load(W/'reconstructed_u8.npy',mmap_mode='r');paths=export(c.to_maps(u),W,'reconstruction')
BW=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat215';BR=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat215';refs={}
for mid in (485,486):
 d=BR/f'mesh{mid}';refs[str(mid)]=dict(mesh_sha=sha(BW/f'source_mesh{mid}.npz'),actual_source_views={v:sha(d/f'{v}_source.png') for v in ('ordinary','detail','challenge')})
write_json(R/'render_inputs.json',dict(actual_packet_sha=sha(W/'actual.oegmlp'),actual_native_nine_sha=sha(W/'reconstructed_u8.npy'),candidate_texture_sha=paths,actual_source_refs=refs))
p=ROOT/'scripts/research/k2_chart_3d/render_corrected.py';s=p.read_text('utf-8-sig')
a="ROOT=Path(__file__).resolve().parents[3];mi=int(sys.argv[-2]);mid=int(sys.argv[-1]);assert (mi,mid) in ((8,20),(215,485),(215,486));W=ROOT/f'artifacts/tmp_probes/k2_chart_3d_20261228/mat{mi}_scalar';R=ROOT/f'artifacts/gate_reports/k2_chart_3d_20261228/mat{mi}_scalar';BW=W.with_name(f'mat{mi}');BR=R.with_name(f'mat{mi}')"
b=f"ROOT=Path({str(ROOT)!r});mi=int(sys.argv[-2]);mid=int(sys.argv[-1]);assert (mi,mid) in ((215,485),(215,486));W=Path({str(W)!r});R=Path({str(R)!r});BW=Path({str(BW)!r});BR=Path({str(BR)!r})"
assert s.count(a)==1
(W/'render_metal.py').write_text(s.replace(a,b).replace('actual C10 corrected full decoded textures','actual paid Q1 complete source morphology program'),encoding='utf8')
