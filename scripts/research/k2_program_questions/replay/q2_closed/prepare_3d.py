"""Export actual anonymous native maps and frozen independent candidate, unchanged source TBN physical semantics."""
from pathlib import Path
import sys,numpy as np
import blind_encode as b
import prepare_mesh as pm
for tag in sys.argv[1:]:
 p,a=b.load_obs(tag);out=b.W/tag;native=out/'independent_native_nine.npz'
 if not native.exists():native=out/'cpu_port_native_nine.npz'
 with np.load(native) as z:q={k:z[k] for k in b.KEYS}
 r=out/'actual_3d';r.mkdir(exist_ok=True)
 rows={'source':pm.export(a,r,'source'),'candidate':pm.export(q,r,'candidate')}
 b.write_json(r/'actual_inputs.json',dict(source_native_sha=b.sha(p),decoded_native_sha=b.sha(native),fixed_source_texture_exports=rows,scope='Existing exact canonical texture export path; same actual controlled 3D specimen for anonymous original graphs (no authored scene geometry available).'))
