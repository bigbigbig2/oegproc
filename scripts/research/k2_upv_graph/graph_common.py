"""Isolated real source adapters for K2-UPV-G, reusing original K2-UPV source loader."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import canonical_source,restrict_cpu,sha,rgb8,save_ab,write_json
WORK=ROOT/'artifacts/tmp_probes/k2_upv_graph_20261228'
REPORT=ROOT/'artifacts/gate_reports/k2_upv_graph_20261228'
UP=ROOT/'open_source_refs/ShaderAgent'
BLENDER=WORK/'blender_portable/blender-4.5.3-windows-x64/blender.exe'
DOC='docs/research/20261228-k2-upv-open-graph-inversion.md'
PREREG='bd5193b';PREREG_SHA='bc423db474294f9b0157c4f313e84ccf51e46da97d9fc63caf5934cfe348054c'
AUTHOR='ee84ce7b0304873024e2178a78704884e0861659'
MATS=(105,189)

def setup():
    original=subprocess.check_output(['git','show',f'{PREREG}:{DOC}'],cwd=ROOT)
    if hashlib.sha256(original).hexdigest()!=PREREG_SHA or not (ROOT/DOC).read_bytes().startswith(original):raise RuntimeError('Protocol changed')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=UP,text=True).strip()!=AUTHOR:raise RuntimeError('ShaderAgent source revision changed')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=UP,text=True).strip():raise RuntimeError('ShaderAgent tracked source modified')
    WORK.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    (REPORT/'preregistered_protocol.md').write_bytes(original)
    sys.path.insert(0,str(UP/'src'))


def stats(a):
    axes=np.percentile(a,[0,5,25,50,75,95,100],axis=(0,1))
    return {'quantiles':[0,5,25,50,75,95,100],'values':axes.tolist(),'mean':np.mean(a,axis=(0,1),dtype=np.float64).tolist(),'std':np.std(a,axis=(0,1),dtype=np.float64).tolist()}


def prepare(mi):
    setup();restrict_cpu()
    scene,md,source=canonical_source(mi)
    out=WORK/f'mat{mi:03d}';out.mkdir(exist_ok=True)
    h,w=source['nx'].shape
    if (h,w)!=(2048,2048):raise ValueError('Native source dimensions changed')
    nx,ny=source['nx'],source['ny'];nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny))
    nor=np.stack([nx,ny,nz],axis=-1);nor/=np.maximum(np.linalg.norm(nor,axis=-1,keepdims=True),1e-8)
    panels={'basecolor':rgb8(source['albedo']),'normal_GL':rgb8(nor*.5+.5),'roughness':rgb8(source['rough']),'metallic':rgb8(source['metal'])}
    sheet=Image.new('RGB',(1048,1088),(25,25,25));draw=ImageDraw.Draw(sheet)
    for i,(name,p) in enumerate(panels.items()):
        im=Image.fromarray(p);im.save(out/f'{name}_source_native.png',compress_level=1)
        px=(i%2)*524+4;py=(i//2)*544+25
        draw.text((px,py-20),f'{mi}: {name}',fill='white')
        sheet.paste(im.convert('RGB').resize((512,512),Image.Resampling.LANCZOS),(px,py))
    sheet.save(out/'designer_source_panels.png')
    sources=[scene.base_dir/scene.gltf['images'][i]['uri'] for i in set(md['slots'].values())]
    meta={'material_index':mi,'material':md['name'],'native_wh':[w,h],
          'actual_source':[{'path':str(p),'sha256':sha(p)} for p in sources],
          'pbr_source_stats':{k:stats(v) for k,v in source.items()},
          'source_panel':str(out/'designer_source_panels.png'),'source_panel_sha256':sha(out/'designer_source_panels.png'),
          'design_input_scope':'Only actual source canonical maps and their source statistics; no Judge coordinates, masks or evaluated scores.'}
    write_json(out/'source_ledger.json',meta)
    print(mi,md['name'],source['albedo'].shape,flush=True)
    return out,meta

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('material',type=int,choices=MATS);a=p.parse_args();prepare(a.material)
