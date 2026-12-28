"""Actual source slot periodicity census; no candidate selection/optimization or quality gate."""
from pathlib import Path
import sys,json,collections,time
import numpy as np,cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv')]
from common import write_json,sha,restrict_cpu
from oegproc.gltf_io import UniversalGltfScene
from oegproc import paths
restrict_cpu();cv2.setNumThreads(2)
R=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228';OUT=ROOT/'artifacts/gate_reports/k2_period_audit_20261228';OUT.mkdir(exist_ok=True)
sc=UniversalGltfScene(paths.BISTRO_GLTF_PATH);B=json.loads((R/'scene_census.json').read_text('utf8'))
U={s['im_id']:s for m in B['materials'] for s in m['slots']}
# Highest unique slot expense 40, plus source period wood id145 (explicit observed).
ids=sorted(U,key=lambda i:-U[i]['bytes'])[:40];ids=sorted(set(ids+[145,143,147]),key=lambda i:-U[i]['bytes'])
def compare_axis(a,axis,shift):
    std=np.std(a,axis=(0,1),dtype=np.float64);vals=np.zeros(a.shape[2],np.float64);absval=np.zeros_like(vals);size=a.shape[0]*a.shape[1]
    h,w=a.shape[:2]
    for y in range(0,h,256):
        yy=np.arange(y,min(y+256,h));base=a[yy].astype(np.float32)
        if axis==0:other=a[(yy+shift)%h].astype(np.float32)
        else:other=np.roll(a[yy],-shift,axis=1).astype(np.float32)
        d=base-other;vals+=np.sum(d*d,axis=(0,1),dtype=np.float64);absval+=np.sum(np.abs(d),axis=(0,1),dtype=np.float64)
    stdvals=np.sqrt(vals/size);corr=np.where(std>1e-6,1-vals/(size*2*np.maximum(std,1e-6)**2),np.where(stdvals==0,1,0))
    return dict(correlation=corr.tolist(),rmse_codes=stdvals.tolist(),mae_codes=(absval/size).tolist(),source_channel_std=std.tolist(),variance_weighted_corr=float(1-vals.sum()/max(1,2*size*np.sum(std*std))))
rows=[]
for i in ids:
    s=U[i];p=sc.base_dir/sc.gltf['images'][i]['uri'];t=time.perf_counter()
    with Image.open(p) as im:a=np.array(im.convert('RGBA'),dtype=np.uint8)
    h,w=a.shape[:2]
    # Fast source-only coarse candidate; verify native true axis periods only when clear signal.
    ks=min(512,h,w);preview=cv2.resize(a,(ks,ks),interpolation=cv2.INTER_AREA);coarse={};full={}
    for axis,d in [(0,h),(1,w)]:
        for divisor in (2,4,8):
            if d%divisor or ks%divisor:continue
            test=compare_axis(preview,axis,ks//divisor);key=f'axis{axis}_div{divisor}';coarse[key]=test
            if test['variance_weighted_corr']>.70:
                full[key]=compare_axis(a,axis,d//divisor)
    row=dict(**s,native_wh=[w,h],source_sha256=sha(p),coarse_period_diagnostics=coarse,actual_native_candidate_diagnostics=full,seconds=time.perf_counter()-t)
    rows.append(row);print(i,s['bytes'],s['uri'],[(k,round(v['variance_weighted_corr'],4))for k,v in full.items()],flush=True)
    del a,preview
write_json(OUT/'summary.json',dict(unique_source_slots_examined=len(rows),slot_union_expense=sum(r['bytes'] for r in rows),baseline_scene_B=B['old_scene_B'],source_only_diagnostic=True,rows=rows,scope='Source periodicity descriptive. Real full native comparisons for candidates with coarse source-only signal; no pixel-equality product gate; no compression or eligibility claim. All slots counted once.'))
