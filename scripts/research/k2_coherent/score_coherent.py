"""Actual same-scale DISTS for finished C1; no automatic numerical quality gate."""
from pathlib import Path
import json,time
from PIL import Image
from coherent_bronze import R,setup,decode_region,sha,write_json
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
setup();s=json.loads((R/'summary.json').read_text('utf-8'));out={}
with dists_evaluator(device='cpu',cpu_threads=2) as m:
    for name,row in s['rates'].items():
        records=[]
        for item in row['native_ab']:
            a,b=item['display_ref'],item['display_rec']
            with Image.open(a) as x,Image.open(b) as y:
                rec=m.compare(x,y,view=item['view'],display_scale='Whole matched 1024x1024 native 2048 rendered observation (no automatic resize)')
                rec.update(reference=a,reconstruction=b,reference_sha256=sha(a),reconstruction_sha256=sha(b));records.append(rec)
            print(name,item['view'],rec['score'],flush=True)
        scope=('Source brush field recovered, lower rate still visibly omits many distinct curved marks in the grazing view.' if name=='lower' else 'Compared to LSD fragments, original coherent long curved scratch structures visibly return in their source locations at upper rate. Original scratches still stronger and more numerous than reconstruction; ordinary view cannot settle equivalence because dark metal. Significant improvement, scoped visible grazing appearance difference, not overall human certification.')
        review={'verdict':'VISIBLE_DEGRADATION','scope':scope+' Assistant observation of full matched previews; no threshold or exact-source pixel criterion.','evidence':[str(R/name/'grazing82_review_AB.png')]}
        out[name]=assess_quality(dists_measurements=records,visual_review=review)
        row['visual_review_sha256']=sha(R/name/'grazing82_review_AB.png')
        data=Path(row['packet']).read_bytes();assert len(data)==row['actual_bytes'] and sha(Path(row['packet']))==row['sha256']
s['dists_quality']=out;write_json(R/'summary.json',s);print('actual C1 DISTS completed')
