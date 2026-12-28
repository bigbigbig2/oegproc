"""Use the pinned DISTS on exactly the two actual source-anchored rate witnesses."""
from pathlib import Path
import json,time
from PIL import Image
import numpy as np
from graph_common import REPORT,WORK,setup,sha,write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
from source_anchored_bronze import decode_region

def main():
    setup();restrict_cpu();r=REPORT/'source_anchored_bronze';s=json.loads((r/'summary.json').read_text('utf-8'));result={}
    with dists_evaluator(device='cpu',cpu_threads=2) as m:
        for name,row in s['streams'].items():
            scores=[]
            for item in row['native_ab']:
                ref,rec=item['display_ref'],item['display_rec']
                with Image.open(ref) as a,Image.open(rec) as b:
                    score=m.compare(a,b,view=item['view'],display_scale='Whole 1024x1024 matching display from real native 2048 square; no default resize')
                    score.update(reference=ref,reconstruction=rec,reference_sha256=sha(ref),reconstruction_sha256=sha(rec));scores.append(score)
                print(name,item['view'],score['score'],flush=True)
            rev={'verdict':'VISIBLE_DEGRADATION','scope':'Assistant visual review of matched full grazing planar previews: horizontal brushing returns and aligns physically; many authored independent curved scratch traces remain missing/fainter. Ordinary view is very dark and cannot establish equivalence. Not a blind human panel or overall product verdict.','evidence':[str(r/name/'grazing82_review_AB.png')]}
            result[name]=assess_quality(dists_measurements=scores,visual_review=rev)
            data=Path(row['packet']).read_bytes();start=time.perf_counter();sub,ids=decode_region(data,(504,504,288,288));elapsed=time.perf_counter()-start
            if 'actual_full_normal_decode_seconds' in row:row['actual_full_plus_local_normal_decode_seconds']=row.pop('actual_full_normal_decode_seconds')
            row['actual_one_local_288_normal_reference_decode_seconds']=elapsed;row['local_288_actual_events']=ids
            row['visual_review_sha256']=sha(r/name/'grazing82_review_AB.png')
    s['dists_quality']=result;write_json(r/'summary.json',s)
    print('DISTS source-anchored complete; bounded same-normal-decode parity recorded.',flush=True)

if __name__=='__main__':main()
