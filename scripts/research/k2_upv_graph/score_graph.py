"""Evaluate already-emitted true images using project pinned DISTS, never a visual auto-verdict."""
import argparse,json
from PIL import Image
from graph_common import setup,WORK,REPORT,sha,write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();setup();restrict_cpu()
    results={}
    with dists_evaluator(device=a.device,cpu_threads=2) as m:
        for mi in (105,189):
            for variant in ('initial','revised'):
                case=WORK/f'mat{mi:03d}';name=f'mat{mi:03d}_{variant}';evidence=json.loads((case/f'{variant}_ab.json').read_text('utf-8'));scores=[]
                for item in evidence:
                    ref,rec=item['display_ref'],item['display_rec']
                    with Image.open(ref) as r,Image.open(rec) as s:
                        assert r.size==s.size==(1024,1024)
                        result=m.compare(r,s,view=item['view'],display_scale='Whole 1024x1024 matched display render of full native 2048x2048; no automatic model resize')
                        result.update(reference=ref,reconstruction=rec,reference_sha256=sha(ref),reconstruction_sha256=sha(rec));scores.append(result)
                    print(name,item['view'],result['score'],result['seconds'],flush=True)
                results[name]=assess_quality(dists_measurements=scores);write_json(REPORT/'dists_quality.json',results)

if __name__=='__main__':main()
