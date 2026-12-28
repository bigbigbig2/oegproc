"""Score actual emitted views using the repository's pinned DISTS, not a resized default."""
from __future__ import annotations
import argparse,json
from PIL import Image
from common import REPORT,setup,write_json,sha,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args();setup();restrict_cpu()
    data={'A0':json.loads((REPORT/'a0_ab.json').read_text('utf-8')),
          'B1':json.loads((REPORT/'b1_ab.json').read_text('utf-8'))['evidence']}
    out={}
    with dists_evaluator(device=args.device,cpu_threads=2) as metric:
        for name,items in data.items():
            records=[]
            for item in items:
                ref,rec=item['display_ref'],item['display_rec']
                with Image.open(ref) as a,Image.open(rec) as b:
                    assert a.size==b.size==(1024,1024)
                    pair=Image.new('RGB',(1024,512))
                    pair.paste(a.resize((512,512),Image.Resampling.LANCZOS),(0,0))
                    pair.paste(b.resize((512,512),Image.Resampling.LANCZOS),(512,0))
                    preview=REPORT/f'{name.lower()}_{item["view"]}_preview_AB.png'
                    pair.save(preview)
                    score=metric.compare(a,b,view=item['view'],display_scale=f'Whole 1024x1024 observation from native {item["native_wh"]}; paired Lanczos display reduction')
                    score.update(reference=ref,reconstruction=rec,reference_sha256=sha(ref),reconstruction_sha256=sha(rec),small_preview=str(preview))
                records.append(score);print(name,item['view'],score['score'],flush=True)
            out[name]=assess_quality(dists_measurements=records)
            write_json(REPORT/'dists_quality.json',out)

if __name__=='__main__':main()
