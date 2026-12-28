"""Author DISTS on actual matched complete native-render display views. Independent visual review comes separately."""
import sys,json
from pathlib import Path
from PIL import Image
from adaptive_fields import ROOT,R,write_json,sha,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
restrict_cpu()
with dists_evaluator(device='cpu',cpu_threads=2) as model:
    for mi in sys.argv[1:]:
        rep=R/f'mat{mi}'; f=rep/'summary.json'; s=json.loads(f.read_text('utf-8')); records=[]
        for item in s['native_ab']:
            p1=Path(item['display_ref']);p2=Path(item['display_rec']);out=rep/f'{item["view"]}_AB_display.png'
            with Image.open(p1) as i,Image.open(p2) as j:
                assert i.size==j.size; w,h=i.size; sheet=Image.new('RGB',(w*2,h));sheet.paste(i,(0,0));sheet.paste(j,(w,0));sheet.save(out)
                r=model.compare(i,j,view=item['view'],display_scale=f'Whole matched {w}x{h} from complete native {item["native_wh"]} GGX views, explicit INTER_AREA scale')
            r.update(reference=str(p1),reconstruction=str(p2),reference_sha256=sha(p1),reconstruction_sha256=sha(p2));records.append(r);item['display_AB']=str(out);print(mi,item['view'],r['score'],flush=True)
        s['dists_quality']=assess_quality(dists_measurements=records);s['image_sha256']=[dict(path=str(p),sha256=sha(p)) for p in rep.glob('*.png')];write_json(f,s)
