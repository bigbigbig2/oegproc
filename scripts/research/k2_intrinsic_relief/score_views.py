"""Official frozen DISTS, actual native displayed flat and real mesh views; no threshold."""
from pathlib import Path
import sys,subprocess,json
from PIL import Image,ImageDraw
import codec
from common import sha,write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
R=codec.R;restrict_cpu()
def idle():
    try:
        v=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
        return int(v[0])<=12 and int(v[1])<2500
    except Exception:return False
def pair(model,a,b,view,scale):
    with Image.open(a) as im, Image.open(b) as rec: 
        assert im.size==rec.size
        d=model.compare(im,rec,view=view,display_scale=scale)
    return dict(d,source=str(a),reconstruction=str(b),source_sha256=sha(a),reconstruction_sha256=sha(b))
def sheet(paths,labels,out):
    ims=[Image.open(p) for p in paths];size=ims[0].size;assert all(i.size==size for i in ims);w,h=size
    canvas=Image.new('RGB',(w*len(ims),h+24),(18,20,24));d=ImageDraw.Draw(canvas)
    for i,(label,im) in enumerate(zip(labels,ims)):d.text((w*i+10,6),label,fill='white');canvas.paste(im,(i*w,24))
    canvas.save(out)
    for im in ims:im.close()
def main(micro=False):
    for mi in codec.IDS:
        rr=R/f'mat{mi}';mesh=rr/'mesh_render';data=json.loads((rr/'summary.json').read_text('utf8'))
        arms=['relief','direct']
        if micro:arms=['micro']
        if micro:
            n=json.loads((rr/'micro/summary.json').read_text('utf8'));data['arms']['micro']=n
            if not (mesh/'challenge_micro.png').is_file():continue
        device='cuda' if idle() else 'cpu';rows=[]
        with dists_evaluator(device=device,cpu_threads=2) as model:
            for arm in arms:
                for v in ('ordinary','grazing82'):
                    a=rr/arm/f'{v}_original_display.png';b=rr/arm/f'{v}_reconstruction_display.png'
                    q=pair(model,a,b,v,'Complete native authored render displayed at same fixed 1024-square scale (both equally downscaled); native PNG preserved')
                    rows.append(dict(material=mi,arm=arm,consumer='flat',**q));print('DISTS',mi,arm,'flat',v,q['score'],device,flush=True)
                for v in ('ordinary','detail','challenge'):
                    q=pair(model,mesh/f'{v}_source.png',mesh/f'{v}_{arm}.png',v,'Complete same original mesh, TBN and fixed Cycles 768-square render')
                    rows.append(dict(material=mi,arm=arm,consumer='actual source 3D',**q));print('DISTS',mi,arm,'mesh',v,q['score'],device,flush=True)
        if device=='cuda':
            import torch;torch.cuda.empty_cache()
        labels=['Original source']+[f"{a}: {data['arms'][a]['ledger']['actual_bytes']:,} B" for a in (['relief','direct','micro'] if micro else ['relief','direct'])]
        comparisons=['relief','direct','micro'] if micro else ['relief','direct']
        for v in ('ordinary','detail','challenge'):
            sheet([mesh/f'{v}_source.png']+[mesh/f'{v}_{a}.png' for a in comparisons],labels,mesh/f'{v}_AB{"4" if micro else "3"}.png')
        for v in ('ordinary','grazing82'):
            sheet([rr/'relief'/f'{v}_original_display.png']+[rr/a/f'{v}_reconstruction_display.png' for a in comparisons],labels,rr/f'{v}_flat_AB{"4" if micro else "3"}.png')
        write_json(rr/('scores_C19.json' if micro else 'scores_C18.json'),dict(dists_measurements=rows,quality_scope='Auxiliary uncalibrated perceptual score, no automated veto or pass, matched actual visual views'))
if __name__=='__main__':main('--micro' in sys.argv)
