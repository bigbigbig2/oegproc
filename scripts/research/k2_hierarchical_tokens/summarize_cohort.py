"""Verified actual native-rate results, plus clearly labelled same-size review overview."""
from pathlib import Path
import argparse,hashlib,json,math
from PIL import Image,ImageDraw
from prepare_bistro_eval import BASE,EVAL,GROUPS

SCENE_OLD=32601747;SCENE_TEXELS=1050988544
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def file(p):p=Path(p);return {'path':str(p),'bytes':p.stat().st_size,'sha':sha(p)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();assert not out.exists()
    prior=a.prior.resolve();ph=sha(prior);src=EVAL/'flat_cohort_receipt.json';co=read(src);assert co['actual_shared_prior_sha']==ph and co['completed_rate_cases']==14
    rows=[];seen=set()
    for name,mats,slots,old,hw in GROUPS:
        assert not set(slots)&seen;seen.update(slots);mi=mats[0];d=EVAL/str(mi);r=read(d/'actual_native_receipt.json');assert r['shared_prior_sha']==ph and r['actual_source_HWC']==[*hw,9]
        material={'label':name,'representative':mi,'native_hw':list(hw),'group_members':list(mats),'closed_original_slots':list(slots),'old_group_bytes_not_all_encoded':old,'rates':[]}
        for rate in (64,192):
            q=next(v for v in co['actual_rate_cases'] if v['material']==mi and v['rate']==rate);p=Path(q['actual_packet']);assert sha(p)==q['actual_packet_sha'] and p.stat().st_size==q['actual_bytes']
            for v in q['views']:
                for x in v['files'].values():assert sha(x['path'])==x['sha']
            material['rates'].append(q)
        rows.append(material)
    texels=sum(math.prod(x['native_hw']) for x in rows);whole=[]
    for rate in (64,192):
        total=sum(next(q['actual_bytes'] for q in m['rates'] if q['rate']==rate) for m in rows)
        whole.append(dict(rate=rate,actual_representative_private_bytes=total,actual_native_texels=texels,private_bpp=8*total/texels,whole_prior_B=prior.stat().st_size,cohort_if_whole_prior_charged_bpp=8*(total+prior.stat().st_size)/texels))
    out.mkdir(parents=True);sheets=[]
    # Overview only: each cell retains full material aspect ratio and is
    # displayed at exactly the same 512 maximum edge for all three arms.
    # Full native and explicit 1024 image files remain the actual evidence.
    cell=512;gap=10;head=36;row_h=cell+42+gap
    for view in ('ordinary','grazing82'):
        im=Image.new('RGB',(gap+3*(cell+gap),head+len(rows)*row_h),(20,22,26));dr=ImageDraw.Draw(im)
        dr.text((10,10),f'{view} / Overview 512px max edge only; full native A/B in each recorded path.',fill='white')
        for iy,m in enumerate(rows):
            v0=next(r for r in m['rates'][0]['views'] if r['view']==view);v1=next(r for r in m['rates'][1]['views'] if r['view']==view)
            arms=[(v0['files']['display_ref']['path'],'A original source'),(v0['files']['display_rec']['path'],f"B1 {m['rates'][0]['actual_bytes']}B / {m['rates'][0]['actual_bpp']:.5f} bpp"),(v1['files']['display_rec']['path'],f"B2 {m['rates'][1]['actual_bytes']}B / {m['rates'][1]['actual_bpp']:.5f} bpp")]
            y=head+iy*row_h;dr.text((gap,y),f"mat{m['representative']} {m['label']} {m['native_hw'][1]}x{m['native_hw'][0]}",fill='white')
            for ix,(f,label) in enumerate(arms):
                x=gap+ix*(cell+gap);dr.text((x,y+19),label,fill='white');pic=Image.open(f).convert('RGB');pic.thumbnail((cell,cell),Image.Resampling.LANCZOS);im.paste(pic,(x+(cell-pic.width)//2,y+40+(cell-pic.height)//2))
        p=out/f'{view}_overview_512.png';im.save(p);sheets.append(file(p))
    rec=dict(status='ACTUAL_M0_FLAT_COHORT_NO_VISUAL_ACCEPTANCE',actual_source_receipt=file(src),actual_prior=file(prior),actual_representatives=len(rows),actual_paid_rate_cases=14,actual_rep_native_texels=texels,actual_source_closed_old_group_bytes=sum(m['old_group_bytes_not_all_encoded'] for m in rows),actual_source_closed_group_members=sum(len(m['group_members']) for m in rows),missing_unencoded_aliases=[m for x in rows for m in x['group_members'][1:]],scene_old_bytes=SCENE_OLD,scene_native_texels=SCENE_TEXELS,scene_target_bytes=[math.floor(SCENE_TEXELS*q/8) for q in (.025,.05)],scene_prior_amortized_bpp=8*prior.stat().st_size/SCENE_TEXELS,actual_product_accepted_savings_B=0,rows=rows,actual_aggregate=whole,overview_sheets=sheets,scope='Real native nine-channel M0 packets only (no Mip, BC, scene integration, product performance or visual acceptance). Group source coverage is conditional; representative-only results must not remove alias group original cost. Overview is a navigation aid, not a quality test.')
    p=out/'actual_m0_cohort.json';p.write_text(json.dumps(rec,indent=2,ensure_ascii=False)+'\n','utf8');print('ACTUAL_COHORT_SUMMARY',p,sha(p),flush=True)
if __name__=='__main__':main()
