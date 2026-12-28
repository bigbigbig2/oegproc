"""C29 existing corrected chart codec on all users of three closed original source families."""
from pathlib import Path
import gc,hashlib,inspect,json,subprocess,sys,traceback
import numpy as np
import codec as cc
import chart_coverage as cv
from common import sha,write_json,restrict_cpu
from prepare_mesh import views_for
restrict_cpu()
ROOT=cc.ROOT
W=ROOT/'artifacts/tmp_probes/k2_geometry_family_20261229';R=ROOT/'artifacts/gate_reports/k2_geometry_family_20261229'
REG='04cd628';IDS=(111,191,192,75,78);BUDGET={111:104857,75:52428,78:52429,191:13107,192:13107}
FAMILIES={'awning':(111,), 'cloths':(191,192),'building':(75,78)}
CENSUS=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json'
def setup():
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{cc.audit.DOC}'],cwd=ROOT)
    assert (ROOT/cc.audit.DOC).read_bytes().startswith(old)
    assert cv.c.sha(cv.c.CJ)=='20b49ec4a017e0ad02f44606aed488dc5f98a996ff3cbbd23ab8032fae748d97'
    assert cv.c.sha(cv.c.DJ)=='81795e834bad0c17db5d707fde1f72520834b36788ea46b54269f3469bc85a5c'
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(old)
    mats={m['mat']:m for m in json.loads(CENSUS.read_text('utf8'))['materials']}
    return mats
def source_hashes(mi):
    original=cv.c.canonical_source
    def read(i):
        sc,md,s=original(i);assert i==mi
        out={}
        for k,v in s.items():
            a=np.ascontiguousarray(v)
            out[k]=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(memoryview(a)).hexdigest())
        r=R/f'mat{mi}';r.mkdir(exist_ok=True)
        write_json(r/'actual_canonical_source_hashes.json',out)
        return sc,md,s
    return original,read
def run_one(mi,mat):
    r=R/f'mat{mi}';w=W/f'mat{mi}';r.mkdir(exist_ok=True);w.mkdir(exist_ok=True)
    if (r/'summary.json').exists():return
    if (r/'failed.json').exists():return
    code=inspect.getsource(cv.run)
    needle='budget=math.floor(h*w*.05/8)'
    assert code.count(needle)==1
    code=code.replace(needle,'budget=ACTUAL_GROUP_ALLOCATION[mi]')
    ns=dict(cv.__dict__,W=W,R=R,ACTUAL_GROUP_ALLOCATION=BUDGET)
    exec(compile(code,'actual_chart_coverage_budget_adapter','exec'),ns)
    original,read=source_hashes(mi);cv.c.canonical_source=read
    try:
        ns['run'](mi,mat)
    finally:
        cv.c.canonical_source=original
    if (r/'inputs.json').is_file():
        a=np.load(next(w.glob('source_mesh*.npz')))
        config=views_for(a);views=config['views'];detail=views['detail']
        target=np.array(detail.get('target',[0,0,0]));cam=np.array(detail['cam']);delta=cam-target
        axis=np.cross(delta,[0.,0.,1.])
        if np.linalg.norm(axis)<.001:axis=np.cross(delta,[1.,0.,0.])
        axis/=np.linalg.norm(axis)
        views['challenge']=dict(detail,key=(target+delta*.32+2.3*axis).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25)
        write_json(r/'views_source.json',config)
def collect(mats):
    result=[]
    for name,ids in FAMILIES.items():
        slots={s['im_id']:s for i in ids for s in mats[i]['slots']}
        assert all(set(s['referencing_materials'])<=set(ids) for s in slots.values())
        groupold=sum(s['bytes'] for s in slots.values())
        packets=[];eligible=True
        for i in ids:
            p=R/f'mat{i}/summary.json'
            if not p.exists():
                eligible=False;packets.append(dict(material=i,status='NO_COMPLETE_ACTUAL_PACKET'));continue
            d=json.loads(p.read_text('utf8'))
            if d['status']!='ACTUAL_CORRECTED_CHART_CANDIDATE_NOT_CERTIFIED':
                eligible=False;packets.append(dict(material=i,status=d['status']));continue
            packets.append(dict(material=i,status=d['status'],actual_B=d['ledger']['actual_bytes'],sha256=d['ledger']['sha256']))
        src=[]
        for i in ids:
            p=R/f'mat{i}/actual_canonical_source_hashes.json'
            src.append(json.loads(p.read_text('utf8')) if p.exists() else None)
        exact={}
        if len(ids)==2 and all(src):
            exact={k:src[0][k]['sha256']==src[1][k]['sha256'] for k in src[0]}
        den=int(np.prod(mats[ids[0]]['native_hw']))
        total=sum(p.get('actual_B',0) for p in packets)
        result.append(dict(family=name,all_users=list(ids),actual_unique_old_B=groupold,slot_ids=sorted(slots),conservative_unique_source_texels=den,group_reference_B=sum(BUDGET[i] for i in ids),actual_complete_family_B=total if eligible else None,actual_group_bpp=total*8/den if eligible else None,conditional_max_storage_difference_B=groupold-total if eligible else None,actual_packets=packets,canonical_source_exact_identity=exact,scope='All original slot references covered only if complete group. No visual/product acceptance, no storage credit until independently judged.'))
    write_json(R/'families.json',dict(old_reference_B=sum(x['actual_unique_old_B'] for x in result),actual_families=result,all_groups_actual_budget_if_complete_B=sum(BUDGET.values()),whole_scene_target_unchanged=True))
    print('C29_CLOSED_GROUPS',result,flush=True)
def main():
    mats=setup()
    for i in IDS:
        try:run_one(i,mats[i])
        except Exception as exc:
            r=R/f'mat{i}';r.mkdir(exist_ok=True)
            write_json(r/'failed.json',dict(status='ACTUAL_SOURCE_OR_DECODE_FAILURE',error=repr(exc),trace=traceback.format_exc(),scope='Preserve all actual packets/input receipts; not product or family success.'))
            print('C29_SOURCE_FAILURE',i,repr(exc),flush=True)
        gc.collect();collect(mats)
if __name__=='__main__':main()
