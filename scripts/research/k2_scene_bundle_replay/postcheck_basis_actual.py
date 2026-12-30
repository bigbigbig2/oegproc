"""Compare actual relocation receipts after execution; never imported by replay."""
import argparse, hashlib, json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)

def read_actual(path,expected_pack,n,with_page=False):
    log=[json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    require(len(log)==n+2+int(with_page),'Wrong receipt record count')
    begin,end=log[0],log[-1]
    require(begin['status']=='ACTUAL_RELOCATION_REPLAY_BEGIN' and begin['package_SHA']==expected_pack,'Wrong actual input')
    require(end['status']=='ACTUAL_RELOCATION_REPLAY_COMPLETE' and end['actual_materials']==n and end['actual_original_source_cache_or_external_artifact_read_attempts']==0 and end['python_optimize']==1,'Incomplete actual guarded replay')
    rows=log[1:1+n];require([r['material'] for r in rows]==begin['materials'],'Actual output ordering/identity differs from begin receipt')
    page=log[-2] if with_page else None
    if with_page:require(page['actual_page_material']==4 and page['actual_page_repeat_max']==0,'Incomplete actual page receipt')
    return begin,end,rows,page


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--representatives-log',type=Path,required=True)
    ap.add_argument('--remaining-log',type=Path,required=True)
    ap.add_argument('--historical-manifest',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    expected_pack='2473862b3a1625edc7db308a69e3c2ed1f671de940c5dbcc289910af5c3dd86e'
    expected_ref='e87919cb0d490ce4681c3c86a549444bb9db77396c71ead0ad30ad03e3068c73'
    require(sha(a.historical_manifest)==expected_ref,'Unexpected historical manifest')
    hist=json.loads(a.historical_manifest.read_text(encoding='utf-8-sig'));require(hist['actual_scene_pack_sha256']==expected_pack,'Wrong historical bundle')
    rep_begin,rep_end,reps,page=read_actual(a.representatives_log,expected_pack,3,True)
    begin,end,remaining,_=read_actual(a.remaining_log,expected_pack,202)
    require(rep_begin['materials']==[0,101,4],'Wrong fixed representative materials')
    require(rep_begin['runtime']==begin['runtime'] and rep_begin['package_B']==begin['package_B'],'Actual execution environment/package discrepancy')
    actual=reps+remaining;require(len(actual)==205 and len({r['material'] for r in actual})==205,'Incomplete or duplicate material receipts')
    expected={r['material']:r['candidate'] for r in hist['rows'] if r['candidate']['decoder'] in ('oeg_hbs_source_slot_v1','oeg_hbs_tiled_source_slot_v1')}
    require(set(expected)=={r['material'] for r in actual},'Actual basis family coverage mismatch')
    bad=[]
    for r in actual:
        q=expected[r['material']]
        if r['actual_native_shape']!=q['shape'] or r['decoder']!=q['decoder'] or q['dtype']!='uint8' or r['actual_native_code_SHA']!=q['native_code_sha256']:bad.append(r['material'])
    out=dict(status='ACTUAL_BASIS_RELOCATION_POSTCHECK',actual_package_SHA=expected_pack,actual_package_B=begin['package_B'],historical_manifest_SHA=expected_ref,representative_actual_log_SHA=sha(a.representatives_log),remaining_actual_log_SHA=sha(a.remaining_log),actual_count=len(actual),exact_historical_native_hash_match=len(actual)-len(bad),mismatch_materials=bad,actual_native_bytes=sum(r['actual_native_bytes'] for r in actual),actual_representative_guard=rep_end,actual_representative_page=page,actual_remaining_guard=end,runtime=begin['runtime'],scope='Independent source-free native M0 replay of two paid decoder families, no visual, target GPU, Mip/BC, or portable decoder claim.',rows=actual)
    require(not a.out.exists(),'Do not overwrite historical receipt');a.out.write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in out.items() if k!='rows'}));require(not bad,'Actual historical replay mismatch')
if __name__=='__main__':main()
