"""Archive already frozen anonymous decisions only, no truth or execution.
Verify actual first return tokens, same source across arms, and actual paid
packet/hash. A max-token incomplete generation is preserved as a decision,
never turned into a candidate. No additional attempts or code correction.
"""
import argparse,hashlib,json,struct,zipfile,zlib
from pathlib import Path
import zstandard as zstd
from infer_actual_anonymous_proposal_pilot import IDS,INPUT_SHA,PLAN_SHA
ARMS=('base','matched','swapped')
def h(x):return hashlib.sha256(x).hexdigest()
def j(p):return json.loads(p.read_text('utf8'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,action='append',required=True);p.add_argument('--cases',nargs='+',choices=IDS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists() and len(set(a.cases))==len(a.cases)
    items=[];decisions=[]
    for case in a.cases:
        inputs=[]
        for arm in ARMS:
            dirs=[r.resolve()/arm/case for r in a.run if (r/arm/case/'actual_proposal_receipt.json').is_file()];assert len(dirs)==1,(case,arm,'requires one actual frozen first decision')
            d=dirs[0];r=j(d/'actual_proposal_receipt.json');i=j(d/'actual_input_receipt.json');t=j(d/'actual_generated_tokens.json')
            assert r['case']==case and r['arm']==arm and i['anonymous_id']==case and i['arm']==arm and i['source_archive_sha']==INPUT_SHA and i['actual_plan_sha']==PLAN_SHA
            assert r['actual_generated_tokens']==len(t['generated_ids']) and r['actual_complete_eos']==(t['finish_reason']=='eos')
            progress=[x for line in (d/'actual_generation_progress.jsonl').read_text('utf8').splitlines() if line for x in json.loads(line)['new_ids']];assert progress==t['generated_ids']
            assert i['actual_input_token_ids_sha'] and i['actual_pixel_values_sha'];inputs.append((i['source_observation_sha'],i['actual_input_token_ids_sha'],i['actual_pixel_values_sha']))
            route=r['actual_adapter_route'];assert route['lora_layers']==196 and (route['all_lora_disabled'] if arm=='base' else (not route['all_lora_disabled'] and route['active_adapters']==[arm]))
            if r['actual_complete_eos']:
                raw=(d/'candidate_unvalidated.py').read_bytes();b=(d/'candidate_research_packet_unvalidated.bin').read_bytes();f=r['actual_frozen_candidate']
                assert h(raw)==f['actual_code_sha'] and h(b)==f['actual_packet_sha'] and len(b)==f['actual_packet_bytes'] and len(raw)==f['actual_code_bytes']
                magic,native,rawlen,payloadlen,crc=struct.unpack('<8sIIII',b[:24]);assert magic==b'OEGVL001' and native==512 and rawlen==len(raw) and payloadlen==len(b)-24 and crc==zlib.crc32(raw)&0xffffffff
                assert zstd.ZstdDecompressor().decompress(b[24:])==raw
            else:assert r['actual_frozen_candidate'] is None and not (d/'candidate_research_packet_unvalidated.bin').exists()
            names=['actual_proposal_receipt.json','actual_input_receipt.json','actual_generated_tokens.json','actual_generation_progress.jsonl','raw_model_response.txt']
            if r['actual_complete_eos']:names+=['candidate_unvalidated.py','candidate_research_packet_unvalidated.bin']
            items.extend((f'{arm}/{case}/{n}',(d/n).read_bytes()) for n in names)
            decisions.append({'case':case,'arm':arm,'actual_complete_eos':r['actual_complete_eos'],'actual_generated_tokens':r['actual_generated_tokens'],'actual_packet':r['actual_frozen_candidate'],'actual_proposal_receipt_sha':h((d/'actual_proposal_receipt.json').read_bytes())})
        assert inputs[0]==inputs[1]==inputs[2],(case,'actual model input mismatch')
    mf=[{'path':k,'bytes':len(v),'sha256':h(v)} for k,v in items]
    with zipfile.ZipFile(a.out,'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in items:z.writestr(k,v)
        z.writestr('manifest.json',json.dumps({'status':'ACTUAL_FROZEN_SOURCE_ONLY_FIRST_DECISIONS','source_sha':INPUT_SHA,'actual_frozen_plan_sha':PLAN_SHA,'actual_decisions':decisions,'actual_files':mf,'scope':'All complete first returned source-only decisions for fixed cases; no truth, no validation/visual result. Incomplete max-token is a failed decision, not a paid candidate.'},indent=2))
    with zipfile.ZipFile(a.out) as z:assert z.testzip() is None
    print(json.dumps({'actual_cases':a.cases,'actual_decisions':len(decisions),'actual_eos_candidates':sum(x['actual_complete_eos'] for x in decisions),'archive_bytes':a.out.stat().st_size,'archive_sha256':h(a.out.read_bytes())},indent=2))
if __name__=='__main__':main()
