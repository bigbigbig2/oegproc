"""Archive actual frozen counted staged first decisions, no evaluator/truth access."""
import argparse,hashlib,json,struct,zipfile,zlib
from pathlib import Path
import zstandard as zs
from infer_actual_counted_three_arm import PLAN_SHA,INPUT_SHA,ALLPAIRS
H=lambda b:hashlib.sha256(b).hexdigest()
J=lambda o:json.dumps(o,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,action='append',required=True);p.add_argument('--schema',type=Path,required=True);p.add_argument('--cases',nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists() and len(set(a.cases))==len(a.cases)
    schema=a.schema.read_bytes();assert len(schema)==2509 and H(schema)=='eea14233a936af433a37429554083d215722a1213229f05fb73b7a36a2561832'
    items=[('shared_schema.oegir',schema)];decisions=[];states=[]
    for case in a.cases:
        fingerprints=[]
        for arm in ('base','matched','swapped'):
            assert f'{case}:{arm}' in ALLPAIRS
            matches=[r/arm/case for r in a.run if (r/arm/case/'actual_staged_proposal_receipt.json').is_file()];assert len(matches)==1,(case,arm)
            d=matches[0];rr=json.loads((d/'actual_staged_proposal_receipt.json').read_bytes());ac=rr['arm_context'];assert ac['anonymous_id']==case and ac['arm']==arm and ac['actual_source_archive_sha']==INPUT_SHA and ac['actual_plan_sha']==PLAN_SHA
            route=ac['actual_adapter_route'];assert route['lora_layers']==196 and route['all_lora_disabled']==(arm=='base') and route['active_adapters']==([] if arm=='base' else [arm])
            fingerprints.append(tuple(json.dumps(ac[k],sort_keys=True) for k in ('source_observation_sha','actual_source_image_sha','actual_initial_input_token_ids_sha','actual_initial_pixel_values_sha')))
            if (d/'count/actual_stage_input.json').is_file():assert json.loads((d/'count/actual_stage_input.json').read_bytes())['actual_prefill_token_ids_sha']==ac['actual_initial_input_token_ids_sha']
            value=0;completed=[]
            for st in rr['actual_stages']:
                k=st['stage'];x=d/k;ar=(x/'actual_generated_ids.json').read_bytes();assert H(ar)==st['actual_generated_ids_sha'];ids=json.loads(ar);assert len(ids)==st['actual_generated_count'];value+=len(ids)
                assert H((x/'raw_generated_text.txt').read_bytes())==st['actual_raw_text_sha'] and H((x/'stage_text.txt').read_bytes())==st['actual_emitted_text_sha']
                assert json.loads((x/'actual_returned_prefix_identity.json').read_bytes())['actual_returned_prefix_equal_input']
                if st['status']=='ACTUAL_COMPLETE_STRUCTURAL_STAGE':
                    assert st['official_independent_matcher_accepted_all_body_ids'] and st['official_structural_complete'];completed.append((x/'stage_text.txt').read_bytes())
            assert value==rr['actual_total_generated_tokens'] and len(completed)==rr['actual_completed_stage_count']
            if rr['status']=='ACTUAL_COMPLETE_GRAPH_FROZEN_UNVALIDATED_PHYSICS':
                assert len(completed)==4
                raw=completed[0]+b'\n['+completed[1]+b','+completed[2]+b','+completed[3]+b']'
                assert raw==(d/'actual_combined_counted_text.txt').read_bytes() and H(raw)==rr['actual_combined_text_sha']
                packet=(d/'candidate_research_packet_unvalidated.bin').read_bytes();graph=(d/'candidate_canonical_numeric.json').read_bytes();code=(d/'candidate_unvalidated.py').read_bytes();m,n,rl,cl,crc=struct.unpack('<8sIIII',packet[:24])
                assert m==b'OEGIR001' and n==512 and rl==len(graph) and cl==len(packet)-24 and crc==zlib.crc32(graph)&0xffffffff and zs.ZstdDecompressor().decompress(packet[24:])==graph
                assert H(packet)==rr['actual_packet_sha'] and len(packet)==rr['actual_packet_B'] and H(graph)==rr['actual_canonical_json_sha'] and H(code)==rr['actual_code_sha'] and rr['actual_shared_schema_B']==2509 and rr['schema_sha']==H(schema)
            else:assert not (d/'candidate_research_packet_unvalidated.bin').exists() and 'actual_packet_sha' not in rr
            for f in sorted(d.rglob('*')):
                if f.is_file():
                    b=f.read_bytes();items.append((f'{arm}/{case}/{f.relative_to(d).as_posix()}',b))
            decisions.append({'case':case,'arm':arm,'actual_status':rr['status'],'actual_completed_stages':rr['actual_completed_stage_count'],'actual_total_tokens':value,'actual_packet_sha':rr.get('actual_packet_sha'),'actual_packet_B':rr.get('actual_packet_B'),'actual_receipt_sha':H((d/'actual_staged_proposal_receipt.json').read_bytes())})
        assert fingerprints[0]==fingerprints[1]==fingerprints[2],(case,'actual source/input mismatch')
    manifest=[{'path':k,'bytes':len(b),'sha256':H(b)} for k,b in items]
    with zipfile.ZipFile(a.out,'w',zipfile.ZIP_DEFLATED) as z:
        for k,b in items:z.writestr(k,b)
        z.writestr('manifest.json',json.dumps({'status':'ACTUAL_FROZEN_COUNTED_STAGED_FIRST_DECISIONS','actual_plan_sha':PLAN_SHA,'actual_source_sha':INPUT_SHA,'actual_shared_schema_B':len(schema),'actual_shared_schema_sha':H(schema),'actual_decisions':decisions,'actual_files':manifest,'scope':'Real first source-only generated stages and paid canonical graph packets only. No hidden truth, repair, independent validation or visual acceptance result.'},indent=2))
    with zipfile.ZipFile(a.out) as z:assert z.testzip() is None
    print(json.dumps({'actual_cases':a.cases,'actual_decisions':len(decisions),'actual_paid_graphs':sum(x['actual_packet_B'] is not None for x in decisions),'archive_B':a.out.stat().st_size,'archive_sha256':H(a.out.read_bytes())},indent=2))
if __name__=='__main__':main()
