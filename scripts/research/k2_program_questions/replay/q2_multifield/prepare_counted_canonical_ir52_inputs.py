"""Actual counted canonical semantic IR training inputs, source-only frozen plan.
Original authentic 52 source images and statistics, exact paid canonical IR.
No heldout source, original source label changes, model or GPU here.
"""
import argparse,hashlib,json,struct,sys,zipfile,zlib
from pathlib import Path
from prepare_common_label_training_sample import sha,dump
import zstandard as zs
PLAN_SHA='3a44f08333af6e3913d6d6a7b0d7bc8bd4c70189a7de5815fbed3640faeb8896'
ARCHIVE_SHA='966a1c3d835e8bb4552762e560ee3ebbc685081ea2f5ce48745b8d7576614b23'
TOKENIZER_SHA='a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7'
INSTRUCTION=('Infer a procedural PBR material from the observed native physical maps. '
 'Output two JSON values only on separate lines: [node_count,edge_count,param_count] then [nodes,edges,params]. '
 'nodes is a list of Blender shader node type names, with no variable names. '
 'Each edge is [source node index,output socket index,destination node index,input socket index]. '
 'Each parameter is [node index,operation,property path string,literal]. '
 'Zero-based indices. Operation 0 assigns a literal; 1 invokes an allowed pure node method with a literal list of arguments. '
 'Tuples use {"t":[...]}. Counts must equal array lengths. No external assets or executable strings. '
 'Preserve authored shapes, motifs, distribution, and distinct correlated physical responses; no absent map invention. ')
def H(b):return hashlib.sha256(b).hexdigest()
def J(o):return json.dumps(o,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
def unpack(b,magic):
    m,n,rl,cl,crc=struct.unpack('<8sIIII',b[:24]);raw=zs.ZstdDecompressor().decompress(b[24:]);assert m==magic and n==512 and len(b)==24+cl and len(raw)==rl and zlib.crc32(raw)&0xffffffff==crc
    return raw
def main():
    p=argparse.ArgumentParser()
    for k in ('plan','ir','deps','tokenizer','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();assert sha(a.plan)==PLAN_SHA and sha(a.ir)==ARCHIVE_SHA and sha(a.tokenizer)==TOKENIZER_SHA and not a.out.exists()
    sys.path.insert(0,str(a.deps.resolve()));from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(a.tokenizer));plan=json.loads(a.plan.read_bytes());assert plan['actual_training_examples_per_arm']==52;source=Path(plan['actual_data_path']).resolve();dest=a.out.resolve();dest.mkdir();rows=[]
    assert sha(source/'actual_train_only_prepared_index.json')==plan['actual_train_index_sha']
    ix=json.loads((source/'actual_train_only_prepared_index.json').read_bytes());assert ix['status']=='ACTUAL_TRAIN_ONLY_SOURCE_INPUTS' and ix['frozen_split_sha']==plan['frozen_root_split_sha']
    orig={r['name']:r for r in ix['actual_records']}
    with zipfile.ZipFile(a.ir) as z:
        assert z.testzip() is None
        schema_packet=z.read('shared_schema.oegir');schema=json.loads(unpack(schema_packet,b'OEGIRS01'));types=schema['types'];paths=schema['paths'];tp={v:i for i,v in enumerate(types)};pa={v:i for i,v in enumerate(paths)}
        receipt=json.loads(z.read('canonical_counted/receipt.json'));assert receipt['status']=='ACTUAL_COUNTED_CANONICAL_ALPHA_IR52' and receipt['actual_roundtrips']==52 and H(schema_packet)==receipt['schema_sha']
        rr={r['name']:r for r in receipt['rows']};assert set(rr)==set(plan['samples'])
        (dest/'shared_schema.oegir').write_bytes(schema_packet);(dest/'instruction.txt').write_bytes(INSTRUCTION.encode())
        for name in plan['exact_optimizer_order']:
            rec=plan['samples'][name];r=rr[name];assert r['original_source_sha']==rec['code_sha']==orig[name]['code_sha'] and r['exact_alpha_normalized_AST'] and r['counted_sender_fully_reversible']
            d='canonical_counted/roots/'+name+'/';packet=z.read(d+'canonical_packet.oegir');graph=z.read(d+'canonical_graph.json');labelbytes=z.read(d+'counted_semantic_sender.txt')
            assert H(packet)==r['canonical_packet_sha'] and H(graph)==r['canonical_graph_sha'] and unpack(packet,b'OEGIR001')==graph and H(labelbytes)==r['sender_text_sha'] and len(packet)==r['canonical_numeric_packet_B']
            l=labelbytes.decode('utf8').splitlines();assert len(l)==2
            counts=json.loads(l[0]);nodes,edges,params=json.loads(l[1]);assert counts==[len(nodes),len(edges),len(params)]==[r['nodes'],r['edges'],r['params']]
            reverse=[[[tp[t],f'n{i}'] for i,t in enumerate(nodes)],edges,[[i,op,pa[path],v] for i,op,path,v in params]]
            assert J(reverse)==graph
            f=(source/rec['sample_json']).resolve();assert f.is_relative_to(source) and sha(f)==rec['sample_sha']==orig[name]['sample_sha']
            src=json.loads(f.read_bytes());assert src['actual_source_label_sha']==rec['code_sha'] and src['actual_source_native_sha']==rec['native_sha']
            old=src['prompt'][0]['content'][-1]['text'];pos=old.find('Native512x512,');assert pos>=0;q=src['prompt'][0]['content'][:-1];assert all(x=={'type':'image'} for x in q)
            text=INSTRUCTION+old[pos:]
            for im in src['images']:
                ip=Path(im['path']).resolve();assert ip.is_relative_to(source) and sha(ip)==im['sha256']
            label=labelbytes.decode('utf8');labelsha=H(labelbytes);s=dest/name;s.mkdir()
            sub={'scope':'Actual train-only source observations with exact canonical counted semantic label; original source immutable; not a learned result.','actual_source_label_sha':labelsha,'actual_source_native_sha':rec['native_sha'],'actual_original_label_sha':rec['code_sha'],'actual_original_sample_sha':rec['sample_sha'],'actual_target_counts':counts,'actual_canonical_packet_sha':H(packet),'actual_canonical_graph_sha':H(graph),'images':src['images'],'source_observations':src['source_observations'],'prompt':[{'role':'user','content':q+[{'type':'text','text':text}]}],'completion':[{'role':'assistant','content':[{'type':'text','text':label}]}]}
            dump(s/'training_sample.json',sub)
            target_tokens=len(tok.encode(label+'<|im_end|>\n',add_special_tokens=False).ids);assert target_tokens==r['sender_completion_tokens']
            delta=len(tok.encode(text,add_special_tokens=False).ids)-len(tok.encode(old,add_special_tokens=False).ids);estimated=rec['tokens']['masked_prompt_tokens']+delta+target_tokens
            rows.append({'name':name,'root':rec['root'],'seed':rec['seed'],'original_code_sha':rec['code_sha'],'source_native_sha':rec['native_sha'],'original_sample_sha':rec['sample_sha'],'canonical_packet_sha':H(packet),'canonical_packet_B':len(packet),'counts':counts,'label_sha':labelsha,'sample_sha':sha(s/'training_sample.json'),'sample_json':str((s/'training_sample.json').relative_to(dest)),'complete_target_tokens':target_tokens,'original_complete_target_tokens':rec['tokens']['complete_target_tokens'],'estimated_full_input_tokens':estimated,'original_actual_full_input_tokens':rec['tokens']['total_tokens'],'raw_prompt_delta_tokens':delta})
            print('ACTUAL_COUNTED_SOURCE',name,counts,target_tokens,flush=True)
    result={'status':'ACTUAL_COUNTED_CANONICAL_IR52_SOURCE_INPUTS_NO_TRAIN','original_plan_sha':PLAN_SHA,'original_frozen_root_split_sha':plan['frozen_root_split_sha'],'original_train_index_sha':plan['actual_train_index_sha'],'actual_source_root':str(source),'canonical_archive_sha':ARCHIVE_SHA,'schema_packet_sha':H(schema_packet),'instruction_sha':H(INSTRUCTION.encode()),'actual_count':len(rows),'actual_target_tokens':sum(r['complete_target_tokens'] for r in rows),'actual_original_target_tokens':sum(r['original_complete_target_tokens'] for r in rows),'estimated_full_input_tokens_total':sum(r['estimated_full_input_tokens'] for r in rows),'estimated_full_input_tokens_max':max(r['estimated_full_input_tokens'] for r in rows),'actual_original_full_input_tokens_total':sum(r['original_actual_full_input_tokens'] for r in rows),'rows':rows,'scope':'Exact 52 source maps/observations and true canonical counted source label packets; estimated full input length until real official multimodal collator. No new learning or evaluation.'}
    assert result['actual_count']==52 and result['actual_target_tokens']==50092
    dump(dest/'actual_counted_preparation_receipt.json',result);print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
if __name__=='__main__':main()

