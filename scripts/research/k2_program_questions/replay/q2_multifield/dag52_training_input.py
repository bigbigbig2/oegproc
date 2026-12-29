"""Strict actual SAME52 DAG plan + official collator evidence reader. No model/training implementation.
Used only by the mechanically adapted, actual original trained chain.
"""
import hashlib,json
from pathlib import Path
DAG_PLAN_SHA='5f86a170faa67ae9ae22ef86fb8fb668f959bfba112c846ae6fd7f5d7a2ef7fd'
DAG_COLLATOR_SHA='f645e9ff842f1e9f3dc3175a2033f1dc3a7a96f5b8d1b5d93e15d27ab5b0c7f6'
OLD_COUNTED_PLAN_SHA='3df5a4c213980855986c6f074b542dd8073b0f264bfd351e849a46d7fcea1106'
DAG_SCHEMA_SHA='eea14233a936af433a37429554083d215722a1213229f05fb73b7a36a2561832'
DAG_ARCHIVE_EXPECTED='ab6b100755c4e2787b360f3c0f5b6ebb7c2f82e8f3bbbe7b533df5524df7905b'
DAG_ARCHIVE_COMBINED='08ef8bdae2a88ce4101d6605451ca0488b4d201da6089ef381caaf5f8f4603f2'
NATIVE_ARCHIVE_EXPECTED='b9629500e661bccc8e7091b15170dfe50a0d235c21df0adb7efc36e33da37593'
NATIVE_MANIFEST_EXPECTED='4c00de28110ba1681307b5aa941d4753632f1db465d9fed46436d86b0945ed3b'
DAG_STATUS='ACTUAL_FROZEN_DAG52_SOURCE_OBSERVATION_ADAPTER'
DAG_ARMS=('matched_compact','matched_full','root_swapped_full')

def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def beneath(root,relative):
    p=(root/relative).resolve();assert p.is_relative_to(root) and p.is_file();return p

def mode(arm):assert arm in DAG_ARMS;return 'compact' if arm=='matched_compact' else 'full'
def source_for(plan,arm,target):return plan['source_swaps'][target] if arm=='root_swapped_full' else target

def read_dag_plan(path,collator_path,collator_sha,BASE,read_original_plan):
    path=path.resolve();collator_path=Path(collator_path).resolve();BASE=BASE.resolve();assert path.is_relative_to(BASE) and collator_path.is_relative_to(BASE) and sha(path)==DAG_PLAN_SHA and sha(collator_path)==collator_sha==DAG_COLLATOR_SHA
    data=load(path);assert data['status']==DAG_STATUS and data['old_frozen_plan_sha']==OLD_COUNTED_PLAN_SHA and data['actual_schema_sha']==DAG_SCHEMA_SHA
    root=Path(data['actual_data_path']).resolve();assert path.parent==root and root.is_relative_to(BASE) and root.is_dir()
    oldpath=BASE/'qwen2b_counted_canonical_frozen52.json';assert sha(oldpath)==OLD_COUNTED_PLAN_SHA;old,oldroot=read_original_plan(oldpath);compact_image_root=Path(old['actual_source_image_root']).resolve();assert compact_image_root.is_relative_to(BASE)
    for k in ('actual_root_count','actual_training_examples_per_arm','fixed_seed','exact_optimizer_order','source_swaps','learning_rate','lora_r','lora_alpha','epochs_this_comparison'):assert data[k]==old[k]
    samples=data['samples'];order=data['exact_optimizer_order'];swaps=data['source_swaps'];assert len(order)==len(set(order))==52 and set(samples)==set(order)==set(swaps)==set(swaps.values())==set(old['samples']);assert all(samples[k]['root']!=samples[swaps[k]]['root'] for k in order)
    ar=load(root/'actual_archive_qualification.json');assert ar['status']=='ACTUAL_ARCHIVE_SOURCE_AND_DAG_HASH_QUALIFICATION' and ar['full_png_verified']==141 and ar['graph_target_hashes_verified']==52 and ar['schema_sha']==DAG_SCHEMA_SHA
    assert data['actual_dag_archive_sha']==ar['actual_dag_archive_sha'] and data['actual_dag_archive_sha'] in (DAG_ARCHIVE_EXPECTED,DAG_ARCHIVE_COMBINED) and data['expected_original_dag_archive_sha']==DAG_ARCHIVE_EXPECTED
    assert data['expected_original_native_archive_sha']==NATIVE_ARCHIVE_EXPECTED and data['expected_original_native_manifest_sha']==NATIVE_MANIFEST_EXPECTED
    for key in ('actual_native_archive_sha','actual_native_manifest_sha','actual_recreate_receipt_sha','native_source_mode','dag_source_mode'):assert data[key]==ar[key]
    if data['native_source_mode']=='verified_local_recreated_directory':assert data['actual_native_archive_sha'] is None and isinstance(data['actual_recreate_receipt_sha'],str) and len(data['actual_recreate_receipt_sha'])==64
    else:assert data['native_source_mode']=='original_archive' and data['actual_native_archive_sha']==NATIVE_ARCHIVE_EXPECTED and data['actual_native_manifest_sha']==NATIVE_MANIFEST_EXPECTED
    assert sha(root/'shared_schema.oegir')==DAG_SCHEMA_SHA
    for name,r in samples.items():
        o=old['samples'][name];assert r['name']==name and r['root']==o['root'] and r['seed']==o['seed'] and r['native_sha']==o['native_sha'] and r['original_code_sha']==o['original_source_code_sha'] and r['old_sample_sha']==o['sample_sha']
        assert sha(beneath(root,r['target_relative']))==r['code_sha'] and sha(root/name/'target_graph.oegir')==r['graph_packet_sha'] and sha(root/name/'target_decoded.py')==r['decoded_code_sha']
        c=load(beneath(root,r['source_compact_relative']));f=load(beneath(root,r['source_full_relative']));assert sha(beneath(root,r['source_compact_relative']))==r['source_compact_sha'] and sha(beneath(root,r['source_full_relative']))==r['source_full_sha']
        assert c['actual_source_native_sha']==f['actual_source_native_sha']==r['native_sha'];assert c['source_observations']==f['source_observations'];assert c['source_mode']=='compact' and f['source_mode']=='full';assert len(c['images'])==r['compact_image_count'] and len(f['images'])==r['full_image_count'] and f['images'][:len(c['images'])]==c['images']
        assert [v['property'] for v in f['images'][len(c['images']):]]==r['native_fields'] and [v['sha256'] for v in f['images'][len(c['images']):]]==r['native_png_sha'] and [v['raw_RGB_sha256'] for v in f['images'][len(c['images']):]]==r['native_rgb_sha']
        for key,obs in [('compact',c),('full',f)]:
            assert all(k not in obs for k in ('completion','actual_source_label_sha','actual_target_counts','actual_canonical_packet_sha','actual_decoded_code_sha'))
            for im in obs['images']:
                ip=Path(im['path']).resolve();allowed=ip.is_relative_to(root/name/'native') if 'raw_RGB_sha256' in im else ip.is_relative_to(compact_image_root);assert allowed and sha(ip)==im['sha256']
    actual_tokens=verify_collator_metadata(data,load(collator_path))
    data['_actual_dag_tokens']=actual_tokens;data['_actual_dag_collator_receipt_sha']=collator_sha;data['_actual_dag_compact_image_root']=str(compact_image_root)
    return data,root

def verify_collator_metadata(data,cr):
    samples=data['samples'];order=data['exact_optimizer_order']
    assert cr['status']=='ACTUAL_SAME52_THREE_ARM_OFFICIAL_TRL_FULL_TARGET_COLLATOR' and cr['actual_plan_sha']==DAG_PLAN_SHA and cr['actual_total_collator_examples']==156 and cr['actual_exact_target_ids_equal_all_arms_count']==52 and set(cr['actual_target_ids_by_name'])==set(samples)
    keyed={(r['arm'],r['target']):r for r in cr['rows']};assert len(cr['rows'])==len(keyed)==156 and set(keyed)=={(a,n) for a in DAG_ARMS for n in order}
    actual_tokens={a:{} for a in DAG_ARMS}
    for arm in DAG_ARMS:
        smode=mode(arm)
        for name in order:
            r=keyed[(arm,name)];source=source_for(data,arm,name);tr=samples[name];sr=samples[source];assert r['actual_source']==source and r['actual_source_mode']==smode and r['actual_source_sha']==sr[f'source_{smode}_sha'] and r['actual_source_native_sha']==sr['native_sha'] and r['target_sha']==tr['code_sha'] and r['target_packet_sha']==tr['graph_packet_sha'] and r['declared_source_swap']==(arm=='root_swapped_full')
            assert r['actual_full_target_ids_match'] and r['actual_complete_target_tokens']==tr['expected_complete_target_tokens'] and r['actual_target_token_ids_sha']==cr['actual_target_ids_by_name'][name] and r['actual_image_count']==sr[f'{smode}_image_count'] and len(r['actual_image_grid_thw'])==r['actual_image_count'] and r['actual_total_tokens']==r['actual_masked_prompt_tokens']+r['actual_complete_target_tokens']
            actual_tokens[arm][name]={'actual_source':source,'actual_source_sha':r['actual_source_sha'],'actual_target_token_ids_sha':r['actual_target_token_ids_sha'],'total_tokens':r['actual_total_tokens'],'complete_target_tokens':r['actual_complete_target_tokens'],'actual_image_count':r['actual_image_count'],'actual_image_grid_thw':r['actual_image_grid_thw'],'actual_image_dimensions':r['actual_image_dimensions']}
    return actual_tokens

def get_dag_target(root,plan,name):
    r=plan['samples'][name];p=beneath(root,r['target_relative']);assert sha(p)==r['code_sha'];return [{'role':'assistant','content':[{'type':'text','text':p.read_bytes().decode('utf8')}]}]
def get_dag_source(root,plan,name,arm):
    r=plan['samples'][name];m=mode(arm);p=beneath(root,r[f'source_{m}_relative']);assert sha(p)==r[f'source_{m}_sha'];s=load(p);assert s['actual_source_native_sha']==r['native_sha'] and s['source_mode']==m;return s
