"""Prepare real native root/author-sampled program pairs; never open holdout payloads.

Use the frozen author/topology split and original author variant receipts. This
is input packaging, not fitted results, visual qualification or product rate.
"""
import argparse,hashlib,json,zipfile,contextlib,re
from pathlib import Path
from prepare_common_label_training_sample import prepare,sha,dump

INDEX_SHA='9278d9c7db5ee3d1f03c61b005d4613d8caa5bc98532b0e203dd3316f00de072'
SPLIT_SHA='ec86a6ffef685115571e8207cd62e4326dca69572d4999a1fbba7054a139933b'
SPLIT_ZIP_SHA='f8dead4e406376461860ec1a548a2be5a9fa526dd57674fa32ce094f55c137ff'
STATS_SHA='fbae453072eaf5d9c942c238d91432c46293e82840e7dfe4d637a7c39d200cf2'
SEEDS={42,73,101,2718,31415,4096,8191,65537}

def digest(b):return hashlib.sha256(b).hexdigest()
def json_read(b):return json.loads(b.decode('utf8'))
class CheckedArchive:
    def __init__(self,path,stack):
        self.path=path;self.z=stack.enter_context(zipfile.ZipFile(path));self.names=set(self.z.namelist())
        assert len(self.names)==len(self.z.namelist()),'ambiguous ZIP entry'
        for k in self.names:
            assert not k.startswith('/') and not any(x in ('..','') for x in k.rstrip('/').split('/')) and '\\' not in k,'unsafe archive path'
        mf=json_read(self.z.read('manifest.json'));f=mf['files'] if isinstance(mf,dict) else mf
        self.entries={x['path']:x for x in f};assert len(self.entries)==len(f)
    def read(self,k):
        r=self.entries[k];b=self.z.read(k);n=r['bytes'] if 'bytes' in r else r['size'];assert len(b)==n and digest(b)==r['sha256'],k
        return b
    def materialize(self,members,folder):
        folder.mkdir(parents=True,exist_ok=False)
        for alias,b in members.items():
            (folder/alias).write_bytes(b)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    source=a.source.resolve();out=a.out.resolve();assert out.is_relative_to(source) and (out.exists()==a.resume)
    splitp=source/'OEGPROC_Frozen_Common_Executable_Label_Root_Split_v1.zip';idxp=source/'actual_common_label_corpus_index.json'
    assert sha(splitp)==SPLIT_ZIP_SHA and sha(idxp)==INDEX_SHA
    index=json_read(idxp.read_bytes());ix={x['name']:x for x in index['records'] if x['status']=='SUCCESS'}
    with contextlib.ExitStack() as stack:
        splitarchive=CheckedArchive(splitp,stack);sbytes=splitarchive.read('frozen_common_label_root_split.json');assert digest(sbytes)==SPLIT_SHA
        split=json_read(sbytes);assert split['source_index_sha256']==INDEX_SHA
        train={r['name']:r for r in split['train']};held={r['name']:r for r in split['heldout']}
        assert len(train)==26 and len(held)==9 and not set(train)&set(held) and set(train)|set(held)==set(ix)
        assert not {r['topology_sha'] for r in train.values()}&{r['topology_sha'] for r in held.values()}
        archives=[CheckedArchive(p,stack) for p in sorted(source.glob('OEGPROC_Common_Executable_Labels*.zip'))+[source/'OEGPROC_VLMaterial_Executable_Labels_Qualification.zip']]
        variants=[CheckedArchive(p,stack) for p in sorted(source.glob('OEGPROC_Train_Only_Original_Variants*.zip'))]
        out.mkdir(exist_ok=a.resume);records=[];failed=[];seen={}
        def add(root,seed,arc,code_b,native_b,receipt_b,expect_code,expect_native,sample_b=None):
            name=root if seed is None else f'{root}_{seed:05d}';assert root in train and root not in held
            rr=json_read(receipt_b);assert rr['status']=='SUCCESS' and rr['device']=='CPU'
            assert digest(code_b)==rr['code_sha']==expect_code and digest(native_b)==rr['native_sha']==expect_native
            if name in seen:
                assert seen[name]==(expect_code,expect_native),'inconsistent duplicate variant';return
            seen[name]=(expect_code,expect_native)
            rootdir=out/'sources'/name;payload={'code.py':code_b,'native.npz':native_b,'receipt.json':receipt_b}
            if sample_b is not None:payload['author_sample_receipt.json']=sample_b
            sample=out/'samples'/name
            if rootdir.exists():
                assert a.resume
                for alias,b in payload.items():assert sha(rootdir/alias)==digest(b)
                if sample.exists():
                    existing=json_read((sample/'training_sample.json').read_bytes())
                    assert existing['actual_source_label_sha']==expect_code and existing['actual_source_native_sha']==expect_native and existing['actual_label_receipt_sha']==digest(receipt_b)
                    assert existing['completion'][0]['content'][0]['text'].encode('utf8')==code_b
                    for x in existing['images']:assert sha(Path(x['path']))==x['sha256'] and Path(x['path']).is_relative_to(sample)
                else:prepare(rootdir/'code.py',rootdir/'native.npz',rootdir/'receipt.json',sample,192,True)
            else:
                arc.materialize(payload,rootdir)
                prepare(rootdir/'code.py',rootdir/'native.npz',rootdir/'receipt.json',sample,192,True)
            rec={'name':name,'root':root,'seed':seed,'topology_sha':train[root]['topology_sha'],'code_sha':expect_code,'native_sha':expect_native,'sample_sha':sha(sample/'training_sample.json'),'sample_json':str((sample/'training_sample.json').relative_to(out)),'source_archive':arc.path.name,'source_archive_sha':arc.digest,'source_label_bytes':len(code_b)}
            records.append(rec)
        for arc in archives+variants:arc.digest=sha(arc.path)
        for root,tr in sorted(train.items()):
            r=ix[root];assert tr['label_code_sha']==r['label_code_sha'] and tr['topology_sha']==r['topology_sha']
            found=None
            for arc in archives:
                base=f'qualification/{root}/' if root=='embossed_copper' and arc.path.name=='OEGPROC_VLMaterial_Executable_Labels_Qualification.zip' else f'common_label/{root}/'
                code=base+'blender_full.py';native=base+'label_native512/named_actual_fields.npz';receipt=base+'label_native512/receipt.json'
                if not {code,native,receipt}.issubset(arc.names):continue
                # Do not read stale candidate bytes when the index proves wrong SHA.
                if arc.entries[code]['sha256']!=r['label_code_sha'] or arc.entries[native]['sha256']!=r['label_native_sha']:continue
                found=(arc,arc.read(code),arc.read(native),arc.read(receipt));break
            assert found is not None,root
            add(root,None,*found,r['label_code_sha'],r['label_native_sha'])
        for arc in variants:
            # Original batch report includes failed author/Blender samples that
            # may never have reached the per-variant sample_receipt creation.
            batch_files=sorted(k for k in arc.names if re.fullmatch(r'batch_(?:initial|(?:continuation|balanced)_[0-9]{2}_[0-9]{2})\.json',k))
            assert len(batch_files)==1,arc.path.name
            batch_bytes=arc.read(batch_files[0]);batch=json_read(batch_bytes)
            assert isinstance(batch,list)
            attempts={(r['root'],r['seed']):r for r in batch}
            assert len(attempts)==len(batch) and all(root in train and root not in held and seed in SEEDS for root,seed in attempts)
            for (root,seed),r in attempts.items():
                if r['status']!='SUCCESS':
                    failed.append({'root':root,'seed':seed,'status':r['status'],'archive':arc.path.name,'batch_sha':digest(batch_bytes),'actual_steps':r.get('steps',[])})
            for entry in sorted(x for x in arc.names if x.endswith('/sample_receipt.json')):
                parts=entry.split('/');assert len(parts)==4 and parts[0]=='variants' and parts[3]=='sample_receipt.json'
                _,root,seedstr,_=parts;assert re.fullmatch(r'[0-9]{5}',seedstr)
                seed=int(seedstr);assert root in train and root not in held and seed in SEEDS
                sb=arc.read(entry);sr=json_read(sb);assert sr['root']==root and sr['seed']==seed
                assert (root,seed) in attempts
                if sr['status']!='SUCCESS' or attempts[(root,seed)]['status']!='SUCCESS':continue
                assert sr['root_label_sha']==train[root]['label_code_sha'] and sr['stats_sha']==STATS_SHA
                assert sr['rooted_topology_exact'] and sr['raw_complete_code_no_deletion']
                base='/'.join(parts[:3])+'/';code=base+'variant_full.py';native=base+'native512/named_actual_fields.npz';receipt=base+'native512/receipt.json'
                if not {code,native,receipt}.issubset(arc.names):
                    failed.append({'root':root,'seed':seed,'status':'NO_NATIVE_BAKE','archive':arc.path.name,'receipt_sha':digest(sb)});continue
                rb=arc.read(receipt);rr=json_read(rb)
                if rr['status']!='SUCCESS':
                    failed.append({'root':root,'seed':seed,'status':rr['status'],'archive':arc.path.name,'receipt_sha':digest(rb)});continue
                assert attempts[(root,seed)]['code_sha']==sr['variant_code_sha'] and attempts[(root,seed)]['native_sha']==rr['native_sha']
                add(root,seed,arc,arc.read(code),arc.read(native),rb,sr['variant_code_sha'],rr['native_sha'],sb)
            assert all(f'{root}_{seed:05d}' in seen for (root,seed),r in attempts.items() if r['status']=='SUCCESS'),arc.path.name
        manifest={'status':'ACTUAL_TRAIN_ONLY_SOURCE_INPUTS','source_index_sha':INDEX_SHA,'frozen_split_sha':SPLIT_SHA,'actual_train_root_count':sum(x['seed'] is None for x in records),'actual_variant_count':sum(x['seed'] is not None for x in records),'actual_failed_variant_receipts':failed,'actual_records':records,'scope':'Real original complete label and its own native fields; train only; no holdout payload, no training/metric/product claim.'}
        dump(out/'actual_train_only_prepared_index.json',manifest)
        print(json.dumps({k:v for k,v in manifest.items() if k!='actual_records'},indent=2))
if __name__=='__main__':main()
