"""Source-only actual original public Material Maker graph corpus feasibility, no render/training."""
from pathlib import Path
import sys,json,collections,hashlib,re,time,urllib.request
import zstandard as zstd
ROOT=Path(__file__).resolve().parents[3]
W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus'
API='https://www.materialmaker.org/api'
IDS=(55,303,331,1023,1099,545,2077,2087,366,678,1241,2079,169,156,2080,221,391,446)
Z=zstd.ZstdCompressor(level=12)
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def graph_refs(x):
    refs=[];image_types=[]
    def visit(a):
        if isinstance(a,dict):
            typ=a.get('type')
            if typ in ('image','image_texture','external_image','bitmap'):image_types.append(dict(type=typ,name=a.get('name')))
            for k,v in a.items():
                if isinstance(v,str) and k.lower() in ('filename','file_name','path','image_path','resource_path','source_file','image') and '$(' not in v and v.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tga','.exr','.tiff','.ptex','.dds','.webp')):refs.append(dict(key=k,value=v))
                visit(v)
        elif isinstance(a,list):
            for v in a:visit(v)
    visit(x);return refs,image_types
def get(i):
    p=W/f'author_api_{i}.json'
    if not p.exists():
        with urllib.request.urlopen(API+f'/getMaterial?id={i}',timeout=35) as f:
            assert f.status==200;p.write_bytes(f.read())
    return p
def main():
    p=W/'actual_public_author_metadata.json';meta=json.loads(p.read_text('utf8'));assert len(meta)>100
    mats=[x for x in meta if x['type']==0];by={x['id']:x for x in mats}
    families={'brick_tile':r'brick|tile|shingle|roof|cobble','stone_concrete':r'stone|rock|concrete|plaster|cement','wood_bark':r'wood|bark|timber','metal':r'metal|rust|iron|copper|bronze|steel','fabric':r'fabric|cloth|woven|weave|textile|carpet|leather','vegetation':r'leaf|leaves|vegetation|foliage|plant|grass|moss','glass':r'glass|window'}
    counts={}
    for name,rx in families.items():
        rows=[x for x in mats if re.search(rx,x['name']+' '+x['tags'],re.I)]
        counts[name]=dict(actual_metadata_matches=len(rows),actual_authors=len({x['author'] for x in rows}),actual_license_counts=dict(collections.Counter(x['license'] for x in rows)))
    result=[]
    for i in IDS:
        row=by[i];assert row['license']=='CC0'
        try:
            p=get(i);d=json.loads(p.read_bytes())
            g=d['json']
            if isinstance(g,str):data=g.encode('utf8');g=json.loads(g)
            else:data=json.dumps(g,separators=(',',':'),ensure_ascii=False).encode('utf8')
            q=W/f'author_graph_{i}.ptex'
            if not q.exists():q.write_bytes(data)
            assert q.read_bytes()==data
            types=collections.Counter(n.get('type','?') for n in g.get('nodes',[]));refs,images=graph_refs(g);exports=[]
            for n in g.get('nodes',[]):
                if n.get('type') not in ('material_export','material'):continue
                connections=[c for c in g.get('connections',[]) if c.get('to')==n['name']]
                input_names=[a.get('name') for a in n.get('shader_model',{}).get('inputs',[])]
                exports.append(dict(name=n['name'],type=n['type'],actual_connected_inputs=[input_names[int(c['to_port'])] if int(c['to_port'])<len(input_names) else int(c['to_port']) for c in connections],actual_connected_input_ports=[c['to_port'] for c in connections]))
            bb=Z.compress(data);out=dict(id=i,name=row['name'],author=row['author'],declared_license=row['license'],actual_response_sha=sha(p),actual_graph_sha=sha(q),actual_graph_B=len(data),actual_Zstd12_program_B=len(bb),top_level_actual_nodes=len(g.get('nodes',[])),top_level_type_counts=dict(types),actual_detected_external_file_refs=refs,actual_detected_image_nodes=images,actual_material_exports=exports)
            result.append(out);print('C41_GRAPH',i,row['name'],len(data),len(bb),len(refs),exports,flush=True)
        except Exception as e:
            result.append(dict(id=i,name=row['name'],actual_retrieval_or_parse_failure=repr(e)));print('C41_FAILURE',i,repr(e),flush=True)
        time.sleep(.15)
    d=dict(actual_author_metadata_sha=sha(W/'actual_public_author_metadata.json'),actual_metadata_entries=len(meta),actual_material_type_zero=len(mats),actual_material_authors=len(set(x['author'] for x in mats)),actual_material_declared_licenses=dict(collections.Counter(x['license'] for x in mats)),actual_nonexclusive_name_tag_category_counts=counts,actual_selected_CC0_source_graphs=result,scope='Public original author metadata and actual source-definition sample only, no image/texture transmission, no original graph forward or quality/fit/training estimate. Names/tags overlap and may not be actual source-compatible.')
    (W/'actual_graph_corpus_capacity.json').write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n','utf8')
def deep_audit():
    # Audit only existing original local source definitions; never open author-supplied path values.
    rows=[];counts=collections.Counter();blocks={};missing=[]
    for i in IDS:
        p=W/f'author_graph_{i}.ptex';g=json.loads(p.read_bytes());nodes=[]
        def walk(obj):
            for n in obj.get('nodes',[]):
                nodes.append(n)
                if 'nodes' in n:walk(n)
        walk(g);types=collections.Counter(n.get('type','?') for n in nodes);counts.update(types)
        refs,images=graph_refs(g);refs_record=[]
        for d in refs:
            v=d['value'];refs_record.append(dict(parameter_key=d['key'],extension=Path(v).suffix.lower(),is_author_absolute_path=bool(re.match(r'^(?:[A-Za-z]:[/\\]|/)',v)),source_path_sha256=hashlib.sha256(v.encode()).hexdigest()))
        for n in nodes:
            m=n.get('shader_model')
            if not isinstance(m,dict):continue
            for k in ('global','instance','code'):
                if not m.get(k):continue
                b=json.dumps(m[k],ensure_ascii=False,separators=(',',':')).encode()
                h=hashlib.sha256(b).hexdigest();blocks[h]=b
        if refs_record:missing.append(i)
        rows.append(dict(id=i,actual_graph_sha256=sha(p),actual_nested_nodes_in_definition=len(nodes),actual_all_nested_types=dict(types),actual_external_source_path_refs=refs_record,actual_image_nodes=images))
    b=b'\n'.join(blocks.values());q=W/'actual_graph_corpus_deep_audit.json'
    d=dict(actual_graph_definitions=len(rows),actual_total_serialized_nested_node_instances=sum(x['actual_nested_nodes_in_definition'] for x in rows),actual_node_types=len(counts),actual_type_counts=dict(counts),actual_unique_inline_source_blocks=len(blocks),actual_unlinked_serialized_inline_source_block_bytes=len(b),actual_Zstd12_unlinked_inline_code_blocks_bytes=len(Z.compress(b)),actual_external_bitmap_dependency_graphs=missing,actual_graphs=rows,scope='Actual original serialized nested definitions, exact duplicate inline source blocks only; no runtime bundle, execution, or qualified graph corpus count. Original author local image path values never opened. Explicit dependencies require qualified source supply before use.')
    assert not q.exists();q.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n','utf8');print('C41_DEEP_AUDIT',len(rows),d['actual_total_serialized_nested_node_instances'],len(counts),len(blocks),len(b),len(Z.compress(b)),missing,sha(q),flush=True)
if __name__=='__main__':
    if '--deep-audit' in sys.argv:deep_audit()
    else:main()
