import collections as C, hashlib, itertools, json, pathlib, networkx as nx, zstandard as zstd
BASE=pathlib.Path(r'D:\oegproc\artifacts\tmp_probes\k2_intrinsic_relief_20261228')
CORPUS=BASE/'C41_author_corpus'
NODE_DIR=BASE/'C35_material_maker'/'author'/'addons'/'material_maker'/'nodes'
OUT=pathlib.Path(__file__).parent
def canon(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def sha(b): return hashlib.sha256(b).hexdigest()
def pack(x): return zstd.ZstdCompressor(level=19).compress(canon(x))
def label(n):
    t=n.get('type','?')
    if t=='shader':
        return t+':'+sha(canon(n.get('shader_model',{})))[:16]
    if t=='material_export':
        return t+':'+sha(canon(n.get('shader_model',{})))[:16]
    return t
def visit(graph):
    ns={n['name']:n for n in graph.get('nodes',[]) if n.get('type') not in {'comment','comment_line'}}
    G=nx.MultiDiGraph()
    for name,n in ns.items():
        G.add_node(name,label=label(n),raw_type=n.get('type'))
    for e in graph.get('connections',[]):
        if e['from'] in ns and e['to'] in ns:
            G.add_edge(e['from'],e['to'],ports=(e['from_port'],e['to_port']))
    if not nx.is_directed_acyclic_graph(G): raise ValueError('cyclic graph')
    primitives=C.Counter(a['label'] for _,a in G.nodes(data=True))
    edges=C.Counter((G.nodes[u]['label'],a['ports'],G.nodes[v]['label']) for u,v,a in G.edges(data=True))
    chains=C.Counter()
    forks=C.Counter()
    for v in G:
        ins=list(G.in_edges(v,data=True))
        outs=list(G.out_edges(v,data=True))
        for u,_,a in ins:
            for _,w,b in outs:
                chains[(G.nodes[u]['label'],a['ports'],G.nodes[v]['label'],b['ports'],G.nodes[w]['label'])]+=1
        for a,b in itertools.combinations(ins,2):
            x=sorted([(G.nodes[i[0]]['label'],i[2]['ports']) for i in (a,b)])
            forks[(tuple(x),G.nodes[v]['label'])]+=1
    nested=[visit(n) for n in ns.values() if n.get('type')=='graph']
    for nn in nested:
        for a,b in zip((primitives,edges,chains,forks),nn): a.update(b)
    return primitives,edges,chains,forks
def aggregate(cs): return tuple(sum((c[i] for c in cs),C.Counter()) for i in range(4))
def cover(test,train):
    return [dict(total=sum(a.values()),covered=sum(v for k,v in a.items() if k in b),distinct=len(a),distinct_covered=len(a.keys()&b.keys())) for a,b in zip(test,train)]
def strip_ui(x):
    if isinstance(x,dict): return {k:strip_ui(v) for k,v in x.items() if k not in {'node_position','scroll_offset','label','shortdesc','longdesc'}}
    if isinstance(x,list): return [strip_ui(v) for v in x]
    return x
files=sorted(CORPUS.glob('author_graph_*.ptex'))
raw={p.stem.split('_')[-1]:json.loads(p.read_text(encoding='utf-8')) for p in files}
data={k:visit(v) for k,v in raw.items()}
native={p.stem for p in NODE_DIR.glob('*.mmg')}
four=aggregate([data[k] for k in ('2077','2079','2080','2087')])
results=[]
for k,v in raw.items():
    others=aggregate([x for j,x in data.items() if j!=k])
    a=data[k][0]
    strict_unseen=[x for x in a if x not in others[0]]
    nodes=list(v['nodes'])
    packed=pack(strip_ui(v))
    assert json.loads(zstd.ZstdDecompressor().decompress(packed))==strip_ui(v)
    (OUT/('structural_full_graph_'+k+'.json.zst')).write_bytes(packed)
    results.append(dict(id=k,native_author_graph_sha256=sha(next(p for p in files if p.stem.endswith('_'+k)).read_bytes()),real_ui_stripped_graph_zstd_bytes=len(packed),packet_sha256=sha(packed),coverage_other_author_graphs=cover(data[k],others),coverage_four_initial_templates=cover(data[k],four),strict_unseen=sorted(strict_unseen),predefined_node_instances=sum(n for t,n in a.items() if t in native),inline_code_instances=sum(n for t,n in a.items() if t.startswith(('shader:','material_export:'))),top_level_nodes=len(nodes)))
receipt=dict(kind='structural audit only, no source-only inverse or optical decoding proven; held-out refers to structural corpus exclusion, not blinded material',method='Port-labeled directed multigraph via NetworkX, recurse nested original graphs; preserve inline shader_model identity by digest; graph labels and node layout do not affect motif statistics; no parameter fitting; no generated program',categories=['strict node definition identity','directed edge with original port indices','directed two-edge chain','two incoming edges shared target'],networkx=nx.__version__,zstandard=zstd.__version__,native_predefined_mmg_count=len(native),results=results,aggregate_LOO=[dict(total=sum(r['coverage_other_author_graphs'][i]['total'] for r in results),covered=sum(r['coverage_other_author_graphs'][i]['covered'] for r in results)) for i in range(4)])
(OUT/'structural_audit.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt['aggregate_LOO']))
print([(r['id'],r['real_ui_stripped_graph_zstd_bytes'],r['coverage_other_author_graphs'],r['strict_unseen']) for r in results if r['id'] in ('1099','2079','2087','1241','545')])
