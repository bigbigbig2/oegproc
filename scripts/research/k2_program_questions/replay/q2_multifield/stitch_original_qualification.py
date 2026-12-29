import os,sys,json,zlib,time,hashlib,pathlib,collections
ROOT=pathlib.Path(r'D:\oegproc')
OUT=ROOT/'artifacts/tmp_probes/k2_multifield_proposals_20261229/stitch_qualification'
SRC=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus'
sys.path.insert(0,str(OUT/'deps'))
import stitch_core as S
def j(x):return json.dumps(x,ensure_ascii=True,separators=(',',':')).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def z(x):return zlib.compress(j(x),9)
def token(s):return str(s).encode().hex()
def untok(s):return bytes.fromhex(s).decode()
def expr(head,*args):return '('+' '.join([head,*args])+')' if args else head
def tobin(x):
 if isinstance(x,str):return x
 a=tobin(x[0])
 for b in x[1:]:a=(a,tobin(b))
 return a
def app(x):
 a=[]
 while isinstance(x,tuple):x,b=x;a.append(b)
 return x,a[::-1]
def render(x):
 if isinstance(x,str):return x
 h,a=app(x);return expr(render(h),*(render(y) for y in a))
def parse(x):return tobin(S.parse(x.replace('#','META_'))) if '(' in x else x.replace('#','META_')
def make_scope(g):
 ns=g.get('nodes',[]); cs=g.get('connections',[]); names={n['name']:i for i,n in enumerate(ns)}
 if len(names)!=len(ns):raise ValueError('nonunique node names')
 ins=collections.defaultdict(list); outgoing=collections.Counter(); extras=[]
 for i,c in enumerate(cs):
  f,t=names[c['from']],names[c['to']]
  ins[t].append((i,f,c['from_port'],c['to_port']))
  outgoing[f]+=1
  extras.append({k:v for k,v in c.items() if k not in ('from','to','from_port','to_port')})
 seen=set()
 def node(i):
  ty='n'+token(ns[i]['type'])
  if i in seen:return expr('ref'+token(ns[i]['type']),'i'+str(i))
  seen.add(i)
  return expr(ty,'i'+str(i),*(expr('in'+str(tp),'e'+str(e),expr('out'+str(fp),node(f))) for e,f,fp,tp in sorted(ins[i],key=lambda x:(x[3],x[0]))))
 roots=[node(i) for i in range(len(ns)) if not outgoing[i]]
 roots += [node(i) for i in range(len(ns)) if i not in seen]
 return expr('scope',*roots), extras
def encode(g, programs):
 if 'nodes' not in g:return {'leaf':g}
 p,ex=make_scope(g); ix=len(programs);programs.append(p)
 children=[]
 for n in g['nodes']:
  ty=n['type']; v={k:w for k,w in n.items() if k!='type'}
  children.append(encode(v,programs))
 meta={k:v for k,v in g.items() if k not in ('nodes','connections')}
 return {'meta':meta,'children':children,'p':ix,'edges':ex,'has_connections':'connections' in g}
def decode(record, programs):
 if 'leaf' in record:return dict(record['leaf'])
 ns=[decode(n,programs) for n in record['children']];edges=[None]*len(record['edges']);types={}; refs={}
 def visit(x):
  h,a=app(x)
  if h.startswith('ref'):
   i=int(a[0][1:]);refs[i]=untok(h[3:]);return i
  assert h.startswith('n')
  i=int(a[0][1:]);assert i not in types;types[i]=untok(h[1:]);ns[i]['type']=types[i]
  for v in a[1:]:
   ih,ia=app(v); assert ih.startswith('in')
   e=int(ia[0][1:]);oh,oa=app(ia[1]); assert oh.startswith('out')
   f=visit(oa[0]);assert edges[e] is None
   edges[e]=dict(record['edges'][e],**{'from':ns[f]['name'],'from_port':int(oh[3:]),'to':ns[i]['name'],'to_port':int(ih[2:])})
  return i
 h,a=app(programs[record['p']]);assert h=='scope'
 for x in a:visit(x)
 assert len(types)==len(ns) and all(types[i]==t for i,t in refs.items()) and all(c is not None for c in edges)
 g=dict(record['meta'],nodes=ns)
 if record['has_connections']:g['connections']=edges
 return g
def expand(t,lib,depth=0):
 if depth>128:raise RuntimeError('expansion depth')
 h,a=app(t)
 a=[expand(x,lib,depth+1) if isinstance(x,tuple) or x in lib else x for x in a]
 if h in lib:
  ar,b=lib[h]
  if len(a)<ar:raise RuntimeError('partial application')
  def sub(t):
   if isinstance(t,tuple):return (sub(t[0]),sub(t[1]))
   return a[int(t[5:])] if t.startswith('META_') else t
  v=sub(b)
  for x in a[ar:]:v=(v,x)
  return expand(v,lib,depth+1)
 v=h
 for x in a:v=(v,x)
 return v
def contains(t,fn):
 return (contains(t[0],fn) or contains(t[1],fn)) if isinstance(t,tuple) else t==fn
def leaves(t):
 return leaves(t[0])+leaves(t[1]) if isinstance(t,tuple) else [t]
meta=json.loads((SRC/'actual_graph_corpus_capacity.json').read_text())['actual_selected_CC0_source_graphs']
records=[];train=[];held=[];origin_train=[];origin_held=[]
for m in meta:
 p=SRC/f'author_graph_{m["id"]}.ptex'; raw=p.read_bytes(); assert sha(raw)==m['actual_graph_sha']
 g=json.loads(raw); ps=[]
 try:
  rec=encode(g,ps)
  assert decode(rec,[parse(v) for v in ps])==g
 except Exception as e:
  records.append(dict(id=m['id'],author=m['author'],excluded=str(e)));continue
 isheld=m['author']=='SindSieEcht'
 pool=held if isheld else train;orig=origin_held if isheld else origin_train
 start=len(pool);pool.extend(ps);orig.extend([m['author']]*len(ps))
 records.append(dict(id=m['id'],author=m['author'],held=isheld,rawSHA=sha(raw),rawBytes=len(raw),canonicalSHA=sha(j(g)),record=rec,start=start,count=len(ps)))
print('actual train/holdout scopes',len(train),len(held),flush=True)
t=time.perf_counter()
res=S.compress(train,iterations=8,max_arity=3,threads=1,silent=True)
print('original Stitch complete',time.perf_counter()-t,len(res.abstractions),flush=True)
rw=S.rewrite(held,res.abstractions)
lib={x.name:(x.arity,parse(x.body)) for x in res.abstractions}; ldata=[dict(name=x.name,arity=x.arity,body=x.body) for x in res.abstractions]
for old,new in [(train,res.rewritten),(held,rw.rewritten)]:
 for x,y in zip(old,new,strict=True): assert expand(parse(y),lib)==parse(x),(x,y)
details=[]
for r in records:
 if 'excluded' in r:details.append(r);continue
 pool=held if r['held'] else train; changed=rw.rewritten if r['held'] else res.rewritten
 start=r['start']; end=start+r['count']; rr=r['record']
 a=pool[start:end];b=changed[start:end]
 assert decode(rr,[expand(parse(x),lib) for x in b])==decode(rr,[parse(x) for x in a])
 base=z(dict(record=rr,programs=a));comp=z(dict(record=rr,programs=b))
 orig=z(decode(rr,[parse(x) for x in a]))
 out=OUT/f'graph_{r["id"]}';out.mkdir(exist_ok=True)
 (out/'baseline.z').write_bytes(base);(out/'learned.z').write_bytes(comp);(out/'direct_json.z').write_bytes(orig)
 details.append({k:v for k,v in r.items() if k!='record'}|dict(baseline_B=len(base),learned_B=len(comp),direct_json_B=len(orig),changed_scopes=sum(x!=y for x,y in zip(a,b)),exact_json_objects=True))
library=z(ldata);(OUT/'learned_library.z').write_bytes(library)
stats=[]
# Count direct usages in rewritten terms (not transitive).
for a in res.abstractions:
 n=a.name
 used={aut for p,aut in zip(res.rewritten,origin_train) if contains(parse(p),n)}
 hused={aut for p,aut in zip(rw.rewritten,origin_held) if contains(parse(p),n)}
 body=leaves(parse(a.body))
 ty=[untok(x[1:]) for x in body if x.startswith('n')]
 stats.append(dict(name=n,body=a.body,arity=a.arity,train_authors=sorted(used),holdout_authors=sorted(hused),node_types=ty,distinct_node_types=len(set(ty))))
receipt=dict(scope='structural only; no render/model/visual qualification; full graph semantic JSON exact not raw-file byte exact',library_B=len(library),details=details,abstractions=stats,stitch_sec=time.perf_counter()-t,stitch_version='0.1.29',train_holdout='SindSieEcht full family held out; all others train',source='C41 public CC0 corpus only')
for h in [False,True]:
 rows=[r for r in details if r.get('held')==h]
 receipt['holdout_totals' if h else 'train_totals']={k:sum(x[k] for x in rows) for k in ['baseline_B','learned_B','direct_json_B','changed_scopes']}
(OUT/'summary.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
print(json.dumps(receipt,indent=2),flush=True)
