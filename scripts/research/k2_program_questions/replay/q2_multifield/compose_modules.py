"""Static, paid canonical author-module composition using native MMGenGraph/MMGenIOs.
No shader implementation, no native renderer launched by this script, no quality claim.
"""
import argparse,collections,copy,json,pathlib
import run_candidate as native
NODES=native.B/'author/addons/material_maker/nodes'
FIELD={'albedo':'albedo_tex','normal':'normal_tex','rough':'roughness_tex','metal':'metallic_tex','ao':'ao_tex','aux':'opacity_tex'}
SCALAR={'rough','metal','ao','aux'}
def load(p):return json.loads(pathlib.Path(p).read_bytes())
def edge(a,ap,b,bp):return dict(from_port=int(ap),to_port=int(bp),**{'from':a,'to':b})
def connections(g):
 c=g.get('connections',[])
 if isinstance(c,list):return copy.deepcopy(c)
 if isinstance(c,dict):return [edge(v['node'],v['port'],k,int(i)) for k,row in c.items() for i,v in row.items()]
 raise ValueError('Unsupported graph connections schema')
def ios(name,ports,x):
 return dict(name=name,type='ios',parameters={},node_position=dict(x=x,y=0),seed_int=0,ports=[dict(name=n,type=t,group_size=0) for n,t in ports])
def out_type(g,name,port,visited=None):
 visited=set() if visited is None else visited
 assert (name,port) not in visited,'Reroute cycle'
 visited.add((name,port));nd=next(x for x in g['nodes'] if x['name']==name);kind=nd['type']
 if kind=='reroute':
  c=[x for x in connections(g) if x['to']==name and x['to_port']==0];assert len(c)==1,'Disconnected/ambiguous reroute'
  return out_type(g,c[0]['from'],int(c[0]['from_port']),visited)
 if kind=='buffer':
  assert int(port) in (0,1),'Unsupported original buffer port'
  return 'rgba' # literal original gen_buffer.gd version0/1 output type
 if kind=='ios':return nd['ports'][port]['type']
 definition=nd if kind in ('shader','graph','material_export') else load(NODES/(kind+'.mmg'))
 if definition['type']=='graph':p=next(x for x in definition['nodes'] if x['name']=='gen_outputs')['ports']
 else:p=definition['shader_model']['outputs']
 assert int(port)<len(p),f'Cannot statically resolve actual native output {name}.{port}'
 t=p[int(port)]['type'];assert t in ('f','rgb','rgba'),f'Non-color material upstream native output {name}.{port}: {t}'
 return t
def m_for_donor(g):
 g=copy.deepcopy(g);g['connections']=connections(g);native.verify_graph(g);return native.material(g)
def remove_remote_target(nd,old,changes):
 if nd.get('type')!='remote':return nd
 def filt(a,path):
  assert isinstance(a,list),f'Unsupported remote linked widget schema {path}'
  out=[]
  for item in a:
   if isinstance(item,dict) and item.get('node')==old:
    changes.append(dict(remote=nd['name'],path=path,removed=copy.deepcopy(item)));continue
   out.append(item)
  return out
 for i,w in enumerate(nd.get('widgets',[])):
  if 'linked_widgets'in w:w['linked_widgets']=filt(w['linked_widgets'],f'widgets/{i}/linked_widgets')
  if 'configurations'in w:
   assert isinstance(w['configurations'],dict)
   for name,a in w['configurations'].items():w['configurations'][name]=filt(a,f'widgets/{i}/configurations/{name}')
 return nd
def module(g,name,fields,N):
 m,model,ports,conn=m_for_donor(g);old=m['name'];c=connections(g)
 assert not any(a['from']==old for a in c),'Original material output feeds donor; moving boundary would change native program'
 kids=[];remotes=[]
 for x0 in g['nodes']:
  x=copy.deepcopy(x0)
  if x['name']==old:continue
  if x['name'] in ('gen_inputs','gen_outputs'):
   assert not any(a['from']==x['name'] or a['to']==x['name'] for a in c),'Donor has live original external graph IOS, unsupported'
   continue
  kids.append(remove_remote_target(x,old,remotes))
 names={x['name'] for x in kids};assert len(names)==len(kids)
 internal=[x for x in c if x['from'] in names and x['to'] in names]
 assert len(internal)+sum(x['to']==old for x in c)==len(c),'Unexpected original disconnected node references'
 # Preserve source root seed and original position; added outer graph has explicit seed zero.
 out=copy.deepcopy(g);out['name']=name;out['nodes']=kids;out['connections']=internal;out['type']='graph'
 out.setdefault('label','Paid Author Module');out.setdefault('shortdesc','');out.setdefault('longdesc','');out.setdefault('parameters',{})
 pp=[];ex={};changes=[];by_source={}
 for target,source in fields:
  sp=ports[FIELD[source]];links=[x for x in c if x['to']==old and x['to_port']==sp]
  if not links:
   assert source in SCALAR,f'Original donor {source} genuinely disconnected'
   d=model['inputs'][sp]['default'];value=m['parameters'][d[1:]] if d.startswith('$') else float(d);assert 0<=float(value)<=1
   ex[target]=dict(kind='constant',value=float(value),origin='original material unconnected default',source_field=source);continue
  assert len(links)==1;l=links[0];key=(l['from'],int(l['from_port']));ty=out_type(g,*key)
  if key not in by_source:
   i=len(pp);by_source[key]=i;pp.append(('port'+str(i),ty));out['connections'].append(edge(key[0],key[1],'gen_outputs',i))
  ex[target]=dict(kind='module',port=by_source[key],native_source_node=key[0],native_source_port=key[1],native_type=ty,source_field=source)
 # Actual original truth export changes only original top-level normal node sizes. After moving them preserve that exact native resolution adjustment.
 for x in kids:
  if x['type'] in ('normal_map','normal_map2') and 'size' in x.get('parameters',{}):
   oldsize=x['parameters']['size'];x['parameters']['size']=N.bit_length()-1
   changes.append(dict(path=[name,x['name']],type=x['type'],old=oldsize,new=x['parameters']['size']))
 retained_count=len(kids)
 out['nodes'] += [ios('gen_inputs',[], -1000),ios('gen_outputs',pp,1000)]
 remote_nodes=[x for x in kids if x['type']=='remote']
 if not remote_nodes:
  assert 'gen_parameters' not in names
  out['nodes'].append(dict(name='gen_parameters',type='remote',parameters={},node_position=dict(x=0,y=-1000),seed_int=0,widgets=[]))
 elif not any(x['name']=='gen_parameters' for x in remote_nodes):
  # Actual get_named_parameters scans all remotes. Do not invent rewrites when a named root control would be lost.
  assert not out.get('parameters'),'Donor has named root parameters but no existing gen_parameters node'
 return out,ex,changes,remotes,retained_count
def compose(mapping,N):
 assert set(mapping)<=set(FIELD) and {'albedo','normal'}<=set(mapping)
 groups=collections.OrderedDict();consts={}
 for k,row in mapping.items():
  assert isinstance(row,dict)
  if 'constant' in row:
   assert k in SCALAR and set(row)=={'constant'} and 0<=float(row['constant'])<=1
   consts[k]=dict(kind='constant',value=float(row['constant']),origin='explicit paid scalar')
  else:
   path=pathlib.Path(row['graph']).resolve();assert path.is_file() and 'issuer_private' not in str(path).lower()
   src=row.get('field',k);assert src in FIELD
   if k in SCALAR:assert src in SCALAR
   else:assert src==k
   groups.setdefault(path,[]).append((k,src))
 stock=load(native.MODEL);m=dict(name='Material',type='material',parameters=copy.deepcopy(stock['parameters']),node_position=dict(x=1200,y=0),seed_int=0,export_paths={});m['parameters']['size']=N.bit_length()-1
 root=dict(name='ComposedAuthorModules',type='graph',parameters={},node_position=dict(x=0,y=0),seed_int=0,label='Independent paid original author modules',shortdesc='',longdesc='',nodes=[m],connections=[])
 receipt=[]
 for i,(path,fields) in enumerate(groups.items()):
  g=load(path);name=f'DonorModule{i:03d}';mod,ex,changes,remotes,count=module(g,name,fields,N)
  receipt.append(dict(source_graph=str(path),source_sha256=native.sha(path),module=name,requested_fields=fields,outputs=ex,remote_removed_terminal_links=remotes,retained_nonterminal_nodes=count,native_resolution_only_changes=changes))
  if any(r['kind']=='module' for r in ex.values()):root['nodes'].append(mod)
  for k,row in ex.items():
   if row['kind']=='module':root['connections'].append(edge(name,row['port'],'Material',next(j for j,x in enumerate(stock['shader_model']['inputs']) if x['name']==FIELD[k])))
   else:consts[k]=row
 for k,row in consts.items():
  val=row['value'];j=next(j for j,x in enumerate(stock['shader_model']['inputs']) if x['name']==FIELD[k]);d=stock['shader_model']['inputs'][j]['default'];base=m['parameters'][d[1:]] if d.startswith('$') else float(d)
  if val==float(base):continue
  nm='Constant_'+k;root['nodes'].append(dict(name=nm,type='uniform_greyscale',parameters=dict(color=val),node_position=dict(x=400,y=100+j*50),seed_int=0))
  root['connections'].append(edge(nm,0,'Material',j))
 native.verify_graph(root)
 return root,dict(scope='STATIC ONLY: original author graph/ios typed module composition, exact source nodes/parameters paid in standalone program. Native execution and visual verdict not established.',donors=receipt,constants=consts,field_mapping=mapping,native_resolution=N)
def main():
 p=argparse.ArgumentParser();p.add_argument('--mapping',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--resolution',type=int,choices=(256,512,2048),required=True);a=p.parse_args()
 assert not a.out.exists();g,r=compose(load(a.mapping),a.resolution);a.out.parent.mkdir(parents=True,exist_ok=True);raw=native.canon(g);a.out.write_bytes(raw)
 packet=a.out.with_suffix('.oegcan');assert not packet.exists();native.pack(raw,a.resolution,packet);w,decoded,gg=native.unpack(packet);assert w==a.resolution and decoded==raw and gg==g
 r.update(composed_graph_sha256=native.sha(a.out),actual_graph_bytes=a.out.stat().st_size,actual_packet_bytes=packet.stat().st_size,actual_packet_bpp=8*packet.stat().st_size/w**2,actual_packet_sha256=native.sha(packet),exact_program_roundtrip=True)
 native.save(a.out.with_suffix('.composition.json'),r);print(json.dumps(r,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
