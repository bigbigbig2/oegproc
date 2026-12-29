# Exact actual executed source artifact SHA256 a86656a75826adcbb1b44c0277c59b501e75a66defe3564cd7caf6149204862c; rooted replay adapter only.
from pathlib import Path
import json,hashlib,urllib.request,re,secrets,random,time,collections,os
ROOT=Path(__file__).resolve().parents[3]
W=Path(os.environ['OEG_Q2_AUTHENTIC_SELECT_REPLAY']).resolve(); assert W != ROOT/'artifacts/tmp_probes/k2_authentic_holdout_20261229/issuer_private'; W.mkdir(parents=True,exist_ok=True)
CORPUS=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus'
NODES=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker/author/addons/material_maker/nodes'
API='https://www.materialmaker.org/api'
OLD={55,303,331,1023,1099,545,2077,2087,366,678,1241,2079,169,156,2080,221,391,446,2086}
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,d):assert not p.exists();p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n','utf8')
# Restrict finite genuine stock operator families; include only original node definitions on disk.
allow={'material','bricks','bricks2','bricks3','fbm','fbm2','fbm3','noise','voronoi','voronoi2','gradient','shape','perlin','transform','transform2','math','invert','blend','blend2','warp','colorize','fill_to_gradient','fill_to_gradient2','bevel','slope_blur','normal_map','normal_map2','constant','uniform','uniform_greyscale','tones','tonality','tones_range','tones_step','tones_map','fill_to_random_grey','fill_to_random_grey2','fill_to_random_color','fill_to_random_color2','occlusion','occlusion2','gaussian_blur','fast_blur','greyscale','noise_anisotropic','mirror','tile2x2','tiler','adjust_hsv','dilate','directional_noise','scratches','remap','sharpen','curve','gradient_map','checker','checkerboard','checker2','truchet','wave','weave','weave2'}
allow={x for x in allow if (NODES/f'{x}.mmg').is_file()}
d=json.loads((CORPUS/'actual_public_author_metadata.json').read_bytes())
eligible=[x for x in d if x['id'] not in OLD and x['type']==0 and x['license']=='CC0' and re.search(r'brick|tile|stone|concrete|plaster|cement|fabric|cloth|wood|metal|floor|wall|rock|marble|slate|worn|rust',x['name']+' '+x.get('tags',''),re.I)]
# Public metadata only names/text; use independently shuffled order, not author source selection after observing encoder.
seed=int(os.environ.get('OEG_Q2_AUTHENTIC_SELECT_SEED','11014684069230806256'));random.Random(seed).shuffle(eligible)
write(W/'source_selection_prereg.json',dict(seed=seed,metadata_sha=sha((CORPUS/'actual_public_author_metadata.json').read_bytes()),source_candidates_private=[x['id'] for x in eligible[:40]],public_allowed_operator_types=sorted(allow),public_min_nodes=8,public_max_nodes=14,source_selection='First authentic original public CC0 material in randomized metadata subset satisfying exact stock source criteria. Old corpus excluded; no graph structure fabricated. Source must connect actual albedo and normal. Bounded 40 actual API checks.'))
rows=[]
for row in eligible[:40]:
 i=row['id'];u=API+'/getMaterial?id='+str(i)
 try:
  with urllib.request.urlopen(u,timeout=12) as f:b=f.read();assert f.status==200
  (W/f'api_{i}.json').write_bytes(b);g=json.loads(b)['json'];g=json.loads(g) if isinstance(g,str) else g
  ns=g.get('nodes',[]);types=[x.get('type') for x in ns]; mats=[x for x in ns if x.get('type')=='material']
  data=json.dumps(g,separators=(',',':'),ensure_ascii=False).encode()
  reject=[]
  if not (8<=len(ns)<=14):reject.append('node_count')
  if len(mats)!=1:reject.append('not_single_stock_material')
  if not all(x in allow for x in types):reject.append('nonpublic_alphabet')
  if any(x.get('shader_model') or x.get('nodes') for x in ns):reject.append('inline_or_nested_custom')
  if re.search(r'\.(?:png|jpg|jpeg|tga|exr|dds|tiff|ptex|webp)"',data.decode(),re.I):reject.append('external_file')
  if mats:
   connect={int(x['to_port']) for x in g.get('connections',[]) if x['to']==mats[0]['name']}
   if not {0,4}<=connect:reject.append('missing_color_or_normal')
   if any(k in connect for k in (3,8)):reject.append('unrepresented_emission_or_sss')
  if not any(t in types for t in ('normal_map','normal_map2')):reject.append('no_native_normal')
  rows.append(dict(id=i,result=';'.join(reject) or 'selected',actual_nodes=len(ns),types=types,api_sha=sha(b),graph_sha=sha(data)))
  if not reject:
   p=W/'actual_original_author.ptex';p.write_bytes(data)
   write(W/'selected_private.json',dict(metadata=row,actual_graph_sha=sha(data),actual_graph_B=len(data),source_url=u,actual_public_api_sha=sha(b),selected_scan_count=len(rows)))
   print('AUTHENTIC_SOURCE_SELECTED',len(rows),len(ns),sha(data),flush=True);break
 except Exception as e:rows.append(dict(id=i,error=repr(e)))
 time.sleep(.12)
write(W/'actual_source_selection_audit.json',dict(attempts=rows,selected=(W/'selected_private.json').exists()))
if not (W/'selected_private.json').exists():print('AUTHENTIC_SOURCE_NONE',len(rows),flush=True)
