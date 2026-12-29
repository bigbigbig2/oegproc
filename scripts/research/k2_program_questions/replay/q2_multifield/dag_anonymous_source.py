"""Read only formal anonymous source observations; never open native NPZ, escrow or labels."""
import hashlib,json,io
from dag_source_prompt_exact import INSTRUCTION,MARK,source_prompt,map_description
IDS=('T11','T12','T13','T14')
INPUT_SHA={'T11':'d78ecd89d16fce707e7e18be20f531decc94337bf723c02cc1908e4e608f94af','T12':'edbdc635fc4a43fe1973ffb688f8fd34d1667ffb7d63ba7571381d256d4d7099','T13':'53538a344f73b1b23c07a41d79d8d0b00381d68e355f2089541e75b19c0e734e','T14':'62a455ed303216945c363d96ac619fb0966b4a5c7db9062f434845c2b3a35b28'}
ORDERS={'T11':['base_color','normal','sheen','specular_tint'],'T12':['base_color','normal'],'T13':['base_color','normal'],'T14':['normal']}
h=lambda b:hashlib.sha256(b).hexdigest()
def observation(z,case,mode,metadata_only=False):
 assert case in IDS and mode in ('compact','full')
 prefix=case+'/'
 def get(n):
  name=prefix+n
  if n=='manifest.json' and name not in z.namelist():name='manifest.json'
  return z.read(name)
 rb=get('manifest.json');manifest=json.loads(rb);assert manifest['anonymous_id']==case and len(manifest['private_truth_escrow_sha'])==64
 fb=get('field_manifest.json');fm=json.loads(fb);assert fm['anonymous_id']==case and fm['native_wh']==[512,512] and fm['full_detail_order']==ORDERS[case]
 cb=get('observation.json');db=get('observation_full_detail.json');c=json.loads(cb);d=json.loads(db)
 assert fm['hashes']['observation.json']==h(cb) and fm['hashes']['observation_full_detail.json']==h(db)
 for x in (c,d):
  assert set(x)=={'anonymous_id','prompt','images'} and x['anonymous_id']==case
  assert len(x['prompt'])==1 and x['prompt'][0]['role']=='user'
  con=x['prompt'][0]['content'];assert len(con)==len(x['images'])+1 and all(y=={'type':'image'} for y in con[:-1]) and con[-1]['type']=='text'
 assert c['images'] in (['physical_fields_primary.png'],['physical_fields_primary.png','physical_fields_extra.png'])
 assert d['images']==c['images']+[f'full_{n}.png' for n in ORDERS[case]]
 txt=c['prompt'][0]['content'][-1]['text'];assert txt.count(MARK)==1 and d['prompt'][0]['content'][-1]['text'].startswith(txt)
 maps=[]
 for i,k in enumerate(ORDERS[case]):
  v=fm['full_detail_native_hashes'][k];assert v['actual_native_field_name']==k and v['shape']==[512,512,3] and v['dtype']=='uint8' and fm['hashes'][f'full_{k}.png']==v['png_sha'] and fm['fields'][k]['status'] in ('AUTHORED_NATIVE_MAP','AUTHORED_EXTRA_NATIVE_MAP')
  maps.append(dict(property=k,order=i,width=512,height=512))
 names=(c if mode=='compact' else d)['images'];extra='' if mode=='compact' else map_description(maps,len(c['images']))
 prompt=source_prompt(txt[txt.index(MARK):],len(names),extra)
 receipt={'anonymous_id':case,'source_mode':mode,'actual_manifest_sha':h(rb),'actual_field_manifest_sha':h(fb),'actual_selected_observation_sha':h(cb if mode=='compact' else db),'source_native_display_order':ORDERS[case] if mode=='full' else [],'source_fields_outside_train_full_image_vocabulary':[k for k in ORDERS[case] if k in ('sheen','specular_tint')] if mode=='full' else [],'image_names':names,'declared_png_sha':[fm['hashes'][n] for n in names],'actual_adapted_prompt_sha':h(json.dumps(prompt,ensure_ascii=False,separators=(',',':')).encode()),'source_only':True}
 if metadata_only:return prompt,[],receipt['actual_selected_observation_sha'],receipt
 from PIL import Image
 blobs=[];identity=[]
 for n in names:
  b=get(n);assert h(b)==fm['hashes'][n]
  with Image.open(io.BytesIO(b)) as im:
   assert im.mode=='RGB';rh=h(im.tobytes());sz=list(im.size)
   if n.startswith('full_'):
    k=n[5:-4];assert sz==[512,512] and rh==fm['full_detail_native_hashes'][k]['rawRGB_sha']
   identity.append({'name':n,'png_sha':h(b),'raw_RGB_sha':rh,'size':sz})
  blobs.append(b)
 receipt['actual_verified_images']=identity
 return prompt,blobs,receipt['actual_selected_observation_sha'],receipt
def read_anonymous(z,case,mode):return observation(z,case,mode,False)
