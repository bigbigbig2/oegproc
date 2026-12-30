"""One fixed actual rank3 paid experiment, no visual feedback. All old normal/spec bytes retained."""
from actual_color_capacity import *
import struct,time,copy
sys.path.insert(0,str(BASE/'frozen_receiver'));from tiled_slot import TiledSlot,encode_tiled_slot
from tiled_receiver import Material
from reference_joint_color_layers import Shared,FactorSlot,matrix_bytes
sys.path.insert(0,str(R/'scripts/research/k2_scene_bundle_replay'));from bundle import Bundle
PACK=T/'k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/actual_primary_source_quality_0050.oegsc';PH='0ae37ba45f26f4d322076cdf799925a8e185143b768c8a4c2d3420e2c8553bab'
C=T/'k2_scene_ai_joint_compile_20261230/catalog_stage4_cold/actual_merged_candidate_catalog.json'
def ref(p):p=Path(p);return dict(path=str(p),B=p.stat().st_size,sha256=sha(p))
def covariance(a):
 n=0;su=np.zeros(6,'f8');g=np.zeros((6,6),'f8')
 for _,_,z in tiles(a,'train'):
  z=z.reshape(-1,6).astype('f8');su+=z.sum(0);g+=z.T@z;n+=len(z)
 mu=su/n;cov=g/n-np.outer(mu,mu);w=np.repeat([1/np.sqrt(np.trace(cov[:3,:3])),1/np.sqrt(np.trace(cov[3:,3:]))],3)
 eig,V=np.linalg.eigh(cov*w[:,None]*w[None,:]);ix=np.argsort(eig)[::-1];return mu,w,V[:,ix][:,:3],eig[ix]
def diag(src,dec):
 d=src.astype('i2')-dec.astype('i2');return np.abs(d).sum((0,1),dtype='f8')
def main():
 assert sha(PACK)==PH;b=Bundle(PACK);q=b.routes[2];assert q['id']=='native_slot_tiled_002';co={x['role']:x for x in q['components']}
 for x in q['components']:b.verify_blob(x['sha256'])
 oldrgb=co['slot:13']['B']+co['slot:89']['B'];assert oldrgb==174912
 a,refs=get_raw();mu,w,V,eig=covariance(a);basis=V/w[:,None]
 assert np.allclose(eig,J(W/'actual_author_color_capacity.json')['eig'],atol=1e-9)
 # Fixed rank3 based on actual paired source eigensystem and red independent chroma.
 # Fixed whole color budget 110,000B before actual paid matrix and receiver code,
 # no parameter or target sweep; existing original TiledSlot independently allocates.
 budget=110000
 reg=dict(source_capacity_SHA=sha(W/'actual_author_color_capacity.json'),source_refs=refs,actual_prior_scene_SHA=PH,actual_old_rgb_B=oldrgb,actual_old_retained_normal_B=co['slot:11']['B'],actual_old_retained_spec_B=co['slot:15']['B'],fixed_rank=3,fixed_latent_budget_B=budget,fixed_codec='original TiledSlot 512 numeric independent physical scalar OpenJPEG/LERC/PNG as original exact cost allocation, no color MCT',scope='True complete source raw native RGB pair; no ignored/padding region; physical other fields unchanged, actual source-independent canonical aliases. One fixed candidate, not a rate sweep or visual acceptance.')
 dump(W/'preregister_rank3.json',reg)
 lo=np.full(3,np.inf);hi=np.full(3,-np.inf)
 for part in ('train','heldout'):
  for _,_,z in tiles(a,part):
   f=((z-mu)*w)@V;lo=np.minimum(lo,f.min((0,1)));hi=np.maximum(hi,f.max((0,1)))
 latent=np.empty((N,N,4),np.uint8);latent[...,3]=255
 idealmae=np.zeros(6,'f8');sst=np.zeros(6,'f8');sse=np.zeros(6,'f8')
 for part in ('train','heldout'):
  for y,x,z in tiles(a,part):
   f=((z-mu)*w)@V;code=np.rint(np.clip((f-lo)/(hi-lo),0,1)*255).astype('u1');latent[y:y+K,x:x+K,:3]=code
   pred=np.clip(mu+f@basis.T,0,1);idealmae+=np.abs(srgb(z)-srgb(pred)).sum((0,1));sse+=((z-pred)**2).sum((0,1));sst+=((z-mu)**2).sum((0,1))
 pmat=W/'joint_color_matrix.oegclr';pmat.write_bytes(matrix_bytes(mu,basis,lo,hi));p=W/'joint_color_layers.oegtile';t0=time.perf_counter()
 enc=encode_tiled_slot(p,65534,latent,7,'numeric',oldrgb,budget);del latent
 shared=Shared(p,pmat)
 old={i:TiledSlot(PACK,*b.blobs[co[f'slot:{i}']['sha256']][:2]) for i in (11,13,15,89)}
 # Actual full native RGB diagnostic (no visual hard gate): true prior same paid codec,
 # true candidate factors independently decoded; no source payload reused.
 met=[]
 for im,src in zip((13,89),a):
  prior=old[im];factor=FactorSlot(shared,im);se0=np.zeros(3,'f8');se1=np.zeros(3,'f8');st=np.zeros(3,'f8');ae0=np.zeros(3,'f8');ae1=np.zeros(3,'f8');source_mean=LUT[src[::4,::4]].mean((0,1))
  for y in range(0,N,K):
   for x in range(0,N,K):
    orig=src[y:y+K,x:x+K];p0=prior.window(x,y,K,K);p1=factor.window(x,y,K,K);p0=np.stack([p0[j] for j in range(3)],-1);p1=np.stack([p1[j] for j in range(3)],-1)
    z=LUT[orig];se0+=((z-LUT[p0])**2).sum((0,1));se1+=((z-LUT[p1])**2).sum((0,1));st+=((z-source_mean)**2).sum((0,1));ae0+=diag(orig,p0);ae1+=diag(orig,p1)
  met.append(dict(slot=im,current_paid_linear_R2=(1-se0/st).tolist(),candidate_paid_linear_R2=(1-se1/st).tolist(),current_paid_srgb_code_MAE=(ae0/(N*N)).tolist(),candidate_paid_srgb_code_MAE=(ae1/(N*N)).tolist()))
 newrgb=p.stat().st_size+pmat.stat().st_size
 rec=dict(preregister_SHA=sha(W/'preregister_rank3.json'),matrix=ref(pmat),latent=ref(p),actual_tiled_cost=enc,actual_prior_color_B=oldrgb,actual_new_color_B=newrgb,actual_net_saved_B=oldrgb-newrgb,actual_new_group_private_B=co['slot:11']['B']+co['slot:15']['B']+newrgb,rank3_ideal_raw_R2=(1-sse/stt).tolist() if False else (1-sse/sst).tolist(),rank3_ideal_srgb_code_MAE=(idealmae/(N*N)*255).tolist(),actual_comparisons=met,actual_elapsed_s=time.perf_counter()-t0)
 dump(W/'actual_rank3_encode_receipt.json',rec);print('ACTUAL_COLOR_RANK3',json.dumps({k:v for k,v in rec.items() if k!='actual_tiled_cost'},indent=2),flush=True)
def decode():
 assert sha(PACK)==PH;b=Bundle(PACK);q=b.routes[2];co={x['role']:x for x in q['components']}
 catalog={x['id']:x for x in J(C)['candidate_recipes']};recipe=copy.deepcopy(catalog[q['id']]);assert [x['sha256'] for x in recipe['components']]==[x['sha256'] for x in q['components']]
 for r in recipe['components']:
  assert sha(r['path'])==r['sha256'];b.verify_blob(r['sha256'])
 p=W/'joint_color_layers.oegtile';pmat=W/'joint_color_matrix.oegclr';enc=J(W/'actual_rank3_encode_receipt.json');assert enc['latent']['sha256']==sha(p) and enc['matrix']['sha256']==sha(pmat)
 roles={r['role']:r for r in recipe['components']};bind=Path(roles['shared_sg2mr_binding']['path']).read_bytes();shared=Shared(p,pmat)
 slots={11:TiledSlot(roles['slot:11']['path']),15:TiledSlot(roles['slot:15']['path']),13:FactorSlot(shared,13),89:FactorSlot(shared,89)}
 # Complete native original physical consumers. Only paid factors; existing normal/spec exact.
 z=shared.slot.full();full={11:slots[11].full(),15:slots[15].full(),13:shared.rgb(z,13),89:shared.rgb(z,89)};del z
 prior=J(T/'k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/selected_native_and_mips/actual_all254_native_pair_routes.json');assert prior['actual_scene_pack_sha256']==PH;priorrows={r['material']:r['candidate'] for r in prior['rows']}
 records=[]
 for mi in (2,18,71):
  m=Material(mi,bind,slots);assert m.w==m.h==N
  dest=W/f'mat_{mi:03d}_native_u8.npy';v=np.lib.format.open_memmap(dest,mode='w+',dtype='u1',shape=(N,N,9));h=hashlib.sha256();y=0;pr=priorrows[mi];assert sha(pr['path'])==pr['file_sha256'];old=np.load(pr['path'],mmap_mode='r')
  exact=np.zeros(6,'i8')
  for row in m.full_strips(256,full):
   v[y:y+len(row)]=row;h.update(row.tobytes());exact+=np.count_nonzero(row[...,3:]!=old[y:y+len(row),...,3:],axis=(0,1));y+=len(row)
  assert y==N;v.flush()
  pages=[]
  for x,y in ((0,0),(1024,1024),(3840,3840)):
   page,r=m.page(x,y);ex=v[np.ix_(np.arange(y-16,y+272)%N,np.arange(x-16,x+272)%N)];assert np.array_equal(page,ex)
   pages.append(dict(origin=[x,y],max_code_delta=0,**r))
  del v;records.append(dict(mi=mi,native_path=str(dest),file_sha256=sha(dest),actual_native_u8_SHA=h.hexdigest(),actual_native_shape=[N,N,9],physical_noncolor_code_changes=exact.tolist(),actual_288_cold_pages=pages))
  print('ACTUAL_NATIVE',mi,records[-1],flush=True)
 # Same actual old shared code components and unchanged physical slot bytes; add new
 # paid fixed decoder wrapper and matrix/layer stream. No old diffuse slot role blobs.
 nsr=Path(__file__).with_name('reference_joint_color_layers.py');recipe['components']=[r for r in recipe['components'] if r['role'] not in ('slot:13','slot:89')]+[dict(role='joint_color_factors',**ref(p)),dict(role='joint_color_matrix',**ref(pmat)),dict(role='reference_joint_color_layers.py',**ref(nsr))]
 recipe['id']='native_slot_tiled_002_joint_author_color_rank3';recipe['decoder']='oeg_hbs_joint_color_layers_v1';recipe['source_score']=None;recipe['actual_independent_native_materials']=records;recipe['expected_native_SHA']={str(v['mi']):v['actual_native_u8_SHA'] for v in records};recipe['actual_group_private_B']=enc['actual_new_group_private_B'];recipe['scope']='Actual two authored diffuse slots jointly reconstructed from paid rank3 linear numeric factors, original exact other paid slot payload, original SG2MR. Source-free full native and actual 288 bounded restart. Independent visual/product Mip/BC/GPU not certified.'
 dump(W/'actual_scene_candidate_recipe_directory.json',dict(candidate_recipes=[recipe],actual_source_pack_SHA=PH,scope='Candidate only; new explicit trusted reader adapter required.'))
 dump(W/'actual_native_receipt.json',dict(encode_receipt_SHA=sha(W/'actual_rank3_encode_receipt.json'),recipe=recipe,actual_new_decoder_source_B=nsr.stat().st_size,actual_net_group_B_after_new_decoder_if_unique=enc['actual_net_saved_B']-nsr.stat().st_size))
if __name__=='__main__':
 (main if sys.argv[1]=='encode' else decode)()
