"""Source-only semantic coverage/actual paid fee and genuine shared glyph audit.
Source images are consumed only locally and never embedded in the receipt.
No independent evaluation, no new encoding, no changed candidate.
"""
from pathlib import Path
import sys,json,hashlib,struct,zlib,collections,io,ctypes
import numpy as np,cv2
from PIL import Image
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';W=T/'k2_scene_semantic_graphics_20261230';sys.path.insert(0,str(R/'scripts/research/k2_scene_bundle_replay'))
from bundle import Bundle,ENTRY,HEAD
from basis_replay import GLTF_CODE,DDNA_CODE,BasisReplay
try:ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception:pass
cv2.setNumThreads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(Path(p).read_text('utf-8-sig'))
P=T/'k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/actual_primary_source_quality_0050.oegsc';b=Bundle(P);assert b.size==6519620
I=rd(R/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C35_source_variants/actual_source_slot_inventory.json')['rows'];inv={x['im_id']:x for x in I}
# Source image inspection: these are real visible contents, not filename guesses.
semantic={187:'raised gold hand-lettered Le Petit Coin Restaurant (MASK)',207:'bread/pastry/food photographs, packaging labels and tie fabric atlas',271:'bottle-label atlas with many distinct fonts and pictograms',289:'chalk handwriting menu on board mixed with wood/frame',295:'printed menu including small Le Petit Coin, metallic frame',349:'road sign symbols and ZONE 30',401:'blue road-name sign 17a Arrt RUE DE LE MARVI DUPLOT',417:'original paintings/illustrations atlas, not font',423:'ornate dark frame, not font',615:'ART GALERIE typography + BOULANGERIE bread plate art, MASK',623:'ties and Eiffel tower silhouette, not text',639:'same-name green restaurant sign split across three UV panels',649:'red LIBRAIRIE and large stylized B logo, weathered',685:'green perforation pattern, no text'}
consumers={60,70,93,96,97,112,133,148,149,220,230,232,235,253};selected={b.routes[m]['id']:b.routes[m] for m in consumers};rows=[];blobfees={};rgb_alpha={}
H=struct.Struct('<8sHHHBB');E=struct.Struct('<BBI')
for q in sorted(selected.values(),key=lambda x:x['groups']):
 slots=[]
 for c in q['components']:
  if not c['role'].startswith('slot:'):continue
  raw=b.blob(c['sha256']);mg,w,h,im,mask,n=H.unpack_from(raw);assert mg==b'OEGHBS01';o=H.size;fields=[]
  for i in range(n):
   fm,mode,sz=E.unpack_from(raw,o);o+=E.size;fields.append({'mask':fm,'mode':mode,'payload_B':sz});o+=sz
  assert o+4==len(raw) and zlib.crc32(raw[:-4])==struct.unpack_from('<I',raw,o)[0];blobfees[c['sha256']]=len(raw)
  x=inv[im];s=R/'datasets/bistro'/x['uri'];assert sha(s)==x['source_file_sha'];row={'slot':im,'actual_current_paid_B':len(raw),'sha256':c['sha256'],'source_file_SHA':x['source_file_sha'],'source_path':str(s),'source_native_hw':[h,w],'source_role':x['role'],'source_content_from_visual':semantic.get(im),'paid_fields':fields};slots.append(row)
  if im in semantic:rgb_alpha[im]=row
 rows.append({'group':q['groups'],'materials':q['materials'],'recipe_id':q['id'],'actual_slot_B':sum(x['actual_current_paid_B'] for x in slots),'slots':slots})
# Actual shared shape qualification from the native original source masks.
def source(i):return np.asarray(Image.open(R/'datasets/bistro'/inv[i]['uri']).convert('RGBA'))
a=source(187);f=source(639);side=np.where(a[...,3]>=128,cv2.cvtColor(a[:,:,:3],cv2.COLOR_RGB2GRAY),0)>130;front=cv2.cvtColor(f[:,:,:3],cv2.COLOR_RGB2GRAY)>115
shape=[]
for glyph,box1,box2 in [('L',(286,19,225,203),(1181,1334,280,287)),('e',(495,108,107,112),(1479,1459,133,158)),('dot_i',(1703,79,34,34),(447,351,44,50))]:
 def cut(v,box):
  x,y,w,h=box;return cv2.resize(v[y:y+h,x:x+w].astype('u1'),(128,128),interpolation=cv2.INTER_NEAREST)>0
 x=cut(side,box1);y=cut(front,box2);iou=lambda xx,yy:float((xx&yy).sum()/(xx|yy).sum());cc,mat=cv2.findTransformECC(y.astype('f4'),x.astype('f4'),np.eye(2,3,dtype='f4'),cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,1e-5),None,5);v=cv2.warpAffine(x.astype('u1'),mat,(128,128),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
 shape.append({'glyph':glyph,'actual_source_boxes_xywh':[box1,box2],'normalized_iou':iou(x,y),'actual_ecc':float(cc),'actual_affine':mat.tolist(),'aligned_iou':iou(v,y)})
# Whole-fragment SIFT cannot reasonably establish exact font/style transfer.
sideg=np.where(a[...,3]>=128,cv2.cvtColor(a[:,:,:3],cv2.COLOR_RGB2GRAY),0);SIFT=cv2.SIFT_create(nfeatures=5000);matcher=cv2.BFMatcher();word=[];t=130;s=((sideg>t)*255).astype('u1')[:275];ka,da=SIFT.detectAndCompute(s,None);f=(front*255).astype('u1')
for name,(y0,y1,x0,x1) in [('coin',(250,600,0,1000)),('petit',(1600,2000,0,1050)),('le',(1300,1670,1150,2048))]:
 bb=f[y0:y1,x0:x1];kb,db=SIFT.detectAndCompute(bb,None);mm=matcher.knnMatch(da,db,k=2);good=[i for i,j in mm if i.distance<.75*j.distance];pa=np.float32([ka[i.queryIdx].pt for i in good]);pb=np.float32([kb[i.trainIdx].pt for i in good]);mat,mask=cv2.estimateAffinePartial2D(pa,pb,method=cv2.RANSAC,ransacReprojThreshold=5) if len(good)>=3 else (None,None)
 oo=None
 if mat is not None:
  out=cv2.warpAffine(s,mat,(bb.shape[1],bb.shape[0]))>=128;z=bb>=128;oo=float((out&z).sum()/(out|z).sum())
 word.append({'name':name,'matched_features':len(good),'actual_inliers':None if mask is None else int(mask.sum()),'actual_affine':None if mat is None else mat.tolist(),'aligned_iou':oo})
# Cold dependency regression caused by choosing another group46 route: real lookup rejection.
old=T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_rgb_repaired_full147_scene.oegsc';mini=T/'k2_scene_ai_joint_compile_20261230/catalog_stage4_cold/actual_cost_only_full147_at_0050_cold_accounted.oegsc';new=W/'actual_closed_group12_glyph_opacity.oegsc';deps=[]
for path in (old,mini,P,new):
 x=Bundle(path);deps.append({'file':str(path),'B':x.size,'SHA':sha(path),'actual_code_presence':[{ 'sha256':h,'present':h in x.blobs,'roles':[(r['id'],c['role']) for r in x.metadata['recipes'] for c in r['components'] if c['sha256']==h]} for h in (GLTF_CODE,DDNA_CODE)]})
replay_error=None
try:BasisReplay(b,T/'k2_intrinsic_relief_20261228/C32b_effective_surface/original_lerc/lerc',sha(P))
except ValueError as e:replay_error=str(e)
assert replay_error=='Unknown blob'
code=[{'path':str(p),'B':p.stat().st_size,'SHA':sha(p)} for p in (R/'src/oegproc/gltf_io.py',R/'src/oegproc/legacy_ddna.py')];assert [x['SHA'] for x in code]==[GLTF_CODE,DDNA_CODE]
cold=rd(W/'actual_glyph_group12_cold_receipt.json');op=rd(W/'actual_slot187_opacity_capacity.json')
res={'scope':'Source-only genuine source semantics and exact paid field audit. Local source thumbnails/arrays not exported. No independent visual approval.','actual_source_semantic_groups':rows,'actual_unique_slot_B_touched_not_semantic_savings':sum(blobfees.values()),'source_graphic_color_slot_B_total_not_text_only':sum(x['actual_current_paid_B'] for x in rgb_alpha.values()),'actual_same_title_relevant_slots_B_not_free':sum(c['actual_current_paid_B'] for r in rows for c in r['slots'] if c['slot'] in (187,189,639,641)), 'actual_cross_sign_glyph_shape_observations':shape,'whole_word_sift_negative_or_weak':word,'actual_opacity_capacity':op,'actual_complete_group_receipt':cold,'actual_cold_dependency_regression':{'packages':deps,'missing_fixed_source_code':code,'actual_missing_full_source_B':sum(x['B'] for x in code),'actual_6519620_cold_init_rejected':replay_error,'actual_policy_scope':'GLTF/DDNA fixed project-wide math, no scene data. Existing self-contained BasisReplay explicitly requires both in container. Old 9MB package paid only via now unselected group46; current selected/minimum packs lack them. Need fixed global dependency edge or clearly segregated common runtime contract; do not claim current exact same cold accounting is closed.'},'decision':'Actual slot187 conditioned opacity payload 44,744B smaller, preserving raw MASK cutoff and exact paid edge, improves coarse coverage but worsens fine opacity mean error; complete closed 13 consumers and unchanged other eight channels confirmed. Cross true shared glyphs are a small source scope; no evidence all signs admit semantic program or that 0.7MB touched fees are avoidable. No further slot sweep. A true independent visual judgement remains.'}
print(json.dumps(res,indent=2,allow_nan=False))
