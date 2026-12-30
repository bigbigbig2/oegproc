"""Source-only author-family raw DDS census, actual unique slot ledger and spatial D4/phase.
No independent evaluator, no decoder artifact, no hidden source condition.
"""
from pathlib import Path
import os,sys,json,hashlib,math,re,collections,time,ctypes
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1')
import numpy as np,cv2
from PIL import Image
from scipy import ndimage
R=Path(r'D:\oegproc');D=R/'datasets/bistro';W=R/'artifacts/tmp_probes/k2_scene_author_family_audit_20261230'
C=R/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json';L=R/'artifacts/tmp_probes/k2_scene_specialized_compiler_20261229/actual_scene_specialization_source_ledger.json'
cv2.setNumThreads(2);ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def j(p):return json.loads(p.read_text('utf-8-sig'))
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def fam(uri):
 p=Path(uri);d=p.parent.name.lower()
 if 'streetlight' in d:return 'metal'
 if 'shared/tiling' not in uri.replace('\\','/').lower():return None
 if d.startswith('brick') or d=='plaster_bricks_01':return 'brick'
 if d.startswith('pavement'):return 'pavement'
 if d.startswith('concrete') or d.startswith('plaster'):return 'concrete_plaster'
 if d.startswith('roofing'):return 'roof'
 if d.startswith('wood'):return 'wood'
 if any(z in d for z in ('metal','bronze')):return 'metal'
 return None
def role(uri):
 s=Path(uri).stem.lower()
 return 'normal' if s.endswith('_ddna') else 'diffuse' if s.endswith('_diff') else 'specular' if s.endswith('_spec') else None
def raw_feature(a,role):
 if role=='normal':
  xy=a[:,:,:2].astype('f4')*(2/255)-1;return np.linalg.norm(xy,axis=-1).astype('f4')
 return (a[:,:,:3].astype('f4')@np.array([.2126,.7152,.0722],np.float32))/255
def bands(f):
 low=cv2.GaussianBlur(f,(0,0),4,borderType=cv2.BORDER_REFLECT101)
 # periodic filtering via scipy (true author tiling); no crop leak.
 lo=ndimage.gaussian_filter(f,4,mode='wrap');hi=f-ndimage.gaussian_filter(f,1.5,mode='wrap');mid=ndimage.gaussian_filter(f,1.5,mode='wrap')-ndimage.gaussian_filter(f,8,mode='wrap')
 return f,lo,mid,hi
def cc(a,b):
 A=a.ravel().astype('f8');B=b.ravel().astype('f8');A-=A.mean();B-=B.mean()
 den=np.linalg.norm(A)*np.linalg.norm(B)
 return float(A@B/den) if den>1e-12 else 0.
def d4(x,z):
 a=np.rot90(x,z%4)
 return np.flip(a,axis=1) if z>=4 else a
def roll(a,shift):return np.roll(a,(shift[1],shift[0]),axis=(0,1))
def find(a,b):
 # Low/mid band phase alignment; evaluate independent hi band without fitting shifts to it.
 best=None
 for z in range(8):
  x=np.ascontiguousarray(d4(a[2],z),np.float32);y=np.ascontiguousarray(b[2],np.float32)
  if float(x.std())<1e-7 or float(y.std())<1e-7:continue
  delta,response=cv2.phaseCorrelate(x,y);base=(int(round(delta[0])),int(round(delta[1])))
  for off in (base,(-base[0],-base[1]),(0,0)):
   m=cc(roll(x,off),y);score=abs(m)
   if best is None or score>best[0]:best=(score,z,off,float(response),m)
 return best
def score_pair(ia,ib,feat,raw):
 a,b=feat[ia],feat[ib];fit=find(a[256],b[256])
 if fit is None:return dict(status='constant_or_no_phase_signal')
 _,z,sh,resp,_=fit
 # Same normalized periodic offset refined once to nearest 512 pixel based on mid band only, for actual resolution scales.
 x=np.ascontiguousarray(d4(a[512][2],z),np.float32);y=np.ascontiguousarray(b[512][2],np.float32);sx,sy=2*sh[0],2*sh[1]
 best=max((abs(cc(roll(x,(sx+dx,sy+dy)),y)),sx+dx,sy+dy) for dx in (-1,0,1) for dy in (-1,0,1));_,sx,sy=best
 def measure(k,shift):
  return [cc(roll(d4(v,z),shift),w) for v,w in zip(a[k],b[k])]
 m=measure(512,(sx,sy));m0=measure(256,sh);z0=[cc(v,w) for v,w in zip(a[512],b[512])]
 # Raw RGB/XY actual sample correspondence at common512. For normal, treat this only as raw channel statistics, not physically interpreted transformation.
 A=roll(d4(raw[ia][512],z),(sx,sy)).astype('f4');B=raw[ib][512].astype('f4')
 af=A.reshape(-1,4);bf=B.reshape(-1,4);x0=af[:,0];y0=bf[:,0]
 # Same phase raw source scalar affine fit, deterministic train/eval split at checkerboard. No hidden evaluator.
 iy,ix=np.indices((512,512));train=((iy+ix)%2==0).ravel();test=~train
 aa=np.concatenate([af[train,:3],np.ones((train.sum(),1),np.float32)],1);coef=np.linalg.lstsq(aa[::4],bf[train,:3][::4],rcond=None)[0]
 pred=np.concatenate([af[test,:3],np.ones((test.sum(),1),np.float32)],1)@coef
 den=float(np.sum((bf[test,:3]-bf[test,:3].mean(0))**2,dtype=np.float64));rs=float(1-np.sum((pred-bf[test,:3])**2,dtype=np.float64)/max(den,1e-6))
 return dict(status='ACTUAL_D4_PHASE_ALIGNMENT',D4=z,phase_shift_at256=list(sh),actual_integer_phase_at512=[sx,sy],phase_response=resp,corr256=list(m0),corr512=list(m),same_unaligned_corr512=z0,raw_RGB_affine_holdout_explained_variance=rs,raw_alpha_corr512=cc(A[:,:,3],B[:,:,3]))
def main():
 W.mkdir(exist_ok=True);assert not (W/'preregister.json').exists()
 census=j(C);ledger=j(L);group={s:g['group_id'] for g in ledger['old_scene_groups_by_fee'] for s in g['slot_ids']}
 active={}
 for m in census['materials']:
  for s in m['slots']:
   if s['im_id'] not in active:active[s['im_id']]=s|dict(group=group[s['im_id']])
 paths={str((D/s['uri']).resolve()).lower():s for s in active.values()}
 rows=[];seen=set()
 for sid,s in active.items():
  uri=s['uri'];f=fam(uri);k=role(uri)
  if not f or not k:continue
  p=D/uri;assert p.is_file() and p.resolve().is_relative_to(D.resolve());seen.add(str(p.resolve()).lower())
  rows.append(dict(id='slot'+str(sid),slot=sid,group=s['group'],family=f,role=k,uri=uri,actual_source_slot_old_B=s['bytes'],materials=s['referencing_materials'],path=str(p),active=True,source_file_SHA=sha(p)))
 # Investigate true author same-folder unused original/variant files ONLY as evidence;
 # no paid scene credit, any eventual base must be separately charged.
 for d in (D/'textures/shared/tiling').iterdir():
  if not d.is_dir():continue
  for p in d.glob('*.dds'):
   uri=p.relative_to(D).as_posix();f=fam(uri);k=role(uri);key=str(p.resolve()).lower()
   if not f or not k or key in seen:continue
   rows.append(dict(id='author_unused:'+uri,slot=None,group=None,family=f,role=k,uri=uri,actual_source_slot_old_B=0,materials=[],path=str(p),active=False,source_file_SHA=sha(p)))
 pr=dict(actual_unique_source_slot_count=len(active),actual_unique_source_slot_old_B=sum(s['bytes'] for s in active.values()),actual_scene_ledger_SHA=sha(L),actual_census_SHA=sha(C),author_sources=['https://imanoldelgado.artstation.com/projects/bnJrE','https://80.lv/articles/elite3d-breaks-down-the-lumberyard-bistro'],actual_family_sources=rows,protocol='Actual raw DDS author domain; same-role named families across distinct source slots/closure, plus true author unused same-folder a/b variants as contextual evidence only, never free. Full raw file hashes and actual old slot fee. D4+periodic phase at256/512 mid-band only; evaluate raw/multiscale correlations and heldout raw RGB affine fit without independent metrics. Not original author graph recovery or visual threshold.',scales=[256,512],bands=['raw','Gaussian4 low','Gaussian1.5-Gaussian8 mid','source-Gaussian1.5 high'],licensed_local_original_assets=True)
 dump(W/'preregister.json',pr);print('PREREG',sha(W/'preregister.json'),'slots',len(active),'family rows',len(rows),flush=True)
 raw={};feat={}
 for r in rows:
  with Image.open(r['path']) as im:
   im=im.convert('RGBA');r['actual_native_wh']=list(im.size);raw[r['id']]={k:np.asarray(im.resize((k,k),Image.Resampling.BOX)).copy() for k in [256,512]}
  feat[r['id']]={k:bands(raw_feature(raw[r['id']][k],r['role'])) for k in [256,512]}
 groups=collections.defaultdict(list)
 for r in rows:groups[(r['family'],r['role'])].append(r)
 pair=[]
 for (f,k),rr in groups.items():
  cnt=0
  for i,a in enumerate(rr):
   for b in rr[i+1:]:
    if not a['active'] and not b['active']:continue
    # For unused author variation only compare same folder explicitly; distinct active all.
    if not(a['active'] and b['active']) and Path(a['uri']).parent!=Path(b['uri']).parent:continue
    m=score_pair(a['id'],b['id'],feat,raw);pair.append(dict(a=a['id'],b=b['id'],family=f,role=k,a_active=a['active'],b_active=b['active'],a_group=a['group'],b_group=b['group'],a_old_B=a['actual_source_slot_old_B'],b_old_B=b['actual_source_slot_old_B'],same_raw_file_SHA=a['source_file_SHA']==b['source_file_SHA'],**m));cnt+=1
  print('FAMILY',f,k,len(rr),cnt,flush=True)
  dump(W/'partial_pair_rows.json',pair)
 by={r['id']:r for r in rows};full=dict(status='ACTUAL_AUTHOR_RAW_VARIANT_PHASE_AUDIT',preregister_SHA=sha(W/'preregister.json'),source_rows=rows,pairs=pair,actual_active_family_unique_old_B=sum(r['actual_source_slot_old_B'] for r in rows),scope='Actual raw DDS full hashes, named families, source-only multiscale phase on common 256/512; no encoder candidate; unused author files not scene assets or savings.')
 dump(W/'actual_author_family_raw_audit.json',full);print('COMPLETE',len(pair),sha(W/'actual_author_family_raw_audit.json'),flush=True)
 for m in sorted([p for p in pair if p['status']=='ACTUAL_D4_PHASE_ALIGNMENT'],key=lambda q:abs(q['corr512'][3]),reverse=True)[:22]:print('TOP',m['a'],m['b'],m['family'],m['role'],m['a_old_B'],m['b_old_B'],m['corr512'],m['raw_RGB_affine_holdout_explained_variance'],flush=True)
if __name__=='__main__':main()
