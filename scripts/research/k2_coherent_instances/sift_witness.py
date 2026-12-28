"""Actual mat207 atlas source-specific branch reuse witness via original OpenCV 5.1.0 SIFT and affine RANSAC. No ground-truth alpha encoded."""
from pathlib import Path
import itertools,json,hashlib,time,sys
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3]; W=ROOT/'artifacts/tmp_probes/k2_coherent_instances_20261228';R=ROOT/'artifacts/gate_reports/k2_coherent_instances_20261228';W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import restrict_cpu,sha,write_json
restrict_cpu();cv2.setNumThreads(2);cv2.setRNGSeed(207)
P=ROOT/'datasets/bistro/objects/natural/bushes/buxus/buxus_diff.dds'
raw=np.array(Image.open(P).convert('RGBA'));N=raw.shape[0];assert raw.shape==(4096,4096,4)
alpha0=raw[:,:,3]; alpha=cv2.resize(alpha0,(2048,2048),interpolation=cv2.INTER_AREA)>=128
rgb=cv2.resize(raw[:,:,:3],(2048,2048),interpolation=cv2.INTER_AREA); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
# Segmentation of actual source connected branches is only a feature search domain, never decoder side information.
n,lab,stats,cent=cv2.connectedComponentsWithStats(alpha.astype(np.uint8),connectivity=8)
ids=[i for i in range(1,n) if stats[i,4]>=2048];ids.sort(key=lambda i:int(stats[i,4]),reverse=True)
sift=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.015); feat={}
for i in ids:
 x,y,w,h,a=map(int,stats[i]); m=(lab[y:y+h,x:x+w]==i).astype(np.uint8)*255
 k,d=sift.detectAndCompute(gray[y:y+h,x:x+w],m); xy=np.array([(kp.pt[0]+x,kp.pt[1]+y) for kp in k],dtype=np.float32);feat[i]=(xy,d)
 print('component',i,'bbox',(x,y,w,h),'area',a,'features',len(k),flush=True)
print('matching',len(ids),flush=True);bf=cv2.BFMatcher(cv2.NORM_L2);results=[]
def rat(a,b):
 return {p.queryIdx:p.trainIdx for pair in bf.knnMatch(a,b,k=2) if len(pair)==2 for p,q in [pair] if p.distance<.78*q.distance}
for i,j in itertools.combinations(ids,2):
 p,d=feat[i];q,e=feat[j]
 if d is None or e is None or min(len(d),len(e))<2:continue
 fw=rat(d,e);bw=rat(e,d);mm=[(a,b) for a,b in fw.items() if bw.get(b)==a]
 if len(mm)<4:continue
 x=np.asarray([p[a] for a,b in mm]);y=np.asarray([q[b] for a,b in mm]);m,inl=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=2.0,maxIters=3000,confidence=.995,refineIters=20)
 if m is None:continue
 inl=inl[:,0].astype(bool); cnt=int(inl.sum());
 if cnt<4:continue
 # Actual full component independent resampling under measured transform; quantify area and appearance agreement.
 sx,sy,sw,sh,sa=map(int,stats[i]);tx,ty,tw,th,ta=map(int,stats[j]);sm=(lab[sy:sy+sh,sx:sx+sw]==i).astype(np.uint8);tm=(lab[ty:ty+th,tx:tx+tw]==j)
 mlocal=m.copy();mlocal[:,2]+=m[:,:2]@np.array([sx,sy])-np.array([tx,ty]);wm=cv2.warpAffine(sm,mlocal,(tw,th),flags=cv2.INTER_NEAREST)>0
 union=int((wm|tm).sum());inter=int((wm&tm).sum());
 if not inter:continue
 wr=cv2.warpAffine(rgb[sy:sy+sh,sx:sx+sw],mlocal,(tw,th),flags=cv2.INTER_LINEAR);target=rgb[ty:ty+th,tx:tx+tw];mae=float(np.mean(np.abs(wr[wm&tm].astype(np.float32)-target[wm&tm].astype(np.float32)))/255)
 points=y[inl];span=np.ptp(points,axis=0); bboxfrac=float(span[0]*span[1]/max(tw*th,1));
 results.append(dict(src=i,dst=j,source_area=sa,target_area=ta,matches=len(mm),inliers=cnt,inlier_fraction=cnt/len(mm),transform=m.tolist(),support_bbox_fraction=bboxfrac,intersection_texels_at_half=inter,source_target_component_iou=inter/max(union,1),overlap_fraction_of_target=inter/ta,overlap_rgb_MAE=mae))
results.sort(key=lambda d:(d['source_target_component_iou']*d['support_bbox_fraction'],d['inliers']),reverse=True)
for r in results[:8]:print(r,flush=True)
if results:
 b=results[0]; i,j=b['src'],b['dst'];sx,sy,sw,sh,sa=map(int,stats[i]);tx,ty,tw,th,ta=map(int,stats[j]);m=np.array(b['transform']);ml=m.copy();ml[:,2]+=m[:,:2]@np.array([sx,sy])-np.array([tx,ty]);sm=(lab[sy:sy+sh,sx:sx+sw]==i).astype(np.uint8);tm=(lab[ty:ty+th,tx:tx+tw]==j);wm=cv2.warpAffine(sm,ml,(tw,th),flags=cv2.INTER_NEAREST)>0;wr=cv2.warpAffine(rgb[sy:sy+sh,sx:sx+sw],ml,(tw,th),flags=cv2.INTER_LINEAR);t=rgb[ty:ty+th,tx:tx+tw];a=np.where(tm[:,:,None],t,40).astype(np.uint8);bim=np.where(wm[:,:,None],wr,40).astype(np.uint8);both=Image.new('RGB',(tw*2,th));both.paste(Image.fromarray(a),(0,0));both.paste(Image.fromarray(bim),(tw,0));both.save(R/'best_branch_affine_AB.png')
report=dict(material_index=207,source=str(P),source_hash=sha(P),opencv=cv2.__version__,dimensions=[4096,4096],feature_resolution=[2048,2048],foreground_half=int(alpha.sum()),components=[dict(id=i,bbox=list(map(int,stats[i,:4])),area=int(stats[i,4]),features=len(feat[i][0])) for i in ids],pair_witnesses=results,status='ACTUAL_SOURCE_BRANCH_AFFINE_REUSE_WITNESS_NOT_COMPRESSION',note='Alpha is used to localize source candidates only. No paid packet or claim of reconstructing entire material; report overlap and support for genuine full-component reuse.')
write_json(R/'sift_branch_witness.json',report)
print('DONE',len(results),flush=True)