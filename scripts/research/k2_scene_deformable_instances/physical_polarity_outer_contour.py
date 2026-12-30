"""One semantic correction to frozen actual prerequisite; no parameter search."""
from paired_source_partition import *
from scipy.ndimage import binary_fill_holes,find_objects
def main():
 global O
 orig=O;dst=orig/'physical_polarity_outer_contour';dst.mkdir(exist_ok=False);q=j(M);es={a['author_base_stem']:a for a in q['actual_entries']}
 save(dst/'frozen_semantic_correction.json',dict(original_prereg_SHA=h(orig/'fixed_preregister.json'),method='Same fixed paired Otsu pipeline; visual source establishes bright stone vs dark stone, select respective polarity; fill closed interior holes as covered appearance instead of geometric holes, use same minarea/contour epsilon. No fitting or thresholds changed, no candidate/visual evaluator.',polarities={200:'bright',202:'dark'}))
 for key,mi,n in [('cobble_02',200,2048),('pavement_cobblestone_01',202,4096)]:
  d=dst/f'mat{mi}';d.mkdir();e=es[key];ys=[load_diff(e['actual_pair_raw_srcs'][a]['diff'],n) for a in ('a','b')];views=[]
  for y in ys:
   lo,hi=np.percentile(y,(5,95));views.append(np.clip((y-lo)/(hi-lo),0,1))
  mean=(views[0]+views[1])*.5;joint=gaussian_filter(mean-.5*gaussian_filter(mean,64*n/2048,mode='wrap'),2*n/2048,mode='wrap')
  th=threshold_otsu(joint);mask=(joint>th if mi==200 else joint<th).astype(np.uint8)
  ksize=int(2*n/2048)+1;mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(ksize,ksize)))
  nr,l,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8);keep=np.flatnonzero(stats[:,cv2.CC_STAT_AREA]>=512*(n/2048)**2);keep=keep[keep>0];out=np.zeros((n,n),np.int32)
  boxes=find_objects(l)
  # Work per authentic connected component; filled interior includes paint/stone chips.
  for i,jj in enumerate(keep,1):
   sl=boxes[jj-1];m=binary_fill_holes(l[sl]==jj);out[sl][m]=i
  p,rows=encode_regions(out,n,2*n/2048);pkt=d/'geometry.oegdip';pkt.write_bytes(p);dec=decode_regions(pkt.read_bytes());a=out>0;b=dec>0;vis=cv2.cvtColor((views[1]*255).astype(np.uint8),cv2.COLOR_GRAY2BGR);edges=cv2.morphologyEx(a.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0;vis[edges]=[40,50,255];cv2.imwrite(str(d/'full_native_partition_overlay.png'),vis);Image.open(d/'full_native_partition_overlay.png').resize((1024,1024),Image.Resampling.BOX).save(d/'full_native_partition_preview.png');np.save(d/'source_only_labels.npy',out)
  # Genuine 16 angular ray support prerequisite: convexity not assumed, measure simple single exterior.
  # Contour geometry paid regardless, no full physical representation asserted.
  num=len(rows);largest=max((x[1] for x in rows),default=0);r=dict(material=mi,regions=num,nonborder_regions=sum(not x[2] for x in rows),coverage=float(a.mean()),largest_fraction=largest/(n*n),paid_geometry_B=len(p),actual_geometry_SHA=h(pkt),decoded_union_iou=float((a&b).sum()/max(1,(a|b).sum())),source_labels_SHA=h(d/'source_only_labels.npy'),threshold=float(th),scope='Semantic polarity/outer contour correction only. Geometry source-only prerequisite; no visual or codec claim.')
  save(d/'actual_partition_receipt.json',r);print(r,flush=True)
if __name__=='__main__':main()
