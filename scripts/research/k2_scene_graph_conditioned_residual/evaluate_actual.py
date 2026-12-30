"""Read-only scientific evaluator after independent decode. No data feeds receiver."""
from __future__ import annotations
import json
import numpy as np
import graph_residual as g
def grad(a):
 return np.diff(a,axis=0),np.diff(a,axis=1)
def main():
 g.low();results=[]
 for mi in (202,203,215):
  a,ac=g.anchor(mi);s,src=g.source(mi,a);d=g.O/str(mi);e=g.j(d/'encode_receipt.json');dec=g.j(d/'decode_receipt.json')
  maps={m:np.memmap(d/(m+'_native_pages.raw'),dtype=np.uint8,mode='r',shape=ac.shape) for m in g.MODES}
  sse={m:np.zeros(9) for m in g.MODES};ge={m:0. for m in (*g.MODES,'anchor')};sen=0.
  for k in range(a['pages']):
   y=src[k];ys=y[...,3:5].astype(np.float32);sg=grad(ys);sen+=sum(np.sum(x*x,dtype=np.float64) for x in sg)
   gg=grad(ac[k][...,3:5].astype(np.float32));ge['anchor']+=sum(np.sum((x-z)**2,dtype=np.float64) for x,z in zip(sg,gg))
   for m,z in maps.items():
    v=z[k];sse[m]+=g.energy(y,v)
    rg=grad(v[...,3:5].astype(np.float32));ge[m]+=sum(np.sum((x-u)**2,dtype=np.float64) for x,u in zip(sg,rg))
  arms={}
  for m in g.MODES:
   assert sse[m].tolist()==e['arms'][m]['err'],'independent decode source SSE differs'
   q=e['arms'][m]
   arms[m]=dict(actual_residual_B=q['B'],actual_anchor_plus_residual_B=q['group_private_total_B'],actual_nine_code_sse=float(sse[m].sum()),actual_normal_sse=float(sse[m][3:5].sum()),actual_normal_gradient_error_vs_anchor=ge[m]/ge['anchor'],actual_source_gradient_error_ratio=ge[m]/sen,source_sse_exact_to_encode=True,packet_SHA=q['sha'],native_page_SHA=dec['arms'][m]['file_SHA'])
  results.append(dict(material=mi,anchor_B=a['anchor_packet_B'],anchor_nine_sse=sum(e['anchor_sse']),anchor_normal_sse=sum(e['anchor_sse'][3:5]),arms=arms,encode_receipt_SHA=g.sha(d/'encode_receipt.json'),decode_receipt_SHA=g.sha(d/'decode_receipt.json')))
 agg={}
 for m in g.MODES:
  agg[m]=dict(private_B=sum(x['arms'][m]['actual_anchor_plus_residual_B'] for x in results),nine_sse=sum(x['arms'][m]['actual_nine_code_sse'] for x in results),normal_sse=sum(x['arms'][m]['actual_normal_sse'] for x in results))
  agg[m]['private_bpp']=8*agg[m]['private_B']/41943040
  agg[m]['with_full_shared_model_B']=agg[m]['private_B']+549720
  agg[m]['cohort_bpp_with_full_model']=8*agg[m]['with_full_shared_model_B']/41943040
 r=dict(status='ACTUAL_INDEPENDENT_NATIVE_CAPACITY_COMPARISON',materials=results,aggregate=agg,charged_model_B=549720,logical_texels=41943040,old_unique_source_slots_B=1046719+783426,scope='Three actual paid packets per mode, paired shared paid anchors. Source-only finite differences within native pages for normal high-frequency diagnostic, not visual veto. Baseline spatial and condition graph both have identical path transform. Full model charged once across scene; cohort all-in above target. No new independent 3D quality, Mip, Halo, GPU certificate. Source slot old source unique dedup, no actual scene replacement claim.')
 g.js(g.O/'actual_final_capacity_receipt.json',r);print(json.dumps(r,indent=2))
if __name__=='__main__':main()
