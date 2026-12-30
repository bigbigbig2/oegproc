"""Explicit cost diagnostic using the original HiGHS exact-cover formulation.

Historical source SHA256 f576a32fce054e1a524b3de978da556f65fbec9ccf00d0dc2667e0a55e609985.
This is not an encoder's visual/source-quality optimizer. No independent
judgement or score is consulted. It cannot return a visual acceptance.
The original solver, codec and historical artifacts are preserved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from bundle import HEAD, ENTRY, require

def jbytes(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf8')

def meta(q):
 # Paths, old source fees and source-side optimization diagnostics stay offline.
 # All decoder choice, scene-private blob references, material and slot routes are explicitly paid.
 return {'id':q['id'],'decoder':q['decoder'],'groups':q['groups'],'materials':q['materials'],'slots':q['slots'],'components':[{k:x[k] for k in ('role','sha256','B')} for x in q['components']]}

def meta_bytes(qs,binding,complete,scene_texels):
 pre=b'{"version":1,"complete_closed_scene":'+(b'true' if complete else b'false')+b',"full_scene_logical_texels":'+str(scene_texels).encode()+b',"binding_sha":'+jbytes(binding['sha256'])+b',"recipes":['
 post=b']}'
 return pre+b','.join(jbytes(meta(q)) for q in sorted(qs,key=lambda x:x['id']))+post

def unique_blobs(qs,binding):
 blobs={binding['sha256']:binding}
 for q in qs:
  for b in q['components']:
   h=b['sha256'];require(h not in blobs or blobs[h]['B']==b['B'], 'Conflicting blob length');blobs[h]=b
 return blobs

def select(pool,required,binding,scene_texels,*,mode,budget=None):
 require(mode=="cost-diagnostic", "Source-quality selection is not implemented: comparable lawful source-only scores and their provenance have not been established")
 verified_unique_blob_count=actual_files(pool,binding)
 # Standard original SciPy HiGHS binary MILP: exact group set partition and
 # unique paid resource activation. This is a minimum actual bytes envelope, not
 # an allocation from visual metrics nor a feasible physical product result.
 req=set(required);pool=[q for q in pool if set(q['groups'])<=req];blobs=unique_blobs(pool,binding); hs=sorted(blobs);hx={h:i+len(pool) for i,h in enumerate(hs)}; n=len(pool)+len(hs); # actual metadata cost is additive by recipe + one comma
 complete=len(req)==147; fixed=len(meta_bytes([],binding,complete,scene_texels))+HEAD.size-1
 cost=np.zeros(n,np.float64)
 for i,q in enumerate(pool):cost[i]=len(jbytes(meta(q)))+1
 for h in hs:cost[hx[h]]=blobs[h]['B']+ENTRY.size
 rows=[];lb=[];ub=[]
 for g in sorted(req):
  ii=[i for i,q in enumerate(pool) if g in q['groups']]
  if not ii:return {'status':'missing_actual_candidate_coverage','missing':[g]}
  rows.append({i:1. for i in ii});lb.append(1.);ub.append(1.)
 for i,q in enumerate(pool):
  for h in set(b['sha256'] for b in q['components']):rows.append({i:1.,hx[h]:-1.});lb.append(-np.inf);ub.append(0.)
 rows.append({hx[binding['sha256']]:1.});lb.append(1.);ub.append(1.)
 if budget is not None:rows.append({i:float(c) for i,c in enumerate(cost) if c});lb.append(-np.inf);ub.append(float(budget-fixed))
 M=lil_matrix((len(rows),n),dtype=np.float64)
 for j,row in enumerate(rows):
  for i,v in row.items():M[j,i]=v
 # Explicit diagnostic mode: scores are not consulted, even if present.
 obj=cost
 z=milp(obj,integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(M.tocsr(),np.array(lb),np.array(ub)),options={'time_limit':30})
 if not z.success:return {'status':'no_solution','message':str(z.message)}
 qs=[q for q,v in zip(pool,z.x[:len(pool)]) if v>.5];paid=unique_blobs(qs,binding); exact=HEAD.size+ENTRY.size*len(paid)+len(meta_bytes(qs,binding,complete,scene_texels))+sum(x['B'] for x in paid.values())
 require(int(round(cost@z.x+fixed))==exact and sum(len(q['groups']) for q in qs)==len(req) and set(g for q in qs for g in q['groups'])==req, 'Solver byte or partition inconsistency')
 return {'status':'ACTUAL_CATALOG_COST_ENVELOPE_NON_VISUAL','mode':mode,'visual_assessment':'NOT_PERFORMED','source_quality_optimized':False,'verified_unique_blob_count':verified_unique_blob_count,'selected':[q['id'] for q in qs],'exact_paid_B':exact,'global_binding_B':binding['B'],'solver_message':str(z.message),'scope':'Minimum actual rate over supplied physical files, including known failures. No visual claim, missing catalog alternatives not proven impossible.'}

def actual_files(pool,binding):
    """Check actual byte identity of every candidate blob before cost inference."""
    refs = {}
    for ref in [binding] + [x for q in pool for x in q['components']]:
        ident = ref['sha256']
        p = Path(ref['path'])
        pair = (p.resolve(),ref['B'])
        if pair in refs.get(ident,set()):
            continue
        require(p.is_file() and p.stat().st_size == ref['B'], 'Missing or wrong-size candidate blob')
        with p.open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==ident, 'Candidate blob SHA mismatch')
        refs.setdefault(ident,set()).add(pair)
    return len(refs)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('catalog',type=Path)
    p.add_argument('ledger',type=Path)
    p.add_argument('--mode',required=True,choices=['cost-diagnostic','source-quality'])
    p.add_argument('--budget',type=int)
    a=p.parse_args()
    require(a.mode=='cost-diagnostic','Source-quality selection is unsupported; missing comparable lawful source-only scores')
    cat=json.loads(a.catalog.read_text(encoding='utf-8-sig'))
    ledger=json.loads(a.ledger.read_text(encoding='utf-8-sig'))
    pool=cat['candidate_recipes']; binding=cat.get('binding',cat.get('actual_binding'))
    groups=[x['group_id'] for x in ledger['old_scene_groups_by_fee']]
    require(len(groups)==len(set(groups))==147,'Scene closure group mismatch')
    require(sum(x['actual_logical_native_texels'] for x in ledger['old_scene_groups_by_fee'])==ledger['actual_scene_logical_texels'],'Scene denominator mismatch')
    result=select(pool,groups,binding,ledger['actual_scene_logical_texels'],mode=a.mode,budget=a.budget)
    result.update(candidate_count=len(pool),non_null_source_score_count=sum(q.get('source_score') is not None for q in pool))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
