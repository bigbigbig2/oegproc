# Actual complete all-axis source geometry audit artifact SHA256 814ee53493eca6fc657dd1ea2252542d66ad0de27af6014531821e9dab5159b5; standalone replay path adaptation only.
from pathlib import Path
import os,sys,time,json,math,hashlib
os.environ["OMP_NUM_THREADS"]="4";os.environ["OPENBLAS_NUM_THREADS"]="4";os.environ["MKL_NUM_THREADS"]="4"
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts/research/k2_upv")]
import numpy as np,cv2
from common import restrict_cpu,sha
restrict_cpu();cv2.setNumThreads(2)
from oegproc.gltf_io import UniversalGltfScene
from oegproc import paths
DIR=Path(sys.argv[1]).resolve();DIR.mkdir(parents=True,exist_ok=True);assert not (DIR/"result_axis_min.json").exists(), "Use fresh replay directory; preserve actual original evidence."
C35=ROOT/"artifacts/gate_reports/k2_intrinsic_relief_20261228/C35_source_variants/actual_source_slot_inventory.json"
CENSUS=ROOT/"artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json"
src=json.loads(C35.read_text("utf8"));rows={r["im_id"]:r for r in src["rows"]}
assert src["source_ledger_sha"]==sha(CENSUS)
scene=UniversalGltfScene(paths.BISTRO_GLTF_PATH)
g=scene.gltf
ds=np.array([.1,.25,.5,1,2,5])
f=1080/(2*math.tan(math.radians(60/2)))
cuts=2.5*f/ds
# Exact area/counter thresholds; source mesh triangle differential may be rank-one.
# Histograms for empirical area quantiles 0.01–1e9 tex/m, log steps 0.005 dex.
bins=np.r_[0.,10.**np.arange(-2,9.005,.005),np.inf]
def rec():
 return dict(geo=np.zeros(len(bins)-1),mx=np.zeros(len(bins)-1),geoc=np.zeros(len(bins)-1),mxc=np.zeros(len(bins)-1),mn=np.zeros(len(bins)-1),mnc=np.zeros(len(bins)-1),
             area=0.,world_deg=0,uv_rank0=0,uv_rank1=0,area_uv_rank0=0.,area_uv_rank1=0.,tris=0,
             high=np.zeros((3,len(ds))),max_geo=0.,max_mx=0.,max_mn=0.,min_geo=float("inf"),min_mx=float("inf"),min_mn=float("inf"),
             material=set(),mesh=set(),node=set(),slots=set())
records={i:rec() for i in rows}
unknown_slots=set();allbindings=set();fails=[]
lo=np.full(3,np.inf);hi=np.full(3,-np.inf)
triangle_count=0;area_world=0.;world_deg=0;rawtris=0;meshset=set();matset=set();bounds_nodes=0
nodes=g["nodes"];scene_ids=g.get("scenes")
def tree(root):
 out=set();stack=list(root)
 while stack:
  i=int(stack.pop())
  if i in out: continue
  out.add(i);stack.extend(nodes[i].get("children",[]))
 return out
active=tree(scene_ids[g.get("scene",0)]["nodes"]) if scene_ids else set(range(len(nodes)))
mesh_nodes=[(ni,nd) for ni,nd in enumerate(nodes) if ni in active and "mesh" in nd]
for n,(ni,nd) in enumerate(mesh_nodes):
 mi=int(nd["mesh"]);matid=g["meshes"][mi]["primitives"][0].get("material")
 meshset.add(mi)
 p=scene.read_primitive(mi);wm=scene.world_mat(ni)
 wp=np.asarray(p.position,dtype=np.float64)@wm[:3,:3].T+wm[:3,3]
 if len(wp):lo=np.minimum(lo,wp.min(0));hi=np.maximum(hi,wp.max(0));bounds_nodes+=1
 tri=p.triangles;rawtris+=len(tri)
 if matid is not None:
  matset.add(matid)
  mat=scene.material(matid)
 else:mat=None
 groups={}
 for key,b in (mat.bindings.items() if mat else []):
  allbindings.add((int(matid),key,b.image))
  if b.image not in rows:unknown_slots.add((int(matid),key,b.image));continue
  assert tuple(b.size)==tuple(rows[b.image]["native_hw"][::-1]),(mi,key,b.size,rows[b.image]["native_hw"])
  if b.uv_set not in p.uv_sets:fails.append([ni,mi,matid,key,b.image,"missing_uv_set"]);continue
  uv=b.sampled_uv(p.uv_sets).astype(np.float64)*np.array(b.size,dtype=np.float64)
  identity=(b.image,b.uv_set,json.dumps(b.transform,sort_keys=True),tuple(b.size))
  if identity not in groups: groups[identity]=(uv,[key])
  else: groups[identity][1].append(key)
 for k in range(0,len(tri),65536):
  tr=tri[k:k+65536];a=wp[tr[:,1]]-wp[tr[:,0]];b=wp[tr[:,2]]-wp[tr[:,0]]
  cross=np.linalg.norm(np.cross(a,b),axis=1)
  la=np.linalg.norm(a,axis=1)
  good=(cross>1e-12)&(la>1e-12)&np.all(np.isfinite(a),axis=1)&np.all(np.isfinite(b),axis=1)
  triangle_count+=int(good.sum());world_deg+=int((~good).sum());area_world+=float((cross[good]*.5).sum())
  e1=a[good];e2=b[good];l=la[good];h=cross[good]/l
  proj=np.sum(e1*e2,axis=1)/l
  area=cross[good]*.5
  tr=tr[good]
  for ident,(uv,keys) in groups.items():
   im=ident[0];r=records[im];r["world_deg"]+=int((~good).sum());r["tris"]+=len(tr);r["area"]+=float(area.sum())
   r["material"].add(int(matid));r["mesh"].add(mi);r["node"].add(ni);r["slots"].update(keys)
   d1=uv[tr[:,1]]-uv[tr[:,0]];d2=uv[tr[:,2]]-uv[tr[:,0]]
   j1=d1/l[:,None];j2=(d2-j1*proj[:,None])/h[:,None]
   det=np.abs(j1[:,0]*j2[:,1]-j1[:,1]*j2[:,0])
   aa=np.sum(j1*j1,axis=1);bb=np.sum(j2*j2,axis=1);ab=np.sum(j1*j2,axis=1)
   vmax=np.sqrt(np.maximum(0,.5*(aa+bb+np.hypot(aa-bb,2*ab))))
   gm=np.sqrt(det)
   vmin=np.divide(det,vmax,out=np.zeros_like(det),where=vmax>0)
   rank0=vmax<=1e-9;rank1=(~rank0)&(gm<=1e-9)
   r["uv_rank0"]+=int(rank0.sum());r["uv_rank1"]+=int(rank1.sum())
   r["area_uv_rank0"]+=float(area[rank0].sum());r["area_uv_rank1"]+=float(area[rank1].sum())
   for j,val in enumerate((gm,vmax,vmin)):
    name=("geo","mx","mn")[j]
    if len(val):
     r[name]+=np.histogram(val,bins,weights=area)[0]
     r[name+"c"]+=np.histogram(val,bins)[0]
     r["high"][j]+=np.array([area[val>=q].sum() for q in cuts])
     r["max_"+name]=max(r["max_"+name],float(val.max()));r["min_"+name]=min(r["min_"+name],float(val.min()))
 scene._primitives.pop(mi,None)
 if (n+1)%100==0:print("NODES",n+1,len(mesh_nodes),"triangles",triangle_count,flush=True)
def qhist(a,q):
 if a.sum()<=0:return None
 k=min(len(a)-1,int(np.searchsorted(np.cumsum(a),q*a.sum(),side="left")))
 return 0. if k==0 else math.sqrt(bins[k]*bins[k+1]) if math.isfinite(bins[k+1]) else float(bins[k])
qs=[.05,.1,.25,.5,.75,.9,.95,.99]
res=[];totalB=sum(r["bytes"] for r in rows.values());cost_area_hist=np.zeros((3,len(bins)-1));coveredB=0
for im,r in records.items():
 old=rows[im]
 out=dict(im_id=im,uri=old["uri"],role=old["role"],bytes=old["bytes"],native_hw=old["native_hw"],
          inventory_materials=old["referencing_materials"],actual_live_materials=sorted(r["material"]),nodes=sorted(r["node"]),meshes=sorted(r["mesh"]),slots=sorted(r["slots"]),
          triangle_count=r["tris"],world_area=r["area"],world_degenerate_count=r["world_deg"],uv_rank0_count=r["uv_rank0"],uv_rank1_count=r["uv_rank1"],
          world_area_rank0=r["area_uv_rank0"],world_area_rank1=r["area_uv_rank1"])
 if r["area"]>0:
  coveredB+=old["bytes"]
  for j,name in enumerate(("geo","mx","mn")):
   cost_area_hist[j]+=r[name]/r[name].sum()*old["bytes"]
   kv=[qhist(r[name],q) for q in qs]
   qc=[qhist(r[name+"c"],q) for q in qs]
   out[name]=dict(area_quantile_texels_per_m=kv,triangle_quantile_texels_per_m=qc,
                  exact_min=r["min_"+name],exact_max=r["max_"+name],
                  area_ratio_ge_2p5_tex_per_pixel=(r["high"][j]/r["area"]).tolist(),
                  median_texels_per_pixel_at_distances=(kv[3]*ds/f).tolist(),
                  distance_m_for_2p5_tpp_at_q05_q10_median_q90_q95=[2.5*f/kv[i] if kv[i]>0 else None for i in (0,1,3,5,6)])
 res.append(out)
res.sort(key=lambda x:-x["bytes"])
summ={}
for j,name in enumerate(("geo","mx","mn")):
 summ[name]=dict(cost_weighted_slot_normalized_area_quantiles_texels_per_m=[qhist(cost_area_hist[j],q) for q in qs],
     cost_weighted_quantiles_of_slot_area_medians_texels_per_m=[None for q in qs],
     per_distance=[])
 for k,d in enumerate(ds):
  valid=[r for r in res if name in r]
  cost_area=sum(r["bytes"]*r[name]["area_ratio_ge_2p5_tex_per_pixel"][k] for r in valid)
  r0=dict(distance_m=float(d),density_threshold=float(cuts[k]),cost_weighted_area_equivalent_B=cost_area,
     slot_cost_B_with_min_surface_area_fraction_oversampled={str(a):sum(r["bytes"] for r in valid if r[name]["area_ratio_ge_2p5_tex_per_pixel"][k]>=a-1e-12) for a in (.1,.5,.9,.95,.99,1.)})
  # Actual byte saving is not inferred; this is a source conditional geometry statistic.
  summ[name]["per_distance"].append(r0)
 ar=sorted((r[name]["area_quantile_texels_per_m"][3],r["bytes"]) for r in res if name in r)
 aa=np.array([x[0] for x in ar]);ww=np.cumsum([x[1] for x in ar])
 summ[name]["cost_weighted_quantiles_of_slot_area_medians_texels_per_m"]=[float(aa[np.searchsorted(ww,q*ww[-1])]) for q in qs]
for r in res: 
 if "geo" in r and "mx" in r:
  pass
receipt=dict(source_gltf=str(paths.BISTRO_GLTF_PATH),source_gltf_sha256=sha(paths.BISTRO_GLTF_PATH),c35_inventory_sha256=sha(C35),
    dimensions="glTF authoritative meters; source static scene world transform, no frame.visibility",
    active_scene=g.get("scene",0),all_nodes=len(nodes),active_nodes=len(active),mesh_nodes=len(mesh_nodes),all_meshes=len(g["meshes"]),unique_live_meshes=len(meshset),
    unique_live_materials=len(matset),raw_instance_triangles=rawtris,valid_world_triangles=triangle_count,world_degenerate_triangles=world_deg,
    world_aabb_min=lo.tolist(),world_aabb_max=hi.tolist(),world_extent=(hi-lo).tolist(),geometry_world_triangle_area=area_world,
    all_bindings_count=len(allbindings),unaccounted_bindings=sorted(unknown_slots),missing_uv_failures=fails,
    inventory_slots=len(rows),covered_slot_B=coveredB,total_inventory_B=totalB,uncovered_slot_B=totalB-coveredB,
    view=dict(vertical_resolution_px=1080,vertical_fov_deg=60,focal_px=f,orthogonal_depth_m=ds.tolist(),threshold_texels_per_pixel=2.5),
    area_percentile_qs=qs,histogram_log10_density_step=.005,
    note="Unique source slot old bytes across actual active material users; area fraction weighted over all instances of each binding with exact duplicate bindings deduplicated. Source texture wrap/clamp derivatives measured prewrap; clamp outside not corrected, no visibility assumptions. Surface normal frontoparallel at orthogonal depth; singular values not screen projected; min singular axis is the necessary geometric test for isotropic decimation. Cost-weighted area equivalent is descriptive, NOT savings, product acceptance or actual demand. No algorithm.",
    summary=summ,slots=res)
(DIR/"result_axis_min.json").write_text(json.dumps(receipt,indent=2,ensure_ascii=False,allow_nan=False)+"\n","utf8")
print(json.dumps({k:receipt[k] for k in ("all_nodes","active_nodes","mesh_nodes","all_meshes","unique_live_meshes","raw_instance_triangles","valid_world_triangles","world_degenerate_triangles","world_extent","inventory_slots","covered_slot_B","uncovered_slot_B","summary")},indent=2),flush=True)
