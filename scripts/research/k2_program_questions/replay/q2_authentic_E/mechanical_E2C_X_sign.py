"""Single mechanical correction of established material exporter X sign only.
E2 candidate_01 was actually tested with original bias, all other parameters immutable.
"""
import pathlib,json,numpy as np,cv2
import native_composition_search as n
import exploratory_E2_paid_geometry_grain as e
P=pathlib.Path(__file__).parent
E=P/'blind_E2';O=P/'blind_E2C';O.mkdir(exist_ok=False)
r=json.loads((E/'candidate_frozen_manifest.json').read_text())
assert n.sha(E/'actual_program.e2v')==r['packet_sha256']
meta,_,pts,ofs,hier=e.parse(E/'actual_program.e2v')
q=r['history'][1];assert q['params']==dict(grain='fbm',grain_amp=.08,geom_amp=.15,strength=.5,bias='original')
# Rebuild precisely same actually executed source graph; compare after relocating its exact native probe paths.
g=e.build(q['params'],meta);original=e.relocate(g,(E/'paid_geometry_probe'/'actual_paid_geometry_mask.png',E/'paid_geometry_probe'/'actual_paid_geometry_height.png'),512)
for v in original['nodes']:
 if v['type'] in ('material','normal_map2'):v['parameters']['size']=9
actual=json.loads((E/'candidate_01'/'candidate.ptex').read_text());assert n.canon(original)==n.canon(actual)
bias=next(x for x in g['nodes'] if x['name']=='Bias');orig=bias['parameters']['color']['r'];bias['parameters']['color']['r']=1.-orig
# Exact independent generated vector probe, no free source image.
mask,paths=e.raster(meta,pts,ofs,hier,512,O/'paid_geometry_probe')
fields,qual=n.run_graph(e.relocate(g,paths,512),O/'one_actual_qualification',512)
interior=cv2.erode((mask==0).astype('u1'),np.ones((9,9),'u1'))>0
means=[float(fields[k][interior].mean()) for k in ('nx','ny')]
# Preserve observed actual means; qualification not a threshold or search criterion.
meta=meta|dict(mechanical_normal_bias_fix={'prior_E2_attempt':1,'original_normal_export':'$normal_tex($uv)*vec3(-1.0, 1.0, -1.0)+vec3(1.0, 0.0, 1.0)','changed_only':'Bias.parameters.color.r = 1-r','old_r':orig,'new_r':1.-orig,'observed_probe_mean':means})
p=O/'actual_program.e2v';nb=e.pack(p,meta,g,pts,ofs,hier);assert nb<=26214
mm,gg,pp,oo,hh=e.parse(p);fm,fp=e.raster(mm,pp,oo,hh,2048,O/'independent_paid_vector_native_2048')
v,rec=n.run_graph(e.relocate(gg,fp,2048),O/'independent_native_2048',2048)
out=O/'actual_decoded_2048.npz';np.savez(out,**v)
r2=dict(scope='E2C single deterministic X sign mechanical implementation correction of actually tested E2 candidate01; no fitting or parameter change beyond coordinate semantics; original E2 frozen',original_E2_packet_sha=r['packet_sha256'],prior_actual_graph_sha=q['native']['graph_sha256'],actual_packet_bytes=nb,bpp=nb*8/2048**2,packet_sha256=n.sha(p),native_sha256=n.sha(out),qualification_native=qual,qualification_physical_mean=means,actual_full_normal_mean=[float(v[k].mean()) for k in ('nx','ny')],actual_native=rec,actual_program=q['params'],mechanical_fix=meta['mechanical_normal_bias_fix'])
(O/'candidate_frozen_manifest.json').write_text(json.dumps(r2,indent=2),encoding='utf8')
print(json.dumps(r2,indent=2),flush=True)
