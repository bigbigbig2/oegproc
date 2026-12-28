# Actual source-fit artifact SHA256 646dc36e3bb9a0ff1a2e7801609b672ca0a3fe68b8fa207ffd0e7a67c9fcedfb; standalone path adaptation only.
"""C36 independent actual mat35 original author graph parameter fit. Source physical shape only."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d
from PIL import Image
p=Path(sys.argv[1]).resolve()
def sha(x):return hashlib.file_digest(Path(x).open('rb'),'sha256').hexdigest()
s=np.load(p/'canonical_source.npz');nx,ny=s['nx'],s['ny'];rgb=s['albedo'];h,w=nx.shape;tex=p/'initial_native2048'
n=np.asarray(Image.open(next(tex.glob('*normal.png'))),np.float32)[:,:,:3]/127.5-1
a=np.asarray(Image.open(next(tex.glob('*albedo.png'))),np.float32)[:,:,:3]/255
nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny))
source=np.sqrt(nx*nx+ny*ny)/np.maximum(.1,nz);author=np.sqrt(n[:,:,0]**2+n[:,:,1]**2)/np.maximum(.1,n[:,:,2])
yy=np.arange(h)*14/h;xx=np.arange(w)*7/w;row=np.floor(yy).astype(int)%14;dy=np.abs(((yy+.5)%1)-.5)*h/14;dx=np.abs(((xx[None,:]-.5*(row[:,None]%2)+.5)%1)-.5)*w/7;dist=np.minimum(dy[:,None],dx)
edge=(dist>=3)&(dist<17);interior=dist>=22;joint=dist<3
def gain(k,quant):
 S=np.quantile(source[k],quant);A=np.quantile(author[k],quant)
 fit=minimize_scalar(lambda l:float(np.mean((np.log(np.maximum(S,1e-5))-np.log(np.maximum(A*np.exp(l),1e-5)))**2)),bounds=(np.log(.01),np.log(2)),method='bounded')
 return float(np.exp(fit.x)),S.tolist(),A.tolist()
# Distinct original physical edge and noise branches; interior low tail limited by 8-bit normal codes.
ge,se,ae=gain(edge,[.75,.90,.95]);gi,si,ai=gain(interior,[.75,.90,.95])
d=json.loads((p/'source_topology_initial_author.ptex').read_bytes());nodes={x['name']:x for x in d['nodes']}
for k,g in [('normal_map',gi),('normal_map_2',ge),('normal_map_3',gi)]:
 nodes[k]['parameters']['param1']=float(nodes[k]['parameters']['param1']*g)
# True original source mean cross section from canonical image-row signed gradient.
# Source phase center near integer seam: physically integrate symmetric slopes from mortar edge to face height.
bins=146;ph=np.floor(np.arange(h)*14/h*bins).astype(int)%bins
avg=np.median(ny/np.maximum(.1,nz),axis=1)
f=np.bincount(ph,weights=avg,minlength=bins)/np.maximum(np.bincount(ph,minlength=bins),1)
f=gaussian_filter1d(f,.6,mode='wrap')
x=np.linspace(0,1,6);distances=3.+x*13.16
def cyc_interp(u):
    return np.interp(np.mod(u,bins),np.arange(bins+1),np.r_[f,f[0]])
u=np.linspace(3.,16.16,128);sym=np.maximum(0,.5*(cyc_interp(-u)-cyc_interp(u)))
z=np.r_[0,cumulative_trapezoid(sym,u)];z=z/max(float(z[-1]),1.e-8);values=np.interp(distances,u,z)
# Use original normal branch colorize_6 existing gradient solely; no new function/node.
v=nodes['colorize_6']['parameters']['gradient'];old=v['points'];v['points']=[{'a':1.,'b':float(t),'g':float(t),'r':float(t),'pos':float(k)} for k,t in zip(x,values)]
# Actual original color-only gradient and uniform: empirically compress color variation and map the median to source tile palette.
Scol=np.median(rgb[interior],axis=0);Acol=np.median(a[interior],axis=0)
contrast=float(np.clip(rgb[interior].mean(1).std()/max(a[interior].mean(1).std(),1e-6),.05,1.0));ratio=Scol/np.maximum(Acol,1e-6)
pal=nodes['colorize']['parameters']['gradient']['points'];oldpal=np.array([[q['r'],q['g'],q['b']] for q in pal]);center=np.median(oldpal,axis=0)
target_center=np.clip(center*ratio,0,1)
def recolor(v):return np.clip(target_center+(np.asarray(v)-center)*ratio*contrast,0,1)
for q in pal:
 c=recolor([q['r'],q['g'],q['b']]);q.update(r=float(c[0]),g=float(c[1]),b=float(c[2]))
u0=nodes['uniform']['parameters']['color'];col=recolor([u0['r'],u0['g'],u0['b']]);u0.update(r=float(col[0]),g=float(col[1]),b=float(col[2]))
out=p/'mat35_author_final.ptex';assert not out.exists();out.write_text(json.dumps(d,separators=(',',':'),ensure_ascii=False),'utf-8')
r={'source_mat':35,'source_native_wh':[2048,2048],'source_topology':[14,7], 'source_roll_initial':[0,0],'source_edge_quantiles':se,'actual_author_initial_edge_quantiles':ae,'edge_gain':ge,'source_interior_quantiles':si,'actual_author_initial_interior_quantiles':ai,'noise_gain':gi,'source_integrated_crosssection_positions':x.tolist(),'source_integrated_crosssection_heights':values.tolist(),'source_phase_symmetric_profile':sym.tolist(),'source_stone_srgb_median':Scol.tolist(),'actual_author_initial_stone_srgb_median':Acol.tolist(),'actual_per_channel_color_ratio':ratio.tolist(),'source_vs_initial_color_contrast_scale':contrast,'initial_graph_sha256':sha(p/'source_topology_initial_author.ptex'),'final_graph_sha256':sha(out),'source_data_sha256':sha(p/'canonical_source.npz'),'source_schema_only': 'Three original normal_map linked strength params; existing normal-only colorize_6 scalar gradient source integrated crosssection; existing albedo-only colorize and uniform palette controls. No new nodes/algorithm. Physical source AO/rough/metal/Aux will remain previously paid source base.'}
(p/'source_fit_receipt.json').write_text(json.dumps(r,indent=2),'utf-8');print(json.dumps({k:v for k,v in r.items() if k!='source_phase_symmetric_profile'},indent=2),flush=True)
