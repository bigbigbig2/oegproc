"""Real mat13/33, two actual stock Material Maker topology compositions; source-only fit."""
import pathlib,sys,json,math,time,hashlib,copy
import numpy as np, cv2
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter
import native_composition_search as n
ROOT=n.ROOT
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief')]
from common import canonical_source,restrict_cpu,save_ab
from prepare_mesh import export,views_for
restrict_cpu();cv2.setNumThreads(2)
P=pathlib.Path(__file__).parent/'roof13_33'
P.mkdir(exist_ok=False)
W=512;N=4096
sc,md,src=canonical_source(13)
assert src['nx'].shape==(N,N)
source_receipt=ROOT/'artifacts/tmp_probes/k2_three_questions_20261229/Q1_real_roof13_33_source/actual_source_shingle_structure.json'
phase=json.loads(source_receipt.read_text())['source_y_phase']
z=np.sqrt(np.maximum(.025,1.-src['nx']**2-src['ny']**2));sy=np.clip(src['ny']/z,-4,4)
yy=((np.arange(N)+.5)/N-phase)*12;bins=np.floor((yy%1)*256).astype(int)
profile=np.bincount(bins,weights=sy.mean(1),minlength=256)/np.maximum(np.bincount(bins,minlength=256),1)
profile-=profile.mean()
v=cumulative_trapezoid(np.r_[profile,profile[0]],dx=1./256,initial=0);v-=np.linspace(0,v[-1],len(v));v=(v-v.min())/max(1e-8,np.ptp(v))
# The author's gradient_uv uses (u-0.5)/sqrt(2)+0.5, so preserve exact local-coordinate support.
ys=np.linspace(0,1,25);h=np.interp(ys,np.linspace(0,1,257),v)
source_small={k:cv2.resize(a,(W,W),interpolation=cv2.INTER_AREA) for k,a in src.items()}
rgb=src['albedo'][::4,::4]
edge_dark=np.quantile(rgb.reshape(-1,3),.025,axis=0).tolist()
face=np.quantile(rgb.reshape(-1,3),.62,axis=0).tolist()
lip=np.quantile(rgb.reshape(-1,3),.91,axis=0).tolist()
rough=float(src['rough'].mean())
def grad(points):
 return dict(type='Gradient',interpolation=1,points=[dict(pos=float(p),r=float(c[0]),g=float(c[1]),b=float(c[2]),a=1.) for p,c in points])
def graph(top,rot,strength=.22,dx=0.,dy=0.,grain=0.,side=.13):
    ns=[];es=[]
    def add(name,type,params,**kw):ns.append(n.node(name,type,params,**kw));return name
    def edge(a,b,p=0,q=0):es.append(n.connect(a,b,p,q))
    add('Material','material',dict(albedo_color=n.color(1.),ao=1.,depth_scale=.05,emission_energy=1.,flags_transparent=True,metallic=0.,normal=1.,roughness=1.,size=12,sss=1.),export_paths={})
    add('Tiles','bricks3',dict(bevel=.045,columns=7.,corner=.3,mortar=.012,pattern=0,repeat=1.,round=.025,row_offset=.2,rows=12.))
    add('Slope','fill_to_gradient2',dict(grad=grad([(float(.5+(y-.5)/math.sqrt(2)),[.1+.8*q]*3) for y,q in zip(ys,h)]),layers=1,mode=0,r_offset=0.,r_rotate=0.,rotate=float(rot)))
    edge('Tiles','Slope',0,1)
    if top=='sum':
        add('SideScale','math',dict(clamp=False,default_in1=0.,default_in2=side,op=2));edge('Tiles','SideScale')
        add('Geometry','math',dict(clamp=False,default_in1=0.,default_in2=0.,op=0));edge('Slope','Geometry');edge('SideScale','Geometry',1)
    elif top=='product':
        add('Geometry','math',dict(clamp=False,default_in1=0.,default_in2=0.,op=2));edge('Slope','Geometry');edge('Tiles','Geometry',1)
    else:raise ValueError(top)
    add('Grain','fbm2',dict(folds=0.,iterations=7.,noise=0.,offset=0.,persistence=.65,scale_x=32.,scale_y=32.))
    add('FineScale','math',dict(clamp=False,default_in1=0.,default_in2=grain,op=2));edge('Grain','FineScale')
    add('Height','math',dict(clamp=False,default_in1=0.,default_in2=0.,op=0));edge('Geometry','Height');edge('FineScale','Height',1)
    for name,source in [('HeightPhase','Height'),('ColorPhase','Color')]:
        add(name,'transform2',dict(mode=1,rotate=0.,scale_x=1.,scale_y=1.,translate_x=float(dx),translate_y=float(dy)));edge(source,name)
    add('Normal','normal_map2',dict(buffer=1.,param2=0,size=12,strength=float(strength)));edge('HeightPhase','Normal');edge('Normal','Material',4)
    # Source-derived dark grooves, physical tile mask, grain and source random-per-tile tint. Color is not inferred from slope direction.
    add('TileColor','fill_to_random_grey2',dict(edgecolor=.5));edge('Tiles','TileColor',0,1)
    add('ColorGrain','blend2',dict(amount1=.65,blend_type1=0),generic_size=1);edge('TileColor','ColorGrain');edge('Grain','ColorGrain',1)
    add('ColorField','blend2',dict(amount1=.12,blend_type1=0),generic_size=1);edge('Tiles','ColorField');edge('ColorGrain','ColorField',1)
    add('Color','colorize',dict(gradient=grad([(0.,edge_dark),(.75,edge_dark),(.9,face),(1.,lip)])));edge('ColorField','Color');edge('ColorPhase','Material',0)
    add('Rough','uniform_greyscale',dict(color=rough));edge('Rough','Material',2)
    return dict(type='graph',name='Roof',label='Roof',parameters={},seed_int=0,node_position=dict(x=0.,y=0.),nodes=ns,connections=es)
def diagnostics(s,c):
    # Source-only normal vectors and source optical color. Gaussian smoothing matches 512 support.
    return dict(normal_mse=float(np.mean((s['nx']-c['nx'])**2+(s['ny']-c['ny'])**2)),color_mse=float(np.mean((s['albedo']-c['albedo'])**2)))
def align(s,c):
    # Mature circular FFT correlation detects true repeated normal layout phase, not pixel-veto evaluation.
    f=np.zeros((W,W),np.complex128)
    for k in ('nx','ny'):
        a=gaussian_filter(s[k],1,mode='wrap');b=gaussian_filter(c[k],1,mode='wrap')
        f+=np.fft.fft2(a)*np.conj(np.fft.fft2(b))
    iy,ix=np.unravel_index(np.argmax(np.fft.ifft2(f).real),f.shape)
    iy=iy if iy<W//2 else iy-W;ix=ix if ix<W//2 else ix-W
    b={k:np.roll(v,(iy,ix),axis=(0,1)) for k,v in c.items()}
    return int(ix),int(iy),b
def gain_for(a,b):
    out=[];dst=[]
    for x in (a,b):
        z=np.sqrt(np.maximum(.025,1-x['nx']**2-x['ny']**2));out.append(np.stack((x['nx']/z,x['ny']/z),axis=-1))
    return float(np.clip(np.sum(out[0]*out[1])/(np.sum(out[1]**2)+1e-8),.3,3.))
hist=[]
def run(params,align_probe=False):
    i=len(hist);g=graph(**params);c,r=n.run_graph(g,P/f'candidate_{i:02d}',W)
    d=diagnostics(source_small,c);record=dict(params=params,unaligned=d,native=r)
    if align_probe:
        dx,dy,b=align(source_small,c);record.update(shift_pixels=[dx,dy],aligned_source_diagnostic=diagnostics(source_small,b),gain=gain_for(source_small,b))
    hist.append(record);(P/'source_only_history.json').write_text(json.dumps(hist,indent=2),encoding='utf8')
    print(i,params,d,record.get('shift_pixels'),record.get('aligned_source_diagnostic'),flush=True)
    return record,c
(P/'source_derived_gradient.json').write_text(json.dumps(dict(source_meta=md,source_rows=12,source_columns=7,source_phase=phase,source_physical_slope_profile=profile.tolist(),height_curve=h.tolist(),source_rgb_dark=edge_dark,source_rgb_face=face,source_rgb_lip=lip,rough=rough,scope='Actual source-derived integrated periodic mean row slope only; no source image stored in graph'),indent=2),encoding='utf8')
for top in ('sum','product'):
 for rot in (90,270):run(dict(top=top,rot=rot),True)
best=min(hist,key=lambda a:a['aligned_source_diagnostic']['normal_mse']);dx,dy=best['shift_pixels'];params=best['params']|dict(strength=float(np.clip(.22*best['gain'],.03,1.5)),grain=.0015)
# Native texture coordinate Y convention explicitly evaluated once in both signs.
for sign in (-1,1):run(params|dict(dx=dx/W,dy=sign*dy/W))
best=min(hist[4:],key=lambda a:a['unaligned']['normal_mse']+a['unaligned']['color_mse'])
# One structural local correction for source fine grain (no broad scan).
for grain in (.0005,.004):run(best['params']|dict(grain=grain))
best=min(hist[4:],key=lambda a:a['unaligned']['normal_mse']+a['unaligned']['color_mse'])
g=graph(**best['params'])
# Explicit original alias metadata included in the actual real packet; graph is shared, distinct source specular binding differs.
alias=[dict(material=13,slots=[71,73],specular=[.0117647061124444]*3,roughness=.5,normal_scale=1.),dict(material=33,slots=[71,73],specular=[.01568627543747425]*3,roughness=.5,normal_scale=1.)]
bundle=dict(graph=g,aliases=alias,canonical_dimensions=[N,N],original_normal_dimensions=[2048,2048],original_color_dimensions=[4096,4096])
packet=P/'actual_roof13_33.otg';nn=n.packet(bundle,packet);assert nn<=104857
dec=n.decode_packet(packet);fields,receipt=n.run_graph(dec['graph'],P/'independent_native_4096',N)
actual=P/'actual_decoded_4096.npz';np.savez(actual,**fields)
(P/'actual_frozen_roof_manifest.json').write_text(json.dumps(dict(scope='Actual source-specific roof morphology composition research; not product runtime',source_alias=alias,old_slot_bytes=734244,actual_packet_bytes=nn,bpp=nn*8/N**2,packet_sha256=n.sha(packet),native_sha256=n.sha(actual),candidate_count=len(hist),best=best,actual_native=receipt,source_fit_only=hist),indent=2),encoding='utf8')
# Real authored source mesh, keep source TBN and original UV, native 16-bit map export.
R=P/'actual_mesh';R.mkdir()
mid=50;nodeidx=next(i for i,x in enumerate(sc.gltf['nodes']) if x.get('mesh')==mid)
pp=sc.read_primitive(mid,tangents=True);uv=sc.material(13).bindings['nm'].sampled_uv(pp.uv_sets)
assert pp.authored and all(np.array_equal(b.sampled_uv(pp.uv_sets),uv) for b in sc.material(13).bindings.values())
fn=R/f'source_mesh{mid}.npz';np.savez(fn,position=pp.position,normal=pp.normal,tangent=pp.tangent,uv=uv,triangles=pp.triangles,world=sc.world_mat(nodeidx))
views=views_for(np.load(fn))['views'];detail=copy.deepcopy(views['detail']);key=np.array(detail['key']);target=np.array(detail['target']);cam=np.array(detail['cam']);d=cam-target;d=d/np.linalg.norm(d);cross=np.cross(d,[0,0,1.]);cross=cross/max(np.linalg.norm(cross),1e-6);detail.update(key=(target+2.0*cross+.35*d).tolist(),key_size=.25,key_y=1.6,key_power=135,fill_power=12,rim_power=25);views['detail_alt_light']=detail
(R/'inputs.json').write_text(json.dumps(dict(mesh=mid,node=nodeidx,vertices=len(pp.position),triangles=len(pp.triangles),mesh_sha=n.sha(fn),native_normal_source_dimensions=[2048,2048],views=views,source_texture=export(src,R,'source'),candidate_texture=export(fields,R,'reconstruction')),indent=2),encoding='utf8')
save_ab(src,fields,P/'visual')
