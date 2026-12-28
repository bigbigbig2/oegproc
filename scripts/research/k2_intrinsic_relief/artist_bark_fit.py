# Actual executed author source artifact SHA256 6bc5b3a69b1713e9a2615328050d67950f296b9008346f701f28af4df45cdb89; only path/dependency replay adapter.
"""C42 original public CC0 #2087 artist graph actual bark source-only inverse."""
from pathlib import Path
import hashlib,json,sys,time,math,subprocess,os
import numpy as np,cv2,zstandard as zstd
from PIL import Image,ImageDraw
from scipy import fft,signal
from scipy.optimize import minimize_scalar,lsq_linear
ROOT=Path(__file__).resolve().parents[3]
W=Path(os.environ.get('OEG_C42_REPLAY',str(ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C42_artist_bark'))).resolve()
SOURCE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus/author_graph_2087.ptex'
BASE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src'),str(BASE),str(BASE/'exr_reader')]
from common import canonical_source,restrict_cpu,sha,write_json
from material_graph_author_workflow import export
import OpenEXR
restrict_cpu();cv2.setNumThreads(2)
Q=(.1,.25,.5,.75,.9,.95,.99)
def save_graph(p,g):p.write_text(json.dumps(g,separators=(',',':'),ensure_ascii=False),'utf8')
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4).astype(np.float32)
def srgb(a):
 a=np.clip(a,0,1);return np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)
def pic(p):
 a=np.asarray(Image.open(p));return a.astype(np.float32)/(255 if a.dtype==np.uint8 else 65535)
def integrate(s):
 h,w=s.shape[:2];kx=2*np.sin(np.pi*fft.rfftfreq(w));ky=2*np.sin(np.pi*fft.fftfreq(h));d=kx[None,:]**2+ky[:,None]**2;d[0,0]=1
 a=fft.rfft2(s[:,:,0],workers=2);b=fft.rfft2(s[:,:,1],workers=2)
 z=fft.irfft2((-1j*kx[None,:]*a-1j*ky[:,None]*b)/d,s=(h,w),workers=2)
 return z
def stats(s,rgb):
 # Signed physical tangential slope and source actual broad shape, source only.
 n=np.linalg.norm(s,axis=-1);h,w=n.shape;z=cv2.GaussianBlur(integrate(s),(0,0),9)
 counts=[]
 for a in (z,z.T):
  cnt=[]
  for k in range(0,len(a),32):
   pk,_=signal.find_peaks(np.r_[a[k],a[k],a[k]],distance=24,prominence=np.std(a[k])*.45)
   cnt.append(int(np.count_nonzero((pk>=a.shape[1])&(pk<2*a.shape[1]))))
  counts.append(np.quantile(cnt,[.25,.5,.75]).tolist())
 v=rgb.reshape(-1,3);ch=(rgb[:,:,0]-rgb[:,:,1])
 return dict(slope_quantiles=np.quantile(n,Q).tolist(),energy_x_y=np.mean(s*s,axis=(0,1)).tolist(),slope_correlation=float(np.corrcoef(s.reshape(-1,2).T)[0,1]),
  energy_blur={str(i):np.mean(cv2.GaussianBlur(s,(0,0),i)**2,axis=(0,1)).tolist() for i in (2,8,16,32)},actual_height_line_peaks_x_y=counts,
  source_RGB_quantiles=np.quantile(v,[.1,.25,.5,.75,.9],axis=0).tolist(),green_chroma_actual_fraction=float(np.mean(ch<0.026)),chroma_red_green_quantiles=np.quantile(ch,[.05,.25,.5,.75,.95]).tolist(),
  height_range_q10_q90=np.quantile(z,[.1,.9]).tolist()),z
def source_slope(a):
 n=np.stack([a['nx'],a['ny']],axis=-1);nz=np.sqrt(np.maximum(0,1-np.sum(n*n,axis=2)));return n/np.maximum(.1,nz[:,:,None])
def node(g):return next(n for n in g['nodes'] if n['name']=='TreeBark')
def checked_params(g,changes):
 n=node(g)
 for k,v in changes.items():
  sc=next(c for c in n['shader_model']['parameters'] if c['name']==k)
  assert (sc['type']=='enum' and 0<=v<len(sc['values'])) or (sc['type']=='float' and sc['min']<=v<=sc['max'])
  n['parameters'][k]=v
def initial():
 W.mkdir(parents=True,exist_ok=True);assert not (W/'actual_source_initial.json').exists();records=[]
 for mi in (105,106):
  _,md,s=canonical_source(mi);p=W/f'canonical_source_{mi}.npz';np.savez(p,**s)
  sl=source_slope(s);a,z=stats(sl,s['albedo']);a.update(material=mi,source_slots=md['slots'],source_canonical_sha256=sha(p))
  records.append(a)
  if mi==105:
   np.save(W/'source_poisson_projection.npy',z)
   mainN=sl.copy()
  else:assert np.array_equal(sl,mainN)
 g=json.loads(SOURCE.read_text('utf8'))
 # Original deep ridges blend cross-cut shapes; actual measured broad x peaks17, y peaks6; original oak n14/s ×3/s with secondary crosscuts.
 ch=records[0]['green_chroma_actual_fraction'];changes={'layout':0,'size':float(14/records[0]['actual_height_line_peaks_x_y'][0][1]),'moss':.20,'lichen':.12,'knots':0.,'peel':0.}
 checked_params(g,changes);p=W/'mat105_106_author_initial.ptex';save_graph(p,g)
 write_json(W/'actual_source_initial.json',dict(source_graph_sha256=sha(SOURCE),initial_graph_sha256=sha(p),initial_parameters=changes,source=records,
    justification='Oak native elongated ridges with secondary cracks compatible with actual source width, measured x17 y6 broad rises; source mild moss chroma heuristic, no observable large peeling or branch scars, preserve author other shaping defaults.'))
 print('C42_INITIAL',changes,records[0],flush=True)
 r=export(p,W/'initial_native2048',2048);write_json(W/'initial_cli_receipt.json',r);print('C42_INITIAL_AUTHOR',r,flush=True)
def raw(folder):
 paths={k:next(folder.glob('*_'+k+s)) for k,s in [('normal','.png'),('albedo','.png'),('mask','.png')]}
 # Original bark graph depth output is not connected to export, so normal convention from previously qualified exact original author Blender output.
 rgb=pic(paths['albedo'])[:,:,:3];mask=pic(paths['mask']);n=pic(paths['normal'])[:,:,:3]*2-1
 nn=n/np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-8);nn[:,:,1]*=-1
 s=nn[:,:,:2]/np.maximum(.1,nn[:,:,2,None])
 return paths,rgb,mask,nn,s
def geometry():
 assert not (W/'actual_geometry_fit.json').exists()
 p=W/'mat105_106_author_initial.ptex';g=json.loads(p.read_text('utf8'));s=np.load(W/'canonical_source_105.npz')
 paths,rgb,mask,n,sl=raw(W/'initial_native2048')
 srcs=source_slope(s);ss,z0=stats(srcs,s['albedo']);aa,z1=stats(sl,rgb)
 # Source physical original q10..95 slope amplitude gain. No final quality score; no arbitrary source phase match because irregular source.
 x=np.array(ss['slope_quantiles'][:6]);y=np.array(aa['slope_quantiles'][:6])
 opt=minimize_scalar(lambda lg:float(np.mean((np.log(x+1e-5)-np.log(y*np.exp(lg)+1e-5))**2)),bounds=(math.log(.25),math.log(4.)),method='bounded')
 gain=float(np.exp(opt.x))
 old=dict(node(g)['parameters']);relief=float(np.clip(old['relief']*gain,0,10))
 # Source and candidate have coarse mid-band ratio: use only source width control if actual broad geometric count differs; preserve topology.
 oldsz=old['size'];peak_s=ss['actual_height_line_peaks_x_y'][0][1];peak_a=aa['actual_height_line_peaks_x_y'][0][1]
 # For actual shader n scales inversely with size; both source geometric peaks and author observed peak count measured.
 newsize=float(np.clip(oldsz*peak_a/max(peak_s,1),.5,2.5))
 # One physical coarse/fine correction: author flaky amplitude multiplies explicit sharp terrace layers; original cross raises secondary crack strength.
 # Source highpass energy includes more than flaky layer, so this is a bounded approximate inverse, not a precise decomposition.
 hs=sum(ss['energy_x_y'])-sum(ss['energy_blur']['2']);ha=sum(aa['energy_x_y'])-sum(aa['energy_blur']['2'])
 fine_gain=math.sqrt(hs/max(ha,1e-8))/max(gain,1e-8)
 sy,sx=ss['energy_blur']['8'][1],ss['energy_blur']['8'][0];ay,ax=aa['energy_blur']['8'][1],aa['energy_blur']['8'][0]
 cross_gain=math.sqrt((sy/max(sx,1e-8))/(ay/max(ax,1e-8)))
 # The original moss shader's scalar drives mix(-.80,.62,moss); approximate source hue-area excess, not semantic mask or exact cover.
 moss_cover=float(mask[:,:,2].mean());moss_target=ss['green_chroma_actual_fraction']
 change={'relief':relief,'size':newsize,'flaky':float(np.clip(old['flaky']*fine_gain,0,1)),
         'cross':float(np.clip(old['cross']*cross_gain,0,1)),
         'moss':float(np.clip(old['moss']+(moss_target-moss_cover)/1.42,0,1))}
 print('C42_SOURCE_ONLY_REFINE_COMPONENTS',hs,ha,fine_gain,cross_gain,moss_cover,moss_target,change,flush=True)
 checked_params(g,change);final=W/'mat105_106_author_geometry.ptex';save_graph(final,g)
 res=dict(actual_initial_geometry=aa,source_geometry=ss,raw_initial_mask_means=np.mean(mask[:,:,:3],axis=(0,1)).tolist(),actual_author_original_slope_gain=gain,initial_geometry_parameters=old,geometry_changes=change,
  original_graph_sha256=sha(SOURCE),initial_graph_sha256=sha(p),geometry_graph_sha256=sha(final),source_no_final_quality=True,source_highband_energy=hs,author_initial_highband_energy=ha,source_flaky_amplitude_gain=fine_gain,source_cross_gain=cross_gain,source_moss_proxy_target=moss_target,author_initial_moss_mask_coverage=moss_cover,
  author_normal_y_flip=True,actual_native_roll_pixels_xy=[0,0],phase_reason='Nonperiodic organic source, statistical spatial appearance rather than manufactured periodic row phase; no arbitrary phase matching.')
 write_json(W/'actual_geometry_fit.json',res);print('C42_GEOMETRY',res,flush=True)
 r=export(final,W/'geometry_native2048',2048);write_json(W/'geometry_cli_receipt.json',r);print('C42_GEOMETRY_AUTHOR',r,flush=True)
def palette():
 assert not (W/'final_graph_fit_receipt.json').exists()
 paths,rgb,mask,normal,sl=raw(W/'geometry_native2048')
 base=lin(rgb);r,g,b=[mask[:,:,i] for i in range(3)]
 # Literal exact original preview ALBEDO = sRGB_to_linear(raw)*mix(mix(mix(bark,lichen,g),moss,b),inner,r).
 Wgt=np.stack([(1-r)*(1-b)*(1-g),(1-r)*(1-b)*g,(1-r)*b,r],2)
 M=np.empty((3,4,4),np.float64)
 for j in range(4):
  wt=Wgt[:,:,j];den=float(wt.sum(dtype=np.float64))
  for k in range(4):M[:,j,k]=np.sum((wt*Wgt[:,:,k])[:,:,None]*base,axis=(0,1),dtype=np.float64)/max(den,1e-12)
 source_z=np.load(W/'source_poisson_projection.npy');ret=[];visual_inputs=[];paid_palettes={}
 for mi in (105,106):
  src=np.load(W/f'canonical_source_{mi}.npz');a=src['albedo'];L=lin(a);lum=L.mean(2);sat=(a.max(2)-a.min(2))/np.maximum(a.max(2),1e-6)
  rg=(a[:,:,0]-a[:,:,1])/np.maximum(a.sum(2),1e-6)
  # Source chroma/brightness source strata—not explicit author semantic masks; no source data stored in decoder.
  moss=rg<=np.quantile(rg,.10)
  lichen=(~moss)&(lum>=np.quantile(lum,.75))&(sat<=np.quantile(sat,.45))
  inner=(~moss)&(~lichen)&(lum<=np.quantile(lum,.22))
  bark=~(moss|lichen|inner)
  groups=(bark,lichen,moss,inner)
  target=np.stack([L[x].mean(0) for x in groups])
  tints=np.stack([lsq_linear(M[ch],target[:,ch],bounds=(0.,1.)).x for ch in range(3)],axis=1)
  pred=np.einsum('cjk,kc->jc',M,tints)
  candidate=srgb(np.clip(base*np.einsum('hwk,kc->hwc',Wgt,tints).astype(np.float32),0,1))
  graph_rgb=np.rint(candidate*255).astype(np.uint8)
  normal_image=np.rint(np.clip(normal*.5+.5,0,1)*255).astype(np.uint8)
  srcn=source_slope(src);srcnorm=srcn/np.sqrt(1+np.sum(srcn*srcn,axis=-1,keepdims=True))
  raw_normal=np.stack([src['nx'],src['ny'],np.sqrt(np.maximum(0,1-src['nx']**2-src['ny']**2))],-1)
  refn=np.rint(np.clip(raw_normal*.5+.5,0,1)*255).astype(np.uint8)
  Image.fromarray(graph_rgb).save(W/f'mat{mi}_calibrated_author_albedo_native.png',compress_level=1)
  Image.fromarray(normal_image).save(W/f'mat{mi}_calibrated_author_normal_native.png',compress_level=1)
  # Native whole material 4 source scalar fields included only for raw visual comparison, not compressed candidate (parent serializes).
  from common import save_ab
  recmap={k:src[k] for k in ('rough','ao','metal','aux')};recmap.update(albedo=candidate,nx=normal[:,:,0],ny=normal[:,:,1])
  native=[];visual_inputs.append((mi,recmap))
  sheet=Image.new('RGB',(1024,1072),(24,24,24));dr=ImageDraw.Draw(sheet)
  for y,lab,ref,rec in [(0,'Actual source / calibrated author albedo',np.rint(a*255).astype(np.uint8),graph_rgb),(536,'Actual source / calibrated author tangent normal',refn,normal_image)]:
   dr.text((4,y+4),lab,fill='white');sheet.paste(Image.fromarray(ref).resize((512,512),Image.Resampling.LANCZOS),(0,y+24));sheet.paste(Image.fromarray(rec).resize((512,512),Image.Resampling.LANCZOS),(512,y+24))
  sheet.save(W/f'mat{mi}_source_calibrated_author_display_AB.png')
  rec=dict(material=mi,tints_linear_RGBA_names=['albedo_color','lichen_tint','moss_tint','inner_tint'],tints_linear_RGB=tints.tolist(),actual_mask_mean_rgb=np.mean(mask[:,:,:3],axis=(0,1)).tolist(),source_class_fraction=[float(x.mean()) for x in groups],source_target_linear_RGB=target.tolist(),actual_author_weighted_linear_RGB_prediction=pred.tolist(),native_ab=native,slope_quantiles=np.quantile(np.linalg.norm(sl,axis=2),Q).tolist())
  ret.append(rec)
  paid_palettes[str(mi)]={k:tints[j].tolist() for j,k in enumerate(('albedo_color','lichen_tint','moss_tint','inner_tint'))}
 write_json(W/'alias_palette.json',paid_palettes)
 print('C42_ALIAS_PALETTE_READY',paid_palettes,flush=True)
 for j,(mi,recmap) in enumerate(visual_inputs):
  src=np.load(W/f'canonical_source_{mi}.npz')
  ret[j]['native_ab']=save_ab({k:src[k] for k in src.files},recmap,W/f'mat{mi}_native_comparison')
 final=W/'mat105_106_author_geometry.ptex';z=zstd.ZstdCompressor(level=12).compress(final.read_bytes());(W/'mat105_106_author_geometry.ptex.zst').write_bytes(z)
 receipt=dict(actual_graph_B=final.stat().st_size,actual_graph_sha256=sha(final),actual_graph_zstd_B=len(z),actual_graph_zstd_sha256=sha(W/'mat105_106_author_geometry.ptex.zst'),actual_author_raw_native_files={k:dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for k,p in paths.items()},physical_normal_y_sign=-1,native_roll_pixels_xy=[0,0],aliases=ret,
  source_palette_strata_scope='Source low red-green ratio chroma, high luma low saturation, dark crevice proxy; not biological labels. Actual original author linear mask formula, coefficients separately paid by parent per alias. No final quality metric.')
 write_json(W/'final_graph_fit_receipt.json',receipt);print('C42_FINAL',[(a['material'],a['tints_linear_RGB']) for a in ret],receipt['actual_graph_zstd_B'],flush=True)
if __name__=='__main__':
 cmd=sys.argv[1]
 {'initial':initial,'geometry':geometry,'palette':palette}[cmd]()
