# Actual source-only executed artifact SHA256 e4e5b6e94cb5a06ef1377dbc5280413724109a71ad4d09ee41c364475fd85699; rooted replay adapter only.
"""C44 actual original #2077 complete source-conditioned native 4K author graph."""
from pathlib import Path
import sys,time,json,hashlib,math,subprocess,gc,os
import numpy as np,cv2,zstandard as zstd
from scipy import fft
from scipy.optimize import minimize_scalar,lsq_linear
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3]
W=Path(os.environ.get('OEG_C44_REPLAY',str(ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C44_artist_brick'))).resolve();W.mkdir(parents=True,exist_ok=True)
SOURCE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus/author_graph_2077.ptex'
BASE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src'),str(BASE),str(BASE/'exr_reader')]
from common import canonical_source,restrict_cpu,sha,write_json
from material_graph_author_workflow import export
import OpenEXR
restrict_cpu();cv2.setNumThreads(2)
N=4096;ROWS=10;COLS=5;Q=(.1,.25,.5,.75,.9,.95,.99)
def save_graph(p,g):p.write_text(json.dumps(g,separators=(',',':'),ensure_ascii=False),'utf8')
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4).astype(np.float32)
def srgb(a):
 a=np.clip(a,0,1);return np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)
def pic(p):
 a=np.asarray(Image.open(p));return a.astype(np.float32)/(255 if a.dtype==np.uint8 else 65535)
def source_slope(a):
 nx=a['nx'];ny=a['ny'];z=np.sqrt(np.maximum(0,1-nx*nx-ny*ny))
 return np.sqrt(nx*nx+ny*ny)/np.maximum(.1,z)
def phase(nx,ny):
 h,w=nx.shape
 y=np.abs(ny).mean(1);fy=fft.rfft(y-y.mean());yp=float((-np.angle(fy[ROWS])/(2*np.pi))%1)
 yy=(np.arange(h)+.5)*ROWS/h
 # rows have manufactured approximate y origin. For x phase choose true fixed row interiors.
 phase=[]
 for j in range(ROWS):
  m=(yy>=j+.25)&(yy<j+.75);v=np.abs(nx[m]).mean(0);f=fft.rfft(v-v.mean());phase.append(float((-np.angle(f[COLS])/(2*np.pi))%1))
 xp=float(np.angle(np.mean(np.exp(2j*np.pi*(np.array(phase)-.5*np.arange(ROWS)))))/(2*np.pi)%1)
 return yp,xp,phase
def circ(a):return ((a+.5)%1)-.5
def folds(s,rgb,ph):
 h,w=s.shape;Y,X=np.meshgrid((np.arange(128,dtype=np.float32)+.5)/128,(np.arange(256,dtype=np.float32)+.5)/256,indexing='ij')
 p_y,p_x,px=ph
 # Coherent source geometry with independently measured compatible row phase, not candidate source-pixel alignment.
 S=[];L=[]
 for j in range(ROWS):
  for i in range(COLS):
   xx=((px[j]+i+X)*w/COLS-.5).astype(np.float32);yy=((j+Y+circ(p_y))*h/ROWS-.5).astype(np.float32)
   S.append(cv2.remap(s,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP))
   L.append(cv2.remap(rgb,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP))
 S=np.asarray(S);L=np.asarray(L);dist=np.minimum(np.minimum(X,1-X)*w/COLS,np.minimum(Y,1-Y)*h/ROWS)
 med=np.median(S,axis=0);medl=np.median(L,axis=0);ys=np.median(med[:,64:192],axis=1);lc=np.mean(medl,axis=-1);yl=np.median(lc[:,64:192],axis=1)
 ii=np.arange(128);d=np.minimum(ii+.5,128-ii-.5)*h/ROWS/128
 # Width above halfway from median face to seam peak, actual measured y profile; dark core width measured separately.
 local=d<30;bas=float(np.median(ys[d>30]));peak=float(ys[local].max());high=local&(ys>=.5*(peak+bas))
 eb=float(high.sum()*h/ROWS/128)
 b=float(np.median(yl[d>40]));q=float(np.min(yl[local]));dark=local&(yl<=.5*(b+q))
 dw=float(dark.sum()*h/ROWS/128)
 interior=dist>=20;edge=dist<12
 vals=dict(slope_q=np.quantile(S,Q).tolist(),interior_slope_q=np.quantile(S[:,interior],Q).tolist(),edge_slope_q=np.quantile(S[:,edge],Q).tolist(),source_y_edge_high_width_px=eb,source_y_mortar_dark_width_px=dw,
  source_y_profile_peak=peak,source_y_profile_base=bas,source_y_luma_min=q,source_y_luma_base=b,source_y_luma_profile=yl.tolist(),source_y_slope_profile=ys.tolist(),
  source_cell_color_center=np.median(L[:,interior],axis=1).tolist(),source_cell_count=len(S))
 return vals
def node(g):return next(n for n in g['nodes'] if n['name']=='Brick')
def setp(g,d):
 n=node(g)
 for k,v in d.items():
  a=next(z for z in n['shader_model']['parameters'] if z['name']==k);assert a['min']<=v<=a['max'];n['parameters'][k]=v
def source_stats(s):
 nx,ny=s['nx'],s['ny'];rgb=s['albedo'];sl=source_slope(s);ph=phase(nx,ny)
 f=folds(sl,rgb,ph)
 f.update(actual_source_phase_yx=[ph[0],ph[1]],actual_source_per_row_x_phase=ph[2],native_slope_quantiles=np.quantile(sl[::2,::2],Q).tolist(),normal_rms_x_y=[float(np.sqrt(np.mean(nx*nx))),float(np.sqrt(np.mean(ny*ny)))],actual_native_shape=list(nx.shape),color_quantiles=np.quantile(rgb[::4,::4].reshape(-1,3),[.1,.25,.5,.75,.9],axis=0).tolist())
 return f
def initial():
 assert not (W/"actual_source_initial.json").exists()
 W.mkdir(parents=True,exist_ok=True)
 sc,md,s=canonical_source(5);assert s['nx'].shape==(N,N);f=source_stats(s);f['material']=5;f['source_slots']=md['slots']
 # Real color fold source core ~6px width; author width normalized by rows.
 mortar=float(np.clip(f['source_y_mortar_dark_width_px']*ROWS/N,.006,.035))
 # Original author R base .0012..007, typical 1.3 modifier. Source edge half-height width spans both sides; R approx half width.
 edges=float(np.clip((.5*f['source_y_edge_high_width_px']/N/1.3-.0012)/(.0070-.0012),0,.35))
 d=json.loads(SOURCE.read_text('utf8'));changes=dict(rows=10.,across=5.,offset=.5,headers=0.,mortar=mortar,edges=edges)
 setp(d,changes)
 # Real original resolution controls: native 4K internal normal buffer as well as output; same authored algorithms.
 for n in d['nodes']:
  if n['name'] in ('Material','normal_map'):
   assert n['parameters']['size']==11.;n['parameters']['size']=12.
  if n['name'] in ('blur_near','blur_far'):
   assert n['parameters']['param0']==11.;n['parameters']['param0']=12.
 p=W/'mat5_87_author_initial.ptex';save_graph(p,d)
 f.update(initial_actual_graph_sha=sha(p),actual_original_graph_sha=sha(SOURCE),actual_initial_changed_parameters=changes,actual_normal_material_blur_resolutions='12=4096 native original node resolution',
  source_scope='Real source physical fold, not candidate image/quality; author original geometry native rows10 across5, stagger .5.')
 write_json(W/'actual_source_initial.json',f);print('C44_INITIAL',changes,{k:f[k] for k in ('source_y_edge_high_width_px','source_y_mortar_dark_width_px','actual_source_phase_yx','actual_source_per_row_x_phase','native_slope_quantiles','interior_slope_q','edge_slope_q')},flush=True)
 del s,sc;gc.collect();rsp=export(p,W/'initial_native4096',4096);write_json(W/'initial_cli_receipt.json',rsp);print('C44_AUTHOR_INITIAL',rsp,flush=True)
def raw(p):
 paths={k:next(p.glob('*_'+k+s)) for k,s in [('normal','.png'),('albedo','.png'),('mask','.png')]}
 # Original author native DX/GL export yields Y sign correction required by OEG canonical source, verified actual EXR in C43/C44.
 n=pic(paths['normal'])[:,:,:3]*2-1;n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-8);n[:,:,1]*=-1
 a=pic(paths['albedo'])[:,:,:3];m=pic(paths['mask']);assert a.shape[:2]==m.shape[:2]==n.shape[:2]==(N,N)
 return paths,n,a,m
def candidate_stats(n,a):
 sl=np.linalg.norm(n[:,:,:2],axis=2)/np.maximum(.1,n[:,:,2])
 ph=phase(n[:,:,0],n[:,:,1]);f=folds(sl,a,ph)
 f.update(actual_source_phase_yx=[ph[0],ph[1]],actual_source_per_row_x_phase=ph[2],native_slope_quantiles=np.quantile(sl[::2,::2],Q).tolist(),normal_rms_x_y=[float(np.sqrt(np.mean(n[:,:,0]**2))),float(np.sqrt(np.mean(n[:,:,1]**2)))])
 return f
def geometry():
 assert not (W/"actual_geometry_fit.json").exists()
 src=json.loads((W/'actual_source_initial.json').read_text('utf8'));p=W/'mat5_87_author_initial.ptex';d=json.loads(p.read_text('utf8'));paths,n,a,m=raw(W/'initial_native4096');f=candidate_stats(n,a)
 ss=np.array(src['native_slope_quantiles'][:6]);aa=np.array(f['native_slope_quantiles'][:6])
 # One bounded physical numerical amplitude calibration; no evaluation images.
 opt=minimize_scalar(lambda lg:float(np.mean((np.log(ss+1e-6)-np.log(aa*np.exp(lg)+1e-6))**2)),bounds=(math.log(.25),math.log(4.)),method='bounded')
 gain=float(np.exp(opt.x));old=dict(node(d)['parameters'])
 # Surface node physically multiplies face roughness; fit actual source interior q50, q90 via geometric mean target ratio after relief gain.
 iu=np.array(src['interior_slope_q'])[[2,4]];iv=np.array(f['interior_slope_q'])[[2,4]]
 surface_gain=float(np.exp(np.mean(np.log((iu+1e-5)/(iv*gain+1e-5)))))
 # Depth original back=.05+.55*depth, source high edge q90 robust; coarse width controlled separately by author edges.
 edge_ratio=float(src['edge_slope_q'][4]/max(f['edge_slope_q'][4]*gain,1e-5))
 old_back=.05+.55*old['depth'];new_depth=float(np.clip((old_back*edge_ratio-.05)/.55,0,1))
 rw0=.0012+.0058*old['edges'];rw1=rw0*src['source_y_edge_high_width_px']/max(f['source_y_edge_high_width_px'],3.2)
 edge_new=float(np.clip((rw1-.0012)/.0058,0,1))
 # Keep authored thin gap already selected from source core; genuine source author mask contains additional smears so not a direct area target.
 change=dict(relief=float(np.clip(old['relief']*gain,0,10)),surface=float(np.clip(old['surface']*surface_gain,0,1)),depth=new_depth,edges=edge_new)
 setp(d,change);p2=W/'mat5_87_author_geometry.ptex';save_graph(p2,d)
 res=dict(source_source_statistics=src,actual_initial_reference_stats=f,initial_parameters=old,actual_geometry_changes=change,actual_geometry_sha=sha(p2),
   actual_relief_gain=gain,source_interior_surface_gain=surface_gain,source_edge_depth_gain=edge_ratio,source_edge_width_ratio=float(src['source_y_edge_high_width_px']/max(f['source_y_edge_high_width_px'],3.2)),actual_initial_mask_rgb_mean=m[:,:,:3].mean((0,1),dtype=np.float64).tolist(),source_only=True)
 write_json(W/'actual_geometry_fit.json',res);print('C44_GEOMETRY',change,{'gain':gain,'surface_gain':surface_gain,'edge_gain':edge_ratio,'actual_author_q':f['native_slope_quantiles'],'actual_author_edge':f['edge_slope_q'],'actual_author_interior':f['interior_slope_q'],'actual_author_width':f['source_y_edge_high_width_px'],'actual_author_phase':f['actual_source_phase_yx']},flush=True)
 del n,a,m;gc.collect();rsp=export(p2,W/'geometry_native4096',4096);write_json(W/'geometry_cli_receipt.json',rsp);print('C44_AUTHOR_GEOMETRY',rsp,flush=True)
def tintfit():
 assert not (W/"final_graph_fit_receipt.json").exists()
 srcstats=json.loads((W/'actual_source_initial.json').read_text('utf8'));paths,n,a,m=raw(W/'geometry_native4096');f=candidate_stats(n,a)
 sy,sx=srcstats['actual_source_phase_yx'];ay,ax=f['actual_source_phase_yx']
 shift=(int(round(circ(sy-ay)*N/ROWS)),int(round(circ(sx-ax)*N/COLS)))
 # In original material shape, opaque alpha+native raw author outputs. Source-only physically meaningful manufactured aggregate phase.
 print('C44_PHASE',shift,f['actual_source_phase_yx'],srcstats['actual_source_phase_yx'],flush=True)
 # Verify original EXR height parity on actual independent native source, no candidate texture score.
 pp=next((W/'geometry_native4096').glob('*displace.exr'));z=OpenEXR.File(str(pp),separate_channels=True).channels()['R'].pixels.astype(np.float32)
 d=[(np.roll(z,-1,axis=i)-np.roll(z,1,axis=i))*.5 for i in (1,0)]
 par=[float(np.corrcoef(n[::4,::4,i].ravel(),d[i][::4,::4].ravel())[0,1]) for i in (0,1)]
 del d,z;gc.collect()
 # Author exact preview tint coefficients. Actual raw color/mask native. Chunk accumulation/area avoids dense 4K*4 weight matrix.
 M=np.zeros((3,4,4),np.float64);den=np.zeros(4,np.float64)
 for row in range(0,N,256):
  A=lin(a[row:row+256]);r,g,b=[m[row:row+256,:,i] for i in range(3)]
  wt=np.stack([(1-r)*(1-b)*(1-g),(1-r)*(1-b)*g,(1-r)*b,r],2)
  den+=wt.sum((0,1),dtype=np.float64)
  for j in range(4):
   for k in range(4):M[:,j,k]+=np.sum((wt[:,:,j]*wt[:,:,k])[:,:,None]*A,axis=(0,1),dtype=np.float64)
 M/=np.maximum(den,1e-12)[None,:,None]
 # Source proper native measured grid boundary proxy (core±3px), exact matched source row phase per source geometry, source class tint, no stored source bitmap.
 h=w=N;yy=((np.arange(h)+.5)*ROWS/h-circ(sy));j=np.floor(yy).astype(int)%ROWS;fy=yy-np.floor(yy)
 xx=(np.arange(w,dtype=np.float64)+.5)*COLS/w;ph=np.asarray(srcstats['actual_source_per_row_x_phase']);fx=(xx[None,:]-ph[j,None])%1
 dist=np.minimum(np.minimum(fy,1-fy)[:,None]*h/ROWS,np.minimum(fx,1-fx)*w/COLS)
 # Smooth gray source face, within-face actual luminance quartiles supply accent/tint classes, source core dark mortar.
 paid={};rows=[]
 for mi in (5,87):
  sc,md,s=canonical_source(mi);L=lin(s['albedo']);l=L.mean(2)
  mortar=dist<=max(2.,srcstats['source_y_mortar_dark_width_px']*.5)
  face=dist>=20;qs=np.quantile(l[face][::8],[.25,.75])
  second=(~mortar)&(l>qs[1]);third=(~mortar)&(l<=qs[0]);main=(~mortar)&(~second)&(~third)
  groups=(main,second,third,mortar);target=np.stack([L[z][::4].mean(0,dtype=np.float64) for z in groups])
  tints=np.stack([lsq_linear(M[ch],target[:,ch],bounds=(0.,1.)).x for ch in range(3)],axis=1);pred=np.einsum('cjk,kc->jc',M,tints)
  paid[str(mi)]={k:tints[j].tolist() for j,k in enumerate(('albedo_color','second_tint','third_tint','mortar_tint'))}
  rows.append(dict(material=mi,actual_src_slots=md['slots'],source_class_fraction=[float(v.mean()) for v in groups],source_target_linear_RGB=target.tolist(),actual_author_weighted_linear_RGB_prediction=pred.tolist(),actual_author_tint_linear_RGB=tints.tolist(),source_actual_color_quantiles=np.quantile(s['albedo'][::4,::4].reshape(-1,3),[.1,.25,.5,.75,.9],axis=0).tolist()))
  del L,l,sc,s;gc.collect()
 write_json(W/'alias_palette.json',paid);print('C44_PALETTE_READY',paid,flush=True)
 final=W/'mat5_87_author_geometry.ptex';blob=zstd.ZstdCompressor(level=12).compress(final.read_bytes());(W/'mat5_87_author_geometry.ptex.zst').write_bytes(blob)
 pre=dict(actual_graph_B=final.stat().st_size,actual_graph_zstd_B=len(blob),graph_sha256=sha(final),graph_zstd_sha256=sha(W/'mat5_87_author_geometry.ptex.zst'),actual_source_author_graph_raw_files={k:dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for k,p in paths.items()},actual_source_alias_palettes=rows,actual_source_phase_shift_yx=list(shift),
   physical_normal_y_sign=-1,actual_source_normal_gain_xy=[1,1],actual_source_normal_offset_xy=[0,0],actual_author_height_normal_correlation_xy=par,actual_final_author_stats=f,source_scope='Actual original author native shape and actual source semantic luminance/mortar proxy; original author preview linear tint formula, per-alias coefficients paid by parent. No evaluator.')
 write_json(W/'final_graph_fit_receipt.json',pre)
 # Full 4K actual graph physical preview; source and generated full-size individual images plus equally displayed 1024px panel.
 n=np.roll(n,shift,axis=(0,1));nu=np.rint(np.clip(n*.5+.5,0,1)*255).astype(np.uint8)
 Image.fromarray(nu).save(W/'actual_calibrated_author_normal_native.png',compress_level=1)
 del n;gc.collect()
 for row in rows:
  mi=row['material'];t=np.asarray(row['actual_author_tint_linear_RGB'],np.float32)
  C=np.empty((N,N,3),np.uint8)
  for y in range(0,N,256):
   b0=lin(a[y:y+256]);r,g,b=m[y:y+256,:,:3].transpose(2,0,1);v=t[0]*(1-g[:,:,None])+t[1]*g[:,:,None];v=v*(1-b[:,:,None])+t[2]*b[:,:,None];v=v*(1-r[:,:,None])+t[3]*r[:,:,None]
   C[y:y+256]=np.rint(srgb(b0*v)*255).astype(np.uint8)
  C=np.roll(C,shift,axis=(0,1));Image.fromarray(C).save(W/f'mat{mi}_calibrated_author_albedo_native.png',compress_level=1)
  _,md,s=canonical_source(mi);src_rgb=np.rint(s['albedo']*255).astype(np.uint8);src_n=np.stack([s['nx'],s['ny'],np.sqrt(np.maximum(0,1-s['nx']**2-s['ny']**2))],-1);src_n=np.rint(np.clip(src_n*.5+.5,0,1)*255).astype(np.uint8)
  Image.fromarray(src_rgb).save(W/f'mat{mi}_actual_source_albedo_native.png',compress_level=1);Image.fromarray(src_n).save(W/f'mat{mi}_actual_source_normal_native.png',compress_level=1)
  sheet=Image.new('RGB',(1024,1072),(24,24,24));dr=ImageDraw.Draw(sheet)
  for y,lab,x,v in [(0,'Actual native source / author albedo',src_rgb,C),(536,'Actual native source / author tangent normal',src_n,nu)]:
   dr.text((4,y+4),lab,fill='white');sheet.paste(Image.fromarray(x).resize((512,512),Image.Resampling.LANCZOS),(0,y+24));sheet.paste(Image.fromarray(v).resize((512,512),Image.Resampling.LANCZOS),(512,y+24))
  sheet.save(W/f'mat{mi}_source_calibrated_author_display_AB.png')
  del C,s,src_rgb,src_n;gc.collect()
 print('C44_FINAL',pre['actual_graph_zstd_B'],shift,par,paid,flush=True)
if __name__=='__main__':
 {'initial':initial,'geometry':geometry,'palette':tintfit}[sys.argv[1]]()
