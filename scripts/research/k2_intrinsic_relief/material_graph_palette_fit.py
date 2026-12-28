# Exact actual research fit helper, artifact source SHA256 09ca256c34e998b917b32780d8b2a1be51a0853b703dadc5faf727333578ce7e; only standalone path adaptation.
"""Source-only C36 fit receipt: exact author preview mask/tint equation, actual source hue groups, actual author's physical output."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,cv2,zstandard as zstd
from scipy.optimize import lsq_linear
from scipy.ndimage import gaussian_filter1d
from PIL import Image,ImageDraw
p=Path(sys.argv[1]).resolve();data=Path(__file__).resolve().parents[3]/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
sys.path.insert(0,str(data/'exr_reader'));import OpenEXR
def sha(x):return hashlib.file_digest(Path(x).open('rb'),'sha256').hexdigest()
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4).astype(np.float32)
def srgb(a):
 a=np.clip(a,0,1);return np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)
def pic(path):return np.array(Image.open(path),np.float32)/255
assert not (p/'mat197_author_final.ptex').exists(), 'Use fresh replay directory; preserve actual original results.'
src=np.load(p/'canonical_source.npz');nx,ny=src['nx'],src['ny'];source_rgb=src['albedo'];h,w=nx.shape;L=lin(source_rgb)
# Approximate geometry-only joint labels (never runtime mask, nor acceptance). Source phase is determined from original actual row fold.
py=np.arange(h)*12/h;by=np.floor(py*64).astype(int)%64
fold=np.bincount(by,weights=np.abs(ny).mean(1),minlength=64)/np.maximum(np.bincount(by,minlength=64),1)
center=np.argmax(gaussian_filter1d(fold,1.,mode='wrap'))/64
phase_y=((py-center+.5)%1)-.5;rowid=np.floor(py-center).astype(int)%12
my=np.abs(phase_y)<.055;mx=np.zeros((h,w),bool);xs=np.arange(w)*8/w
for ri in range(12):
 q=(rowid==ri)&(np.abs(phase_y)>.22);v=np.abs(nx[q]).mean(0);ph=np.floor(xs*64).astype(int)%64
 f=np.bincount(ph,weights=v,minlength=64)/np.maximum(np.bincount(ph,minlength=64),1);f=gaussian_filter1d(f,1,mode='wrap');peak=np.argmax(f)/64
 mx[rowid==ri,:]=np.abs(((xs-peak+.5)%1)-.5)<.045
joint=my[:,None]|mx
stone=L[~joint][::16];chrom=stone/np.maximum(stone.sum(1,keepdims=True),1e-8);cv2.setRNGSeed(197)
_,lab,cent=cv2.kmeans(chrom.astype(np.float32),2,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,50,1e-6),1,cv2.KMEANS_PP_CENTERS)
warm=int(np.argmax(cent[:,0]-cent[:,2]));cold=1-warm
grel=source_rgb[:,:,1]-source_rgb[:,:,0];green=(~joint)&(grel>=np.quantile(grel[~joint],.9))
target=np.stack([stone[lab[:,0]==warm].mean(0),stone[lab[:,0]==cold].mean(0),L[green].mean(0),L[joint].mean(0)])
d=p/'calibrated_geometry_native2048';paths={k:next(d.glob('*_'+k+s)) for k,s in [('normal','.png'),('albedo','.png'),('mask','.png'),('displace','.exr')]}
normal=pic(paths['normal'])[:,:,:3]*2-1;rgb=pic(paths['albedo'])[:,:,:3];mask=pic(paths['mask']);base=lin(rgb);r,g,b=[mask[:,:,i] for i in range(3)]
# Exact original preview equation:
# ALBEDO = sRGB_to_linear(albedo_tex)*mix(mix(mix(stone,second,mask.g),moss,mask.b),joint,mask.r).
W=np.stack([(1-r)*(1-b)*(1-g),(1-r)*(1-b)*g,(1-r)*b,r],2)
# Fit RGB values of four author preview tint controls via constrained least squares on actual generated masks and source measured category means, not source positions.
M=np.empty((3,4,4),np.float64)
for j in range(4):
 wj=W[:,:,j];den=float(wj.sum(dtype=np.float64))
 for k in range(4):
  M[:,j,k]=np.sum((wj*W[:,:,k])[:,:,None]*base,axis=(0,1),dtype=np.float64)/max(den,1e-12)
tints=np.stack([lsq_linear(M[ch],target[:,ch],bounds=(0.,1.)).x for ch in range(3)],axis=1)
pred=np.einsum('cjk,kc->jc',M,tints)
# Store precisely original author preview controls, original graph no shader/algorithm changes.
graph=json.loads((p/'calibrated_geometry_author.ptex').read_bytes());n=next(v for v in graph['nodes'] if v['name']=='Material');names=('albedo_color','second_tint','moss_tint','joint_tint')
for k,v in zip(names,tints):n['parameters'][k]={'type':'Color','r':float(v[0]),'g':float(v[1]),'b':float(v[2]),'a':1.}
final=p/'mat197_author_final.ptex';final.write_text(json.dumps(graph,separators=(',',':'),ensure_ascii=False),'utf-8')
z=zstd.ZstdCompressor(level=12).compress(final.read_bytes());assert len(z)<19350;(p/'mat197_author_final.ptex.zst').write_bytes(z)
# Choose only real source Y row periodic phase by coherent UV circular translation (x=0 because intentionally variable source stone phases not forced).
k=12
four=lambda a:np.fft.rfft(np.abs(a).mean(1))[k]
shift=int(np.rint(-np.angle(four(ny)/four(normal[:,:,1]))*h/(2*np.pi*k)))
# Source DDNA image row normal convention follows same derivative sign as x; author Blender exports x=-dh/dx,y=+dh/dy.
height=OpenEXR.File(str(paths['displace']),separate_channels=True).channels()['R'].pixels.astype(np.float32)
dx=(np.roll(height,-1,axis=1)-np.roll(height,1,axis=1))*.5;dy=(np.roll(height,-1,axis=0)-np.roll(height,1,axis=0))*.5
parities=[float(np.corrcoef(normal[:,:,0].ravel(),dx.ravel())[0,1]),float(np.corrcoef(normal[:,:,1].ravel(),dy.ravel())[0,1])]
out_rgb=srgb(np.clip(base*np.einsum('hwk,kc->hwc',W,tints).astype(np.float32),0,1))
out_norm=normal.copy();out_norm[:,:,1]*=-1
out_rgb=np.roll(out_rgb,shift,axis=0);out_norm=np.roll(out_norm,shift,axis=0)
src_slope=np.sqrt(nx*nx+ny*ny)/np.maximum(.1,np.sqrt(np.maximum(0,1-nx*nx-ny*ny)))
out_slope=np.sqrt(out_norm[:,:,0]**2+out_norm[:,:,1]**2)/np.maximum(.1,out_norm[:,:,2])
qs=[.1,.25,.5,.75,.9,.95,.99]
rpt={'status':'ACTUAL_ORIGINAL_AUTHOR_GRAPH_SOURCE_ONLY_CALIBRATED_FULL_NATIVE_QUALIFICATION','source_mat':197,'source_native_wh':[w,h],'source_npz_sha256':sha(p/'canonical_source.npz'),'final_actual_graph':str(final),'actual_graph_B':final.stat().st_size,'actual_graph_sha256':sha(final),'actual_graph_zstd_B':len(z),'actual_graph_zstd_sha256':sha(p/'mat197_author_final.ptex.zst'),'calibrated_geometry_author_raw_export':{k:{'path':str(v),'sha256':sha(v)} for k,v in paths.items()},'tint_names':names,'linear_tint_gain_RGB':tints.tolist(),'actual_source_category_target_linear_means':target.tolist(),'actual_author_category_linear_means_estimate':pred.tolist(),'original_author_preview_mask_formula':'linear_rgb * mix(mix(mix(stone, second, mask.g), moss, mask.b), joint, mask.r)','actual_source_joint_fraction_estimate':float(joint.mean()),'actual_author_joint_mean_mask':float(r.mean()),'source_hue_cluster_weights':[float(np.mean(lab[:,0]==i)) for i in (warm,cold)],'source_color_categories':'source geometry-only approximate joints, source interior chromaticity two-cluster OpenCV Kmeans, high G-R top decile green','normal_map':'Blender output tangent normal, source canonical DDNA expected same image-row derivative parity; flip exported Y only, x unchanged; do not vertically mirror source images. Actual graph relief fitted and paid, no extra slope gain.','actual_author_height_normal_correlation_xy':parities,'source_reference_integrability_native_parity_plus':.65892499557595,'source_reference_integrability_native_parity_minus':.4153776599813809,'physical_normal_y_sign':-1,'native_roll_pixels_xy':[0,shift],'actual_full_source_slope_quantiles':np.quantile(src_slope,qs).tolist(),'actual_full_candidate_slope_quantiles':np.quantile(out_slope,qs).tolist(),'slope_quantiles':qs,'actual_source_normal_RMS':float(np.sqrt(np.mean(nx*nx+ny*ny))),'actual_author_normal_RMS':float(np.sqrt(np.mean(out_norm[:,:,0]**2+out_norm[:,:,1]**2))),'scope':'Original complete material author graph actual native raw output, explicit original preview color masks fitted source-only, paid tints in final graph; original preview is not applied to raw exported PNG, independent final decoder must export final graph (tints not used by raw export) and apply this exact original linear equation. Source scalar rough/AO/metal/Aux remain from real paid base. No product/random-access proof.'}
(p/'final_graph_fit_receipt.json').write_text(json.dumps(rpt,indent=2),'utf-8')
# Source and graph full native independent material attribute preview, not product rendered quality.
rawimg=np.rint(np.clip(out_rgb,0,1)*255).astype(np.uint8);nimg=np.rint(np.clip(out_norm*.5+.5,0,1)*255).astype(np.uint8)
Image.fromarray(rawimg).save(p/'calibrated_author_albedo_native.png',compress_level=1)
Image.fromarray(nimg).save(p/'calibrated_author_normal_native.png',compress_level=1)
sheet=Image.new('RGB',(1024,1072),(24,24,24));dr=ImageDraw.Draw(sheet)
src_nz=np.sqrt(np.maximum(0.,1.-nx*nx-ny*ny));refn=np.rint(np.clip(np.stack([nx,ny,src_nz],axis=2)*.5+.5,0,1)*255).astype(np.uint8)
for y,lab,ref,rec in [(0,'Actual source / calibrated author albedo',np.rint(source_rgb*255).astype(np.uint8),rawimg),(536,'Actual source / calibrated author tangent normal',refn,nimg)]:
 dr.text((4,y+4),lab,fill='white');sheet.paste(Image.fromarray(ref).resize((512,512),Image.Resampling.LANCZOS),(0,y+24));sheet.paste(Image.fromarray(rec).resize((512,512),Image.Resampling.LANCZOS),(512,y+24))
sheet.save(p/'source_calibrated_author_display_AB.png')
print(json.dumps({k:rpt[k] for k in ('actual_graph_B','actual_graph_zstd_B','actual_graph_sha256','actual_graph_zstd_sha256','linear_tint_gain_RGB','native_roll_pixels_xy','actual_source_joint_fraction_estimate','actual_author_joint_mean_mask','actual_full_source_slope_quantiles','actual_full_candidate_slope_quantiles','actual_author_height_normal_correlation_xy')},indent=2),flush=True)
