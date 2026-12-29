"""C45 actual source-adapted physical program capacity. Mature original Delatin, explicit TIN interpolation, original C44 program output, paid source parameters."""
from pathlib import Path
import sys,struct,zlib,hashlib,json,subprocess,time,math,gc,os,io
import numpy as np,cv2,zstandard as zstd
from scipy.ndimage import gaussian_filter
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"artifacts/tmp_probes/k2_three_questions_20261229/C45_capacity_tin/deps"))
import matplotlib,matplotlib.tri as mtri
sys.path[:0]=[str(ROOT/'scripts/research/k2_intrinsic_relief'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_chart_fields'),str(ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker/exr_reader')]
import OpenEXR
from PIL import Image,features,__version__ as PIL_VERSION
from openjpeg_observation import cod_info
import codec as cc,audit,artist_brick_pair as c44,source_correspondence as corr,chart_data_fix as fix,prepare_mesh as pm
from common import canonical_source,sha,write_json,save_ab,render_native,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=ROOT/'artifacts/tmp_probes/k2_three_questions_20261229/C45_capacity_tin';R=ROOT/'artifacts/gate_reports/k2_three_questions_20261229/C45_capacity_tin'
REG='412c036';DOC='docs/research/20261229-k2-program-capacity-and-blind-inference.md'
OLD=c44.W/'actual.oegbrk';REF=c44.W/'actual_independent_cli';FIT=c44.W.parent/'actual_source_initial.json'
N=4096;ROWS=10;COLS=5;P=256;Q=128;F=8;G=N//F;D=G+2;PAGE=512;NT=N//PAGE;HSTEP=1/32;GAIN_G=128;HP_SIG=4.
UPPER=104857;LOWER=52428
Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor();H=struct.Struct('<8sHHHHHHH2f11f6f');MAGIC=b'OEGTIN45';MAGIC2=b'OEGTNR45';MAGIC3=b'OEGTNC45';TH=struct.Struct('<HH')
def load(p):return json.loads(p.read_text('utf8'))
def setup():
 W.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
 old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT)
 assert (ROOT/DOC).read_bytes().startswith(old)
 (R/'preregistered_protocol.md').write_bytes(old)
 assert subprocess.check_output(['git','-C',str(W/'delatin_author'),'rev-parse','HEAD'],text=True).strip()=='9bb2f3455c0435bb66eafd9000a6f3161d8451a4'
 assert not subprocess.check_output(['git','-C',str(W/'delatin_author'),'status','--porcelain','--untracked-files=no'],text=True).strip()
 return dict(matplotlib_version=matplotlib.__version__,delatin_commit='9bb2f3455c0435bb66eafd9000a6f3161d8451a4',delatin_index_sha=sha(W/'delatin_author/index.js'),delatin_license_sha=sha(W/'delatin_author/LICENSE'))
def phases():
 d=load(FIT);y=(d['actual_source_phase_yx'][0]+.5)%1-.5
 return np.array([y,*d['actual_source_per_row_x_phase']],dtype='<f4')
def coords(rect,ph):
 x,y,X,Y=rect;ys=((np.arange(y,Y,dtype=np.int64)%N).astype(np.float64)+.5)*ROWS/N-float(ph[0]);xs=((np.arange(x,X,dtype=np.int64)%N).astype(np.float64)+.5)*COLS/N
 j=np.floor(ys).astype(np.int32)%ROWS;fy=ys-np.floor(ys);u=xs[None,:]-ph[1:][j,None].astype(np.float64);fx=u-np.floor(u)
 mx=(fx*P-.5).astype(np.float32);my=np.broadcast_to((fy*Q-.5).astype(np.float32)[:,None],mx.shape).copy()
 dist=np.minimum(np.minimum(fx,1-fx)*N/COLS,np.minimum(fy,1-fy)[:,None]*N/ROWS).astype(np.float32)
 return mx,my,dist
def tpl_eval(t,rect,ph):
 mx,my,dist=coords(rect,ph)
 return cv2.remap(t,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP),dist
def template(z,ph):
 X,Y=np.meshgrid((np.arange(P,dtype=np.float32)+.5)/P,(np.arange(Q,dtype=np.float32)+.5)/Q)
 cells=[]
 for j in range(ROWS):
  for i in range(COLS):
   xx=((float(ph[j+1])+i+X)*N/COLS-.5).astype(np.float32);yy=((j+Y+float(ph[0]))*N/ROWS-.5).astype(np.float32)
   q=cv2.remap(z,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cells.append(q-np.median(q))
 v=np.median(cells,axis=0).astype(np.float32);qq=np.rint(v/HSTEP).clip(-32768,32767).astype('<i2')
 t=qq.astype(np.float32)*HSTEP
 return qq,t
def load_author(inner,qualify=False):
 # This is a verified existing independent original graph output cache, not a source image or a new local execution.
 assert hashlib.sha256(inner).hexdigest()==sha(OLD)
 ip=W/'actual_inner_from_paid_packet.oegbrk'
 if ip.exists():assert ip.read_bytes()==inner
 else:ip.write_bytes(inner)
 b,g,p,parts,shift,gain,offset,flip=c44.unpack(ip)
 graph=json.loads(g);node=next(x for x in graph['nodes'] if x['name']=='Brick');relief=node['parameters']['relief']
 rec=load(c44.R/'actual_source_free_original_cli.json');f=REF/'decoded_displace.exr'
 assert sha(f)==next(x['sha'] for x in rec['actual_raw_author_outputs'] if x['name']=='decoded_displace.exr')
 # Original node height output=h*relief*.16; original 8-tap Sobel*size/128; Blender flips X and native canonical flip Y.
 # Negative central-difference equivalent physical height has scale -8*N/128 * relief*.16.
 raw=OpenEXR.File(str(f),separate_channels=True).channels()['R'].pixels.astype(np.float32);assert raw.shape==(N,N)
 scale=-N*relief*.16/16
 z=np.roll(raw*scale,shift,axis=(0,1));z-=z.mean()
 cor=None
 if qualify:
  ref=np.load(c44.W/'mat5/reconstructed_u8.npy',mmap_mode='r')
  xy=ref[::8,::8,3:5].astype(np.float32)/127.5-1
  a,bxy=xy[:,:,0],xy[:,:,1];zz=np.sqrt(np.maximum(0,1-a*a-bxy*bxy));a=a/np.maximum(.1,zz);bxy=bxy/np.maximum(.1,zz)
  ax=audit.deriv(z,1)[::8,::8];ay=audit.deriv(z,0)[::8,::8]
  cor=[float(np.corrcoef(a.ravel(),ax.ravel())[0,1]),float(np.corrcoef(bxy.ravel(),ay.ravel())[0,1])]
  assert min(cor)>.5,('actual original physical height orientation mismatch',cor)
 hp=z-gaussian_filter(z,HP_SIG,mode='wrap');del z,raw
 return hp,parts,dict(actual_inner_sha=sha(OLD),actual_raw_author_height_sha=sha(f),actual_author_source_height_scale=scale,actual_original_normal_correlation_xy=cor,scope='Existing source-independent original whole-graph decoded height cache, exact original packet provenance, not new bounded original graph execution.')
def shape_probe(g):
 ph=phases();_,_,src=canonical_source(5);sx,sy,clip=audit.slope(src);means=np.array([sx.mean(),sy.mean()],dtype='<f4')
 z=audit.author_fft(sy-means[1],sx-means[0]);z-=z.mean()
 q,t=template(z,ph);tpl_bytes=Z.compress(q.tobytes());(W/'template_height.zst').write_bytes(tpl_bytes)
 base=np.empty_like(z);mask=np.empty_like(z)
 for y in range(0,N,256):
  base[y:y+256],d=tpl_eval(t,(0,y,N,y+256),ph);mask[y:y+256]=np.clip((d-12)/12,0,1)
 residual=z-base;low=gaussian_filter(residual,HP_SIG,mode='wrap');high=residual-low
 grid=cv2.resize(low,(G,G),interpolation=cv2.INTER_AREA);pad=np.pad(grid,1,mode='wrap').astype('<f4')
 (W/'source_tin_height_grid.f32').write_bytes(pad.tobytes())
 hp,parts,author=load_author(OLD.read_bytes(),True)
 high_s=audit.deriv(high,0)**2+audit.deriv(high,1)**2
 high_a=audit.deriv(hp,0)**2+audit.deriv(hp,1)**2
 mask_energy=np.maximum(cv2.resize(mask*mask,(GAIN_G,GAIN_G),interpolation=cv2.INTER_AREA),1e-4)
 es=cv2.resize(high_s*mask*mask,(GAIN_G,GAIN_G),interpolation=cv2.INTER_AREA)/mask_energy
 ea=cv2.resize(high_a*mask*mask,(GAIN_G,GAIN_G),interpolation=cv2.INTER_AREA)/mask_energy
 log=np.log2(np.clip(np.sqrt((es+1e-5)/(ea+1e-5)),2**-4,2**3))
 gainq=np.rint((log+4)/7*255).astype(np.uint8);ga=Z.compress(gainq.tobytes());(W/'physical_gain.zst').write_bytes(ga)
 ar=dict(**g,**author,actual_source_mean_slope=means.tolist(),actual_phase=ph.tolist(),actual_template_B=len(tpl_bytes),actual_gain_B=len(ga),actual_gain_quantiles=np.quantile(2**log,[0,.05,.25,.5,.75,.95,1]).tolist(),
  native_source_slope_energy=float(np.mean(sx*sx+sy*sy,dtype=np.float64)),actual_source_height_residual_std=float(residual.std()),actual_source_low_height_std=float(low.std()),actual_source_high_height_std=float(high.std()),
  actual_origin_source_height_std=float(z.std()),actual_tin_source_grid_sha=sha(W/'source_tin_height_grid.f32'),actual_source_gain_grid_shape=list(gainq.shape),actual_source_slope_clipped_fraction=clip)
 del z,base,residual,low,high,mask,hp,high_s,high_a,sx,sy;gc.collect()
 # Source diffuse shared slot but canonical material-specific colour mapping: source-only per-channel linear affine fit.
 A=c44.linear(src['albedo']);_,_,srcb=canonical_source(87);B=c44.linear(srcb['albedo']);params=[];err=[]
 for j in range(3):
  x=A[::8,::8,j].ravel().astype(np.float64);y=B[::8,::8,j].ravel().astype(np.float64)
  m,b=np.linalg.lstsq(np.column_stack([x,np.ones_like(x)]),y,rcond=None)[0];params.extend([m,b]);err.append(float(np.sqrt(np.mean((m*x+b-y)**2))))
 affine=np.array(params,dtype='<f4');ar.update(actual_alias_linear_affine=affine.tolist(),actual_alias_affine_RMSE=err)
 del B,srcb,src;gc.collect()
 for n in (512,768,1024):
  grid=c44.srgb(cv2.resize(A,(n,n),interpolation=cv2.INTER_AREA));u=cc.c.rgb8(grid)
  b=cc.c.jxl_encode(u,W/f'actual_source_color_{n}',1.,False);(W/f'actual_color_{n}.payload').write_bytes(b)
  ar.setdefault('actual_source_color_streams',[]).append(dict(grid=n,actual_B=len(b),sha=sha(W/f'actual_color_{n}.payload')))
 del A;gc.collect()
 write_json(R/'actual_source_program_layers.json',ar)
 print('C45_SOURCE_LAYERS',ar,flush=True)
def decode_numeric_template(b):
    assert PIL_VERSION=='13.0.0' and features.version('jpg_2000')=='2.5.4'
    assert cod_info(b)['mct']==0
    with Image.open(io.BytesIO(b)) as im:
        assert im.size==(P,Q)
        v=np.asarray(im).astype(np.int32)
    return (v-32768).astype(np.float32)*HSTEP
def rate_rescue():
    work=W/'rate_rescue';work.mkdir(exist_ok=True);src=load(R/'actual_source_program_layers.json');ph=np.array(src['actual_phase'],np.float32)
    assert not (R/'actual_rate_rescue_source_layers.json').exists()
    oldq=np.frombuffer(ZD.decompress((W/'template_height.zst').read_bytes()),'<i2').reshape(Q,P)
    u=(oldq.astype(np.int32)+32768).astype(np.uint16)
    actual_template_attempts=[]
    for ratio in (8.,12.,16.):
        b0=io.BytesIO();Image.fromarray(u).save(b0,format='JPEG2000',no_jp2=True,mct=0,irreversible=True,quality_mode='rates',quality_layers=[ratio])
        b=b0.getvalue();dec=decode_numeric_template(b);actual_template_attempts.append(dict(ratio=ratio,B=len(b),numeric_codestream=cod_info(b)))
        if len(b)<=10000:break
    assert len(b)<=10000,('Actual numeric template rate failed',actual_template_attempts)
    (work/'template_height.j2k').write_bytes(b)
    old=oldq.astype(np.float32)*HSTEP;diff=old-dec;delta=np.empty((N,N),np.float32)
    for y in range(0,N,256):delta[y:y+256],_=tpl_eval(diff,(0,y,N,y+256),ph)
    grid0=np.fromfile(W/'source_tin_height_grid.f32',dtype='<f4').reshape(D,D)[1:-1,1:-1]
    grid=(grid0+cv2.resize(gaussian_filter(delta,HP_SIG,mode='wrap'),(G,G),interpolation=cv2.INTER_AREA)).astype(np.float32);del delta
    (work/'source_tin_height_grid.f32').write_bytes(np.pad(grid,1,mode='wrap').astype('<f4').tobytes())
    q=np.frombuffer(ZD.decompress((W/'physical_gain.zst').read_bytes()),np.uint8);q4=np.rint(q.astype(np.float32)/17).astype(np.uint8);assert q4.max()<=15
    gp=(q4[0::2] | (q4[1::2]<<4)).astype(np.uint8);gb=Z.compress(gp.tobytes());(work/'physical_gain.zst').write_bytes(gb)
    _,_,ss=canonical_source(5);A=c44.linear(ss['albedo']);del ss
    colors=[]
    for n,d in ((256,2.),(384,3.),(512,4.)):
        g=c44.srgb(cv2.resize(A,(n,n),interpolation=cv2.INTER_AREA));u=cc.c.rgb8(g)
        p=cc.c.jxl_encode(u,work/f'source_color_{n}',d,False);(work/f'actual_color_{n}.payload').write_bytes(p);colors.append(dict(grid=n,distance=d,actual_B=len(p),sha=sha(work/f'actual_color_{n}.payload')))
    del A
    rec=dict(actual_original_failed_template_B=src['actual_template_B'],actual_original_failed_gain_B=src['actual_gain_B'],actual_template_attempts=actual_template_attempts,actual_compact_template_B=len(b),actual_template_physical_error_RMSE=float(np.sqrt(np.mean(diff*diff))),actual_template_physical_error_max=float(np.max(np.abs(diff))),actual_source_tin_corrected_grid_sha=sha(work/'source_tin_height_grid.f32'),actual_gain_4bit_B=len(gb),actual_color_streams=colors,
        scope='Single real source rate correction using same shape representation, original OpenJPEG numeric height and same physical control. Actual residual grid corrected relative to independently decoded lossy height template, not using old free detail in decoder.')
    write_json(R/'actual_rate_rescue_source_layers.json',rec);print('C45_RATE_RESCUE_SOURCE',rec,flush=True)
    tin_run(work);select(True)
def tin_run(work=W):
 r=subprocess.run(['node',str(ROOT/'scripts/research/k2_program_questions/delatin_author_io.mjs'),str(work),str(work/'source_tin_height_grid.f32'),str(D),str(W/'delatin_author/index.js')],capture_output=True,check=True,timeout=180)
 (work/'actual_delatin.log').write_bytes(r.stdout);print(r.stdout.decode('utf8'),flush=True)
def pack_tin(goal,work=W):
 f=work/f'tin_{goal}';xy=np.fromfile(str(f)+'.xy',dtype='<u2').reshape(-1,2);z=np.fromfile(str(f)+'.z',dtype='<f4');t=np.fromfile(str(f)+'.tri',dtype='<u2').reshape(-1,3)
 assert len(xy)==len(z) and len(z)<32767 and len(t)<65535 and t.max()<len(z)
 # Mechanical ordering for actual compressed scene record, triangle semantics intact.
 order=np.lexsort((xy[:,0],xy[:,1]));rev=np.empty(len(order),np.uint16);rev[order]=np.arange(len(order),dtype=np.uint16);t=rev[t];xy=xy[order];z=z[order]
 q=np.rint(z/HSTEP).clip(-32768,32767).astype('<i2')
 vertices=np.empty((len(xy),3),dtype='<i2');vertices[:,:2]=xy.astype(np.int16);vertices[:,2]=q
 # Explicit source triangle winding for mature Matplotlib explicit triangulation.
 pts=xy[t].astype(np.int32);u=pts[:,1]-pts[:,0];v=pts[:,2]-pts[:,0];area=u[:,0]*v[:,1]-u[:,1]*v[:,0];assert np.all(area!=0)
 neg=area<0;t[neg]=t[neg][:,[0,2,1]]
 # Actual finite page/triangle directory. A conservative 1-grid-unit margin includes page halo and edges.
 mins=xy[t].min(1).astype(np.float64);maxs=xy[t].max(1).astype(np.float64)
 lower=np.clip(np.floor((mins-1.5)/(PAGE/F)),0,NT-1).astype(int);upper=np.clip(np.floor((maxs+.5)/(PAGE/F)),0,NT-1).astype(int)
 lists=[[] for _ in range(NT*NT)]
 for i,(a,b) in enumerate(zip(lower,upper)):
  for y in range(a[1],b[1]+1):
   for x in range(a[0],b[0]+1):lists[y*NT+x].append(i)
 idx=np.zeros(NT*NT+1,dtype='<u4');p=[]
 for i,k in enumerate(lists):p+=k;idx[i+1]=len(p)
 directory=idx.tobytes()+np.asarray(p,dtype='<u2').tobytes()
 streams=[('vertices',Z.compress(vertices.tobytes())),('triangles',Z.compress(t.astype('<u2').tobytes())),('tile_tri_directory',Z.compress(directory))]
 return TH.pack(len(z),len(t)),streams,dict(goal=goal,actual_vertices=len(z),actual_triangles=len(t),actual_page_references=len(p),max_triangles_per_page=max(map(len,lists)),actual_tin_stream_payload_B={k:len(v) for k,v in streams})
def packet(goal,color,src,rescue=False):
 work=W/'rate_rescue' if rescue else W
 inner=OLD.read_bytes();th,tt,info=pack_tin(goal,work)
 h=H.pack(MAGIC2 if rescue else MAGIC,N,N,P,Q,GAIN_G,color,G,*src['actual_source_mean_slope'],*src['actual_phase'],*src['actual_alias_linear_affine'])
 b=h+th;led={}
 for k,v in [('inner_original_author_program',inner),('source_template_height',(work/('template_height.j2k' if rescue else 'template_height.zst')).read_bytes()),('source_gain',(work/'physical_gain.zst').read_bytes()),('actual_source_color',(work/f'actual_color_{color}.payload').read_bytes()),*tt]:b=cc.partpack(b,k,led,v)
 b+=struct.pack('<I',zlib.crc32(b)&0xffffffff);return b,dict(actual_bytes=len(b),actual_bpp=len(b)*8/N**2,actual_sections_B=led,header_crc_B=len(b)-sum(led.values()),actual_color_grid=color,**info)
def select(rescue=False):
 work=W/'rate_rescue' if rescue else W
 src=load(R/'actual_source_program_layers.json');ar=load(work/'actual_delatin_native_receipts.json');tries=[]; chosen={}
 for goal in [r['goal'] for r in ar]:
  for color in ((256,384,512) if rescue else (512,768,1024)):
   b,r=packet(goal,color,src,rescue);tries.append(dict(r,packet_sha=hashlib.sha256(b).hexdigest()))
   # Fixed policy favors actual broad source morphology and visible source colour balanced, never sees render quality.
   # First choose maximum source TIN vertices times colour linear scale, subject to real byte cap.
   util=r['actual_vertices']*color
   for name,cap in [('lower',LOWER),('upper',UPPER)]:
    if len(b)<=cap and (name not in chosen or util>chosen[name][0]):
     chosen[name]=(util,b,r)
 out={}
 for name,(_,b,r) in chosen.items():
  w=W/name;rr=R/name;w.mkdir(exist_ok=True);rr.mkdir(exist_ok=True);p=w/'actual.oegtin';p.write_bytes(b)
  r=dict(r,actual_packet_sha=sha(p),actual_path=str(p));write_json(rr/'actual_ledger.json',r);out[name]=r;print('C45_RATE',name,r,flush=True)
 write_json(R/('actual_rate_rescue_selection.json' if rescue else 'actual_rate_directed_selection.json'),dict(actual_combinations=tries,actual_selected=out,scope='Real actual byte-directed packing only (no rendering/score access).'))
 return out
def c1_make():
 src=load(R/'actual_source_program_layers.json');prior=load(R/'actual_rate_rescue_selection.json')['actual_selected']
 goals=[r['goal'] for r in load(W/'rate_rescue/actual_delatin_native_receipts.json')];out={};attempts=[]
 for name,cap in [('lower',LOWER),('upper',UPPER)]:
    if name not in prior:continue
    color=prior[name]['actual_color_grid']
    for goal in sorted((i for i in goals if i<=prior[name]['goal']),reverse=True):
        b,led=packet(goal,color,src,True);n,t=TH.unpack_from(b,H.size);off=H.size+TH.size;parts=[]
        for i in range(7):
            ln=struct.unpack_from('<I',b,off)[0];off+=4;parts.append(b[off:off+ln]);off+=ln
        assert off==len(b)-4
        v=np.frombuffer(ZD.decompress(parts[4]),'<i2').reshape(n,3);tr=np.frombuffer(ZD.decompress(parts[5]),'<u2').reshape(t,3).astype(np.int32)
        vv=v.astype(np.float64);mt=mtri.Triangulation(vv[:,0],vv[:,1],tr)
        start=time.perf_counter();inter=mtri.CubicTriInterpolator(mt,vv[:,2]*HSTEP,kind='min_E')
        a,g=inter.gradient(vv[:,0],vv[:,1]);assert not np.ma.getmaskarray(a).any() and not np.ma.getmaskarray(g).any()
        grad=np.column_stack([np.asarray(a),np.asarray(g)]).astype('<f2');assert np.all(np.isfinite(grad))
        data=Z.compress(grad.tobytes());body=MAGIC3+b[8:-4]+struct.pack('<I',len(data))+data;body+=struct.pack('<I',zlib.crc32(body)&0xffffffff)
        r=dict(led,actual_bytes=len(body),actual_bpp=len(body)*8/N**2,actual_sections_B=dict(led['actual_sections_B'],actual_c1_vertex_gradient_fp16=len(data)+4),actual_c1_gradient_B=len(data),actual_c1_gradient_shape=list(grad.shape),actual_c1_gradient_from_paid_geometry=True,min_E_seconds=time.perf_counter()-start,actual_same_linear_packet_sha=hashlib.sha256(b).hexdigest())
        attempts.append(dict(r,cap=cap,actual_packet_sha=hashlib.sha256(body).hexdigest()))
        print('C45_C1_RATE',name,r,flush=True)
        if len(body)<=cap:
            nm='smooth_'+name;wr=W/nm;rr=R/nm;wr.mkdir(exist_ok=True);rr.mkdir(exist_ok=True);f=wr/'actual.oegtin';f.write_bytes(body);r.update(actual_packet_sha=sha(f),actual_path=str(f));write_json(rr/'actual_ledger.json',r);out[nm]=r;break
 write_json(R/'actual_c1_rate_selection.json',dict(actual_attempts=attempts,actual_selected=out,scope='Original actual min_E gradient estimates from paid quantized mesh only, paid fp16 gradient field; rate-directed fewer existing points only if necessary; exact same source shape/colour/conditions.'))
 return out
class Decoder:
 def __init__(self,data,work):
  work.mkdir(exist_ok=True)
  assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
  z=H.unpack_from(data);assert z[0] in (MAGIC,MAGIC2,MAGIC3) and z[1:6]==(N,N,P,Q,GAIN_G);self.cubic=z[0]==MAGIC3;rescue=z[0] in (MAGIC2,MAGIC3);self.color_n=z[6];assert z[7]==G
  self.means=np.array(z[8:10],np.float32);self.ph=np.array(z[10:21],np.float32);self.aff=np.array(z[21:27],np.float32).reshape(3,2)
  nv,nt=TH.unpack_from(data,H.size);off=H.size+TH.size;parts=[]
  for i in range(8 if self.cubic else 7):
   n=struct.unpack_from('<I',data,off)[0];off+=4;parts.append(data[off:off+n]);off+=n
  assert off==len(data)-4
  self.hp,inners,au=load_author(parts[0]);self.author_scope=au
  self.tpl=decode_numeric_template(parts[1]) if rescue else np.frombuffer(ZD.decompress(parts[1]),'<i2').reshape(Q,P).astype(np.float32)*HSTEP
  g=np.frombuffer(ZD.decompress(parts[2]),np.uint8)
  if rescue:
   u=np.empty(g.size*2,np.uint8);u[0::2]=(g&15)*17;u[1::2]=(g>>4)*17;g=u
  self.gain=2**(g.reshape(GAIN_G,GAIN_G).astype(np.float32)/255*7-4)
  self.color=c44.linear(cc.c.jxl_decode(parts[3],work/'source_color').astype(np.float32)/255)
  self.v=np.frombuffer(ZD.decompress(parts[4]),'<i2').reshape(nv,3)
  self.t=np.frombuffer(ZD.decompress(parts[5]),'<u2').reshape(nt,3).astype(np.int32)
  d=ZD.decompress(parts[6]);self.idx=np.frombuffer(d[:4*(NT*NT+1)],'<u4');self.ids=np.frombuffer(d[4*(NT*NT+1):],'<u2');assert self.idx[-1]==len(self.ids)
  self.phys=[np.concatenate([fix.group_decode(inners[2*i],work/f'phys{i}'),corr.unpack_scalar(inners[2*i+1],256,256,work/f'aux{i}')[:,:,None]],axis=-1) for i in range(2)]
  self.grad=np.frombuffer(ZD.decompress(parts[7]),'<f2').reshape(nv,2).astype(np.float64) if self.cubic else None
  self.all_interp=self.interp(self.t);self.actual_B=len(data);self.tri_B=len(parts[5]);self.vertex_B=len(parts[4])
 def interp(self,t):
  v=self.v;tri=mtri.Triangulation(v[:,0].astype(np.float64),v[:,1].astype(np.float64),t)
  z=v[:,2].astype(np.float64)*HSTEP
  if self.cubic:return mtri.CubicTriInterpolator(tri,z,kind='user',dz=(self.grad[:,0],self.grad[:,1]))
  return mtri.LinearTriInterpolator(tri,z)
 def tin(self,rect,selected=False):
  x,y,X,Y=rect;xx=np.arange(x,X)%N;yy=np.arange(y,Y)%N
  gx=(xx.astype(np.float64)+.5)/F+.5;gy=(yy.astype(np.float64)+.5)/F+.5
  if not selected:
   q=self.all_interp(*np.meshgrid(gx,gy));assert not np.ma.getmaskarray(q).any();return np.asarray(q,np.float32),len(self.t)
  # Local wrap parts use independent tile subset triangulation for each contiguous input coordinate span.
  out=np.empty((Y-y,X-x),np.float32);reads=set()
  # Piecewise contiguous by page and wrap.
  for py in np.unique(yy//PAGE):
   yi=np.where(yy//PAGE==py)[0]
   for px in np.unique(xx//PAGE):
    xi=np.where(xx//PAGE==px)[0];id=int(py)*NT+int(px);sel=self.ids[self.idx[id]:self.idx[id+1]].astype(np.int32);reads.update(sel.tolist())
    q=self.interp(self.t[sel])(*np.meshgrid(gx[xi],gy[yi]));assert not np.ma.getmaskarray(q).any(),('missing actual local triangle coverage',id)
    out[np.ix_(yi,xi)]=np.asarray(q,np.float32)
  return out,len(reads)
 def height(self,rect,selected=False):
  x,y,X,Y=rect;z,d=tpl_eval(self.tpl,rect,self.ph);q,count=self.tin(rect,selected);z+=q
  gg=corr.grid_sample(self.gain,rect,N,N);hp=self.hp[np.ix_(np.arange(y,Y)%N,np.arange(x,X)%N)]
  z+=hp*gg*np.clip((d-12)/12,0,1)
  return z,count
 def region(self,rect,selected=False):
  x,y,X,Y=rect;z,count=self.height((x-1,y-1,X+1,Y+1),selected)
  sx=(z[1:-1,2:]-z[1:-1,:-2])*.5+self.means[0];sy=(z[2:,1:-1]-z[:-2,1:-1])*.5+self.means[1]
  l=np.sqrt(1+sx*sx+sy*sy);n=cc.c.rgb8(np.stack([sx/l,sy/l],2)*.5+.5)
  c=corr.grid_sample(self.color,rect,N,N);out=[]
  for i in range(2):
   col=c if i==0 else c*self.aff[:,0]+self.aff[:,1]
   q=np.empty((Y-y,X-x,9),np.uint8);q[:,:,:3]=cc.c.rgb8(c44.srgb(col));q[:,:,3:5]=n;q[:,:,5:]=corr.grid_sample(self.phys[i],rect,N,N);out.append(q)
  return out,count
def decode_all(out):
 for name,r in out.items():
  w=W/name;rr=R/name;p=w/'actual.oegtin';d=Decoder(p.read_bytes(),w/'decode');a=[np.empty((N,N,9),np.uint8) for _ in range(2)];t=time.perf_counter()
  step=64 if d.cubic else 256
  for y in range(0,N,step):
   q,c=d.region((0,y,N,y+step))
   for o,s in zip(a,q):o[y:y+step]=s
  full=time.perf_counter()-t;rows=[]
  for x,y in ((491,797),(2000,1901),(-16,-16),(N-125,N-117)):
   t=time.perf_counter();q,n=d.region((x,y,x+288,y+288),True);er=[]
   for f,s in zip(a,q):
    v=f[np.ix_(np.arange(y,y+288)%N,np.arange(x,x+288)%N)];e=np.abs(v.astype(np.int16)-s.astype(np.int16));er.append(dict(max=int(e.max()),different=int(np.count_nonzero(e))))
   rows.append(dict(rect=[x,y,x+288,y+288],actual_selected_tin_triangles=n,actual_all_tin_triangles=len(d.t),actual_full_nine_channel_vs_full=er,seconds=time.perf_counter()-t,source_original_graph_cache_dependent=True))
  for mi,u in zip((5,87),a):
   ww=w/f'mat{mi}';ww.mkdir(exist_ok=True);np.save(ww/'reconstructed_u8.npy',u)
  write_json(rr/'actual_decode_receipt.json',dict(actual_packet_sha=sha(p),actual_full_pair_seconds=full,actual_local_composition=rows,actual_alias_native_sha={str(mi):sha(w/f'mat{mi}/reconstructed_u8.npy') for mi in (5,87)},actual_author_scope=d.author_scope,scope='Actual source-free new TIN/template/gain/source-color decode; original graph uses verified complete original source-independent native decoded height cache. Not standalone bounded original graph/BC/Mip/target GPU qualification.'))
  print('C45_DECODE',name,full,rows,flush=True);del d,a;gc.collect()
def flat_refs_reuse(u,r,mi):
 # Existing C44 actual full native source views from same canonical material; reuse only original images, generate new full recon.
 from PIL import Image,ImageDraw
 import shutil
 prior=c44.R/f'mat{mi}';r.mkdir(parents=True,exist_ok=True);rows=[]
 for v,rec in zip(('ordinary','grazing82'),render_native(cc.c.to_maps(u))):
    p=prior/f'{v}_original_native.png';d=r/f'{v}_original_native.png'
    if not d.exists():shutil.copyfile(p,d)
    assert sha(p)==sha(d)
    with Image.open(d) as a:
        left=a.convert('RGB');assert left.size==(N,N)
    right=Image.fromarray(rec);assert right.size==(N,N);f=r/f'{v}_reconstruction_native.png';right.save(f,compress_level=1)
    sheet=Image.new('RGB',(2*N+36,N+54),(18,20,24));dr=ImageDraw.Draw(sheet);dr.text((12,8),f'Original {N}x{N}',fill='white');dr.text((N+24,8),f'Reconstructed {N}x{N}',fill='white');sheet.paste(left,(12,42));sheet.paste(right,(N+24,42));ab=r/f'{v}_native_AB.png';sheet.save(ab,compress_level=1)
    del sheet,left
    d0=r/f'{v}_original_display.png';p0=prior/f'{v}_original_display.png'
    if not d0.exists():shutil.copyfile(p0,d0)
    assert sha(p0)==sha(d0);d1=r/f'{v}_reconstruction_display.png';Image.fromarray(cv2.resize(rec,(1024,1024),interpolation=cv2.INTER_AREA)).save(d1)
    rows.append(dict(view=v,native_wh=[N,N],display_wh=[1024,1024],original=str(d),actual_source_sha=sha(d),reconstruction=str(f),comparison=str(ab),display_ref=str(d0),display_rec=str(d1)))
 return rows
def references(c1=False):
 out=load(R/('actual_c1_rate_selection.json' if c1 else ('actual_rate_rescue_selection.json' if (R/'actual_rate_rescue_selection.json').exists() else 'actual_rate_directed_selection.json')))['actual_selected']
 for name in out:
  for mi in (5,87):
   w=W/name/f'mat{mi}';r=R/name/f'mat{mi}';w0=c44.W/f'mat{mi}/mesh_render';r0=c44.R/f'mat{mi}/mesh_render'
   wm=w/'mesh_render';rm=r/'mesh_render';wm.mkdir(parents=True,exist_ok=True);rm.mkdir(parents=True,exist_ok=True)
   u=np.load(w/'reconstructed_u8.npy',mmap_mode='r');v=flat_refs_reuse(u,r,mi);gc.collect()
   q=pm.export(cc.c.to_maps(u),wm,'reconstruction')
   info=load(r0/'inputs.json');import shutil
   for k in (f"source_mesh{info['mesh']}.npz",'source_color.png','source_normal.png','source_arm.png'):
    dest=wm/k
    if not dest.exists():shutil.copyfile(w0/k,dest)
    assert sha(dest)==sha(w0/k)
   hashes={}
   for v0 in info['views']:
    dest=rm/f'{v0}_source.png';source=r0/f'{v0}_source.png'
    if not dest.exists():shutil.copyfile(source,dest)
    assert sha(dest)==sha(source);hashes[v0]=sha(dest)
   info['actual_source_reused_hashes']=hashes;write_json(rm/'inputs.json',info);write_json(r/'actual_source_and_native_ref.json',dict(actual_reconstruction_sha=sha(w/'reconstructed_u8.npy'),actual_native_AB=v,actual_reconstructed_texture_sha=q))
def main():
 mode=sys.argv[1];g=setup()
 if mode=='prepare':shape_probe(g);tin_run();select()
 elif mode=='select':select()
 elif mode=='rescue':rate_rescue()
 elif mode=='decode':decode_all(load(R/('actual_rate_rescue_selection.json' if (R/'actual_rate_rescue_selection.json').exists() else 'actual_rate_directed_selection.json'))['actual_selected'])
 elif mode=='reference':references()
 elif mode=='c1':c1_make()
 elif mode=='decode_c1':decode_all(load(R/'actual_c1_rate_selection.json')['actual_selected'])
 elif mode=='reference_c1':references(True)
 else:raise ValueError(mode)
if __name__=='__main__':main()
