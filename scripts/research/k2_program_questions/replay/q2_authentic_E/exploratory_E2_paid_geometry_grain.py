"""Exploratory E2 source-only (E1 immutable). Two independent fields:
charged small OpenCV polygon/hierarchy of actual binary AO geometry, independent original native author grain.
Paid geometry is re-rasterized from packet only, no source image sampled at decode.
"""
import argparse,pathlib,json,io,zlib,time,math,itertools
import numpy as np,cv2,zstandard as zstd
from scipy.ndimage import gaussian_filter
import native_composition_search as n
from authentic_source_adaptive_search import gradient
cv2.setNumThreads(2)
N=2048;PROBE=512;CAP=12
P=pathlib.Path(__file__).parent
def raster(meta,points,offsets,hierarchy,N,size_dir):
    size_dir.mkdir(exist_ok=False)
    contours=[np.rint((points[offsets[i]:offsets[i+1]].astype(np.float64)+.5)*N/meta['source_size']-.5).astype(np.int32).reshape(-1,1,2) for i in range(len(offsets)-1)]
    mask=np.zeros((N,N),np.uint8)
    cv2.drawContours(mask,contours,-1,255,cv2.FILLED,hierarchy=hierarchy.reshape(1,-1,4).astype('i4'))
    # Original mature distance transform, fixed paid vector-derived shape profile, periodic source topology.
    padding=max(4,int(math.ceil(meta['bevel_px']*N/meta['source_size']*2)))
    z=np.pad(mask>0,padding,mode='wrap').astype('u1')
    inside=cv2.distanceTransform(z,cv2.DIST_L2,5);outside=cv2.distanceTransform(1-z,cv2.DIST_L2,5)
    signed=(inside-outside)[padding:padding+N,padding:padding+N]
    w=meta['bevel_px']*N/meta['source_size'];t=np.clip(.5+.5*signed/max(.25,w),0,1)
    # Fixed polynomial bevel from distance (native symbolic height profile), no source raster retained.
    h=1.-t*t*(3.-2*t)
    a=size_dir/'actual_paid_geometry_mask.png';b=size_dir/'actual_paid_geometry_height.png'
    assert cv2.imwrite(str(a),mask) and cv2.imwrite(str(b),np.rint(h*65535).astype('u2'))
    return mask,(a,b)
def build(c,meta):
    ns=[];es=[]
    def add(name,k,p,**kw):ns.append(n.node(name,k,p,**kw));return name
    def link(a,b,p=0,q=0):es.append(n.connect(a,b,p,q))
    add('Material','material',dict(albedo_color=n.color(1.),ao=1.,depth_scale=.05,emission_energy=1.,flags_transparent=True,metallic=0.,normal=1.,roughness=1.,size=11,sss=1.),export_paths={})
    for name,field in [('GeometryMask','$GEOMETRY_MASK'),('GeometryHeight','$GEOMETRY_HEIGHT')]:
        add(name,'image',dict(image=field,fix_ar=False,clamp=False,filter=True))
    add('AO','colorize',dict(gradient=gradient([(0.,[meta['ao_high']]*3),(1.,[meta['ao_low']]*3)])));link('GeometryMask','AO');link('AO','Material',5)
    if c['grain']=='fbm':
        add('Grain','fbm2',dict(folds=0.,iterations=6.,noise=1.,offset=0.,persistence=.65,scale_x=32.,scale_y=3.));g='Grain'
    elif c['grain']=='anisotropic':
        add('RawGrain','noise_anisotropic',dict(interpolation=1.,scale_x=4.,scale_y=256.,smoothness=1.))
        add('Grain','transform2',dict(mode=1,rotate=90.,scale_x=1.,scale_y=1.,translate_x=0.,translate_y=0.));link('RawGrain','Grain');g='Grain'
    elif c['grain']=='directional':
        add('RawGrain','directional_noise',dict(n_scale=1.,param0=0,param1=11))
        add('Grain','transform2',dict(mode=1,rotate=90.,scale_x=1.,scale_y=1.,translate_x=0.,translate_y=0.));link('RawGrain','Grain');g='Grain'
    else:raise ValueError(c)
    add('Color','colorize',dict(gradient=gradient(meta['palette'])));link(g,'Color');link('Color','Material',0)
    add('GeomScale','math',dict(clamp=False,default_in1=0.,default_in2=float(c['geom_amp']),op=2));link('GeometryHeight','GeomScale')
    add('GrainScale','math',dict(clamp=False,default_in1=0.,default_in2=float(c['grain_amp']),op=2));link(g,'GrainScale')
    add('Height','math',dict(clamp=False,default_in1=0.,default_in2=0.,op=0));link('GeomScale','Height');link('GrainScale','Height',1)
    add('Normal','normal_map2',dict(buffer=1.,param2=0.,size=11,strength=float(c['strength'])));link('Height','Normal')
    tail='Normal'
    if c['bias']!='none':
       nx,ny=meta['normal_interior_mean'];nx=float(nx);ny=float(ny)*(1 if c['bias']=='original' else -1)
       z=-math.sqrt(max(.03,1-nx*nx-ny*ny))
       add('Bias','uniform',dict(color=dict(r=.5+.5*nx,g=.5-.5*ny,b=.5+.5*z,a=1.,type='Color')))
       add('BiasedNormal','normal_blend2',dict(amount1=1.),generic_size=1);link('Bias','BiasedNormal');link('Normal','BiasedNormal',1);tail='BiasedNormal'
    link(tail,'Material',4)
    for k,port in [('rough',2),('metal',1),('aux',7)]:
      add(k,'uniform_greyscale',dict(color=float(meta[k])));link(k,'Material',port)
    return dict(type='graph',name='E2PaidGeometryGrain',label='E2PaidGeometryGrain',parameters={},seed_int=0,node_position=dict(x=0.,y=0.),nodes=ns,connections=es)
def relocate(graph,paths,N):
    g=json.loads(n.canon(graph))
    for a in g['nodes']:
      if a['type']=='image':
         k=a['parameters']['image'];assert k in ('$GEOMETRY_MASK','$GEOMETRY_HEIGHT');a['parameters']['image']=paths[0 if k=='$GEOMETRY_MASK' else 1].as_posix()
      if a['type']=='directional_noise':a['parameters']['param1']=int(math.log2(N))
    return g
def spectrum(a,m):
    # Source-only masked normalized normal field spectrum, bins rather than fixed pixel texture phase.
    x=(a-float(a[m].mean()))*m;F=abs(np.fft.fft2(x))**2;F[0,0]=0
    q=np.fft.fftfreq(len(x))*len(x);r=np.sqrt(q[:,None]**2+q[None,:]**2);th=np.arctan2(q[:,None],q[None,:])%np.pi
    out=[]
    for lo,hi in ((1,4),(4,16),(16,64),(64,128),(128,384)):
      for i in range(4):out.append(float(F[(r>=lo)&(r<hi)&(th>=i*np.pi/4)&(th<(i+1)*np.pi/4)].sum()))
    out=np.asarray(out);return out/(out.sum()+1e-9)
def score(src,fields,interior,boundary):
    ao=float(np.mean((src['ao']-fields['ao'])**2));color=float(np.mean((src['albedo']-fields['albedo'])**2))
    # Geometry/perceptual source-only fit: compare actual edge optical structure; allow different interior statistical phase.
    edge=sum(float(np.mean((src[k][boundary]-fields[k][boundary])**2)) for k in ('nx','ny'))
    mean=sum(float((src[k][interior].mean()-fields[k][interior].mean())**2) for k in ('nx','ny'))
    spread=sum(float((src[k][interior].std()-fields[k][interior].std())**2) for k in ('nx','ny'))
    spec=sum(float(np.mean(abs(spectrum(src[k],interior)-spectrum(fields[k],interior)))) for k in ('nx','ny'))
    return 3*ao+color+edge+.8*mean+.8*spread+spec,dict(ao_mse=ao,rgb_mse=color,edge_normal_mse=edge,interior_normal_mean_mse=mean,interior_normal_spread_mse=spread,interior_spectral=spec)
def pack(path,meta,g,points,offsets,hierarchy):
    f=io.BytesIO();np.savez(f,meta=np.frombuffer(n.canon(meta),'u1'),graph=np.frombuffer(n.canon(g),'u1'),points=points,offsets=offsets,hierarchy=hierarchy)
    b=f.getvalue();path.write_bytes(b'E2V1'+len(b).to_bytes(4,'little')+zlib.crc32(b).to_bytes(4,'little')+zstd.ZstdCompressor(level=19).compress(b));return path.stat().st_size
def parse(path):
    b=path.read_bytes();assert b[:4]==b'E2V1'
    r=zstd.ZstdDecompressor().decompress(b[12:]);assert len(r)==int.from_bytes(b[4:8],'little') and zlib.crc32(r)==int.from_bytes(b[8:12],'little')
    q=dict(np.load(io.BytesIO(r),allow_pickle=False));return json.loads(q['meta'].tobytes()),json.loads(q['graph'].tobytes()),q['points'],q['offsets'],q['hierarchy']
def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=False)
    src=dict(np.load(a.source));assert src['ao'].shape==(N,N)
    mask=(src['ao']<.6).astype('u1')*255;contours,hi=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    contours=[cv2.approxPolyDP(c,2.,True).reshape(-1,2) for c in contours]
    points=np.concatenate(contours).astype('u2');offsets=np.r_[0,np.cumsum([len(c) for c in contours])].astype('u4');hierarchy=hi.astype('i2')
    lum=np.dot(src['albedo'],[.2126,.7152,.0722]);cuts=np.quantile(lum,np.linspace(0,1,6));palette=[]
    for i,pos in enumerate(np.linspace(0,1,5)):
      m=(lum>=cuts[i])&(lum<=cuts[i+1]);palette.append((float(pos),src['albedo'][m].mean(0).tolist()))
    interior=cv2.erode((mask==0).astype('u1'),np.ones((25,25),'u1'))>0
    meta=dict(source_size=N,bevel_px=5.,geometry_threshold=.6,geometry_simplify_epsilon_source_px=2.,contour_vertices=int(len(points)),contour_count=int(len(contours)),hierarchy_semantics='OpenCV RETR_TREE,next,previous,child,parent',rasterization='OpenCV drawContours FILLED and signed distance profile derived from paid polygons, periodic wrap padding',ao_high=float(np.median(src['ao'][mask==0])),ao_low=float(np.median(src['ao'][mask>0])),palette=palette,normal_interior_mean=[float(src[k][interior].mean()) for k in ('nx','ny')],rough=float(src['rough'].mean()),metal=float(src['metal'].mean()),aux=float(src['aux'].mean()))
    rec,probe_paths=raster(meta,points,offsets,hierarchy,PROBE,a.out/'paid_geometry_probe')
    sm={k:cv2.resize(v,(PROBE,PROBE),interpolation=cv2.INTER_AREA) for k,v in src.items()}
    m=(sm['ao']<.6).astype('u1');bound=cv2.morphologyEx(m,cv2.MORPH_GRADIENT,np.ones((9,9),'u1'))>0
    inside=cv2.erode(1-m,np.ones((9,9),'u1'))>0
    hist=[]
    def run(c):
      assert len(hist)<CAP
      g=build(c,meta);po=a.out/f'candidate_{len(hist):02d}'
      try:
       fields,receipt=n.run_graph(relocate(g,probe_paths,PROBE),po,PROBE)
       v,detail=score(sm,fields,inside,bound)
       # A successful original export with missing actual paid geometry is a technical integration failure.
       source_mask=rec>0;decoded_mask=fields['ao']<.6
       iou=float((source_mask&decoded_mask).sum()/max(1,(source_mask|decoded_mask).sum()))
       hist.append(dict(params=c,score=v,detail=detail,actual_geometry_ao_iou=iou,native=receipt))
      except Exception as ex:hist.append(dict(params=c,score=1e9,error=str(ex)))
      (a.out/'actual_source_only_search.json').write_text(json.dumps(hist,indent=2),encoding='utf8');print(len(hist),hist[-1]['params'],hist[-1]['score'],hist[-1].get('actual_geometry_ao_iou'),flush=True)
    for grain,am in itertools.product(('fbm','anisotropic','directional'),(.03,.08)):
      run(dict(grain=grain,grain_amp=am,geom_amp=.15,strength=.5,bias='original'))
    valid=[h for h in hist if h.get('actual_geometry_ao_iou',0)>.8];assert valid,'Actual original image graph failed paid vector geometry input'
    best=min(valid,key=lambda h:h['score'])
    for bias in ('none','opposite_y'):run(best['params']|dict(bias=bias))
    valid=[h for h in hist if h.get('actual_geometry_ao_iou',0)>.8];best=min(valid,key=lambda h:h['score'])
    for amp in (.08,.26):run(best['params']|dict(geom_amp=amp))
    valid=[h for h in hist if h.get('actual_geometry_ao_iou',0)>.8];best=min(valid,key=lambda h:h['score'])
    g=build(best['params'],meta);packet=a.out/'actual_program.e2v';nb=pack(packet,meta,g,points,offsets,hierarchy);assert nb<=26214
    mm,gg,pp,oo,hh=parse(packet)
    full_mask,paths=raster(mm,pp,oo,hh,N,a.out/'independent_paid_vector_native_2048')
    vector_iou=float(((mask>0)&(full_mask>0)).sum()/max(1,((mask>0)|(full_mask>0)).sum()))
    fields,receipt=n.run_graph(relocate(gg,paths,N),a.out/'independent_native_2048',N)
    out=a.out/'actual_decoded_2048.npz';np.savez(out,**fields)
    report=dict(scope='Exploratory E2 after seeing anonymous source, not original E1 frozen prereg and not exact authored graph recovery; original compiler offline; vector paid separately and full graph native output',source_sha=n.sha(a.source),actual_packet_bytes=nb,bpp=nb*8/N**2,packet_sha256=n.sha(packet),native_sha256=n.sha(out),candidate_count=len(hist),actual_vector_geometry_native_iou=vector_iou,actual_paid_vector_numeric_bytes=int(pp.nbytes+oo.nbytes+hh.nbytes),actual_generated_mask_sha=n.sha(paths[0]),actual_generated_height_sha=n.sha(paths[1]),metadata=meta,best=best,native=receipt,history=hist)
    (a.out/'candidate_frozen_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()
