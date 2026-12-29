"""Source-adaptive original stock native DAG search, no whole-template retrieval.
Actual bounded structured and stochastic candidates, real program graph edits.
No final DISTS/perceptual scores read; search sees only anonymous 256 PBR maps.
"""
import argparse, pathlib, math, json, copy, itertools, time
import numpy as np,cv2
from scipy.ndimage import gaussian_filter
from scipy.fft import fft2,ifft2,fftfreq
import native_composition_search as n
cv2.setNumThreads(2)
W=256;CAP=42
def source_structure(s):
 lum=np.dot(s['albedo'],[.2126,.7152,.0722])
 z=np.sqrt(np.maximum(.025,1-s['nx']**2-s['ny']**2));sx=np.clip(s['nx']/z,-4,4);sy=np.clip(s['ny']/z,-4,4)
 kx=2*np.pi*fftfreq(W)[None,:];ky=2*np.pi*fftfreq(W)[:,None]
 q=-(1j*kx*fft2(sx)+1j*ky*fft2(-sy))/np.maximum(kx*kx+ky*ky,1e-9);q[0,0]=0
 H=np.real(ifft2(q));H=(H-np.quantile(H,.01))/max(np.quantile(H,.99)-np.quantile(H,.01),1e-6);H=np.clip(H,0,1)
 F=np.abs(fft2(gaussian_filter(lum,1,mode='wrap')-lum.mean()))**2 + np.abs(fft2(gaussian_filter(H,1,mode='wrap')-H.mean()))**2
 F[0,0]=0;frac=float(np.sort(F.ravel())[-8:].sum()/(F.sum()+1e-9))
 # Axial harmonics: strongest low-mid frequency, clip to actual primitive schemas.
 xx=F[:,:33].sum(0);yy=F[:33,:].sum(1);xx[0]=0;yy[0]=0
 px=int(np.argmax(xx[1:])+1);py=int(np.argmax(yy[1:])+1)
 # Characteristic nonperiodic scale using power centroid of first octave band.
 nx=int(np.clip(round(px),1,32));ny=int(np.clip(round(py),1,32))
 periodic=frac>.22
 return dict(periodic=bool(periodic),power_top8=frac,nx=nx,ny=ny,source_color_mean=np.mean(s['albedo'],axis=(0,1)).tolist(),source_normal_std=[float(s[k].std()) for k in ('nx','ny')]),H
def descriptor(a):
 x=np.asarray(a,np.float32);x-=x.mean();F=np.abs(fft2(x))**2;F[0,0]=0
 # Finite angular+radial power histogram, frequency organization independent of phase.
 fy=np.fft.fftfreq(W)*W;fx=fy;rho=np.sqrt(fy[:,None]**2+fx[None,:]**2);theta=np.arctan2(fy[:,None],fx[None,:])%np.pi
 bins=[]
 for lo,hi in ((1,3),(3,6),(6,12),(12,24),(24,48),(48,96),(96,192)):
  for j in range(4):bins.append(float(F[(rho>=lo)&(rho<hi)&(theta>=j*np.pi/4)&(theta<(j+1)*np.pi/4)].sum()))
 v=np.asarray(bins);return v/(v.sum()+1e-9)
def shift_score(s,c,periodic):
 src=np.stack((s['nx'],s['ny']),-1);dst=np.stack((c['nx'],c['ny']),-1)
 f=sum(fft2(gaussian_filter(src[:,:,i],.8,mode='wrap'))*np.conj(fft2(gaussian_filter(dst[:,:,i],.8,mode='wrap'))) for i in (0,1))
 iy,ix=np.unravel_index(np.argmax(np.real(ifft2(f))),f.shape)
 iy=iy if iy<W//2 else iy-W;ix=ix if ix<W//2 else ix-W
 if not periodic:ix=iy=0
 cr=np.roll(dst,(iy,ix),(0,1))
 gain=float(np.clip(np.sum(src*cr)/(np.sum(cr*cr)+1e-8),.1,4.)) if periodic else float(np.clip(np.sqrt(np.mean(src**2)/(np.mean(cr**2)+1e-8)),.1,4.))
 # Source-only structure, not user visual verdict. Phase sensitive only for periodic authored structure.
 source_norm=float(np.mean(src**2))+1e-5
 aligned=float(np.mean((src-gain*cr)**2)/source_norm)
 spectral=float(sum(np.mean(np.abs(descriptor(s[k].copy())-descriptor(c[k].copy())))*28 for k in ('nx','ny')))
 qdiff=float(np.mean(np.abs(np.quantile(src,[.05,.25,.5,.75,.95],axis=(0,1))-np.quantile(gain*cr,[.05,.25,.5,.75,.95],axis=(0,1))))/math.sqrt(source_norm))
 return (aligned if periodic else 0.15*aligned)+.45*spectral+.3*qdiff,dict(dx=int(ix),dy=int(iy),gain=gain,aligned=aligned,spectral=spectral,quantile=qdiff)
def primitive_set(d):
 x,y=d['nx'],d['ny'];lo=max(1,min(x,y)//2);sx=max(1,min(32,x));sy=max(1,min(32,y))
 def item(k,p,port=0):return dict(k=k,p=p,port=port)
 fb=lambda no,xx,yy:item('fbm2',dict(folds=0.,iterations=5.,noise=no,offset=0.,persistence=.5,scale_x=float(xx),scale_y=float(yy)))
 pat=lambda a,b,m:item('pattern',dict(x_wave=a,y_wave=b,mix=m,x_scale=float(sx),y_scale=float(sy)))
 vor=lambda port:item('voronoi2',dict(intensity=.75,randomness=.85,scale_x=float(sx),scale_y=float(sy),stretch_x=1.,stretch_y=1.),port)
 B=item('bricks3',dict(bevel=.08,columns=float(sx),corner=.3,mortar=.06,pattern=0,repeat=1.,round=.06,row_offset=.5,rows=float(sy)))
 weave=item('weave2',dict(columns=float(max(2,sx)),rows=float(max(2,sy)),stitch=1.,width_x=.8,width_y=.8))
 noise=item('noise_anisotropic',dict(interpolation=1.,scale_x=float(sx),scale_y=float(max(sy,32)),smoothness=1.))
 shape=item('shape',dict(edge=.10,radius=.8,shape=0,sides=6.))
 if d['periodic']:
   return [pat(0,0,0),pat(1,1,0),pat(2,2,0),pat(0,4,0),pat(4,0,0),B,weave,vor(0),vor(1),fb(0,sx,sy),fb(2,sx,sy),shape]
 return [fb(0,lo,lo),fb(1,sx,sy),fb(2,sx,sy),fb(3,sx,sy),vor(0),vor(1),noise,pat(0,0,0),B,weave,shape,item('wavelet_noise2',dict(frequency=1.,iterations=4.,offset=0.,persistence=.5,scale_x=float(sx),scale_y=float(sy),type=0))]
def gradient(points):
 return dict(type='Gradient',interpolation=1,points=[dict(pos=float(p),r=float(c[0]),g=float(c[1]),b=float(c[2]),a=1.) for p,c in points])
def graph(spec,ops,strength=.35,dx=0.,dy=0.,materials=None):
 nodes=[];edges=[]
 def add(name,k,p,**kw):nodes.append(n.node(name,k,p,**kw));return name
 def link(a,b,p=0,q=0):edges.append(n.connect(a,b,p,q))
 add('Material','material',dict(albedo_color=n.color(1.),ao=1.,depth_scale=.05,emission_energy=1.,flags_transparent=True,metallic=0.,normal=1.,roughness=1.,size=11,sss=1.),export_paths={})
 add('SeedField',spec['k'],spec['p']);h='SeedField';port=spec['port']
 for j,op in enumerate(ops):
  name=f'Op{j}'
  if op in ('blend_noise','warp_noise','multiply_noise'):
   q=f'Noise{j}';add(q,'fbm2',dict(folds=0.,iterations=5.,noise=1.,offset=0.,persistence=.55,scale_x=16.,scale_y=16.))
   if op=='warp_noise':add(name,'warp',dict(amount=.025,eps=.065,mode=1))
   elif op=='blend_noise':add(name,'blend2',dict(amount1=.2,blend_type1=0),generic_size=1)
   else:add(name,'math',dict(clamp=False,default_in1=0.,default_in2=0.,op=2))
   link(h,name,0,port);link(q,name,1)
  elif op=='threshold':
   add(name,'tones_step',dict(invert=False,value=.5,width=.2));link(h,name,0,port)
  elif op=='invert':
   add(name,'invert',{});link(h,name,0,port)
  else:raise ValueError(op)
  h=name;port=0
 if dx or dy:
  add('Phase','transform2',dict(mode=1,rotate=0.,scale_x=1.,scale_y=1.,translate_x=float(dx),translate_y=float(dy)));link(h,'Phase',0,port);h='Phase';port=0
 add('Normal','normal_map2',dict(buffer=1.,param2=0.,size=11,strength=float(strength)));link(h,'Normal',0,port);link('Normal','Material',4)
 if materials is None:materials={'albedo':[(0.,[0.,0.,0.]),(1.,[1.,1.,1.])],'rough':.5,'metal':0.,'ao':1.,'aux':1.}
 add('Color','colorize',dict(gradient=gradient(materials['albedo'])));link(h,'Color',0,port);link('Color','Material',0)
 for k,p in [('rough',2),('metal',1),('ao',5),('aux',7)]:
  val=materials[k]
  if isinstance(val,list):
   add(k,'colorize',dict(gradient=gradient([(x,[y]*3) for x,y in val])));link(h,k,0,port)
  else:add(k,'uniform_greyscale',dict(color=float(val)))
  link(k,'Material',p)
 return dict(type='graph',name='SourceAdaptive',label='SourceAdaptive',parameters={},seed_int=0,node_position=dict(x=0.,y=0.),nodes=nodes,connections=edges)
def materials_fit(s,height,periodic):
    h=height.mean(2);lum=np.dot(s['albedo'],[.2126,.7152,.0722])
    # If phase correspondence is poor, preserve tied source RGB samples along luminance ranks,
    # not independent channel histograms. No arbitrary source raster stored.
    corr=float(np.corrcoef(h.ravel(),lum.ravel())[0,1]) if h.std()>1e-7 and lum.std()>1e-7 else 0.
    values=[]
    if periodic and abs(corr)>.15:
      for pos in np.linspace(0,1,5):
       mask=abs(h-pos)<.15
       v=np.mean(s['albedo'][mask],axis=0) if mask.any() else s['albedo'].mean((0,1))
       values.append((float(pos),v.tolist()))
    else:
      cuts=np.quantile(lum,np.linspace(0,1,6));hp=np.quantile(h,np.linspace(0,1,5));hp[0]=0;hp[-1]=1
      hp=.98*hp+.02*np.linspace(0,1,5)
      for i,pos in enumerate(hp):
       mask=(lum>=cuts[i])&(lum<=cuts[i+1])
       v=np.mean(s['albedo'][mask],axis=0) if mask.any() else s['albedo'].mean((0,1))
       values.append((float(pos),v.tolist()))
    out={'albedo':values}
    for k in ('rough','metal','ao','aux'):
      a=s[k];cor=float(np.corrcoef(h.ravel(),a.ravel())[0,1]) if a.std()>1e-5 and h.std()>1e-5 else 0.
      if periodic and abs(cor)>.25 and a.std()>.025:
       pts=[]
       for x in np.linspace(0,1,5):
        mask=abs(h-x)<.15;pts.append((float(x),float(a[mask].mean() if mask.any() else a.mean())))
       out[k]=pts
      else:out[k]=float(a.mean())
    return out
def main():
 p=argparse.ArgumentParser();p.add_argument('observation',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=False)
 src=dict(np.load(a.observation));assert src['nx'].shape==(W,W)
 d,H=source_structure(src);history=[];images={}
 def evaluate(spec,ops,strength=.35,dx=0.,dy=0.,materials=None,previous=None,arm='structure'):
   assert len(history)<CAP
   k=len(history);g=graph(spec,ops,strength,dx,dy,materials)
   try:fields,rec=n.run_graph(g,a.out/f'candidate_{k:02d}',W)
   except Exception as ex:
    history.append(dict(id=k,spec=spec,ops=ops,score=1e9,error=str(ex),actual_graph_attempted=True))
    return None
   score,shift=shift_score(src,fields,d['periodic'])
   if materials is not None:
     color=float(np.mean((src['albedo']-fields['albedo'])**2))/(float(np.var(src['albedo']))+.005)
     score+=.35*color
     for key in ('rough','metal','ao','aux'):score+=.1*float(np.mean((src[key]-fields[key])**2))
   record=dict(id=k,spec=spec,ops=ops,strength=strength,dx=dx,dy=dy,materials=materials,arm=arm,score=score,shift=shift,native=rec)
   history.append(record);images[k]=fields;(a.out/'source_only_search.json').write_text(json.dumps(history,indent=2),encoding='utf8');print(k,spec['k'],ops,score,flush=True);return record
 for s in primitive_set(d):evaluate(s,[])
 initial=sorted((q for q in history if 'native' in q),key=lambda q:q['score'])[:3]
 for q in initial:
  for op in ('warp_noise','blend_noise','multiply_noise','threshold','invert'):evaluate(q['spec'],[op])
 refined=sorted((q for q in history if 'native' in q),key=lambda q:q['score'])[:2]
 for q in refined:
  for op in ('warp_noise','blend_noise','threshold'):
   if op not in q['ops']:evaluate(q['spec'],q['ops']+[op])
 ranked=sorted((q for q in history if 'native' in q),key=lambda q:q['score'])[:3]
 finals=[]
 for q in ranked:
  dx=q['shift']['dx']/W if d['periodic'] else 0.;dy=q['shift']['dy']/W if d['periodic'] else 0.
  st=float(np.clip(q['strength']*q['shift']['gain'],.025,2.))
  phase_record=evaluate(q['spec'],q['ops'],st,dx,dy)
  if phase_record is None:continue
  m=materials_fit(src,images[phase_record['id']]['albedo'],d['periodic'])
  q2=evaluate(q['spec'],q['ops'],st,dx,dy,m,arm='final_material')
  if q2 is not None:finals.append(q2)
 assert finals
 best=min(finals,key=lambda q:q['score'])
 g=graph(best['spec'],best['ops'],best['strength'],best['dx'],best['dy'],best['materials'])
 packet=a.out/'actual_program.otg';nb=n.packet(g,packet);assert nb<=26214
 fields,rec=n.run_graph(n.decode_packet(packet),a.out/'independent_native_2048',2048)
 out=a.out/'actual_decoded_2048.npz';np.savez(out,**fields)
 report=dict(scope='Source-adaptive finite typed native graph composition; not arbitrary unbounded search; original unknown material identity never read',observation_sha=n.sha(a.observation),source_structure=d,candidate_count=len(history),actual_packet_bytes=nb,bpp=nb*8/2048**2,packet_sha256=n.sha(packet),native_sha256=n.sha(out),best=best,actual_native=rec,history=history)
 (a.out/'candidate_frozen_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()
