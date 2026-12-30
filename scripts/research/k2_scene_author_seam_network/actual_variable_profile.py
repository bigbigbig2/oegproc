import io,sys
from actual_seam_capacity import *
from PIL import features
STEP=64; BUDGET=140000; H=struct.Struct("<8s7I")
def j2k(x,budget):
 f=io.BytesIO();Image.fromarray((x+32768).astype("u2")).save(f,format="JPEG2000",no_jp2=True,quality_mode="rates",quality_layers=[x.size*2/budget],irreversible=False,num_resolutions=6)
 return f.getvalue()
def jdecode(b):return np.asarray(Image.open(io.BytesIO(b)),dtype="f4")-32768
def slope(x,y):
 z=np.maximum(np.sqrt(np.maximum(1-x*x-y*y,0)),.1)
 return -x/z,y/z
def normal(p,q):
 z=np.sqrt(1+p*p+q*q)
 return -p/z,q/z
def coarse_decode(b):
 a=np.frombuffer(ZD.decompress(b,max_output_size=64*64*2),dtype="i1").reshape(64,64,2).astype("f4")/127
 return cv2.resize(a,(S,S),interpolation=cv2.INTER_LINEAR)
def arc(p):
 ds=np.linalg.norm(np.diff(p,axis=0),axis=1);return np.r_[0,np.cumsum(ds)]
def knots(p):
 d=arc(p);n=max(2,int(np.ceil(d[-1]/STEP))+1);return np.linspace(0,d[-1],n,dtype="f4")
def fit_profiles(paths,rp,rq):
 out=[]
 for p in paths:
  d=arc(p);u=knots(p);v=np.clip(u[:,None]+np.array([-8,0,8],"f4"),0,d[-1]).ravel()
  xx=np.interp(v,d,p[:,0]);yy=np.interp(v,d,p[:,1])
  av=np.maximum(0,v-2);bv=np.minimum(d[-1],v+2)
  dx=np.interp(bv,d,p[:,0])-np.interp(av,d,p[:,0]);dy=np.interp(bv,d,p[:,1])-np.interp(av,d,p[:,1]);l=np.maximum(np.hypot(dx,dy),1e-6);dx/=l;dy/=l
  X=(xx[:,None]-dy[:,None]*OFF).astype("f4");Y=(yy[:,None]+dx[:,None]*OFF).astype("f4")
  gx=cv2.remap(rp,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);gy=cv2.remap(rq,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  f=np.stack([gx*dx[:,None]+gy*dy[:,None],-gx*dy[:,None]+gy*dx[:,None]],axis=-1).reshape(len(u),3,len(OFF),2).mean(1)
  # finite support taper at edge; smooth along arc via linear knot interpolation.
  f[:,[0,-1]]=0
  out.append(np.rint(np.clip(f,-7.9375,7.9375)*16).astype("i1"))
 return Z.compress(b"".join(v.tobytes() for v in out))
def unpack_profiles(paths,b):
 n=sum(len(knots(p)) for p in paths);raw=ZD.decompress(b,max_output_size=n*len(OFF)*2);assert len(raw)==n*len(OFF)*2
 q=np.frombuffer(raw,dtype="i1").reshape(n,len(OFF),2).astype("f4")/16
 out=[];off=0
 for p in paths:
  m=len(knots(p));out.append(q[off:off+m]);off+=m
 return out
def predict(cb,gb,pb):
 coarse=coarse_decode(cb)
 if not gb:return coarse
 paths=decode_packet(gb);profiles=unpack_profiles(paths,pb)
 predp,predq=slope(coarse[:,:,0],coarse[:,:,1])
 closest=np.full((S,S),D*D+1,dtype="f4")
 for p,profile in zip(paths,profiles):
  d=arc(p);u=knots(p)
  for j in range(len(p)-1):
   a,b=p[j],p[j+1];dx,dy=b-a;l=float(np.hypot(dx,dy))
   if l<1e-5:continue
   tx=dx/l;ty=dy/l
   x0=max(0,math.floor(min(a[0],b[0])-D));x1=min(S,math.ceil(max(a[0],b[0])+D+1))
   y0=max(0,math.floor(min(a[1],b[1])-D));y1=min(S,math.ceil(max(a[1],b[1])+D+1))
   if x0>=x1 or y0>=y1:continue
   x=np.arange(x0,x1,dtype="f4")[None,:]-a[0];y=np.arange(y0,y1,dtype="f4")[:,None]-a[1]
   along=x*tx+y*ty;v=np.clip(along,0,l);cross=-x*ty+y*tx;dist2=(along-v)**2+cross**2
   old=closest[y0:y1,x0:x1];take=(dist2<=D*D)&(dist2<old)
   if not take.any():continue
   # overwrite by nearest segment, not additive double counting parallel edges.
   # Previous predicted delta stored in independent arrays below.
   ss=d[j]+v[take];dd=cross[take]
   si=np.clip(np.searchsorted(u,ss,side="right")-1,0,len(u)-2);st=(ss-u[si])/np.maximum(u[si+1]-u[si],1e-8)
   di=np.clip(np.searchsorted(OFF,dd,side="right")-1,0,len(OFF)-2);dt=np.clip((dd-OFF[di])/2,0,1)
   f0=profile[si,di]*(1-dt[:,None])+profile[si,di+1]*dt[:,None];f1=profile[si+1,di]*(1-dt[:,None])+profile[si+1,di+1]*dt[:,None]
   f=f0*(1-st[:,None])+f1*st[:,None];f*=np.clip(1-np.sqrt(dist2[take])/D,0,1)[:,None] # bounded taper across support
   # Preserve original base at overwritten pixels; compute same local coarse projection.
   cp,cq=slope(coarse[y0:y1,x0:x1,0][take],coarse[y0:y1,x0:x1,1][take])
   predp[y0:y1,x0:x1][take]=cp+tx*f[:,0]-ty*f[:,1]
   predq[y0:y1,x0:x1][take]=cq+ty*f[:,0]+tx*f[:,1]
   old[take]=dist2[take]
 x,y=normal(predp,predq);return np.stack([x,y],-1)
def packetize(cb,gb,pb,xb,yb,m):
 parts=[cb,gb,pb,xb,yb];body=H.pack(b"OEGSPHY1",m,S,*map(len,parts))+b"".join(parts)
 return body+struct.pack("<I",zlib.crc32(body))
def decode_full(data):
 magic,m,n,*sizes=H.unpack_from(data);assert magic==b"OEGSPHY1" and n==S and len(data)==H.size+sum(sizes)+4 and zlib.crc32(data[:-4])==struct.unpack_from("<I",data,len(data)-4)[0]
 parts=[];off=H.size
 for k in sizes:parts.append(data[off:off+k]);off+=k
 cb,gb,pb,xb,yb=parts;base=predict(cb,gb,pb)
 base[:,:,0]+=jdecode(xb)/8191;base[:,:,1]+=jdecode(yb)/8191
 l=np.maximum(np.sqrt(np.sum(base*base,axis=-1)),1);base/=l[:,:,None]
 return base
def main():
 prereg=dict(source=[5,202],normal_budget_each_B=BUDGET,coarse="Same paid 64x64 2 field signed XY Q8/Zstd coarse anchor",geometry="Exact previously frozen paid line geometry packet, no redetection",profile="At fixed 64native arc-knot spacing including endpoints, 3 real s offsets -8,0,8, 17 fixed signed distance knots, physical residual slope projections in local tangent/normal; Q4 fractional int8 Zstd. Finite nearest segment interpolation and support taper. No learned or per-source uncharged map. Direct arm uses same coarse and exact codec. Whole image independent decode, random access not proven. No visual verdict or full 9.",reference_full_scene_group_050_B=419430,upstream={"jpeg2000":features.version("jpg_2000")})
 dump(OUT/"fixed_variable_profile_preregister.json",prereg)
 for m in (5,202):
  dest=OUT/f"mat{m}";a=np.load(SOURCE/f"mat_{m:03}.npy",mmap_mode="r");src=np.array(a[:,:,3:5],dtype="f4")
  coarse=cv2.resize(src,(64,64),interpolation=cv2.INTER_AREA);cb=Z.compress(np.rint(np.clip(coarse,-1,1)*127).astype("i1").tobytes())
  base=coarse_decode(cb);p,q=slope(src[:,:,0],src[:,:,1]);bp,bq=slope(base[:,:,0],base[:,:,1]);p-=bp;q-=bq;del base,bp,bq
  gb=(dest/"actual_geometry.oegseam").read_bytes();paths=decode_packet(gb);pb=fit_profiles(paths,p,q);del p,q
  print(m,"actual profile bytes",len(pb),"geometry",len(gb),flush=True)
  results={}
  for name,g,b in [("direct",b"",b""),("seam",gb,pb)]:
   pred=predict(cb,g,b)
   remaining=BUDGET-H.size-4-len(cb)-len(g)-len(b);assert remaining>8192
   target=remaining//2
   rx=np.rint((src[:,:,0]-pred[:,:,0])*8191).astype("i4");xb=j2k(rx,target);del rx
   ry=np.rint((src[:,:,1]-pred[:,:,1])*8191).astype("i4");yb=j2k(ry,target);del ry,pred
   packet=packetize(cb,g,b,xb,yb,m);path=dest/(name+"_variable.oegsp");path.write_bytes(packet)
   out=decode_full(path.read_bytes());np.save(dest/(name+"_variable_normal.npy"),out)
   mse=[];hp=[]
   for c in range(2):
    e=out[:,:,c]-src[:,:,c];mse.append(float(np.mean(e*e)));e-=cv2.GaussianBlur(e,(0,0),2);hp.append(float(np.mean(e*e)))
   center=np.zeros((S,S),np.uint8)
   for line in paths:cv2.polylines(center,[np.rint(line*4).astype("i4")],False,1,1,cv2.LINE_8,2)
   band=cv2.distanceTransform(1-center,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)<=D
   rows=dict(B=len(packet),SHA=sha(path),coarse_B=len(cb),geometry_B=len(g),profile_B=len(b),residual_x_B=len(xb),residual_y_B=len(yb),normal_mse=mse,normal_hp_mse=hp,band_mse=float(np.mean(np.sum((out[band]-src[band])**2,axis=-1))),output_SHA=sha(dest/(name+"_variable_normal.npy")),scope="Complete actual native signed XY only; paid full coefficients, no source in decoder, all source observations only encoder. Diagnostics not visual gate.")
   results[name]=rows;print(m,name,rows,flush=True);del out,center,band
  dump(dest/"actual_variable_normal_capacity.json",results)
if __name__=="__main__":
 if len(sys.argv)==4 and sys.argv[1]=="--decode":np.save(sys.argv[3],decode_full(Path(sys.argv[2]).read_bytes()))
 else:main()
