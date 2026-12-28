"""C33 source-only native residual fitting observations and paid-chart ownership.
External original FFT integrator and OpenCV; no Judge or evaluation calls."""
from pathlib import Path
import sys,hashlib,json,gc
import numpy as np, cv2
import audit
import chart_codec as c
import chart_data_fix as f
from common import canonical_source,sha,write_json,restrict_cpu
from c33_pptbf_qualify import R,W
restrict_cpu();cv2.setNumThreads(2)
BASE=f.W/'mat215/actual.oegchart2'
SZ=128
def features(z):
    # Source-only phase-insensitive distribution & directional lag morphology.
    gx=(z[1:-1,2:]-z[1:-1,:-2])*.5
    gy=(z[2:,1:-1]-z[:-2,1:-1])*.5
    energy=float(np.mean(gx*gx+gy*gy));norm=max(energy,1e-12)**.5
    zz=(z-z.mean())/norm
    ux=gx/norm;uy=gy/norm
    a=np.sqrt(ux*ux+uy*uy)
    vv=[*np.quantile(zz,[.05,.25,.75,.95]), *np.quantile(a,[.1,.25,.5,.75,.9,.95,.99]),float((ux*ux).mean())]
    # signed local curvature and derivatives describe cellular shape instead of energy alone
    lap=(zz[1:-1,2:]+zz[1:-1,:-2]+zz[2:,1:-1]+zz[:-2,1:-1]-4*zz[1:-1,1:-1])
    vv.extend(np.quantile(lap,[.05,.25,.5,.75,.95]))
    for lag in (1,2,4,8,16,24):
        for axis in (0,1):
            x0,x1=(zz[:-lag],zz[lag:]) if axis==0 else (zz[:,:-lag],zz[:,lag:])
            vv.append(float(np.mean((x0-x1)**2)**.5))
            x0,x1=(ux[:-lag],ux[lag:]) if axis==0 else (uy[:,:-lag],uy[:,lag:])
            vv.append(float(np.mean((x0-x1)**2)**.5))
    return np.asarray(vv,np.float32),norm
def chart_ownership(regions,rect):
    # Same paid guard arbitration and order as chart_codec (no free source mask).
    x0,y0,X,Y=rect;level=np.zeros((Y-y0,X-x0),np.uint8);owner=np.zeros(level.shape,np.uint16)
    for idx,(x,y,bw,bh,gx,gy,gw,gh,polys) in enumerate(regions):
        l=max(x,x0);r=min(x+bw,X);u=max(y,y0);d=min(y+bh,Y)
        if l>=r or u>=d:continue
        mask=np.zeros((bh,bw),np.uint8);cv2.fillPoly(mask,polys,1);guard=cv2.dilate(mask,c.KERNEL)
        q=mask[u-y:d-y,l-x:r-x]+guard[u-y:d-y,l-x:r-x]
        dst=level[u-y0:d-y0,l-x0:r-x0];take=q>dst
        owner[u-y0:d-y0,l-x0:r-x0][take]=idx+1;dst[take]=q[take]
    return owner,level
def prepare():
    assert not (R/'source_capacity.json').exists()
    work=W/'c10_verify';work.mkdir(exist_ok=True)
    s,m,a=canonical_source(215);h,w=a['nx'].shape
    c.MAGIC=f.MAGIC;c.jxl_decode=f.new_decode
    blob=BASE.read_bytes();assert len(blob)==51472
    base,own0,receipt=c.decode_region(blob,(0,0,w,h),work)
    assert np.array_equal(base,np.load(BASE.parent/'reconstructed_u8.npy',mmap_mode='r'))
    _,_,_,regions,pv,grid,_=c.parse(blob,work)
    owner,level=chart_ownership(regions,(0,0,w,h));assert np.array_equal(own0,level)
    active,_=c.geometry_mask(s,m)
    dist=cv2.distanceTransform(active.astype(np.uint8),cv2.DIST_L2,5)
    interior=dist>32
    sx,sy,_=audit.slope(a);bx,by,_=audit.slope(c.to_maps(base));del a,base
    rx=sx-bx;ry=sy-by;del sx,sy,bx,by;gc.collect()
    e=rx*rx+ry*ry;z=audit.author_fft(ry,rx)
    gx=audit.deriv(z,1);gy=audit.deriv(z,0)
    capture=1-float(((rx-gx)**2+(ry-gy)**2)[interior].mean()/e[interior].mean())
    hp=z-cv2.GaussianBlur(z,(0,0),16);del z,gx,gy;gc.collect()
    ax=audit.deriv(hp,1);ay=audit.deriv(hp,0);energy=ax*ax+ay*ay
    capture_hp=1-float(((rx-ax)**2+(ry-ay)**2)[interior].mean()/e[interior].mean())
    del rx,ry,ax,ay
    gains=np.zeros(len(regions),np.float32);rows=[]
    for i in range(1,len(regions)+1):
        q=(owner==i)&(level==2)&active
        if q.any():
            # Erosion avoids using seams; when too small source residual still not free.
            a0=q&interior
            if a0.sum()<size_min:continue
            gains[i-1]=float(np.sqrt(energy[a0].mean()))
            rows.append(dict(id=i,pixels=int(a0.sum()),rms=float(gains[i-1]),capture=float(energy[a0].mean()/max(1e-12,e[a0].mean()))))
    # Full-native 128x128 source patches: high-coverage, one same paid chart, spatially consistent.
    patches=[]
    for y in range(0,h-SZ+1,64):
        for x in range(0,w-SZ+1,64):
            cut=(slice(y,y+SZ),slice(x,x+SZ))
            if np.mean(interior[cut])<.99:continue
            ids=np.unique(owner[cut])
            if len(ids)!=1 or ids[0]==0:continue
            patch=hp[cut];en=energy[cut];m0=float(en.mean())
            if m0<1e-4:continue
            q=[float(en[j:j+64,i:i+64].mean()) for j in (0,64) for i in (0,64)]
            station=max(q)/max(1e-9,min(q))
            fs,norm=features(patch)
            if station<=2.5:
                patches.append((int(ids[0]),x,y,m0,station,fs,norm))
    # Deterministic source-first choice, highest residual energy stationary patches, ≤2 per chart.
    chosen=[];seen={}
    for p in sorted(patches,key=lambda a:(-a[3],a[1],a[2])):
        if seen.get(p[0],0)>=2:continue
        if any(abs(p[1]-q[1])<SZ and abs(p[2]-q[2])<SZ for q in chosen):continue
        chosen.append(p);seen[p[0]]=seen.get(p[0],0)+1
        if len(chosen)==8:break
    coords=np.array([[p[1],p[2],SZ,SZ] for p in chosen],np.int32)
    vals=np.stack([p[5] for p in chosen]) if chosen else np.empty((0,41),np.float32)
    np.savez(W/'source_observations.npz',rects=coords,features=vals,gains=gains,source_patches=np.stack([hp[p[2]:p[2]+SZ,p[1]:p[1]+SZ] for p in chosen]) if chosen else np.empty((0,SZ,SZ),np.float32))
    row=dict(status='SOURCE_ONLY_C33_NATIVE_RESIDUAL_CAPACITY',packet_B=len(blob),packet_sha256=sha(BASE),native_wh=[w,h],full_original_decode_exact=True,shared_base_remaining_B=52428-len(blob),actual_paid_region_count=len(regions),interior_pixels=int(interior.sum()),source_residual_energy=float(e[interior].mean()),poisson_capture=capture,sigma16_capture=capture_hp,selected_stationary_patches=[dict(chart=p[0],x=p[1],y=p[2],native_wh=[SZ,SZ],energy=p[3],quadrant_energy_ratio=p[4],native_slope_norm=p[6]) for p in chosen],source_observations_sha256=sha(W/'source_observations.npz'),chart_gain_rows=rows,possible_stationary_count=len(patches),feature_dim=int(vals.shape[1]),scope='Encoder-only actual full native source and paid chart; no evaluator. Qualifies statistical relief only, no proof visual near-lossless.')
    write_json(R/'source_capacity.json',row);print({k:v for k,v in row.items() if k!='chart_gain_rows'},flush=True)
size_min=256
if __name__=='__main__':prepare()
