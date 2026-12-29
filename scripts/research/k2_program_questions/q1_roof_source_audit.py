"""Replay actual source-only roof13/33 qualification in a fresh output directory.

Uses the same original canonical source, geometry bindings, field statistics and
signed-normal FFT/phase measurements used to propose the native shingle composition.
Not an encoder or a perceptual acceptance test.
"""
import os,sys,cv2,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import canonical_source,restrict_cpu,write_json,sha
from PIL import Image
from oegproc.gltf_io import UniversalGltfScene
from oegproc import paths

def main():
    restrict_cpu();cv2.setNumThreads(2)
    r=Path(os.environ['OEG_ROOF_AUDIT_OUT']).resolve()
    assert r.is_relative_to((ROOT/'artifacts/tmp_probes').resolve())
    r.mkdir(parents=True,exist_ok=False)
    _,md,a=canonical_source(13);h,w=a['nx'].shape
    assert (h,w)==(4096,4096) and set(md['slots'].values())=={71,73}
    d={}
    for k,v in a.items():
        d[k]={'shape':list(v.shape),'min':float(np.min(v)),'max':float(np.max(v)),'mean':float(np.mean(v)),'std':float(np.std(v))}
        if k=='albedo':
            im=cv2.resize(v,(1024,1024),interpolation=cv2.INTER_AREA)
            Image.fromarray(np.rint(np.clip(im,0,1)*255).astype('u1')).save(r/'albedo_overview_1024.png')
    nx=a['nx'];ny=a['ny'];nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny))
    im=cv2.resize(np.stack((nx,ny,nz),axis=-1),(1024,1024),interpolation=cv2.INTER_AREA)
    Image.fromarray(np.rint(np.clip((im+1)/2,0,1)*255).astype('u1')).save(r/'normal_overview_1024.png')
    del nz
    for k in ('nx','ny'):
        v=cv2.resize(a[k],(1024,1024),interpolation=cv2.INTER_AREA)
        z=np.abs(np.fft.rfft2(v-v.mean()))**2;fx=z.sum(0);fy=z.sum(1)[:513]
        d[k]['axial_top_period_counts_x']=[(int(i),float(fx[i]/(fx[1:].sum()+1e-12))) for i in np.argsort(fx[1:97])[-8:][::-1]+1]
        d[k]['axial_top_period_counts_y']=[(int(i),float(fy[i]/(fy[1:].sum()+1e-12))) for i in np.argsort(fy[1:97])[-8:][::-1]+1]
    write_json(r/'actual_source_only_roof13.json',dict(status='Actual source qualification; not new codec',source_shape=[h,w],fields=d,source_binding=md,source_preview_sha={x.name:sha(x) for x in r.glob('*.png')}))
    profile=np.mean(ny,axis=1);z=np.fft.rfft(profile-profile.mean())
    p0=(-np.angle(z[12])/(2*np.pi*12))%(1/12)
    frac=((np.arange(h,dtype='f8')+.5)/h-p0)*12;fy=frac%1
    b=np.minimum(255,np.floor(fy*256).astype('i4'))
    yprof=np.bincount(b,weights=profile,minlength=256)/np.maximum(1,np.bincount(b,minlength=256))
    kmax=int(np.argmax(yprof));kmin=int(np.argmin(yprof));phase=(p0+(kmax+.5)/256/12)%(1/12)
    edges=((np.arange(h,dtype='f8')+.5)/h-phase)*12;jk=np.floor(edges).astype('i4')%12;f=edges%1
    rows=[]
    for ix in range(12):
        msk=(jk==ix)&(f>.15)&(f<.85);v=np.mean(np.abs(nx[msk]),axis=0);ft=np.fft.rfft(v-v.mean())[7]
        ph=(-np.angle(ft)/(2*np.pi))%1
        rows.append(dict(row=ix,x_seam_cell_fraction=float(ph),normalized_harmonic_strength=float(abs(ft)/(np.linalg.norm(v-v.mean())*np.sqrt(w)+1e-9)),y_profile_std=float(np.std(ny[msk]))))
    scene=UniversalGltfScene(paths.BISTRO_GLTF_PATH);bindings=[]
    for mi in (13,33):
        raw=scene.gltf['materials'][mi];meshes=[i for i,q in enumerate(scene.gltf['meshes']) if q['primitives'][0].get('material')==mi]
        bindings.append(dict(material=mi,name=raw.get('name'),raw_material=raw,actual_mesh_ids=meshes,actual_mesh_count=len(meshes)))
    write_json(r/'actual_source_shingle_structure.json',dict(actual_numerical_source_rows=12,actual_dominant_horizontal_tiles=7,source_y_phase=float(phase),source_y_profile_peak=float(yprof[kmax]),source_y_profile_trough=float(yprof[kmin]),source_y_peak_bin=kmax,source_y_trough_bin=kmin,actual_y_profile_256=[float(x) for x in yprof],source_rows=rows,actual_original_bindings=bindings,scope='Actual source signals and source aliases only, no reconstructed candidate or codec.'))
if __name__=='__main__':main()
