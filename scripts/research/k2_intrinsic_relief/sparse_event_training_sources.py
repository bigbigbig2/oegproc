"""C30 obtain original provider GL maps for fixed historical training names, no evaluation assets."""
from pathlib import Path
import json,hashlib,zipfile,io,subprocess,concurrent.futures
import numpy as np,cv2
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from scipy.ndimage import gaussian_filter
from oegproc.data.matsynth_loader import assert_not_blacklisted
import codec as cc,audit
from common import sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C30_sparse_events';R=cc.R/'C30_sparse_events'
names={'acg_metal_037':'Metal037','acg_wood_floor_014':'WoodFloor014','acg_bark_010':'Bark010','acg_bricks_005':'Bricks005','acg_concrete_006':'Concrete006','acg_fabric_011':'Fabric011','acg_paving_stones_015':'PavingStones015','acg_plaster_003':'Plaster003'}
def download(asset,path):
    url='https://ambientcg.com/api/v2/full_json'
    if path.is_file():
        meta=path.with_suffix('.json');assert meta.exists()
        d=json.loads(meta.read_text('utf8'))
    else:
        with urlopen(Request(url+'?'+urlencode({'id':asset,'include':'downloadData'}),headers={'User-Agent':'OEG-PROC research source/1'}),timeout=40) as z:blob=z.read(2_000_000)
        d=json.loads(blob);path.with_suffix('.json').write_bytes(blob)
    a=d['foundAssets'];assert len(a)==1 and a[0]['assetId']==asset
    ds=[x for folder in a[0]['downloadFolders'].values() for cat in folder['downloadFiletypeCategories'].values() for x in cat['downloads'] if x.get('attribute')=='1K-PNG' and x['fileName']==asset+'_1K-PNG.zip']
    assert len(ds)==1;spec=ds[0];n=int(spec['size']);assert 0<n<45_000_000
    if path.is_file():assert path.stat().st_size==n;return spec,None
    import urllib.parse
    with urlopen(Request(spec['downloadLink'],headers={'User-Agent':'OEG-PROC research source/1'}),timeout=90) as res:
        final=res.geturl();host=urllib.parse.urlparse(final).hostname
        assert host and (host.endswith('.ambientcg.com') or host=='ambientcg.com' or host=='acg-download.struffelproductions.com'),final
        part=path.with_suffix('.partial')
        with part.open('xb') as f:
            cnt=0
            while True:
                b=res.read(1<<20)
                if not b:break
                cnt+=len(b);assert cnt<=n;f.write(b)
        assert cnt==n;part.rename(path)
        return spec,final
def read_normal(name,asset):
    assert_not_blacklisted(name)
    orig=cc.ROOT/'artifacts/gate_reports/k0_k1_20261225/k0/corrected_official_transport'
    old=list(orig.glob(f'*_{asset}_1K-PNG.zip'))
    if old:
        path=old[0];spec=None;final=None
        exact={'Metal037':'9a0656ad7cf524d2769065d70d84bab9337ad1b480702f09ee590ecc3da930f6','WoodFloor014':'c753e90e0fee597ab1e07e24d8df8026d0a9566b49c8b264e4c390b7972284f8'}
        assert sha(path)==exact[asset]
    else:
        path=W/'training_sources'/f'{asset}_1K-PNG.zip';spec,final=download(asset,path)
    with zipfile.ZipFile(path) as z:
        def get(role):
            a=[n for n in z.namelist() if n.lower().endswith('_'+role.lower()+'.png')];assert len(a)==1
            b=z.read(a[0]);digest=hashlib.sha256(b).hexdigest();assert_not_blacklisted(name,sha256_hex=digest)
            im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_UNCHANGED)
            assert im.shape==(1024,1024,3) and im.dtype==np.uint16
            return im[:,:,::-1],digest,a[0]
        n,sh,member=get('NormalGL');d,dh,dm=get('NormalDX')
        delta=n.astype(np.int32)-d.astype(np.int32);g=n[:,:,1].astype(np.int32)+d[:,:,1].astype(np.int32)-65535
        check=[int(np.abs(delta[:,:,0]).max()),int(np.abs(delta[:,:,2]).max()),int(np.abs(g).max())]
        assert check[0:2]==[0,0] and check[2]<=1,(asset,check)
    v=n.astype(np.float32)/32767.5-1;v/=np.maximum(np.sqrt((v*v).sum(2)),1e-8)[:,:,None]
    a,b,clip=audit.slope(dict(nx=v[:,:,0],ny=v[:,:,1]));s=np.stack([a,b],-1)
    residual=s-gaussian_filter(s,(8,8,0),mode='wrap')
    patches=[]
    # Fixed 8 source-interior nonoverlapping native 128 patches, four rows.
    for y in (128,384,640,768):
        for x in (192,704):patches.append(residual[y:y+128,x:x+128].copy())
    row=dict(name=name,asset=asset,archive=str(path),archive_sha=sha(path),actual_B=path.stat().st_size,official_spec=spec,official_final=final,normal_member=member,normal_sha=sh,paired_dx_member=dm,paired_dx_sha=dh,paired_max_rgb_error=check,source_clip_fraction=clip,local_historical_partition='historical_train',official_GL_not_unverified_local_label=True)
    print('C30_TRAIN_SOURCE',asset,check,flush=True)
    return row,patches
def main():
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(W/'training_sources').mkdir(exist_ok=True)
    reg=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show','dfed57a:'+audit.DOC],cwd=cc.ROOT)
    assert (cc.ROOT/audit.DOC).read_bytes().startswith(reg)
    (R/'preregistered_protocol.md').write_bytes(reg)
    inv=cc.ROOT/'artifacts/gate_reports/source_governance_20261225/inventory/train_development_assets.jsonl'
    rows=[json.loads(v) for v in inv.read_text('utf8').splitlines()]
    assert set(names)=={r['name'] for r in rows if r['original_partition']=='historical_train' and r['name'] in names}
    # Preserve independent original-source names and actual provenance, not a new frozen reference.
    out=[];patch=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for r,b in ex.map(lambda p:read_normal(*p),names.items()):
            out.append(r);patch.extend(b)
    p=W/'train_patches.npy';np.save(p,np.asarray(patch,dtype=np.float32))
    write_json(R/'training_sources.json',dict(status='INDEPENDENT_ORIGINAL_PROVIDER_ACTUAL_TRAIN_SOURCE_NOT_FROZEN_REFERENCE',rows=out,source_inventory_sha=sha(inv),patches_sha=sha(p),shape=list(np.load(p,mmap_mode='r').shape),fixed_gaussian_sigma=8,source_blacklist_enforced=True,no_bistro_or_eval_sources=True))
if __name__=='__main__':main()
