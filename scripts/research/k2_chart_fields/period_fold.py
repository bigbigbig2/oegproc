"""C14 source-intrinsic period, one actual shared two-material packet, original paid C13 inner Texton codec."""
from pathlib import Path
import sys,json,hashlib,struct,zlib,subprocess,time,math,gc
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_chart_fields'),str(ROOT/'scripts/research/k2_upv')]
import texton_noise as t
import source_correspondence as corr
import chart_codec as c
import chart_data_fix as f
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=ROOT/'artifacts/tmp_probes/k2_period_fold_20261228';R=ROOT/'artifacts/gate_reports/k2_period_fold_20261228'
DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';REG='539ff75';LOCK='64053ce1f3f7a3384c297b50bd10e67012e3c0aff00f71f1bd2168accf5df668'
OUTER=struct.Struct('<8s7HBI');MAGIC=b'OEGPER01';FULL=2048;P=1024;GG=32;SLOT=145;IDS=(46,66);BUDGET=int(FULL*FULL*.025/8)
def setup():
    p=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(p).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(p)
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(p)
    share=json.loads((ROOT/'artifacts/gate_reports/k2_texton_20261228/mat66/shared_source_identity.json').read_text('utf8'))
    return share
def fold(a):
    h,w=a.shape[:2];assert h==w==FULL
    return (a[:P,:P]+a[:P,P:]+a[P:,:P]+a[P:,P:])*.25
def outer(inner,flag):
    b=OUTER.pack(MAGIC,FULL,FULL,P,P,SLOT,*IDS,flag,len(inner))+inner
    return b+struct.pack('<I',zlib.crc32(b)&0xffffffff)
def parse(data,case,mi):
    magic,w,h,pw,ph,slot,a,b,flag,n=OUTER.unpack_from(data);assert magic==MAGIC and (w,h,pw,ph,slot,a,b)==(FULL,FULL,P,P,SLOT,*IDS) and mi in (a,b) and flag in (0,1)
    assert len(data)==OUTER.size+n+4 and zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
    return t.parse(data[OUTER.size:-4],case),flag
def decode(ctx,rect):
    a,flag=ctx
    if flag:return t.decode_region(a,rect)[0]
    return corr.grid_sample(a[4],rect,P,P)
def make(src,gbs,case):
    # Fold all four true observed source quarters in linear RGB and numeric physical fields.
    base=np.empty((gbs,gbs,9),np.uint8);box=corr.box
    base[:,:,:3]=c.rgb8(t.srgb(box(fold(t.lin(src['albedo'])),gbs,gbs)))
    for i,k in enumerate(('nx','ny'),3):base[:,:,i]=c.rgb8(box(fold(src[k]),gbs,gbs)*.5+.5)
    for i,k in enumerate(('rough','ao','metal','aux'),5):base[:,:,i]=c.rgb8(box(fold(src[k]),gbs,gbs))
    bc=c.jxl_encode(base[:,:,:3],case/'base_color',1.,False);base[:,:,:3]=c.jxl_decode(bc,case/'actual_color')
    b1=f.fixed_group(base[:,:,3:6],case/'base_numeric',(1,1,1));b2=f.fixed_group(base[:,:,6:9],case/'base_other',(1,1,1))
    baseparts=[('base_color',bc),('base_numeric',b1),('base_other',b2)]
    residual=np.empty((FULL,FULL,3),np.float32)
    for y in range(0,FULL,256):
        lo=corr.grid_sample(base,(0,y,FULL,y+256),P,P)[:,:,:3].astype(np.float32)/255
        residual[y:y+256]=t.lin(src['albedo'][y:y+256])-t.lin(lo)
    rr=fold(residual);mu=rr.mean((0,1));std=np.maximum(1e-6,rr.std((0,1)));choices=[]
    for y in (0,256,512):
        for x in (0,256,512):
            q=rr[y:y+512,x:x+512];score=float(np.mean(((q.mean((0,1))-mu)/std)**2+((q.std((0,1))-std)/std)**2));choices.append((score,y,x))
    _,ey,ex=min(choices);kernel,proj=t.compute_texton(rr[ey:ey+512,ex:ex+512],t.SEED)
    scales=np.maximum(1e-8,np.abs(kernel).max((0,1))/127).astype(np.float32);q=np.rint(kernel/scales+128).clip(1,255).astype(np.uint8);dec=(q.astype(np.float32)-128)*scales
    parts=baseparts.copy();qstats=[]
    for j in range(3):
        blob,s=corr.pack_scalar(q[:,:,j],case/f'kernel{j}');parts.append((f'kernel{j}',blob));qstats.append(s)
    noise,nstats=t.synth(dec,(0,0,FULL,FULL),t.SEED);srce=box(fold(np.sum(residual*residual,axis=2)),GG,GG);ne=box(fold(np.sum(noise*noise,axis=2)),GG,GG);gain=np.clip(np.sqrt(srce/np.maximum(1e-10,ne)),.25,4)
    gb,gs=corr.pack_scalar(c.rgb8((np.log2(gain)+2)/4),case/'gain');parts.append(('gain',gb))
    head=(t.MAGIC,P,P,gbs,GG,t.S,1,t.SEED,*list(scales));inner,cost=t.assemble(head,parts);real=outer(inner,1)
    # Exact same paid base, independent complete zero-kernel packet as causal control.
    nullparts=baseparts.copy()
    for j in range(3):blob,_=corr.pack_scalar(np.full((t.S,t.S),128,np.uint8),case/f'zero{j}');nullparts.append((f'kernel{j}',blob))
    blob,_=corr.pack_scalar(np.full((GG,GG),128,np.uint8),case/'zero_gain');nullparts.append(('gain',blob))
    inner0,cost0=t.assemble((t.MAGIC,P,P,gbs,GG,t.S,1,t.SEED,1.,1.,1.),nullparts);control=outer(inner0,0)
    return real,control,dict(base_wh=[gbs,gbs],actual_bytes=len(real),base_only_actual_bytes=len(control),bpp=len(real)*8/(FULL*FULL),base_only_bpp=len(control)*8/(FULL*FULL),budget=BUDGET,section_bytes=cost,base_only_section_bytes=cost0,outer_binding_header_crc_B=OUTER.size+4,inner_header_B=len(inner)-sum(cost.values()),source_residual_crop_in_motif=[ex,ey,512,512],original_author_projection=proj,original_noise_stats=nstats,independent_numeric_residual=qstats,gain_numeric=gs,source_residual_std=residual.std((0,1)).tolist())
def run():
    shared=setup();sc,md,src=canonical_source(46);hashes={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in src.items()};assert hashes==shared['all_canonical_source_float32_hashes']
    rows=[];picked=None
    for side in (256,128):
        w=W/f'base{side}';w.mkdir(exist_ok=True);d,z,row=make(src,side,w);rows.append(row);(w/'actual_candidate.oegperiod').write_bytes(d);(w/'actual_base_only.oegperiod').write_bytes(z);print('C14_REAL',side,row['actual_bytes'],row['base_only_actual_bytes'],flush=True)
        if len(d)<=BUDGET:picked=d,z,row;break
    if picked is None:write_json(R/'summary.json',dict(status='NO_BUDGET',actual_attempts=rows));return
    d,z,row=picked;p=W/'actual.oegperiod';p.write_bytes(d);p0=W/'actual_base_only.oegperiod';p0.write_bytes(z);dd=W/'decode';dd.mkdir(exist_ok=True)
    q=parse(p.read_bytes(),dd,46);out=decode(q,(0,0,FULL,FULL));np.save(W/'reconstructed_u8.npy',out)
    q0=parse(p0.read_bytes(),dd,46);out0=decode(q0,(0,0,FULL,FULL));np.save(W/'base_only_u8.npy',out0)
    loc=[]
    for mi,x,y in ((46,887,903),(66,387,395)):
        ts=time.perf_counter();pdecoded=parse(p.read_bytes(),dd,mi);cold=time.perf_counter()-ts;ts=time.perf_counter()
        locally=decode(pdecoded,(x,y,x+288,y+288));dt=time.perf_counter()-ts;err=int(np.abs(locally.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16)).max());assert err==0
        loc.append(dict(material=mi,rect=[x,y,x+288,y+288],max_code_delta=err,cold_seconds=cold,local_seconds=dt))
    full=save_ab(src,c.to_maps(out),R/'combined');control=save_ab(src,c.to_maps(out0),R/'base_only')
    row.update(packet=str(p),sha256=sha(p),base_only_packet=str(p0),base_only_sha256=sha(p0),actual_logical_texels=FULL*FULL)
    write_json(R/'summary.json',dict(status='ACTUAL_ONE_SHARED_SOURCE_PERIOD_PACKET_NOT_CERTIFIED',source_identity=shared,ledger=row,attempts=rows,independent_local_alias=loc,actual_combined_native_ab=full,actual_base_only_native_ab=control,slot_145_old_B=254160,conditional_removable_colour_net_B=254160-len(d),retained_other_source_shared_slots=True,no_product_pass=True,prior_C13_ref=str(ROOT/'artifacts/gate_reports/k2_texton_20261228/mat46/summary.json')))
    print('C14_FINISHED',row['actual_bytes'],row['bpp'],loc,flush=True)
if __name__=='__main__':run()
