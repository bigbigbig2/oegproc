"""C12: actual author's guided PatchMatch outputs paid local indices, not a runtime PatchMatch approximation."""
from pathlib import Path
import sys,os,math,struct,zlib,hashlib,subprocess,json,time,gc
import numpy as np,cv2,zstandard as zstd
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_chart_fields'),str(ROOT/'scripts/research/k2_upv')]
import chart_codec as c
import chart_data_fix as f
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2);os.environ['OMP_NUM_THREADS']='1'
W=ROOT/'artifacts/tmp_probes/k2_correspondence_20261228';R=ROOT/'artifacts/gate_reports/k2_correspondence_20261228'
AUTHOR=ROOT/'artifacts/tmp_probes/k2_chart_coverage_20261228/ebsynth_author';DLL=AUTHOR/'bin/ebsynth.dll'
DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';REG='5f73faa';LOCK='9d4a7c6bb43f52abef32f2fa7b473a5ff2940065a0f6821c3cb2c77ef9b48b80'
DIRECT=ROOT/'artifacts/tmp_probes/k2_correspondence_20261228/asan_diag/oeg_nnf_direct.exe'
MAGIC=b'OEGCOR01';HEAD=struct.Struct('<8s6HffB');Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
def setup():
    b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(b).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(b)
    assert sha(DLL)=='267d4f45e9694839cbd94b0403fbf61c00f6bc21b51664be0b8fe7cef258c6d7'
    assert sha(DIRECT)=='8c073d479717cffcad450c80b5388f42dd99415539c3a85def410ca78862d906'
    assert subprocess.check_output(['git','-c',f'safe.directory={AUTHOR.as_posix()}','-C',str(AUTHOR),'rev-parse','HEAD'],text=True).strip()=='2f5c97c0c21a86bb7334dee61453623e6a3d41c3'
    assert not subprocess.check_output(['git','-c',f'safe.directory={AUTHOR.as_posix()}','-C',str(AUTHOR),'diff','--name-only'],text=True).strip()
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(b)
def box(v,w,h):return cv2.resize(v,(w,h),interpolation=cv2.INTER_AREA)
def grid_sample(im,rect,w,h):
    x,y,X,Y=rect;gh,gw=im.shape[:2]
    xx=((np.arange(x,X,dtype=np.float64)+.5)*gw/w-.5).astype(np.float32)
    yy=((np.arange(y,Y,dtype=np.float64)+.5)*gh/h-.5).astype(np.float32);mx,my=np.meshgrid(xx,yy)
    return cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def pack_scalar(q,path):
    data,stats=f.fixed_scalar(q,1,path);return data,stats
def unpack_scalar(data,h,w,path):
    step,mode,ln=f.PHR.unpack_from(data);assert step==1 and len(data)==f.PHR.size+ln
    return f.decode_scalar(mode,data[f.PHR.size:],h,w,path)
def synth_resid(example,nn,rect,cell):
    x,y,X,Y=rect;gh,gw=nn.shape[:2];side=example.shape[0]
    xx=np.arange(x,X,dtype=np.int32)[None,:];yy=np.arange(y,Y,dtype=np.int32)[:,None]
    bx=np.floor((xx+.5)/cell-.5).astype(np.int32);by=np.floor((yy+.5)/cell-.5).astype(np.int32)
    fx=((xx+.5)/cell-.5-bx).astype(np.float32);fy=((yy+.5)/cell-.5-by).astype(np.float32)
    dst=np.zeros((Y-y,X-x,2),np.float32)
    for i in range(2):
        for j in range(2):
            ax=bx+i;ay=by+j;ind=nn[ay%gh,ax%gw]
            sx=(ind[:,:,0].astype(np.int32)*cell+xx-ax*cell)%side;sy=(ind[:,:,1].astype(np.int32)*cell+yy-ay*cell)%side
            weight=(fx if i else 1-fx)*(fy if j else 1-fy)
            dst+=example[sy,sx]*weight[:,:,None]
    return dst
def author_nnf(source,target,work):
    sh,sw,ng=source.shape;th,tw,n=target.shape;assert ng==n==7 and sw==sh and sw<=16
    src=np.ascontiguousarray(source,np.uint8);tgt=np.ascontiguousarray(target,np.uint8)
    num_levels=1;patch=3
    while min(sh,sw)//(2**num_levels)>=2*patch+1:num_levels+=1
    a=work/'author_source.raw';b=work/'author_target.raw';outf=work/'author_nnf.raw';imagef=work/'author_vote.raw'
    a.write_bytes(src.tobytes());b.write_bytes(tgt.tobytes())
    t=time.perf_counter()
    cp=subprocess.run([str(DIRECT),str(sw),str(tw),str(num_levels),str(a),str(b),str(outf),str(imagef)],capture_output=True,timeout=180)
    (work/'author_process_direct.log').write_bytes(cp.stdout+cp.stderr)
    cp.check_returncode()
    nn=np.frombuffer(outf.read_bytes(),'<i4').reshape(th,tw,2).copy()
    assert (nn>=0).all() and nn[:,:,0].max()<sw and nn[:,:,1].max()<sh
    return nn.astype(np.uint8),dict(seconds=time.perf_counter()-t,actual_pyramid_levels=num_levels,patch=patch,actual_CPU_vote="plain (author CPU ignores requested weighted vote)",adapter_sha256=sha(DIRECT),unique_source_anchors=len(np.unique(nn.reshape(-1,2),axis=0)),source_guide_shape=list(src.shape),target_guide_shape=list(tgt.shape),output_nnf_min=nn.min(axis=(0,1)).tolist(),output_nnf_max=nn.max(axis=(0,1)).tolist())
def assemble(head,parts):
    b=HEAD.pack(*head);cost={}
    for name,p in parts:b+=struct.pack('<I',len(p))+p;cost[name]=len(p)+4
    b+=struct.pack('<I',zlib.crc32(b)&0xffffffff);return b,cost
def parse(data,work):
    magic,w,h,cell,side,gbs,gg,sx,sy,bits=HEAD.unpack_from(data)
    assert magic==MAGIC and bits in (4,5) and w%cell==h%cell==0 and side%cell==0
    assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
    off=HEAD.size;parts=[]
    for _ in range(7):
        n=struct.unpack_from('<I',data,off)[0];off+=4;parts.append(data[off:off+n]);off+=n
    assert off==len(data)-4
    base=np.concatenate([c.jxl_decode(parts[0],work/'basecolor'),f.group_decode(parts[1],work/'basenumeric'),f.group_decode(parts[2],work/'baseother')],axis=2)
    assert base.shape==(gbs,gbs,9)
    ex=np.stack([unpack_scalar(parts[3],side,side,work/'exx'),unpack_scalar(parts[4],side,side,work/'exy')],axis=-1)
    ex=(2*ex.astype(np.float32)/((1<<bits)-1)-1)*np.array([sx,sy],np.float32)
    q=np.frombuffer(ZD.decompress(parts[5],max_output_size=w*h//(cell*cell)),np.uint8).reshape(h//cell,w//cell)
    nn=np.stack([q&15,q>>4],axis=-1);assert int(nn.max())<side//cell
    gain=2**(unpack_scalar(parts[6],gg,gg,work/'gain').astype(np.float32)/255*4-2)
    stats=dict(read_bytes=len(data),base_decoded_B=base.nbytes,exemplar_decoded_B=ex.nbytes,nnf_decoded_B=nn.nbytes,gain_decoded_B=gain.nbytes)
    return w,h,cell,base,ex,nn,gain,stats
def decode_region(context,rect):
    w,h,cell,base,ex,nn,gain,_=context
    low=grid_sample(base,rect,w,h);nxny=low[:,:,3:5].astype(np.float32)/127.5-1
    nxny+=synth_resid(ex,nn,rect,cell)*grid_sample(gain,rect,w,h)[:,:,None]
    length=np.sqrt(np.sum(nxny*nxny,axis=2));nxny/=np.maximum(1,length)[:,:,None]
    low[:,:,3:5]=np.rint(np.clip(nxny*.5+.5,0,1)*255).astype(np.uint8)
    return low
def run(mi):
    assert mi in (4,5);work=W/f'mat{mi}';rep=R/f'mat{mi}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True)
    assert not (work/'actual.oegcor').exists()
    print('C12_LOADING',mi,flush=True);sc,md,src=canonical_source(mi);print('C12_LOADED',mi,flush=True);h,w=src['nx'].shape;assert w==h and h in (2048,4096)
    cell=16 if h==2048 else 32;side=8*cell;gbs=h//32;gg=h//64;gw=w//cell;gh=h//cell;budget=math.floor(w*h*.05/8)
    base=np.empty((gbs,gbs,9),np.uint8);base[:,:,:3]=c.rgb8(box(src['albedo'],gbs,gbs))
    for j,k in enumerate(('nx','ny'),3):base[:,:,j]=c.rgb8(box(src[k],gbs,gbs)*.5+.5)
    for j,k in enumerate(('rough','ao','metal','aux'),5):base[:,:,j]=c.rgb8(box(src[k],gbs,gbs))
    residual=np.empty((h,w,2),np.float32)
    for y in range(0,h,256):
        low=grid_sample(base[:,:,3:5],(0,y,w,min(y+256,h)),w,h).astype(np.float32)/127.5-1
        residual[y:y+256,:,0]=src['nx'][y:y+256]-low[:,:,0];residual[y:y+256,:,1]=src['ny'][y:y+256]-low[:,:,1]
    r0=residual[:,:,0];r1=residual[:,:,1]
    e0=box(r0*r0,gw,gh);e1=box(r1*r1,gw,gh);cross=box(r0*r1,gw,gh)
    desc=np.stack([box(src['nx'],gw,gh),box(src['ny'],gw,gh),box(src['rough'],gw,gh),box(np.dot(src['albedo'],np.array([.2126,.7152,.0722],np.float32)),gw,gh),np.sqrt(e0),np.sqrt(e1),cross/np.sqrt(np.maximum(1e-8,e0*e1))],axis=-1)
    flat=desc.reshape(-1,7);lo=np.quantile(flat,.01,axis=0);hi=np.quantile(flat,.99,axis=0);q=c.rgb8((desc-lo)/np.maximum(1e-5,hi-lo))
    # Source-only selection by local descriptor distribution, not candidate quality.
    bins=side//cell;glob=q.astype(np.float32).reshape(-1,7);gmu=glob.mean(0);gsd=glob.std(0);cand=[]
    for y in range(0,gh-bins+1,bins//2):
        for x in range(0,gw-bins+1,bins//2):
            qs=q[y:y+bins,x:x+bins].astype(np.float32).reshape(-1,7)
            cost=float(np.mean((qs.mean(0)-gmu)**2+(qs.std(0)-gsd)**2));cand.append((cost,y,x))
    _,ey,ex=min(cand);sample=residual[ey*cell:ey*cell+side,ex*cell:ex*cell+side].copy()
    print('C12_AUTHOR_START',mi,q.shape,(ey,ex),flush=True);nn,ast=author_nnf(q[ey:ey+bins,ex:ex+bins],q,work);np.save(work/'actual_author_nnf.npy',nn)
    np.save(work/'author_source_guide.npy',q[ey:ey+bins,ex:ex+bins]);np.save(work/'author_target_guide.npy',q)
    packed=(nn[:,:,0]|(nn[:,:,1]<<4)).astype(np.uint8);nfb=Z.compress(packed.tobytes())
    bc=c.jxl_encode(base[:,:,:3],work/'basecolor',1.,False);b1=f.fixed_group(base[:,:,3:6],work/'basenumeric',(1,1,1));b2=f.fixed_group(base[:,:,6:9],work/'baseother',(1,1,1))
    scales=np.maximum(1e-5,np.quantile(np.abs(sample).reshape(-1,2),.999,axis=0)).astype(np.float32);rows=[];chosen=None
    source_energy=box(r0*r0+r1*r1,gg,gg);del r0,r1,e0,e1,cross,desc,flat,q,glob
    for bits in (5,4):
        case=work/f'bits{bits}';case.mkdir(exist_ok=True);lv=(1<<bits)-1
        quant=np.rint(np.clip(sample/scales*.5+.5,0,1)*lv).astype(np.uint8)
        deq=(2*quant.astype(np.float32)/lv-1)*scales
        sx,stx=pack_scalar(quant[:,:,0],case/'rx');sy,sty=pack_scalar(quant[:,:,1],case/'ry')
        actual_energy=np.empty((h,w),np.float32)
        for y in range(0,h,256):
            z=synth_resid(deq,nn,(0,y,w,min(h,y+256)),cell);actual_energy[y:y+256]=np.sum(z*z,axis=2)
        rec_energy=box(actual_energy,gg,gg);del actual_energy
        gain=np.clip(np.sqrt(source_energy/np.maximum(rec_energy,1e-8)),.25,4)
        gain_code=c.rgb8((np.log2(gain)+2)/4);gb,sg=pack_scalar(gain_code,case/'gain')
        head=(MAGIC,w,h,cell,side,gbs,gg,float(scales[0]),float(scales[1]),bits)
        body,cost=assemble(head,[('base_color',bc),('base_numeric',b1),('base_other',b2),('signed_residual_x',sx),('signed_residual_y',sy),('actual_author_nnf',nfb),('gain_numeric',gb)])
        rec=dict(bits=bits,actual_bytes=len(body),bpp=8*len(body)/(w*h),budget=budget,section_bytes=cost,header_B=len(body)-sum(cost.values()),independent_numeric_pass=[stx,sty,sg],gain_min=float(gain.min()),gain_max=float(gain.max()),gain_clamp_fractions=[float((gain<=.25).mean()),float((gain>=4).mean())])
        rows.append(rec);(case/'candidate.oegcor').write_bytes(body);print('C12_ACTUAL',mi,bits,len(body),budget,flush=True)
        if len(body)<=budget:chosen=(body,rec);break
    detail=dict(material=mi,name=md['name'],budget=budget,native_wh=[w,h],selected_source_crop=[ex*cell,ey*cell,side,side],actual_author=ast,residual_scale_xy=scales.tolist(),candidate_attempts=rows,source_dds={sc.gltf['images'][i]['uri']:sha(sc.base_dir/sc.gltf['images'][i]['uri']) for i in md['slots'].values()},author_revision='2f5c97c0c21a86bb7334dee61453623e6a3d41c3',dll_sha256=sha(DLL),author_nnf_sha256=sha(work/'actual_author_nnf.npy'))
    if chosen is None:
        write_json(rep/'summary.json',dict(detail,status='NO_REAL_BUDGET_PACKET'));return
    data,row=chosen;fp=work/'actual.oegcor';fp.write_bytes(data);dd=work/'decode';dd.mkdir(exist_ok=True)
    t=time.perf_counter();context=parse(fp.read_bytes(),dd);parse_time=time.perf_counter()-t
    out=np.empty((h,w,9),np.uint8)
    for y in range(0,h,256):out[y:y+256]=decode_region(context,(0,y,w,min(h,y+256)))
    np.save(work/'reconstructed_u8.npy',out);loc=[]
    for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117)):
        t=time.perf_counter();local=parse(fp.read_bytes(),dd);cold=time.perf_counter()-t;t=time.perf_counter()
        z=decode_region(local,(x,y,x+288,y+288));dt=time.perf_counter()-t;delta=int(np.abs(z.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16)).max());assert delta==0
        loc.append(dict(rect=[x,y,x+288,y+288],cold_parse_seconds=cold,local_seconds=dt,max_delta=delta,**local[-1]))
    vis=save_ab(src,c.to_maps(out),rep)
    detail.update(status='ACTUAL_NNF_CANDIDATE_NOT_PRODUCT_CERTIFIED',ledger=dict(row,packet=str(fp),sha256=sha(fp)),local_decode=loc,cold_parse_seconds=parse_time,native_ab=vis,decode_scope='Actual source independent bounded four-index lookup; no runtime Ebsynth. Full packet CPU parse; no Mip/Halo GPU certification.')
    write_json(rep/'summary.json',detail);print('C12_DONE',mi,len(data),ast,flush=True)
if __name__=='__main__':
    setup()
    for mi in map(int,sys.argv[1:]):run(mi)
