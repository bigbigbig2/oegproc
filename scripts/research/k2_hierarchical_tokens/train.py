"""K2-HT independent research. Actual author PULSE local transform + author EMA VQ + original PatchGAN.
No product ABI, no Judge inputs, no GUI. Train only verified MatSynth cached native crops.
"""
from pathlib import Path
import argparse,hashlib,json,math,os,sys,time,subprocess,random,io,struct,zlib
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
W=ROOT/'artifacts/tmp_probes/k2_hierarchical_tokens_20261229'
sys.path[:0]=[str(W/'deps'),str(ROOT/'open_source_refs/vector-quantize-pytorch'),str(ROOT/'open_source_refs/GenCodec/PULSE'),str(ROOT/'artifacts/tmp_probes/learned-upstream-taming'),str(ROOT/'src')]
import torch
from torch import nn
from torch.nn import functional as F
from codec.models.modules.encoder import Encoder
from codec.models.modules.decoder import Decoder
from vector_quantize_pytorch import VectorQuantize
from taming.modules.discriminator.model import NLayerDiscriminator,weights_init
from oegproc.codec.gate2_ab_fitter import _PhysicalSvbrdfLoss
from oegproc.bc_tail import gpu_lock
import zstandard as zstd

C=64
RATES=(0,64,192)
CACHE=ROOT/'artifacts/tmp_probes/learned_material_v1_train_cache'
PREV='1bd7bbf'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n','utf8')
def source_base(x):
    # Actual paid source mean in u8, exact constants only. No source partition masks.
    b=x.mean((2,3),keepdim=True).mul(255).round().div(255)
    c=(x.amax((2,3),keepdim=True)==x.amin((2,3),keepdim=True))
    return b,c
def output_physical(y,base,constant):
    y=(base+y).clamp(0,1)
    xy=y[:,3:5]*2-1
    xy=xy/xy.square().sum(1,keepdim=True).clamp_min(1.).sqrt()
    y=torch.cat([y[:,:3],(xy+1)*.5,y[:,5:]],1)
    return torch.where(constant,base,y)
def decoder_module():
    # Every PULSE-S DCB/AdaLN operator stays author supplied, only terminal 9-channel shape.
    d=Decoder(C,hidden_size=96,hidden_size_x=32,hx_bottleneck=16,mlp_ratio=2,num_cond_blocks=2,dico_block_variant='plain')
    orig=d.renderer.output[0]
    d.renderer.output[0]=nn.Conv2d(orig.in_channels,9*16,kernel_size=1,bias=True)
    nn.init.normal_(d.renderer.output[0].weight,std=.02);nn.init.zeros_(d.renderer.output[0].bias)
    return d
def expander():
    return nn.Sequential(nn.Conv2d(C,4*C,1),nn.PixelShuffle(2))
class Receiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.expand=expander()
        self.decoder=decoder_module()
        self.register_buffer('coarse_book',torch.zeros(1024,C))
        self.register_buffer('fine_book',torch.zeros(256,C))
    def latent(self,ci,fi,mask):
        assert ci.ndim==fi.ndim==mask.ndim==3
        a=F.embedding(ci.long(),self.coarse_book).permute(0,3,1,2).contiguous()
        b=F.embedding(fi.long(),self.fine_book).permute(0,3,1,2).contiguous()
        return self.expand(a)+b*mask[:,None]
    def forward(self,ci,fi,mask,base,const,qp):
        return output_physical(self.decoder(self.latent(ci,fi,mask),qp),base,const)
    def page_forward(self,ci,fi,mask,base,const,qp):
        # Mechanical split of original PULSE Decoder.forward, same author operators and order.
        # Paid 24x24 latent context for two DCB supports; renderer itself emits only 288x288.
        d=self.decoder;latent=self.latent(ci,fi,mask)
        assert latent.shape[-2:]==(24,24)
        dico=d._select_qp_scale_4d(d.q_scale_dico,qp)
        render=d._select_qp_scale_4d(d.renderer.q_scale,qp)
        scale=d._select_qp_scale_4d(d.q_scale_codec_dec,qp,clamp=True)
        latent=latent*scale.to(latent.dtype);body=d.up0(latent)
        for block in d.blocks:
            body=block(body);body=body*dico.to(body.dtype)
        # Origin-aligned whole latent cells retain exact AdaLN positional-bias period.
        return output_physical(d.renderer(latent[...,3:21,3:21].contiguous(),body[...,3:21,3:21].contiguous(),render),base,const)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Encoder(z_ch=C,dico_block_variant='plain')
        # Author patch embed and exact DCB topology. Nonzero latent initialization to permit true K-means.
        self.encoder.patch_embed=nn.Conv2d(9,512,kernel_size=16,stride=16,bias=True)
        nn.init.normal_(self.encoder.proj_out.weight,std=.02)
        self.expand=expander()
        self.decoder=decoder_module()
        self.qc=VectorQuantize(dim=C,codebook_size=1024,decay=.8,kmeans_init=True,kmeans_iters=10,threshold_ema_dead_code=2,accept_image_fmap=True,commitment_weight=.25,rotation_trick=False)
        self.qf=VectorQuantize(dim=C,codebook_size=256,decay=.8,kmeans_init=True,kmeans_iters=10,threshold_ema_dead_code=2,accept_image_fmap=True,commitment_weight=.25,rotation_trick=False)
    def encode_latent(self,x,base):
        return self.encoder(x-base)
    def quantize_latent(self,z,rate):
        # Coarse token spans 32x32, fine residual exactly 16x16. All transmitted positions explicit.
        a,ci,lc=self.qc(F.avg_pool2d(z.float(),2,2))
        up=self.expand(a)
        resid=z.float()-up.detach()
        b,fi,lf=self.qf(resid)
        n=resid.shape[-1]*resid.shape[-2];k=min(n,rate*n//256)
        mag=resid.detach().square().sum(1).flatten(1)
        mask=torch.zeros_like(mag)
        if k:mask.scatter_(1,mag.topk(k,dim=1,largest=True,sorted=False).indices,1.)
        mask=mask.reshape_as(fi)
        # Asymmetric learned sender. Parameter gradient to coarse expansion is retained.
        return up+b*mask[:,None],lc+lf,ci,fi,mask
    def forward(self,x,base,const,rate):
        z=self.encode_latent(x,base)
        z,loss,ci,fi,m=self.quantize_latent(z,rate)
        return output_physical(self.decoder(z,RATES.index(rate)),base,const),loss,ci,fi,m
    def to_receiver(self):
        r=Receiver()
        r.expand.load_state_dict({k:v.detach().cpu() for k,v in self.expand.state_dict().items()})
        r.decoder.load_state_dict({k:v.detach().cpu() for k,v in self.decoder.state_dict().items()})
        r.coarse_book.copy_(self.qc.codebook.detach().cpu())
        r.fine_book.copy_(self.qf.codebook.detach().cpu())
        return r.eval()

def export_receiver(model,p):
    r=model.to_receiver()
    a={k:v.numpy().astype('<f2') for k,v in r.state_dict().items()}
    bio=io.BytesIO();np.savez(bio,**a);raw=bio.getvalue();comp=zstd.ZstdCompressor(level=9).compress(raw)
    head=struct.pack('<8sII',b'OEGHTR01',len(raw),len(comp));q=head+comp
    q+=struct.pack('<I',zlib.crc32(q)&0xffffffff)
    if len(q)>4194304:raise RuntimeError('shared archive above product cap')
    p.write_bytes(q);return {'B':len(q),'sha':sha(p),'raw_nbytes':len(raw),'shared_tensor_count':len(a),'actual_F16_tensor_bytes':sum(v.nbytes for v in a.values())}
def load_receiver(p,device='cpu'):
    data=p.read_bytes();magic,rawlen,n=struct.unpack_from('<8sII',data)
    assert magic==b'OEGHTR01' and rawlen<8*1024**2 and len(data)==16+n+4 and len(data)<=4194304
    assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
    decoded=zstd.ZstdDecompressor().decompress(data[16:-4],max_output_size=rawlen);assert len(decoded)==rawlen
    r=Receiver()
    with np.load(io.BytesIO(decoded),allow_pickle=False) as z:
        assert set(z.files)==set(r.state_dict())
        r.load_state_dict({k:torch.from_numpy(z[k].astype(np.float32)) for k in z.files},strict=True)
    return r.to(device).eval()

class PhysicalTraining(_PhysicalSvbrdfLoss):
    """Existing OEG GGX/LEAN unchanged; source-only loss on true native crop."""
    def __init__(self):
        nn.Module.__init__(self)
        self.register_buffer('weights',torch.tensor([1.,1.,1.,1.3,1.3,.8,1.3,2.,2.])[None,:,None,None])
    def lights(self,angle):
        vx,vy=math.cos(angle),math.sin(angle)
        s,c=math.sin(math.radians(75)),math.cos(math.radians(75))
        self._lights=[(.15*vx,.15*vy,math.sqrt(1-.15**2),-.55*vx,-.55*vy,math.sqrt(1-.55**2),2.5),(s*vx,s*vy,c,-s*vx,-s*vy,c,3.)]
    def render(self,x):
        b,_,h,w=x.shape
        f=x.permute(0,2,3,1).reshape(-1,9).float()
        v=self._ggx_render_flat(f).reshape(b,h,w,6).permute(0,3,1,2)
        alpha=x[:,8:9].float()
        return v*alpha+.12*(1-alpha)
    def forward(self,y,x):
        # Author boundaries via low/mid-scale actual source mean; full position loss weak for microtexture.
        p=x.float();q=y.float()
        struct=.12*(self.weights*(p-q).abs()).mean()
        for size in (4,8,16):
            struct=struct+(self.weights*(F.avg_pool2d(p,size)-F.avg_pool2d(q,size)).abs()).mean()/3
        # Alpha/metal boundaries exact location is meaningful, but still no hard quality gate.
        struct=struct+.25*(p[:,7:9]-q[:,7:9]).abs().mean()
        pm=self._lean_moments(p.permute(0,2,3,1)).permute(0,3,1,2)
        qm=self._lean_moments(q.permute(0,2,3,1)).permute(0,3,1,2)
        lean=0.
        for size in (8,32):
            pp=F.avg_pool2d(pm,size);qq=F.avg_pool2d(qm,size)
            lean=lean+((pp-qq).abs()/(pp.abs().mean((-2,-1),keepdim=True)+.1)).mean()*.5
        target=self.render(p).detach();pred=self.render(q)
        render=0.;texture=0.
        for size in (4,16):
            render=render+F.l1_loss(F.avg_pool2d(pred,size),F.avg_pool2d(target,size))*.5
        # Locally constrained optical microstructure distribution; not same-pixel high-frequency L1.
        for size in (8,32):
            pmn=F.avg_pool2d(pred,size);tmn=F.avg_pool2d(target,size)
            ps=(F.avg_pool2d(pred.square(),size)-pmn.square()).clamp_min(1e-6).sqrt()
            ts=(F.avg_pool2d(target.square(),size)-tmn.square()).clamp_min(1e-6).sqrt()
            texture=texture+F.l1_loss(ps,ts)*.5
        total=struct+.15*lean+.8*render+.6*texture
        return total,pred,target,{'structure':float(struct.detach()),'lean':float(lean.detach()),'render':float(render.detach()),'texture':float(texture.detach())}

class NativeRows:
    """Use real original NPY fixed row offsets via NumPy's header parser.

    Unlike memmap, no full 9GB view can accumulate in this process working set.
    Reads exactly one verified immutable native source row into its NumPy array.
    Caller keeps at most 80 rows in the bounded sampler; never rewrites data.
    """
    def __init__(self,path):
        self.path=Path(path)
        with self.path.open('rb') as f:
            version=np.lib.format.read_magic(f)
            if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
            elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
            else:raise ValueError(('unsupported original NPY version',version))
            self.offset=f.tell()
        self.shape=shape;self.dtype=np.dtype(dtype)
        assert not fortran and self.dtype==np.uint8 and tuple(shape[1:])==(512,512,9)
        self.row_bytes=math.prod(shape[1:])*self.dtype.itemsize
        assert self.path.stat().st_size==self.offset+shape[0]*self.row_bytes
    def __len__(self):return self.shape[0]
    def __getitem__(self,key):
        i=key[0] if isinstance(key,tuple) else key
        i=int(i);assert 0<=i<len(self)
        x=np.empty(self.shape[1:],dtype=self.dtype)
        target=memoryview(x).cast('B')
        with self.path.open('rb',buffering=0) as f:
            f.seek(self.offset+i*self.row_bytes);done=0
            while done<self.row_bytes:
                n=f.readinto(target[done:]);assert n and n>0,('truncated immutable source',i,done)
                done+=n
        return x[key[1:]] if isinstance(key,tuple) else x
def read_cache():
    mpath=CACHE/'manifest.json';m=json.loads(mpath.read_bytes())
    assert m['status']=='complete' and m['train_only'] and m['verify_hashes'] and m['train_materials']==720 and m['dev_materials']==80
    arr=NativeRows(CACHE/'raw_u8.npy');assert list(arr.shape)==m['shape'] and arr.dtype==np.uint8
    train=np.array([r['i'] for r in m['rows'] if r['partition']=='train'])
    dev=np.array([r['i'] for r in m['rows'] if r['partition']=='dev'])
    assert len(train)==3600 and len(dev)==400 and not set(train)&set(dev)
    urn=sorted(set(r['name'] for r in m['rows'] if r['partition']=='train'));dvn=sorted(set(r['name'] for r in m['rows'] if r['partition']=='dev'))
    assert len(urn)==720 and len(dvn)==80 and not set(urn)&set(dvn)
    return arr,train,dev,m
def author_base_tables(manifest):
    # Same author-specific material-wide base semantics as the charged native packet.
    byname={}
    for row in manifest['rows']:byname.setdefault(row['name'],[]).append(row)
    bases=np.zeros((len(manifest['rows']),9),np.uint8);constants=np.zeros_like(bases,dtype=bool)
    for name,rs in byname.items():
        glob=[r for r in rs if r['tag']=='global'];assert len(glob)==1
        base=np.asarray(glob[0]['base'],np.uint8)
        common=np.array([all((r['constant_mask']&(1<<ch)) and r['base'][ch]==int(base[ch]) for r in rs) for ch in range(9)],bool)
        for r in rs:bases[r['i']]=base;constants[r['i']]=common
    return bases,constants
def author_batch_base(rows,bases,constants,device):
    b=torch.from_numpy(bases[rows].copy()).to(device).float().view(-1,9,1,1)/255.
    c=torch.from_numpy(constants[rows].copy()).to(device).view(-1,9,1,1)
    return b,c
def make_batch(arr,rows,rng,batch,device,with_indices=False):
    idx=rng.choice(rows,size=batch,replace=False)
    # True native 320 crop with globally aligned 32px origin, center 256 supervised.
    starts=rng.integers(0,7,size=(batch,2))*32
    q=np.stack([arr[i,y:y+320,x:x+320,:] for i,(y,x) in zip(idx,starts)])
    x=torch.from_numpy(q.copy()).to(device,non_blocking=True).permute(0,3,1,2).float().mul(1./255)
    return (x,idx) if with_indices else x
class WindowSampler:
    """Bounded native-source IO cache: shuffled author windows, full corpus traversal.

    Source arrays remain the verified read-only memmap. Only 16 actual materials
    (80 native crops, 180 MiB) are loaded sequentially and sampled twice at
    independent aligned crop positions before rotating. No additional training data.
    """
    def __init__(self,arr,manifest,rng,state=None):
        self.arr=arr;self.rng=rng;g={}
        for r in manifest['rows']:
            if r['partition']=='train':g.setdefault(r['name'],[]).append(r['i'])
        self.groups=[g[n] for n in sorted(g)];assert len(self.groups)==720 and all(len(x)==5 for x in self.groups)
        self.order=[];self.gcursor=0;self.epoch=0;self.queue=[];self.qcursor=0;self.ids=[];self.cache={}
        if state is not None:
            self.order=state['order'];self.gcursor=state['gcursor'];self.epoch=state['epoch'];self.queue=state['queue'];self.qcursor=state['qcursor'];self.ids=state['ids']
            self.cache={i:np.array(arr[i],copy=True) for i in sorted(self.ids)}
    def state(self):
        return {'order':self.order,'gcursor':self.gcursor,'epoch':self.epoch,'queue':self.queue,'qcursor':self.qcursor,'ids':self.ids}
    def refill(self):
        if self.gcursor>=len(self.order):
            self.order=self.rng.permutation(len(self.groups)).tolist();self.gcursor=0;self.epoch+=1
        group_ids=self.order[self.gcursor:self.gcursor+16];self.gcursor+=len(group_ids)
        self.ids=sorted(i for g in group_ids for i in self.groups[g]);self.cache.clear()
        self.cache={i:np.array(self.arr[i],copy=True) for i in self.ids}
        self.queue=self.rng.permutation(self.ids).tolist()+self.rng.permutation(self.ids).tolist();self.qcursor=0
        print('NATIVE_SOURCE_WINDOW',self.epoch,self.gcursor,len(self.cache),flush=True)
    def batch(self,n,device):
        if len(self.queue)-self.qcursor<n:self.refill()
        idx=self.queue[self.qcursor:self.qcursor+n];self.qcursor+=n
        starts=self.rng.integers(0,7,size=(n,2))*32
        q=np.stack([self.cache[i][y:y+320,x:x+320,:] for i,(y,x) in zip(idx,starts)])
        return torch.from_numpy(q).to(device).permute(0,3,1,2).float()/255.,np.asarray(idx,dtype=np.int64)
def context_crop(x):return x[...,32:288,32:288]
def current_gpu():
    cs=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    r=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw,memory.total,memory.free','--format=csv,noheader,nounits'],creationflags=cs,text=True,timeout=8).strip().splitlines()[0]
    return [float(v.strip()) for v in r.split(',')]
def host_free_mib():
    import psutil
    return psutil.virtual_memory().available/2**20
def active_funsim():
    import psutil
    return [p.info['pid'] for p in psutil.process_iter(['pid','name'],ad_value='') if 'funsim' in (p.info['name'] or '').lower()]
def checkpoint(out,model,disc,opt,dopt,step,rng,summary,sampler=None):
    p=out/'train_latest.pt.tmp';torch.save({'model':model.state_dict(),'disc':disc.state_dict(),'opt':opt.state_dict(),'dopt':dopt.state_dict(),'step':step,'rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'sampler':sampler.state() if sampler else None,'summary':summary},p)
    os.replace(p,out/'train_latest.pt')
    bundle=export_receiver(model,out/f'shared_{step:06d}.oeghtprior')
    dump(out/f'checkpoint_{step:06d}.json',{'step':step,'shared':bundle,'actual_source_train_only':True,'summary':summary})
    return bundle
def train(a):
    assert a.device=='cuda' and 100<=a.steps<=8000 and 2<=a.batch<=8
    out=a.out.resolve();assert out.is_relative_to(W.resolve())
    if a.resume:assert (out/'train_latest.pt').is_file() and not (out/'STOP').exists()
    else:assert not out.exists();out.mkdir()
    torch.set_num_threads(3);torch.manual_seed(20261229);rng=np.random.default_rng(20261229);torch.set_float32_matmul_precision('high')
    # User explicitly allows shared GPU with FunSim when actual spare compute and memory exist.
    before=current_gpu();assert before[1]<88 and before[4]>=2300 and host_free_mib()>=2000,('GPU or system RAM genuinely close to saturation',before,host_free_mib())
    memory_limit_mib=min(before[3]*.70,before[4]-1024.)
    effective_batch=min(a.batch,4 if memory_limit_mib>=3300 else 2)
    throttle=.08 if before[1]>35 else .025
    print('SHARED_GPU_ADMISSION',before,'FunSim',active_funsim(),'training budget MiB',memory_limit_mib,'batch',effective_batch,flush=True)
    arr,rows,drows,manifest=read_cache();bases,constants=author_base_tables(manifest)
    if not a.resume:dump(out/'run_prereg.json',{'source_manifest_sha':sha(CACHE/'manifest.json'),'expected_raw_sha':manifest['array_sha256'],'source_rows':len(rows),'dev_rows':len(drows),'train_materials':720,'dev_materials':80,'seed':20261229,'steps':a.steps,'batch':a.batch,'rates_fine_per_256':RATES,'initial_GPU':before,'shared_memory_limit_MiB':memory_limit_mib,'initial_effective_batch':effective_batch,'actual_FunSim_pids_at_admission':active_funsim(),'scope':'Complete actual training only MatSynth training corpus, no Bistro or independent Judge inputs','source_pulse_commit':'cdb5a73508b6206676aca800fe7f5b3ffc24b218','source_vq_commit':'6684c2229eea6efbd22c0a6a29d0cb46934e0df1','source_taming_commit':'3ba01b241669f5ade541ce990f7650a3b8f65318','prereg_commit':PREV})
    dev=torch.device('cuda')
    with gpu_lock('oegproc-k2-hierarchical-tokens',timeout_sec=2):
        torch.cuda.set_per_process_memory_fraction(memory_limit_mib/before[3])
        model=Model().to(dev);disc=NLayerDiscriminator(input_nc=6,ndf=32,n_layers=3,use_actnorm=False).apply(weights_init).to(dev)
        physical=PhysicalTraining().to(dev)
        # Actual author k-means receives 1600 coarse vectors from 16 native training crops.
        if not a.resume:
            with torch.no_grad():
                init_z=[]
                for _ in range(4):
                    xx,ids=make_batch(arr,rows,rng,4,dev,with_indices=True);bb,_=author_batch_base(ids,bases,constants,dev)
                    with torch.autocast('cuda',dtype=torch.bfloat16):init_z.append(model.encode_latent(xx,bb).float())
                zz=torch.cat(init_z,0); aa,_,_=model.qc(F.avg_pool2d(zz,2,2)); model.qf(zz-model.expand(aa))
                del init_z,zz,aa,xx,bb
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,betas=(.9,.99),weight_decay=.01)
        dopt=torch.optim.Adam(disc.parameters(),lr=1e-4,betas=(.5,.9))
        # No full evaluator imports; source-only mini validation same held-out author train corpus.
        start=time.monotonic();last=0;sampler_state=None
        if a.resume:
            old=json.loads((out/'run_prereg.json').read_bytes());assert old['source_manifest_sha']==sha(CACHE/'manifest.json') and old['batch']==a.batch and old['steps']==a.steps
            saved=torch.load(out/'train_latest.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(saved['model']);disc.load_state_dict(saved['disc']);opt.load_state_dict(saved['opt']);dopt.load_state_dict(saved['dopt']);last=int(saved['step']);rng.bit_generator.state=saved['rng'];torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng']);sampler_state=saved.get('sampler');del saved
            print('RESUMED_FROM',last,flush=True)
        sampler=WindowSampler(arr,manifest,rng,sampler_state)
        with (out/'train_log.jsonl').open('a',encoding='utf8') as log:
            for step in range(last+1,a.steps+1):
                if step%25==1 and step>1:
                    # Drain own queue briefly, measuring external compute and real remaining memory.
                    torch.cuda.synchronize();time.sleep(1.2)
                    gpu=current_gpu();own=torch.cuda.memory_reserved()/2**20
                    if gpu[1]>=90 or gpu[4]<640 or host_free_mib()<1200 or (out/'STOP').exists():
                        print('PAUSE_FOR_USER_GPU_CAPACITY',step,gpu,own,flush=True);break
                    if gpu[4]<1400:effective_batch=2
                    elif gpu[4]>2200 and a.batch>=4 and memory_limit_mib>=3300:effective_batch=4
                    throttle=.22 if gpu[1]>65 else .10 if gpu[1]>30 else .025
                rate=RATES[(step-1)%3]
                model.train();x,ids=sampler.batch(effective_batch,dev);base,const=author_batch_base(ids,bases,constants,dev)
                physical.lights(float(rng.uniform(0,2*math.pi)))
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    y,lossq,ci,fi,mask=model(x,base,const,rate)
                y=context_crop(y).float();target=context_crop(x)
                loss,pred_img,tgt_img,details=physical(y,target)
                adv=pred_img.new_zeros(())
                if step>1000:
                    disc.requires_grad_(True);dopt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        real=disc(tgt_img*2-1);fake=disc(pred_img.detach()*2-1)
                        dl=.5*(F.relu(1.-real).mean()+F.relu(1.+fake).mean())
                    dl.backward();dopt.step();disc.requires_grad_(False)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        adv=-disc(pred_img*2-1).float().mean()
                total=loss+lossq.mean()+.035*adv
                if not torch.isfinite(total):raise FloatingPointError('nonfinite training loss')
                total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step();last=step
                time.sleep(throttle)
                if step%25==0 or step==1:
                    rec={'step':step,'mode':rate,'base_mode':'author_global','source_sampler_epoch':sampler.epoch,'source_sampler_author_cursor':sampler.gcursor,'effective_batch':effective_batch,'source_loss':float(loss.detach()),'quant_loss':float(lossq.mean().detach()),'adv':float(adv.detach()),**details,'coarse_codes_batch':int(ci.unique().numel()),'fine_codes_batch':int(fi.unique().numel()),'elapsed':time.monotonic()-start,'gpu_allocated_MiB':torch.cuda.memory_allocated()/2**20,'gpu_reserved_MiB':torch.cuda.memory_reserved()/2**20}
                    log.write(json.dumps(rec)+'\n');log.flush();print(json.dumps(rec),flush=True)
                if step%500==0 or step==a.steps:
                    model.eval()
                    vals=[]
                    with torch.no_grad():
                        vrng=np.random.default_rng(159602)
                        fixed=[make_batch(arr,drows,vrng,4,dev,with_indices=True) for _ in range(3)]
                        for qrate in RATES:
                            vl_all=[];cs=[];fs=[]
                            for vx,ids in fixed:
                                vb,vc=author_batch_base(ids,bases,constants,dev)
                                vy,_,vcodes,vfine,vmask=model(vx,vb,vc,qrate)
                                physical.lights(.31)
                                vl,*_=physical(context_crop(vy),context_crop(vx))
                                vl_all.append(float(vl));cs.append(vcodes.unique());fs.append(vfine.unique())
                            vals.append({'rate':qrate,'source_validation_loss':float(np.mean(vl_all)),'coarse_codes':int(torch.cat(cs).unique().numel()),'fine_codes':int(torch.cat(fs).unique().numel()),'identical_dev_source_rows':[int(i) for _,ids in fixed for i in ids]})
                        del fixed
                    bundle=checkpoint(out,model,disc,opt,dopt,step,rng,{'dev_source_only':vals,'elapsed':time.monotonic()-start},sampler)
                    print('CHECKPOINT',step,bundle,'VALIDATION',vals,flush=True)
            if last and not (out/f'checkpoint_{last:06d}.json').exists():
                checkpoint(out,model,disc,opt,dopt,last,rng,{'status':'PAUSED','elapsed':time.monotonic()-start},sampler)
        dump(out/'actual_train_final.json',{'completed_steps':last,'target_steps':a.steps,'actual_seconds':time.monotonic()-start,'peak_GPU_bytes':torch.cuda.max_memory_allocated(),'status':'COMPLETE' if last==a.steps else 'PAUSED'})
    print('GPU_RELEASED',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True,type=Path);parser.add_argument('--steps',type=int,default=8000);parser.add_argument('--batch',type=int,default=4);parser.add_argument('--device',default='cuda');parser.add_argument('--resume',action='store_true');args=parser.parse_args();train(args)
