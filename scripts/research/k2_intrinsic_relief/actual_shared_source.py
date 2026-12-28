"""C20 exact identity of canonical normal source slot, paid real multi-material alias and variant fields."""
from pathlib import Path
import sys,json,struct,zlib,time,subprocess,hashlib,gc
import numpy as np,cv2
import codec as cc,micro_relief as mr,chart_codec as c,chart_data_fix as f,source_correspondence as corr
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W;R=cc.R;REG='ee60322';LOCK='6ec75a2865e6caa4986fbad35d9359015553a5e5b999a8c4ce415cee0fe513cd'
MAGIC=b'OEGSHR01';HEAD=struct.Struct('<8s5HBI')
GROUPS=((5,87,29),(202,203,571),(105,106,325));KEYS=(('albedo',),('rough','ao','metal'),('aux',))
def setup():
    b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{cc.audit.DOC}'],cwd=cc.ROOT)
    assert hashlib.sha256(b).hexdigest()==LOCK and (cc.ROOT/cc.audit.DOC).read_bytes().startswith(b)
    (R/'shared_preregistration.md').write_bytes(b)
def hashes(src):return {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in src.items()}
def parse(data,mi,dd):
    magic,w,h,slot,a,b,flags,n=HEAD.unpack_from(data);assert magic==MAGIC and mi in (a,b) and not flags&~7
    assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
    off=HEAD.size;inner=mr.Decoder(data[off:off+n],dd);off+=n
    assert (inner.w,inner.h)==(w,h);changed={}
    for k in range(3):
        if flags&(1<<k):
            n=struct.unpack_from('<I',data,off)[0];off+=4;changed[k]=data[off:off+n];off+=n
    assert off==len(data)-4
    if mi==b:
        base=inner.inner.base.copy()
        if 0 in changed:base[:,:,:3]=c.jxl_decode(changed[0],dd/'variant_color')
        if 1 in changed:base[:,:,3:6]=f.group_decode(changed[1],dd/'variant_numeric')
        if 2 in changed:base[:,:,6]=corr.unpack_scalar(changed[2],h//16,w//16,dd/'variant_aux')
        inner.inner.base=base
    return inner,dict(actual_alias_input_B=len(data),binding_and_variant_B=len(data)-inner.size,slot=slot,flags=flags)
def run(a,b,slot,materials):
    work=W/f'shared_{a}_{b}';rep=R/f'shared_{a}_{b}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True);dd=work/'decode';dd.mkdir(exist_ok=True)
    s1,m1,x=canonical_source(a);h1=hashes(x);hw=x['nx'].shape;del x,s1;gc.collect()
    s2,m2,y=canonical_source(b);h2=hashes(y);assert m1['slots']['nm']==m2['slots']['nm']==slot and y['nx'].shape==hw
    h,w=hw;eq={k:h1[k]==h2[k] for k in h1};normals=eq['nx'] and eq['ny']
    refs=[next(m for m in materials if m['mat']==i) for i in (a,b)];slots={q['im_id']:q for m in refs for q in m['slots']}
    assert all(set(q['referencing_materials'])<={a,b} for q in slots.values())
    source=dict(source_normal_slot=slot,source_uri=s2.gltf['images'][slot]['uri'],source_sha256=sha(s2.base_dir/s2.gltf['images'][slot]['uri']),source_canonical_sha256={str(a):h1,str(b):h2},same_canonical_fields=eq,source_materials=[a,b],native_wh=[w,h],old_unique_slots=list(slots.values()),old_unique_union_B=sum(q['bytes'] for q in slots.values()),source_bindings={str(a):m1['slots'],str(b):m2['slots']})
    if not normals:
        write_json(rep/'summary.json',dict(status='CANONICAL_NORMAL_NOT_IDENTICAL_STOP_ALIAS',source=source));print('C20_STOP_NORMAL_DIFFERENT',a,b,eq,flush=True);return
    old=W/f'mat{a}/micro/actual.oegmhr';ob=old.read_bytes();bits=sum(1<<k for k,ks in enumerate(KEYS) if not all(eq[j] for j in ks));sections={}
    p=HEAD.pack(MAGIC,w,h,slot,a,b,bits,len(ob))+ob
    if bits:
        v=cc.canvas(y,w,h,work)
        for i,(name,blob) in enumerate(v):
            if bits&(1<<i):p=cc.partpack(p,f'actual_variant_{name}',sections,blob)
    p+=struct.pack('<I',zlib.crc32(p)&0xffffffff)
    fn=work/'actual.oegshr';fn.write_bytes(p);d,meta=parse(fn.read_bytes(),b,dd);out,full=d.decode();np.save(work/'reconstructed_u8.npy',out)
    original=np.load(W/f'mat{a}/micro/reconstructed_u8.npy',mmap_mode='r');loc=[]
    for mi,x0,y0 in ((a,w//2-137,h//2-121),(b,w//4-125,h//4-117),(b,0,0)):
        d,st=parse(fn.read_bytes(),mi,dd);q,info=d.decode((x0,y0,x0+288,y0+288));target=original if mi==a else out
        delta=np.abs(q.astype(np.int16)-target[y0:y0+288,x0:x0+288].astype(np.int16));info.update(st,material=mi,origin=[x0,y0],max_code_delta=int(delta.max()),different_codes=int(np.count_nonzero(delta)));assert delta.max()==0;loc.append(info)
    if all(eq.values()):
        assert np.array_equal(out,original);vis=json.loads((R/f'mat{a}/micro/summary.json').read_text('utf8'))['native_ab'];reused=True
    else:vis=save_ab(y,c.to_maps(out),rep);reused=False
    ledger=dict(packet=str(fn),sha256=sha(fn),actual_bytes=len(p),inner_actual_B=len(ob),inner_sha256=sha(old),binding_header_crc_B=len(p)-len(ob)-sum(sections.values()),variant_sections_B=sections,shared_logical_native_texels=w*h,conservative_bpp=len(p)*8/(w*h),conditional_old_unique_union_B=source['old_unique_union_B'],conditional_delta_B=source['old_unique_union_B']-len(p))
    write_json(rep/'summary.json',dict(status='ACTUAL_SHARED_SOURCE_NOT_CERTIFIED',source=source,ledger=ledger,independent_local=loc,full=full,reused_identical_full_flat_files=reused,native_ab=vis))
    print('C20_ACTUAL',a,b,eq,ledger,flush=True)
if __name__=='__main__':
    setup();materials=json.loads((cc.ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf8'))['materials']
    for group in GROUPS:run(*group,materials)
