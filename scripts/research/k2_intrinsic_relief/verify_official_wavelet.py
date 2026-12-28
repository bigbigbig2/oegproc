"""Independent original wheel re-encode/selected native page parity for package metadata anomaly."""
from pathlib import Path
import sys,json,hashlib,math,gc
import numpy as np
ROOT=Path(__file__).resolve().parents[3];TARGET=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/pywavelets_author_1_8_0'
sys.path.insert(0,str(TARGET))
import pywt
assert Path(pywt.__file__).resolve().is_relative_to(TARGET.resolve()) and pywt.__version__=='1.8.0'
import codec as cc,micro_relief as mr,color_micro as cr,actual_shared_source as sh,audit
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu()
W=cc.W;R=cc.R
def reconstruct(p,step,fields,height,w,h,means):
    x=p.read_bytes();pb,row=cc.make_packet(fields,height,w,h,means,step,mr.base_parts(x))
    return dict(path=str(p),existing_sha256=sha(p),official_reencoded_sha256=hashlib.sha256(pb).hexdigest(),byte_identical=pb==x,existing_B=len(x),official_reencoded_B=len(pb))
def compare(decoder,p,original,dd,extra_args=()):
    # Same selected independent page against immutable actual full reconstruction; exact, not source pixel gate.
    data=p.read_bytes();out=np.load(original,mmap_mode='r');h,w=out.shape[:2];rows=[]
    for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117),(0,0)):
        if extra_args:d,_=decoder(data,*extra_args,dd)
        else:d=decoder(data,dd)
        a,st=d.decode((x,y,x+288,y+288));z=out[y:y+288,x:x+288];delta=np.abs(a.astype(np.int16)-z.astype(np.int16))
        rows.append(dict(origin=[x,y],max_delta=int(delta.max()),different_codes=int(np.count_nonzero(delta))))
    return dict(packet=str(p),actual_bytes=len(data),local=rows)
def main():
    official=Path(pywt.__file__).parent;installed=ROOT/'.venv/Lib/site-packages/pywt'
    names=['version.py','_multilevel.py','_dwt.py','__init__.py']+[f.relative_to(official).as_posix() for f in (official/'_extensions').glob('*.pyd')]
    source_hashes=[dict(file=n,official_sha256=sha(official/n),existing_installed_sha256=sha(installed/n),exact=sha(official/n)==sha(installed/n)) for n in names]
    receipts=[];reenc=[];dd=W/'official_wavelet_parity';dd.mkdir(exist_ok=True)
    for mi in cc.IDS:
        sc,md,src=canonical_source(mi);h,w=src['nx'].shape;xx,yy,_=audit.slope(src);mx=float(xx.mean());my=float(yy.mean());xx-=mx;yy-=my;del src;gc.collect()
        for arm in ('relief','direct'):
            p=W/f'mat{mi}/{arm}/actual.oegrlf';row=json.loads((R/f'mat{mi}/{arm}/summary.json').read_text('utf8'))['ledger']
            if arm=='relief':
                z=audit.author_fft(yy,xx);z-=z.mean();fields=cc.bands(z);del z
            else:fields=cc.bands(xx)+cc.bands(yy)
            reenc.append(dict(material=mi,arm=arm,**reconstruct(p,row['step'],fields,arm=='relief',w,h,(mx,my))))
            if arm=='relief':
                m=json.loads((R/f'mat{mi}/micro/summary.json').read_text('utf8'))
                if m['ledger']['repack_rate_only']:
                    pp=W/f'mat{mi}/micro/inner.oegrlf';target=pp.stat().st_size;step=next(x['step'] for x in m['inner_rate_attempts'] if x['actual_bytes']==target)
                    reenc.append(dict(material=mi,arm='C19_rate_repack_inner',**reconstruct(pp,step,fields,True,w,h,(mx,my))))
            del fields;gc.collect()
            receipts.append(dict(material=mi,arm=arm,**compare(cc.Decoder,p,W/f'mat{mi}/{arm}/reconstructed_u8.npy',dd)))
        del xx,yy;gc.collect()
        p=W/f'mat{mi}/micro/actual.oegmhr';receipts.append(dict(material=mi,arm='micro-height',**compare(mr.Decoder,p,W/f'mat{mi}/micro/reconstructed_u8.npy',dd)))
        if mi in (5,202):
            p=W/f'mat{mi}/color_micro/actual.oegcri';receipts.append(dict(material=mi,arm='color_micro',**compare(cr.Decoder,p,W/f'mat{mi}/color_micro/reconstructed_u8.npy',dd)))
        print('OFFICIAL_WAVELET',mi,[(q['arm'],q['byte_identical']) for q in reenc if q['material']==mi],flush=True)
    for a,b,slot in sh.GROUPS:
        p=W/f'shared_{a}_{b}/actual.oegshr';base=W/f'mat{a}/micro/reconstructed_u8.npy';v=W/f'shared_{a}_{b}/reconstructed_u8.npy'
        for mi,o in ((a,base),(b,v)):receipts.append(dict(material=mi,arm='actual_shared',**compare(sh.parse,p,o,dd,(mi,))))
    report=dict(status='OFFICIAL_AUTHOR_1P8_WHEEL_INDEPENDENT_PARITY',actual_original_source_metadata_mismatch='Existing installed pywt runtime reported 1.8.0 but dist-info was 1.10.0; preserved. Independently installed original 1.8.0 wheel under isolated research target, not replacing environment.',actual_official_module=str(pywt.__file__),actual_official_version=pywt.__version__,source_hashes=source_hashes,full_native_source_reencode=reenc,local_selected_packet_receipts=receipts,all_existing_selected_pages_exact=all(v['max_delta']==0 for q in receipts for v in q['local']),all_native_reencode_bytes_exact=all(q['byte_identical'] for q in reenc))
    write_json(R/'official_wavelet_parity.json',report);print('OFFICIAL_WAVELET_FINAL',report['all_native_reencode_bytes_exact'],report['all_existing_selected_pages_exact'],len(reenc),len(receipts),flush=True)
if __name__=='__main__':main()
