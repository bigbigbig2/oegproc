"""Source-only blind material observations; never reads hidden author identity."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,zipfile,io
import numpy as np
from PIL import Image,ImageDraw

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--expected-sha',required=True);a=p.parse_args()
    assert sha(a.zip)==a.expected_sha and not a.out.exists()
    z=zipfile.ZipFile(a.zip);assert set(z.namelist())=={'manifest.json','named_actual_fields.npz'} and not z.testzip()
    m=json.loads(z.read('manifest.json'));assert m['anonymous_id']=='T01' and m['width']==m['height']==1024 and 'sealed_truth_commitment_sha256' in m
    fields=tuple(m['fields']);assert set(fields)=={'base_color','normal','roughness','specular','coat','coat_roughness'}
    a.out.mkdir(parents=True);z.extractall(a.out)
    layout=('base_color','normal','roughness','specular','coat','coat_roughness');res=512;head=24;g=8
    board=Image.new('RGB',(3*res+4*g,2*(res+head)+3*g),(20,22,25));draw=ImageDraw.Draw(board);stats={}
    with np.load(a.out/'named_actual_fields.npz',allow_pickle=False) as n:
        assert set(n.files)==set(fields)
        for i,k in enumerate(layout):
            raw=n[k];assert raw.dtype==np.float32 and raw.shape==(1024,1024,3) and np.isfinite(raw).all()
            assert hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()==m['fields'][k]['sha256_float32_c_order']
            stats[k]={'mean':raw.mean((0,1),dtype=np.float64).tolist(),'std':raw.std((0,1),dtype=np.float64).tolist(),'p01_p50_p99':np.percentile(raw,(1,50,99),axis=(0,1)).tolist(),'min':raw.min((0,1)).tolist(),'max':raw.max((0,1)).tolist()}
            if k=='base_color':d=np.where(raw<=.0031308,raw*12.92,1.055*np.maximum(raw,0)**(1/2.4)-.055)
            else:d=raw
            if k not in ('base_color','normal'):assert np.array_equal(raw[:,:,0],raw[:,:,1]) and np.array_equal(raw[:,:,0],raw[:,:,2])
            image=Image.fromarray(np.rint(np.clip(d,0,1)*255).astype(np.uint8),'RGB');image.save(a.out/f'{k}_native_display.png');image=image.resize((res,res),Image.Resampling.LANCZOS)
            x=g+(i%3)*(res+g);y=g+(i//3)*(res+head+g);draw.text((x,y),k+' (sRGB display)' if k=='base_color' else k+' (native encoded, no renormalization)',fill='white');board.paste(image,(x,y+head))
    png=a.out/'anonymous_T01_source_fields_preview.png';board.save(png)
    q={'actual_input_zip_sha':a.expected_sha,'actual_anonymous_source_manifest_sha':sha(a.out/'manifest.json'),'actual_named_npz_sha':sha(a.out/'named_actual_fields.npz'),'sealed_truth_commitment_sha':m['sealed_truth_commitment_sha256'],'source_only_descriptive_statistics':stats,'actual_preview_sha':sha(png),'actual_preview_scale':'512x512 per field, original native1024 arrays retained. BaseColor display linear-to-sRGB only, normal and scalar maps encoded raw without normalization. This is proposer observation, not Judge or truth source code.'}
    (a.out/'source_only_observation_receipt.json').write_text(json.dumps(q,indent=2)+'\n','utf8');print('Actual anonymous native fields verified',a.out,sha(png))
if __name__=='__main__':main()
