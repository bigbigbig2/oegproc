"""Prepare source-only physical contact sheets from an actual native label bake.

The image is an encoder observation, never a replacement for native material
data or a product/visual acceptance report. The target is the unchanged actual
official executable code which independently produced these exact native maps.
"""
import argparse,hashlib,json,math
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

PRIMARY=('base_color','normal','roughness','metallic','ambient_occlusion','alpha','specular','coat','coat_roughness')
ALIASES={'ambient_occlusion':('ambient_occlusion','ao')}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,r):p.write_bytes((json.dumps(r,indent=2,ensure_ascii=False)+'\n').encode('utf8'))
def srgb(v):
    x=np.clip(v,0,1)
    return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
def stat(a):
    a=np.asarray(a)
    if a.ndim==2:a=a[...,None]
    return {'min':np.min(a,axis=(0,1)).tolist(),'max':np.max(a,axis=(0,1)).tolist(),
            'mean':np.mean(a,axis=(0,1),dtype=np.float64).tolist(),
            'std':np.std(a,axis=(0,1),dtype=np.float64).tolist()}
def rgb(a,field):
    a=np.asarray(a)
    if a.ndim==2:a=a[...,None]
    assert a.ndim==3 and a.shape[-1] in (1,3,4) and np.isfinite(a).all()
    if a.shape[-1]==1:a=np.repeat(a,3,axis=-1)
    elif a.shape[-1]==4:a=a[:,:,:3]
    if field=='base_color':a=srgb(a)
    else:a=np.clip(a,0,1)
    return Image.fromarray(np.rint(a*255).astype(np.uint8),'RGB')
def panel(sheet,x,y,side,label,status,img):
    draw=ImageDraw.Draw(sheet)
    draw.rectangle((x,y,x+side-1,y+side-1),fill=(52,52,52))
    header=24
    draw.text((x+4,y+3),label,fill=(255,255,255))
    draw.text((x+4,y+13),status,fill=(200,220,240))
    if img is not None:
        # Display-scale visual observations only: raw native input arrays and
        # all physical statistics are retained. Never use these as Mip data.
        img=img.resize((side,side-header),Image.Resampling.BOX)
        sheet.paste(img,(x,y+header))
    else:
        draw.rectangle((x,y+header,x+side-1,y+side-1),fill=(74,74,74))
        draw.text((x+10,y+side//2),'NOT AN AUTHORED MAP',fill=(230,230,230))
def concise(v):
    if isinstance(v,(int,float)):return f'{v:.6g}'
    if isinstance(v,list):return '['+','.join(concise(x) for x in v)+']'
    return str(v)
def prepare(code,npz,receipt,out,side,compact_text=False):
    r=json.loads(receipt.read_text('utf8'));code_sha=sha(code);native_sha=sha(npz)
    assert code_sha==r['code_sha'] and native_sha==r['native_sha']
    assert r['device']=='CPU' and r['status']=='SUCCESS'
    program=code.read_text('utf8')
    assert 'def shader_material(material: bpy.types.Material):' in program
    constants=r['constants'];assert isinstance(constants,dict)
    with np.load(npz,allow_pickle=False) as z:
        fields={k:z[k] for k in z.files}
    assert fields and all(x.shape[:2]==(512,512) and np.isfinite(x).all() for x in fields.values())
    out.mkdir(parents=True,exist_ok=False)
    display_source={};consumed=set()
    def field_panel(k):
        names=ALIASES.get(k,(k,));actual=next((n for n in names if n in fields),None)
        if actual:
            consumed.add(actual);a=fields[actual];display_source[k]={'status':'AUTHORED_NATIVE_MAP','actual_name':actual,'raw_source_stats':stat(a)}
            return rgb(a,k),'MAP'
        v=next((constants[n] for n in names if constants.get(n) is not None),None)
        if v is not None:
            a=np.asarray(v,dtype=np.float32).reshape(1,1,-1)
            if a.shape[-1] in (1,3,4) and np.isfinite(a).all():
                display_source[k]={'status':'ACTUAL_CLOSURE_CONSTANT','value':v}
                return rgb(a,k),'CONSTANT'
        display_source[k]={'status':'NOT_AUTHORED_OR_UNKNOWN'}
        return None,'ABSENT'
    sheet=Image.new('RGB',(side*3,side*3),(0,0,0))
    for i,k in enumerate(PRIMARY):
        im,status=field_panel(k);panel(sheet,(i%3)*side,(i//3)*side,side,k,status,im)
    first=out/'physical_fields_primary.png';sheet.save(first);images=[first]
    extra=sorted(set(fields)-consumed)
    if extra:
        cols=min(3,len(extra));rows=math.ceil(len(extra)/cols)
        sheet=Image.new('RGB',(side*cols,side*rows),(0,0,0))
        for i,k in enumerate(extra):
            a=fields[k];display_source[k]={'status':'AUTHORED_EXTRA_NATIVE_MAP','actual_name':k,'raw_source_stats':stat(a)}
            panel(sheet,(i%cols)*side,(i//cols)*side,side,k,'EXTRA MAP',rgb(a,k))
        second=out/'physical_fields_extra.png';sheet.save(second);images.append(second)
    # Exclude no authored constants; non-scalar values are preserved as actual
    # source closure observations in metadata, even outside the OEG9 contract.
    description={'field_presence':display_source,'actual_closure_constants':constants,
                 'native_wh':[512,512],'original_uv_min':r.get('source_uv_min'),'original_uv_max':r.get('source_uv_max'),
                 'original_plane_extent':r.get('source_plane_extent')}
    # Keep the actual full observations in the receipt. The optional compact
    # text avoids tokenizing duplicated long JSON keys/float tails while
    # retaining source presence, range, mean, variance and all actual constants.
    if compact_text:
        observations='; '.join(k+':'+(v['status']+' range='+concise(v['raw_source_stats']['min'])+'..'+concise(v['raw_source_stats']['max'])+' mean='+concise(v['raw_source_stats']['mean'])+' std='+concise(v['raw_source_stats']['std']) if 'raw_source_stats' in v else ('constant='+concise(v['value']) if 'value' in v else 'absent')) for k,v in display_source.items())
        closure='; '.join(k+'='+concise(v) for k,v in constants.items() if v is not None and not (k in display_source and 'value' in display_source[k]))
        observation_text=('Native512x512, original UV '+concise(r.get('source_uv_min'))+'..'+concise(r.get('source_uv_max'))+'; panels: '+observations+'; other actual closure constants: '+closure+'. Numeric source observations rounded to six significant digits; original arrays retained.')
    else:observation_text=json.dumps(description,separators=(',',':'))
    text=('Generate the complete executable Blender 4.5 procedural material program in the original VLMaterial shader_material(material) code format. '
          'Only procedural Blender shader nodes; no source image assets or external file references. Preserve dynamic source fields, physical responses, and actual closure constants; do not invent an absent AO map. '
          'The labeled sheets are display observations from the actual native material, not a physical Mip or the target resolution. '+observation_text)
    content=[{'type':'image'} for _ in images]+[{'type':'text','text':text}]
    target=[{'role':'assistant','content':[{'type':'text','text':program}]}]
    result={'scope':'Actual original native label bake source-supervision preparation; no inference, candidate acceptance, training step or product result.',
            'root_role':'TECHNICAL_TRAINING_SAMPLE_ONLY','actual_source_label_sha':code_sha,'actual_source_native_sha':native_sha,
            'actual_label_receipt_sha':sha(receipt),'actual_native_shape':[512,512],
            'panel_side_pixels':side,'source_text_encoding':'compact-six-significant-digits' if compact_text else 'full-json-observations','images':[{'path':str(p.resolve()),'sha256':sha(p)} for p in images],
            'source_observations':description,'prompt':[{'role':'user','content':content}],'completion':target}
    dump(out/'training_sample.json',result)
    print(json.dumps({'image_sizes':[list(Image.open(p).size) for p in images],'native_material_sha':native_sha,'label_code_sha':code_sha,
                      'program_bytes':len(program.encode('utf8')),'actual_field_names':list(fields),'sample_sha':sha(out/'training_sample.json')},indent=2))
def main():
    a=argparse.ArgumentParser();a.add_argument('--code',type=Path,required=True);a.add_argument('--npz',type=Path,required=True);a.add_argument('--receipt',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--panel-side',type=int,choices=(160,192),default=192);a.add_argument('--compact-source-text',action='store_true')
    p=a.parse_args();prepare(p.code,p.npz,p.receipt,p.out,p.panel_side,p.compact_source_text)
if __name__=='__main__':main()
