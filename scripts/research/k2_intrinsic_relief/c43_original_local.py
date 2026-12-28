# Actual original executed artifact SHA256 6f9d1b4e1205072841918714e72780723cae2a33584abbb4c397b0c32577d538; only standalone path and replay output guard.
"""C43 original #2087 GLSL author core bounded execution, no authored parameter changes."""
from pathlib import Path
import sys,os,json,re,hashlib,time,math,struct,zlib,subprocess,argparse,gc
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C43_bark_local_glsl';W=Path(os.environ.get('OEG_C43_REPLAY',str(BASE))).resolve();W.mkdir(parents=True,exist_ok=True)
REF=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C42_artist_bark/pair_package'
AUTHOR=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker/author/addons/material_maker'
sys.path[:0]=[str(BASE/'deps'),str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief')]
import moderngl,glcontext
from importlib.metadata import version
from common import sha,write_json,restrict_cpu
from material_graph_packet import idle
from oegproc.bc_tail import gpu_lock
from artist_bark_pair import unpack,linear,srgb
import codec as cc,chart_data_fix as fix,source_correspondence as corr
restrict_cpu();cv2.setNumThreads(2)
N=2048
def sha_bytes(x):return hashlib.sha256(x).hexdigest()
def source():
 b,g,p,parts,shift,gain,offset,flip=unpack(REF/'actual.oegbrk');d=json.loads(g);n=next(x for x in d['nodes'] if x['name']=='TreeBark');sm=n['shader_model']
 assert n['seed_locked'] and n['seed_int']==1589137900
 assert d['nodes'][2]['parameters']=={'buffer':1.0,'param2':0.0,'size':11.0,'strength':1.0}
 assert shift==(0,0) and gain==(1.,1.) and offset==(0.,0.) and flip==1
 original_global=sm['global'];original_instance=sm['instance'];params=n['parameters']
 assert all(k in params for k in ('layout','size','relief','cross','flaky'))
 assert 'texture(' not in original_global+original_instance and 'imageLoad' not in original_global+original_instance
 for name,text in [('original_bark_global.glsl',original_global),('original_bark_instance.glsl',original_instance)]:
  (W/name).write_text(text,'utf8',newline='\n')
 # Material Maker gen_shader.gd passes uniforms for float/seed and enum literal. No altered stochastic core.
 seed=float(n['seed_int'])/4294967296
 uniform_params={f'p_{k}':float(v) for k,v in params.items() if k!='layout'}
 uniform_params['p_seed']=seed
 replacements={'name':'bark','seed':'p_seed','layout':str(int(params['layout'])),**{k:'p_'+k for k in params if k!='layout'}}
 def expand(s):
  return re.sub(r'\$\(([^)]+)\)',lambda m: replacements[m.group(1)],s)
 core=expand(original_global)+'\n'+expand(original_instance)
 assert '$' not in core
 out=sm['outputs'];before=sm['code']
 assert out[2]['rgb']=='vec3(1.055*pow((0.5+0.5*$(name_uv)_v.z), 1.0/2.4)-0.055)'
 assert out[4]['f']=='$(name_uv)_v.x*$(relief)*0.16' and out[6]['rgba']=='$(name_uv)_m'
 # Actual author code and actual output expressions, original reference default opacity 1.
 variables={**replacements,'name_uv':'node_here'}
 def expanded_output(s):
  return re.sub(r'\$\(([^)]+)\)',lambda m:variables[m.group(1)],s).replace('$uv','uv')
 body=expanded_output(before)
 decl='\n'.join('uniform float '+k+';' for k in uniform_params)
 compute_height=r"""#version 430
layout(local_size_x=8,local_size_y=8) in;
layout(r32f, binding=0) uniform writeonly image2D height_out;
layout(rgba16f, binding=1) uniform writeonly image2D color_out;
layout(rgba16f, binding=2) uniform writeonly image2D mask_out;
uniform ivec2 page_origin;
uniform ivec2 page_size;
const float PI=3.14159265359;
const float TAU=2.0*PI;
"""+decl+'\n'+core+r"""
void main() {
 ivec2 lp=ivec2(gl_GlobalInvocationID.xy);
 if(any(greaterThanEqual(lp,page_size))) return;
 ivec2 wrapped=((page_origin+lp)%2048+2048)%2048;
 vec2 uv=(vec2(wrapped)+vec2(0.5))/2048.0;
 """+body+'\n imageStore(height_out,lp,vec4('+expanded_output(out[4]['f'])+',0.,0.,1.));\n imageStore(color_out,lp,vec4('+expanded_output(out[2]['rgb'])+',1.));\n imageStore(mask_out,lp,'+expanded_output(out[6]['rgba'])+');\n}\n'
 original_normal=(AUTHOR/'nodes/normal_map2.mmg').read_text('utf8')
 nmodel=next(x for x in json.loads(original_normal)['nodes'] if x['name']=='edge_detect_1')['shader_model'];normal_source='\n'.join(nmodel['instance'])
 (W/'original_normal_map2_sobel.glsl').write_text(normal_source,'utf8',newline='\n')
 # $in() is original buffered scalar. Author's textureLod at exact 2048 power-of-two texel centers = local texelFetch from genuine 1px halo.
 orig=normal_source.replace('$name','author').replace('$algo','0').replace('$in','sample_author_height')
 assert '$' not in orig
 npart=r"""#version 430
layout(local_size_x=8,local_size_y=8) in;
layout(rgba16f,binding=0) uniform writeonly image2D normal_out;
uniform sampler2D height_buffer;
uniform ivec2 page_origin;
uniform ivec2 page_size;
float sample_author_height(vec2 uv){
 ivec2 abs_pixel=ivec2(floor(uv*2048.0));
 return texelFetch(height_buffer,abs_pixel-page_origin+ivec2(1),0).r;
}
"""+orig+r"""
void main(){
 ivec2 lp=ivec2(gl_GlobalInvocationID.xy);
 if(any(greaterThanEqual(lp,page_size))) return;
 vec2 uv=(vec2(page_origin+lp)+vec2(0.5))/2048.0;
 vec3 v=nm_author(uv,1.0,2048.0);
 // exact original graph Blender material export output7
 vec3 rgb=v*vec3(-1.0,1.0,-1.0)+vec3(1.0,0.0,1.0);
 imageStore(normal_out,lp,vec4(rgb,1.0));
}
"""
 assert d['nodes'][0]['shader_model']['outputs'][7]['rgb']=='$normal_tex($uv)*vec3(-1.0, 1.0, -1.0)+vec3(1.0, 0.0, 1.0)'
 (W/'actual_author_core_compute.glsl').write_text(compute_height,'utf8',newline='\n')
 (W/'actual_author_normal_compute.glsl').write_text(npart,'utf8',newline='\n')
 return b,g,p,parts,uniform_params,compute_height,npart,dict(actual_input_packet_sha=sha(REF/'actual.oegbrk'),actual_graph_sha=sha_bytes(g),source_original_global_sha=sha_bytes(original_global.encode('utf8')),source_original_instance_sha=sha_bytes(original_instance.encode('utf8')),
    original_sobel_node_sha=sha(AUTHOR/'nodes/normal_map2.mmg'),original_buffer_template_sha=sha(AUTHOR/'engine/nodes/buffer_compute.tres'),original_seed_code_sha=sha(AUTHOR/'engine/nodes/gen_base.gd'),actual_seed_value=seed,actual_uniforms=uniform_params,
    glsl_macro_source='Original TreeBark global/instance and shader_model output expressions, actual packet. Only replacing author macro names/seed and actual uniform values, no algorithm rewrite. Original normal map full function text and exact Blender output7. Local texelFetch of author exact texel centers and actual repeat neighbors, buffer original R32F.',
    actual_original_core_glsl_sha=sha(W/'actual_author_core_compute.glsl'),actual_normal_glsl_sha=sha(W/'actual_author_normal_compute.glsl'),
    author_scope='C42 paid scalar fields replace original AO, roughness/metal/Aux branches; this is not evaluation of whole original Material Maker graph and no WGSL/BC/GTX1650Ti product claim.')
def gpu_data():
 try:return subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip()
 except:return None
def qfloat(a,mode):
 f=np.clip(a.astype(np.float32),0,1)*255
 return (np.floor(f) if mode=='floor' else np.rint(f)).astype(np.uint8)
class GLSL:
 def __init__(self,h,n,uniform):
  t=time.monotonic();self.ctx=moderngl.create_standalone_context(require=430)
  self.context_secs=time.monotonic()-t;t=time.monotonic()
  self.hp=self.ctx.compute_shader(h);self.np=self.ctx.compute_shader(n)
  self.compile_seconds=time.monotonic()-t
  for k,v in uniform.items():
   if k in self.hp:self.hp[k].value=v
  self.np['height_buffer'].value=0
  self.info=dict(GL_VENDOR=self.ctx.info['GL_VENDOR'],GL_RENDERER=self.ctx.info['GL_RENDERER'],GL_VERSION=self.ctx.info['GL_VERSION'],modernGL=version('moderngl'),glcontext_distribution=version('glcontext'),actual_glcontext_module_label=glcontext.__version__,context_seconds=self.context_secs,compile_seconds=self.compile_seconds)
  print('C43_GL',self.info,flush=True)
 def run(self,x,y,w,h):
  t=time.monotonic();ctx=self.ctx
  bump=ctx.texture((w+2,h+2),1,dtype='f4');color=ctx.texture((w+2,h+2),4,dtype='f2');mask=ctx.texture((w+2,h+2),4,dtype='f2');normal=ctx.texture((w,h),4,dtype='f2')
  bump.bind_to_image(0,read=False,write=True);color.bind_to_image(1,read=False,write=True);mask.bind_to_image(2,read=False,write=True)
  self.hp['page_origin'].value=(x-1,y-1);self.hp['page_size'].value=(w+2,h+2)
  q=ctx.query(time=True)
  with q:self.hp.run(group_x=math.ceil((w+2)/8),group_y=math.ceil((h+2)/8));ctx.memory_barrier()
  ht=q.elapsed
  bump.use(location=0);normal.bind_to_image(0,read=False,write=True)
  self.np['page_origin'].value=(x,y);self.np['page_size'].value=(w,h)
  q=ctx.query(time=True)
  with q:self.np.run(group_x=math.ceil(w/8),group_y=math.ceil(h/8));ctx.memory_barrier()
  nt=q.elapsed
  read=[np.frombuffer(z.read(alignment=1),dtype=np.float16).reshape((h+2,w+2,4))[1:-1,1:-1,:].copy() for z in (color,mask)]
  read.append(np.frombuffer(normal.read(alignment=1),dtype=np.float16).reshape(h,w,4).copy())
  ctx.finish()
  for z in (bump,color,mask,normal):z.release()
  return read,dict(rect=[x,y,w,h],gpu_core_ms=ht/1e6,gpu_sobel_ms=nt/1e6,wall_seconds=time.monotonic()-t,allocated_explicit_texture_bytes=(w+2)*(h+2)*(4+8+8)+w*h*8,gpu_smi=gpu_data())
 def close(self):
  self.hp.release();self.np.release();self.ctx.release()
def refraw():
 from PIL import Image
 return [np.asarray(Image.open(REF/'actual_independent_cli'/f'decoded_{k}.png')) for k in ('albedo','mask','normal')]
def extract(a,x,y,w,h):
 return a[np.ix_(np.arange(y,y+h)%N,np.arange(x,x+w)%N)]
def errors(a,b):
 d=np.abs(a.astype(np.int16)-b.astype(np.int16))
 return dict(mean=float(d.mean()),max=int(d.max()),equal_code_fraction=float(np.mean(d==0)),gt1_count=int(np.count_nonzero(d>1)),gt2_count=int(np.count_nonzero(d>2)),per_channel_mean=d.mean((0,1)).tolist(),per_channel_max=d.max((0,1)).tolist())
def qualify(G,ref):
 a,t=G.run(503,797,288,288)
 receipt=dict(actual_first_page=t,conversion_options={})
 for mode in ('floor','round'):
  receipt['conversion_options'][mode]={k:errors(qfloat(z,mode),extract(r,503,797,288,288)) for k,z,r in zip(('albedo','mask','normal'),a,ref)}
 print('C43_QUAL',receipt,flush=True)
 write_json(W/'first_actual_source_comparison.json',receipt)
 for k,z in zip(('albedo','mask','normal'),a):np.save(W/f'first_{k}_f16.npy',z)
 return receipt
def physical_decode(p,parts,raw,rect,work):
 x,y,w,h=rect;r=(x,y,x+w,y+h)
 color,mask,n=raw
 f=n[:,:,:3].astype(np.float32)/127.5-1;f/=np.maximum(np.linalg.norm(f,axis=2,keepdims=True),1e-8);f[:,:,1]*=-1
 nn=cc.c.rgb8(f[:,:,:2]*.5+.5)
 c=linear(color[:,:,:3].astype(np.float32)/255);m=mask[:,:,:3].astype(np.float32)/255
 out=[]
 for i,mi in enumerate((105,106)):
  a=p[i];t=a[0]*(1-m[:,:,1:2])+a[1]*m[:,:,1:2];t=t*(1-m[:,:,2:3])+a[2]*m[:,:,2:3];t=t*(1-m[:,:,0:1])+a[3]*m[:,:,0:1]
  ph=np.concatenate([fix.group_decode(parts[2*i],work/f'numeric{mi}'),corr.unpack_scalar(parts[2*i+1],128,128,work/f'aux{mi}')[:,:,None]],axis=-1)
  out.append(np.concatenate([cc.c.rgb8(srgb(c*t)),nn,corr.grid_sample(ph,r,N,N)],axis=2))
 return out
def full(G,ref,p,parts,mode):
 result=[np.zeros((N,N,4),np.uint8) for _ in ref];rows=[]
 for y in range(0,N,256):
  a,t=G.run(0,y,N,min(256,N-y));rows.append(t)
  for dest,v in zip(result,a):dest[y:y+v.shape[0]]=qfloat(v,mode)
  print('C43_SLICE',y,t,flush=True)
 rr={k:errors(a,b) for k,a,b in zip(('albedo','mask','normal'),result,ref)}
 from PIL import Image
 for k,a in zip(('albedo','mask','normal'),result):Image.fromarray(a).save(W/f'actual_native_{k}.png',compress_level=1)
 local=[];m0=(491,797,288,288);m1=(635,941,288,288)
 for rect in (m0,m1,m0,(-16,-16,288,288),(N-125,N-117,288,288)):
  a,t=G.run(*rect);raw=[qfloat(v,mode) for v in a]
  e={k:errors(v,extract(src,*rect)) for k,v,src in zip(('albedo','mask','normal'),raw,result)}
  t['raw_parity_vs_same_full']=e
  local.append((rect,raw,t))
 # actual independently overlapping requests, both same raw and full9.
 raw0,raw1=local[0][1],local[1][1]
 cross={k:errors(a[144:,144:],b[:144,:144]) for k,a,b in zip(('albedo','mask','normal'),raw0,raw1)}
 repeated={k:errors(a,b) for k,a,b in zip(('albedo','mask','normal'),raw0,local[2][1])}
 return result,rows,rr,local,cross,repeated
def main():
 cmd=argparse.ArgumentParser();cmd.add_argument('mode',choices=['prepare','qualify','full']);cmd.add_argument('--quant',choices=['floor','round'],default='floor');q=cmd.parse_args()
 assert not (W/'actual_complete_local_receipt.json').exists(), 'Use separate OEG_C43_REPLAY directory to preserve evidence'
 b,g,p,parts,u,h,n,receipt=source();write_json(W/'source_qualification.json',receipt)
 if q.mode=='prepare':return
 ref=refraw();ok,samples=idle();assert ok,('GPU busy',samples)
 with gpu_lock('oegproc-c43-author-local-glsl',timeout_sec=5):
  ok2,samples2=idle();assert ok2,('GPU busy lock',samples2)
  info_before=gpu_data();G=GLSL(h,n,u)
  try:
   receipt.update(actual_idle_samples=samples,actual_idle_locked_samples=samples2,actual_GL=G.info,smi_before=info_before)
   if q.mode=='qualify':
    receipt['first_actual_comparison']=qualify(G,ref);write_json(W/'first_receipt.json',receipt);return
   result,rows,rr,local,cross,repeat=full(G,ref,p,parts,q.quant);receipt.update(actual_glsl_full_raw_vs_original=rr,actual_glsl_full_dispatches=rows,raw_overlapping_page_parity=cross,raw_repeated_page_parity=repeat,actual_png_quantization=q.quant)
  finally:G.close()
 # CPU numerical full output independent actual same packet, no original source bitmaps used.
 t=time.monotonic();fdir=W/'actual_scalar_decode';fdir.mkdir(exist_ok=True)
 outs=physical_decode(p,parts,result,(0,0,N,N),fdir)
 receipt['actual_nine_channel_own_vs_original']=[]
 for mi,a in zip((105,106),outs):
  old=np.load(REF/f'mat{mi}/reconstructed_u8.npy',mmap_mode='r');e=errors(a,old);f=W/f'mat{mi}_reconstructed_u8.npy';np.save(f,a)
  receipt['actual_nine_channel_own_vs_original'].append(dict(material=mi,actual_output_B=a.nbytes,sha=sha(f),code_errors=e))
 lst=[];decoded=[]
 for rect,raw,ti in local:
  oo=physical_decode(p,parts,raw,rect,fdir);ti['full9_parity_vs_same_reconstruction']=[errors(x,extract(y,*rect)) for x,y in zip(oo,outs)];lst.append(ti);decoded.append(oo)
 receipt['actual_local_dispatches']=lst
 receipt['actual_overlap9_parity']=[errors(a[144:,144:],b[:144,:144]) for a,b in zip(decoded[0],decoded[1])]
 receipt['actual_repeat9_parity']=[errors(a,b) for a,b in zip(decoded[0],decoded[2])]
 receipt['actual_CPU_paid_alias_assembly_seconds']=time.monotonic()-t
 receipt['actual_output_file_sha']={k:sha(W/f'actual_native_{k}.png') for k in ('albedo','mask','normal')}
 receipt['actual_reference_file_sha']={k:sha(REF/'actual_independent_cli'/f'decoded_{k}.png') for k in ('albedo','mask','normal')}
 write_json(W/'actual_complete_local_receipt.json',receipt)
 print('C43_COMPLETE',receipt['actual_glsl_full_raw_vs_original'],receipt['actual_nine_channel_own_vs_original'],receipt['actual_overlap9_parity'],flush=True)
if __name__=='__main__':main()
