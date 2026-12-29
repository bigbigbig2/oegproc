"""Source-free native author graph decoder using exact original MM GLSL used branches.
Fuses original repeated author core evaluation; original normal and mip-sampled fast blur functions intact.
Mesa llvmpipe CPU only. Original Godot backend parity is measured separately where available.
"""
from pathlib import Path
import sys,os,json,re,time,math,struct,zlib
import numpy as np
import blind_encode as b
W=b.W;N=b.N
GLSL='''#version 430
layout(local_size_x=8,local_size_y=8) in;
uniform int start_y;
'''
def run(tag):
 out=W/tag;f=out/'frozen_candidate.oegblind';data=f.read_bytes();magic,n,i,l=struct.unpack_from('<8sHHI',data);assert magic==b'OEGBLIND' and n==N and zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
 raw=b.zstd.ZstdDecompressor().decompress(data[16:-4],max_output_size=l);assert len(raw)==l;d=json.loads(raw);assert not b.graph_refs(d)
 node=next(n for n in d['nodes'] if n.get('type')=='shader' and len(n['shader_model'].get('instance',''))>1000);sm=node['shader_model']
 mat=d['nodes'][0];assert mat['parameters']['size']==11 and all(mat['parameters'][k]==1 for k in ('normal','roughness','ao'))
 assert all(v['r']==v['g']==v['b']==v['a']==1 for v in mat['parameters'].values() if isinstance(v,dict) and v.get('type')=='Color')
 assert node['seed_locked'];params={f'p_{k}':float(v) for k,v in node['parameters'].items()};params['p_seed']=float(node['seed_int'])/4294967296
 subs={'name':'author','seed':'p_seed',**{k:'p_'+k for k in node['parameters']}}
 core=re.sub(r'\$\(([^)]+)\)',lambda m:subs[m.group(1)],sm['global']+'\n'+sm['instance']);assert '$' not in core
 assert sm['outputs'][0]['f']=='$(name_uv)_v.x' and sm['outputs'][1]['f']=='$(name_uv)_v.y' and sm['outputs'][2]['rgb']=='vec3(1.055*pow((0.5+0.5*$(name_uv)_v.z), 1.0/2.4)-0.055)' and sm['outputs'][4]['f']=='$(name_uv)_v.x*$(relief)*0.16'
 ctx=b.moderngl.create_standalone_context(require=430);assert 'llvmpipe' in ctx.info['GL_RENDERER'].lower();backend=dict(renderer=ctx.info['GL_RENDERER'],version=ctx.info['GL_VERSION'])
 def tex(n,c,t):return ctx.texture((n,n),c,dtype=t)
 height=tex(N,1,'f4');relief=tex(N,1,'f4');blurinput=tex(N,1,'f2');color=tex(N,4,'f2');phys=tex(N,4,'f2');normal=tex(N,4,'f2')
 near=tex(N,1,'f2');far=tex(N,1,'f2');ao=tex(N,1,'f4')
 code=GLSL+'''layout(r32f,binding=0) uniform writeonly image2D height_out;
layout(r32f,binding=1) uniform writeonly image2D rel_out;
layout(r16f,binding=2) uniform writeonly image2D blurinput_out;
layout(rgba16f,binding=3) uniform writeonly image2D color_out;
layout(rgba16f,binding=4) uniform writeonly image2D phys_out;
const float PI=3.14159265359;const float TAU=2.0*PI;
'''+ '\n'.join('uniform float '+k+';' for k in params)+'\n'+core+'''
void main(){
 ivec2 ip=ivec2(gl_GlobalInvocationID.xy)+ivec2(0,start_y);
 vec2 uv=(vec2(ip)+0.5)/2048.0;vec4 m;vec4 v=author_core(uv,m);
 imageStore(height_out,ip,vec4(v.x,0,0,1));
 imageStore(rel_out,ip,vec4(v.x*p_relief*0.16,0,0,1));
 imageStore(blurinput_out,ip,vec4(v.x,0,0,1));
 vec3 c=vec3(1.055*pow(0.5+0.5*v.z,1.0/2.4)-0.055);
 imageStore(color_out,ip,vec4(c,1));
 imageStore(phys_out,ip,vec4(v.y,'''+('v.w' if i==2079 else '0.')+''',1.,1.));
}
'''
 # Use literal original normal function and exact repeat neighboring native texel center.
 orig='\n'.join(next(x for x in json.loads(b.NORMAL.read_bytes())['nodes'] if x['name']=='edge_detect_1')['shader_model']['instance'])
 orig=orig.replace('$name','author').replace('$algo','0').replace('$in','sample_author_height')
 ncode=GLSL+'''uniform sampler2D height_buffer;
layout(rgba16f,binding=0) uniform writeonly image2D normal_out;
float sample_author_height(vec2 uv){ivec2 ip=ivec2(floor(uv*2048.0));ip=(ip%2048+2048)%2048;return texelFetch(height_buffer,ip,0).r;}
'''+orig+'''
void main(){ivec2 ip=ivec2(gl_GlobalInvocationID.xy)+ivec2(0,start_y);vec2 uv=(vec2(ip)+0.5)/2048.0;vec3 n=nm_author(uv,1.0,2048.0);imageStore(normal_out,ip,vec4(n*vec3(-1.,1.,-1.)+vec3(1.,0.,1.),1.));}
'''
 blurpath=b.MM/'author/addons/material_maker/nodes/fast_blur_shader.mmg';blursm=json.loads(blurpath.read_bytes())['shader_model']
 blurfn='\n'.join(blursm['instance']).replace('$(name)','author').replace('$in.texture','height_tex')
 assert '$' not in blurfn
 blurcode=GLSL+'''uniform sampler2D height_tex;uniform float sigma;uniform int quality;
layout(r16f,binding=0) uniform writeonly image2D blurout;
'''+blurfn+'''
void main(){ivec2 ip=ivec2(gl_GlobalInvocationID.xy)+ivec2(0,start_y);vec2 uv=(vec2(ip)+0.5)/2048.0;
vec4 v=author_blur(uv,vec2(1.)/2048.0,max(1.,floor(sigma*2048.0/2048.0)),quality);
imageStore(blurout,ip,vec4(v.r,0,0,1));}
'''
 occ=next(x for x in d['nodes'] if x['name']=='occlusion')
 expr=occ['shader_model']['outputs'][0]['f'].replace('$(strength)','strength').replace('$near($uv)','texelFetch(near_tex,ip,0).r').replace('$far($uv)','texelFetch(far_tex,ip,0).r').replace('$height($uv)','texelFetch(height_tex,ip,0).r');assert '$' not in expr
 occcode=GLSL+'''uniform sampler2D height_tex;uniform sampler2D near_tex;uniform sampler2D far_tex;uniform float strength;
layout(r32f,binding=0) uniform writeonly image2D ao_out;
void main(){ivec2 ip=ivec2(gl_GlobalInvocationID.xy)+ivec2(0,start_y);float x='''+expr+''';imageStore(ao_out,ip,vec4(x,0,0,1));}
'''
 sdir=out/'actual_original_cpu_port_sources';sdir.mkdir(exist_ok=False)
 shaderfiles={}
 for key,ss in [('core',code),('normal',ncode),('fast_blur',blurcode),('occlusion',occcode)]:
  p=sdir/f'{key}.glsl';p.write_text(ss,'utf8',newline='\n');shaderfiles[key]=b.sha(p)
 stages=[]
 def dispatch(code,configure,label):
  t=time.perf_counter();p=ctx.compute_shader(code);configure(p)
  for y in range(0,N,128):
   p['start_y'].value=y;p.run(group_x=N//8,group_y=128//8);ctx.memory_barrier()
  ctx.finish();p.release();stages.append(dict(stage=label,seconds=time.perf_counter()-t));print(tag,label,stages[-1]['seconds'],flush=True)
 def cconf(p):
  for j,x in enumerate((height,relief,blurinput,color,phys)):x.bind_to_image(j,read=False,write=True)
  for k,v in params.items():
   if k in p:p[k].value=v
 dispatch(code,cconf,'complete_original_shader_core_fused')
 def nconf(p):relief.use(0);p['height_buffer'].value=0;normal.bind_to_image(0,read=False,write=True)
 dispatch(ncode,nconf,'original_native_normal_map2_sobel')
 blurinput.repeat_x=True;blurinput.repeat_y=True;blurinput.build_mipmaps();blurinput.filter=(b.moderngl.LINEAR_MIPMAP_LINEAR,b.moderngl.LINEAR)
 for nm,dst in [('blur_near',near),('blur_far',far)]:
  p0=next(x for x in d['nodes'] if x['name']==nm)['parameters'];assert p0['param0']==11 and p0['param3']==1
  def conf(p):
   blurinput.use(0);p['height_tex'].value=0;p['sigma'].value=float(p0['param1']);p['quality'].value=int(p0['param2']);dst.bind_to_image(0,read=False,write=True)
  dispatch(blurcode,conf,nm+'_literal_original_fast_blur')
 def oconf(p):
  for j,(n,t) in enumerate((('height_tex',height),('near_tex',near),('far_tex',far))):t.use(j);p[n].value=j
  p['strength'].value=float(occ['parameters']['strength']);ao.bind_to_image(0,read=False,write=True)
 dispatch(occcode,oconf,'literal_original_occlusion')
 def rd(t,channels,dtype):return np.frombuffer(t.read(alignment=1),dtype).reshape(N,N,channels).astype('f4')
 c=np.floor(np.clip(rd(color,4,'f2'),0,1)*255)/255
 n=np.floor(np.clip(rd(normal,4,'f2'),0,1)*255)/127.5-1;n=n[:,:,:3];n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-8)
 ph=rd(phys,4,'f2');a=rd(ao,1,'f4')[:,:,0]
 q=dict(albedo=c[:,:,:3],nx=n[:,:,0],ny=-n[:,:,1],rough=ph[:,:,0],metal=ph[:,:,1],ao=a,aux=c[:,:,3])
 for t in (height,relief,blurinput,color,phys,normal,near,far,ao):t.release()
 ctx.release()
 np.savez(out/'cpu_port_native_nine.npz',**q)
 b.write_json(out/'cpu_port_decode_receipt.json',dict(actual_packet_sha=b.sha(f),actual_original_full_graph_code_sha=b.sha_bytes(raw) if hasattr(b,'sha_bytes') else __import__('hashlib').sha256(raw).hexdigest(),source_free=True,native_output_sha=b.sha(out/'cpu_port_native_nine.npz'),actual_native_shape=[N,N,9],actual_original_fast_blur_source_sha=b.sha(blurpath),actual_original_normal_source_sha=b.sha(b.NORMAL),actual_compiled_wrappers_sha=shaderfiles,actual_software_backend=backend,stages=stages,scope='Original author shader and actual graph-connected blur/Sobel/AO source faithfully executed, fused core, same native grid. CPU OpenGL backend, half float export conventions; original Godot CPU Vulkan cross-backend parity separate; no exact whole-Godot or GPU product certification.'))
 print('CPU_PORT_NATIVE',tag,flush=True)
if __name__=='__main__':run(sys.argv[1])
