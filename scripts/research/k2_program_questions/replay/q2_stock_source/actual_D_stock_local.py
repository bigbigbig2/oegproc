"""Actual stock-compiled DAG source local execution qualification; node expressions untouched.
Only mechanical native pixel origin, buffer target size, and native texel-center sampler address remap.
Mesa llvmpipe CPU-only, no GPU/BC/Mip/production certification.
"""
from pathlib import Path
import os,sys,json,hashlib,struct,zlib,ast,re,time,math
ROOT=Path(r'D:\oegproc')
W=ROOT/'artifacts/tmp_probes/k2_open_topology_20261229/D_runtime_source_audit/local_cpu_qualification';W.mkdir(exist_ok=True)
AUD=W.parent;D=AUD.parent/'blind_D';CAP=AUD/'stock_capture_isolated/actual_author_compiler_sections.json'
MM=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker/author'
MESA=ROOT/'artifacts/tmp_probes/k2_blind_program_20261229/encoder/mesa_cpu'
DEP=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C43_bark_local_glsl/deps'
os.environ.update(GALLIUM_DRIVER='llvmpipe',LIBGL_ALWAYS_SOFTWARE='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',GLCONTEXT_WIN_LIBGL=str(MESA/'opengl32.dll'))
sys.path.insert(0,str(DEP))
import numpy as np,zstandard as zstd,moderngl
N=2048
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def js(p,d):p.write_text(json.dumps(d,indent=2),encoding='utf8')
assert sha(CAP)=='c6bccccff2641157665ac9d618eaeee31495a0589c9e78267854d42a80bd22e2'
receipt=json.loads((AUD/'actual_stock_shader_capture_receipt.json').read_bytes())
assert receipt['actual_stock_compiler_sections_sha']==sha(CAP)
raw=(D/'actual_program.otg').read_bytes()
assert sha(D/'actual_program.otg')=='1c9e8c69375baa0d98494fa60636a1538d3f8f11e8d6d19140c78b027d212667'
assert raw[:4]==b'OTG1'
g=zstd.ZstdDecompressor().decompress(raw[12:]);assert len(g)==int.from_bytes(raw[4:8],'little') and zlib.crc32(g)&0xffffffff==int.from_bytes(raw[8:12],'little')
graph=json.loads(g);assert len(graph['nodes'])==7 and len(graph['connections'])==8
Q=json.loads(CAP.read_bytes())
common_file=MM/'addons/material_maker/shader_functions.tres'
common=common_file.read_text('utf8').split('\ntext = "',1)[1].rsplit('"',1)[0]
assert not '\\' in common
# The source emitter's actual functions, definitions, and inline code are retained verbatim.
header="""#version 430
layout(local_size_x=8,local_size_y=8) in;
uniform ivec2 oeg_target_size;
uniform ivec2 oeg_native_origin;
uniform int oeg_dispatch_y;
const float PI = 3.14159265359;
const float TAU = 2.0*PI;
"""
def build(key,local=False):
 d=Q[key];definition=d['definitions'];suffix=''
 if key=='material_7' and local:
  sampler=next(a['name'] for a in d['uniforms'] if a['type']=='sampler2D')
  expression='textureLod('+sampler+', fract(uv), 0.0).r'
  # At native texel centers with N=2048 (power of two) and integer +/-1/N Sobel offsets, the source linear repeat LOD0 is mathematically an exact single native texel.
  # Region's 290x290 texture stores wrapped source centers, indexed relative to its wrapped halo origin. No algorithm rewrite.
  replacement='texelFetch('+sampler+', (ivec2(floor(fract(uv)*2048.0)) - oeg_halo_origin + ivec2(2048)) % 2048, 0).r'
  assert definition.count(expression)==1;definition=definition.replace(expression,replacement)
  suffix='uniform ivec2 oeg_halo_origin;\n'
 fmt='r32f' if key=='R32F_buffer_input' else 'rgba16f'
 declarations='\n'.join('uniform '+u['type']+' '+u['name']+(('['+str(u['size'])+']') if u['size'] else '')+';' for u in d['uniforms'])
 # Stock buffer_compute.tres uv=(global invocation+0.5)/native resolution; only the destination region's native coordinate origin differs.
 # Native periodic repeat semantics are applied before evaluating the original analytic height/color/rough at the original global coordinate.
 wrapper="""\nvoid main(){
 ivec2 ip=ivec2(gl_GlobalInvocationID.xy)+ivec2(0,oeg_dispatch_y);
 if (any(greaterThanEqual(ip,oeg_target_size))) return;
 ivec2 native_ip=((ip+oeg_native_origin)%2048+2048)%2048;
 vec2 uv=(vec2(native_ip)+0.5)/2048.0;
 float _seed_variation_=0.0;
 vec4 _controlled_variation_=vec4(0.0);
"""
 return header+'layout('+fmt+',binding=0) uniform writeonly image2D oeg_result;\n'+suffix+declarations+'\n'+common+'\n'+d['globals_used']+'\n'+definition+wrapper+d['inline_code']+'\nimageStore(oeg_result,ip,'+d['output_values']['rgba']+');\n}\n'
keys=['R32F_buffer_input','material_0','material_13','material_7']
sources={k:build(k) for k in keys};sources['material_7_local']=build('material_7',True)
for k,v in sources.items():(W/(k+'.glsl')).write_text(v,'utf8',newline='\n')
ctx=moderngl.create_standalone_context(require=430)
backend={'renderer':ctx.info['GL_RENDERER'],'version':ctx.info['GL_VERSION'],'vendor':ctx.info['GL_VENDOR']}
assert 'llvmpipe' in backend['renderer'].lower(),backend
print('CPU_ONLY',backend,flush=True)
programs={};compile_s={}
for k,v in sources.items():
 start=time.perf_counter();p=ctx.compute_shader(v);programs[k]=p
 q=Q['material_7' if k=='material_7_local' else k]
 for u in q['uniforms']:
  nm=u['name']
  if nm not in p:continue
  if u['type']=='sampler2D':p[nm].value=0;continue
  a=ast.literal_eval(u['value_text'])
  if u['size']:
   p[nm].write(np.asarray(a,dtype='f4').tobytes())
  else:p[nm].value=a
 compile_s[k]=time.perf_counter()-start
 print('COMPILED',k,compile_s[k],flush=True)
timings=[]
def tex(w,h,key):return ctx.texture((w,h),1 if key=='R32F_buffer_input' else 4,dtype='f4' if key=='R32F_buffer_input' else 'f2')
def run(k,dst,x,y,w,h,height=None,halo=None,tag=''):
 p=programs[k];p['oeg_target_size'].value=(w,h);p['oeg_native_origin'].value=(x,y)
 if k=='material_7_local':p['oeg_halo_origin'].value=halo
 if height is not None:
  height.repeat_x=True;height.repeat_y=True;height.filter=(moderngl.LINEAR,moderngl.LINEAR);height.use(0)
 dst.bind_to_image(0,read=False,write=True)
 start=time.perf_counter()
 # Chunk origin is explicit and divisible by workgroup size except final padded row guarded by bound check.
 for yy in range(0,h,128):
  p['oeg_dispatch_y'].value=yy;p.run(group_x=(w+7)//8,group_y=(min(128,h-yy)+7)//8);ctx.memory_barrier()
 ctx.finish();elapsed=time.perf_counter()-start
 timings.append(dict(label=tag,stage=k,dims=[w,h],origin=[x,y],dispatch_and_finish_sec=elapsed));print('EXEC',tag,k,w,h,elapsed,flush=True)
def read(t,w,h,key):return np.frombuffer(t.read(alignment=1),dtype='<f4' if key=='R32F_buffer_input' else '<f2').reshape(h,w,1 if key=='R32F_buffer_input' else 4).copy()
def decode_region(x,y,w,h,label,full=False):
 hx,hy,hw,hh=(0,0,N,N) if full else (x-1,y-1,w+2,h+2)
 ht=tex(hw,hh,'R32F_buffer_input');run('R32F_buffer_input',ht,hx,hy,hw,hh,tag=label)
 out={'height':read(ht,hw,hh,'R32F_buffer_input')}
 for k,f in [('material_0','color'),('material_13','rough'),('material_7','normal')]:
  t=tex(w,h,k);local=k=='material_7' and not full
  run(k+'_local' if local else k,t,x,y,w,h,height=ht if k=='material_7' else None,halo=(hx%N,hy%N) if local else None,tag=label)
  out[f]=read(t,w,h,k);t.release()
 ht.release()
 return out
# First use independent local regions only, then a true full native stock-expression reference with original textureLod unmodified.
regions=[('interior',321,557),('repeat',321,557),('overlap',487,701),('wrap_neg',-17,-23),('wrap_pos',N-125,N-117)]
local={}
for lab,x,y in regions:
 local[lab]=decode_region(x,y,288,288,lab)
 np.savez(W/(lab+'_raw.npz'),**local[lab])
full=decode_region(0,0,N,N,'full_native_reference',True)
np.savez(W/'actual_same_backend_full_native_raw.npz',**full)
def extract(f,x,y,w,h):return f[np.ix_(np.arange(y,y+h)%N,np.arange(x,x+w)%N)]
def diff(a,b):
 e=np.abs(a.astype('f4')-b.astype('f4'));return dict(shape=list(a.shape),different=int(np.count_nonzero(e)),max_abs=float(e.max()),MAE=float(e.mean()),exact=bool(np.array_equal(a,b)))
rows=[]
for lab,x,y in regions:
 comp={}
 for f in full:
  a=local[lab][f]
  if f=='height':b=extract(full[f],x-1,y-1,290,290)
  else:b=extract(full[f],x,y,288,288)
  comp[f]=diff(a,b)
 rows.append(dict(label=lab,origin=[x,y],raw_same_backend_full_vs_local=comp))
print('LOCAL_PARITY',json.dumps(rows),flush=True)
repeat={k:diff(local['interior'][k],local['repeat'][k]) for k in full}
inter,ov=local['interior'],local['overlap'];dx,dy=487-321,701-557
overlap={k:diff(inter[k][dy:,dx:],ov[k][:-dy,:-dx]) for k in full}
# Actual original Godot half-float export conversion control: stock PNG converts clamped half to uint8 by floor (prior tested same backend C42).
def canonical(m):
 co=np.floor(np.clip(m['color'].astype('f4'),0,1)*255).astype('u1')
 no=np.floor(np.clip(m['normal'].astype('f4'),0,1)*255).astype('u1')[:,:,:3]
 n=no.astype('f4')/127.5-1;n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-8)
 r=np.clip(m['rough'][:,:,0].astype('f4'),0,1)
 return dict(albedo=co[:,:,:3].astype('f4')/255,nx=n[:,:,0],ny=-n[:,:,1],rough=r,metal=np.zeros_like(r),ao=np.ones_like(r),aux=co[:,:,3].astype('f4')/255)
z=canonical(full)
np.savez(W/'actual_same_backend_native_nine.npz',**z)
stockfile=D/'actual_decoded_2048.npz'
assert sha(stockfile)==json.loads((D/'candidate_frozen_manifest.json').read_bytes())['actual_native_reconstruction_sha256']
with np.load(stockfile) as stock:
 cross={k:diff(v,stock[k]) for k,v in z.items()}
 print('CROSS_BACKEND',json.dumps(cross),flush=True)
 # Check pointwise data output differences attributable to runtime/export, not assume code bit-identical.
 for f in ('albedo','nx','ny','rough','metal','ao','aux'):
  assert np.all(np.isfinite(z[f]))
canonical_local=[]
for lab,x,y in regions:
 p=canonical(local[lab]);comp={k:diff(v,extract(z[k],x,y,288,288)) for k,v in p.items()};canonical_local.append(dict(label=lab,canonical_nine_vs_full=comp))
 # Explicit actual raw source-independent native outputs persisted per region.
 np.savez(W/(lab+'_canonical_nine.npz'),**p)
ctx.release()
out=dict(actual_packet_sha=sha(D/'actual_program.otg'),actual_original_native_stock_sha=sha(stockfile),actual_stock_capture_sha=sha(CAP),actual_common_source_sha=sha(common_file),actual_CPU_Mesa_dll_sha=sha(MESA/'opengl32.dll'),CPU_backend=backend,software_compile_seconds=compile_s,actual_wrapper_files={k:dict(bytes=(W/(k+'.glsl')).stat().st_size,sha256=sha(W/(k+'.glsl'))) for k in sources},actual_source_free_generated_native_raw_sha=sha(W/'actual_same_backend_full_native_raw.npz'),actual_source_free_generated_native_nine_sha=sha(W/'actual_same_backend_native_nine.npz'),actual_local_raw_rows=rows,actual_local_canonical_nine=canonical_local,actual_same_region_repeat=repeat,actual_intersection_overlap=overlap,actual_stock_Godot_cross_backend=cross,actual_dispatch_measurements_seconds=timings,actual_local_memory_layout_B=dict(height_290x290_R32F=290**2*4,one_288_RGBA16F_output=288**2*8,simultaneous_active_GL_texture_explicit_bytes=290**2*4+288**2*8,all_raw_output_fields_if_retained=3*288**2*8+290**2*4,canonical_288_9u8_output=288**2*9,scope='Explicit actual local GL allocation sizes from real texture formats/dimensions, CPU readback arrays separately retained for audit; excludes driver/workgroups/compiler/context/host caches, not production transient certification.'),scope='Actual stock compiler output and original author common GLSL used without rewriting operators. Mechanical region coordinate and exact native center LOD0 remap only. Independent local and native full reference, same Mesa software backend; original stock SwiftShader native comparison separate. Original source packet/compiled sections fixed; no source texture accessed during local decode. No target GPU, BC, Mip, ABI or complete general graph-runtime certification.')
js(W/'actual_local_runtime_receipt.json',out)
print('QUALIFICATION_SHA',sha(W/'actual_local_runtime_receipt.json'),flush=True)
