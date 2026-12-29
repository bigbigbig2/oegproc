"""Independent post-reveal audit of exact frozen D source dependencies and real paid source archive. No decoder claim."""
from pathlib import Path
import json,hashlib,subprocess,struct,zlib,zstandard as zstd
ROOT=Path(r'D:\oegproc')
W=ROOT/'artifacts/tmp_probes/k2_open_topology_20261229/D_runtime_source_audit'
D=W.parent/'blind_D'
B=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
A=B/'author';M=A/'addons/material_maker';N=M/'nodes'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def meta(p,base):
 return dict(path=p.relative_to(base).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
packet=D/'actual_program.otg';bb=packet.read_bytes()
assert bb[:4]==b'OTG1'
raw=zstd.ZstdDecompressor().decompress(bb[12:])
assert len(raw)==int.from_bytes(bb[4:8],'little') and zlib.crc32(raw)&0xffffffff==int.from_bytes(bb[8:12],'little')
d=json.loads(raw)
assert len(d['nodes'])==7 and len(d['connections'])==8
freeze=json.loads((D/'candidate_frozen_manifest.json').read_bytes());assert sha(packet)==freeze['packet_sha256']
Q={q['type']:q for q in d['nodes']}
closure=set();notes={}
builtin_types={'remote','ios','graph','shader','switch','buffer','material_export'}
def traverse(q,owner):
 for nm in q.get('shader_model',{}).get('includes',[]):
  deps(nm+'.mmg')
 for n in q.get('nodes',[]):
  if n['type'] not in builtin_types:deps(n['type']+'.mmg')
  traverse(n,owner)
def deps(n):
 if n in closure:return
 closure.add(n);f=N/n;j=json.loads(f.read_bytes())
 notes[n]=dict(type=j['type'],includes=j.get('shader_model',{}).get('includes',[]),nested_operator_types=[x['type'] for x in j.get('nodes',[])],outputs=j.get('shader_model',{}).get('outputs',[]))
 traverse(j,n)
for typ in Q:deps(typ+'.mmg')
source_files=[N/n for n in sorted(closure)]+[M/'shader_functions.tres',A/'LICENSE.md']
# Real portable research-only source byte archive with raw source filenames, sizes, CRC plus compressed raw archive.
# This counts literal full author operator source, not a compiled runtime or bytecode package.
def bundle(files,name,base):
 files=sorted(set(files));body=bytearray(struct.pack('<8sI',b'OEGSRC01',len(files)))
 rows=[]
 for p in files:
  name_utf=p.relative_to(base).as_posix().encode('utf8');q=p.read_bytes()
  row=meta(p,base);rows.append(row)
  body+=struct.pack('<HI',len(name_utf),len(q))+name_utf+q
 body+=struct.pack('<I',zlib.crc32(body)&0xffffffff)
 out=W/name;out.write_bytes(zstd.ZstdCompressor(level=19).compress(body));assert zstd.ZstdDecompressor().decompress(out.read_bytes())==body
 return dict(actual_raw_source_B=sum(x['bytes'] for x in rows),archive_raw_with_paths_lengths_crc_B=len(body),actual_zstd_archive_B=out.stat().st_size,archive_sha256=sha(out),source_members=rows)
source_receipt=bundle(source_files,'actual_D_full_original_operator_sources.zst',A)
# Real count of broader original node corpus and compiler source, explicitly not selective transitive executable closure.
# .uid/editor resources in engine retained; no Godot binary or wrappers counted here.
all_nodes=list(N.rglob('*.mmg'))+[M/'shader_functions.tres',A/'LICENSE.md']
all_engine=[p for p in (M/'engine').rglob('*') if p.is_file()]+[p for p in (M/'types').rglob('*') if p.is_file()]+[M/'shader_functions.tres',A/'LICENSE.md']
all_nodes_receipt=bundle(all_nodes,'actual_original_node_corpus.zst',A)
all_engine_receipt=bundle(all_engine,'actual_original_engine_and_types_source.zst',A)
# Identify exact code-semantic source paths for local execution audit, not a complete independent engine implementation.
engine_paths=('engine/loader.gd','engine/nodes/gen_shader.gd','engine/nodes/gen_base.gd','engine/nodes/gen_graph.gd','engine/nodes/gen_context.gd','engine/nodes/gen_material.gd','engine/nodes/gen_texture.gd','engine/nodes/gen_buffer.gd','engine/nodes/gen_switch.gd','engine/nodes/gen_ios.gd','engine/nodes/gen_remote.gd','engine/io_types.gd','engine/pipeline/compute_shader.gd','engine/pipeline/pipeline.gd','engine/pipeline/texture.gd','engine/nodes/buffer_compute.tres','engine/multi_renderer.gd','engine/dependencies.gd','engine/preprocessor.gd','engine/text_resource.gd','engine/shader_base.gd','engine/shader_compute.gd')
relevant=[meta(M/p,A) for p in engine_paths]
grad=[meta(p,A) for p in (M/'types').rglob('gradient.gd')];relevant+=grad
tool=B/'portable/material_maker_1_8_windows'
swift=Path(r'C:\Program Files\Google\Chrome\Application\159.0.8154.113')
tool_files=[meta(p,tool) for p in (tool/'material_maker.exe',tool/'c35_wait_device.gd',tool/'override.cfg')]
swift_files=[meta(p,swift) for p in (swift/'vk_swiftshader_icd.json',swift/'vk_swiftshader.dll',swift/'vulkan-1.dll')]
source_material=json.loads((N/'material.mmg').read_text('utf8'))
normal=json.loads((N/'normal_map2.mmg').read_text('utf8'))
normal_buffer=next(n['parameters'] for n in normal['nodes'] if n['name']=='buffer_2')
assert normal_buffer['f32'] and normal_buffer['filter'] and not normal_buffer['mipmap']
out=dict(actual_D_packet=meta(packet,D),actual_D_json_raw_B=len(raw),actual_D_json_crc32=zlib.crc32(raw)&0xffffffff,actual_D_bpp=8*len(bb)/2048**2,actual_D_frozen_graph=Q,actual_D_edges=d['connections'],actual_original_source_git_commit=subprocess.check_output(['git','-C',str(A),'rev-parse','HEAD'],text=True).strip(),actual_original_source_git_status=subprocess.check_output(['git','-C',str(A),'status','--porcelain','--untracked-files=no'],text=True).strip(),actual_operator_source_closure=source_receipt,actual_node_source_metadata=notes,source_corpus=all_nodes_receipt,engine_and_types_source=all_engine_receipt,actual_relevant_engine_source_files=relevant,actual_relevant_engine_source_B=sum(x['bytes'] for x in relevant),actual_original_executable_support_files=tool_files,actual_original_tool_support_B=sum(x['bytes'] for x in tool_files),actual_CPUSwiftShader_tool_files=swift_files,actual_CPU_backend_file_bytes=sum(x['bytes'] for x in swift_files),actual_stock_D_native_receipt=freeze['native'],actual_normal_graph_inner_buffer_params=normal_buffer,actual_blender_export_profile=source_material['shader_model']['exports']['Blender'],locality_analysis=dict(bricks3='Running Bond rb, pointwise procedural height, defaults 1.0 for mortar/bevel/round maps',fbm2='Value noise, five fixed octaves, folds=0, no arbitrary source textures; pointwise periodic coordinates',blend2='Normal blend amount0.15, generic_size1, exactly two inputs and alpha default1; pointwise',rough='invert exact original rgba formula, then scalar conversion',color='two-point gradient interpolation1; original gradient code generation remains part of compiler',normal='Stock graph uses nested buffer2 R32F filter=true mipmap=false size11, ensure_greyscale, switch source1 and Sobel algo0 with 8 offsets exactly one native texel. Original gen_texture.gd uses textureLod(...,0.0) and fract(u,v), original pipeline sampler linear/repeat. Independent local implementation needs evaluate original analytic height over requested region+1 texel halo, preserving R32F precision and textureLod semantics. No whole-scene mathematical dependence but original engine allocates whole image. If matching arbitrary non-native-center samples, account extra linear footprint appropriately.',material='Stock Blender output0 albedo RGBA, output13 roughness, output7 normal flip, only connected exports; source benchmark fills AO=1,metal=0,Aux=alpha.',native_full_height_R32F_bytes=2048**2*4,analytical_local_288_halo_height_R32F_bytes=290**2*4,analytical_local_288_nine_u8_output_bytes=288**2*9,analytical_local_288_nine_f32_output_bytes=288**2*9*4,source_specific_program_and_only_this_library_bytes=len(bb)+source_receipt['actual_zstd_archive_B'],fixed_global_budget_B=4*1024**2,scope='Native-coordinate dependency estimate, not measured runtime/memory, not current production page layout, not GPU/Mip/BC certification'),decision='Stock original graph compiler and tiling feasibility must be distinguished. Already measured full stock CPU decode, actual source-only reusable closure byte archive; bounded local execution plausible for these limited exact nodes, not actually executed locally and not general DAG runtime. Full stock tool dependency cannot count under fixed 4MiB global budget. Static library source archive under budget does not prove product compiled package size/performance. No code rewrite or production changes.')
(W/'actual_D_runtime_source_audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print('packet',out['actual_D_packet'])
for k in ('actual_operator_source_closure','source_corpus','engine_and_types_source'):
 x=out[k];print(k,{j:v for j,v in x.items() if j!='source_members'},'member count',len(x['source_members']))
print('actual source closure',sorted(closure));print('tool',out['actual_original_tool_support_B'],'CPU backend',out['actual_CPU_backend_file_bytes'],'D+closure',out['locality_analysis']['source_specific_program_and_only_this_library_bytes'])
