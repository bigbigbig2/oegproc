"""Actual stock compiler extraction and release node-file parity fee audit."""
from pathlib import Path
import hashlib,json,re,zlib,struct,zstandard as zstd
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_open_topology_20261229/D_runtime_source_audit';C=W/'stock_capture_isolated'
B=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker';A=B/'author';S=A/'addons/material_maker';O=B/'portable/material_maker_1_8_windows';R=O/'nodes'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
base=json.loads((W/'actual_D_runtime_source_audit.json').read_bytes())
q=json.loads((C/'actual_author_compiler_sections.json').read_bytes());log=(C/'actual_capture.log').read_text('utf8')
assert set(q)=={'material_0','material_7','material_13','R32F_buffer_input'}
assert 'SwiftShader Device (Subzero)' in log and 'AUDIT_STOCK_SHADER_SECTIONS_CAPTURED' in log
assert sha(C/'material_maker.exe')==sha(O/'material_maker.exe')==base['actual_stock_D_native_receipt']['original_exe_sha256']
assert q['R32F_buffer_input']['output_type']=='f'
assert 'textureLod' not in q['R32F_buffer_input']['inline_code'] and 'sampler2D' not in [x['type'] for x in q['R32F_buffer_input']['uniforms']]
assert 'old_fbm_2d_value' in q['R32F_buffer_input']['inline_code'] and 'bricks_rb' in q['R32F_buffer_input']['inline_code']
assert 'textureLod(' in q['material_7']['definitions'] and 'fract(uv), 0.0).r' in q['material_7']['definitions']
assert '2048.0' in q['material_7']['inline_code']
assert [x['type'] for x in q['material_7']['uniforms']].count('sampler2D')==1
source_names=[Path(r['path']).name for r in base['actual_operator_source_closure']['source_members'] if r['path'].endswith('.mmg')]+['io_types.mmt']
parity=[];members=[]
for nm in sorted(source_names):
 f=R/nm;src=S/'nodes'/nm;iso=C/'nodes'/nm
 data=f.read_bytes()
 assert iso.read_bytes()==data and src.read_bytes().replace(b'\r\n',b'\n')==data
 parity.append(dict(name=nm,release_exact_bytes=len(data),release_exact_sha256=sha(f),local_source_revision_sha256=sha(src),local_source_normalized_LF_is_exact_release=True,isolated_release_copy_sha256=sha(iso)))
 members.append(('release/nodes/'+nm,data))
# Common shader and license from checked-out exact original author sources; original executable common loaded embedded, not extracted byte-for-byte.
for f in [S/'shader_functions.tres',A/'LICENSE.md']:members.append(('author/'+f.relative_to(A).as_posix(),f.read_bytes()))
body=bytearray(struct.pack('<8sI',b'OEGSRC02',len(members)))
for name,blob in members:
 n=name.encode();body+=struct.pack('<HI',len(n),len(blob))+n+blob
body+=struct.pack('<I',zlib.crc32(body)&0xffffffff)
archive=W/'actual_D_exact_release_node_sources_with_types.zst';archive.write_bytes(zstd.ZstdCompressor(level=19).compress(body))
assert zstd.ZstdDecompressor().decompress(archive.read_bytes())==body
capture=C/'actual_author_compiler_sections.json'
zcap=W/'actual_D_stock_emitted_sections.zst';zcap.write_bytes(zstd.ZstdCompressor(level=19).compress(capture.read_bytes()))
assert zstd.ZstdDecompressor().decompress(zcap.read_bytes())==capture.read_bytes()
entry={}
for k,x in q.items():
 entry[k]=dict(output_type=x['output_type'],actual_global_function_names=re.findall(r"// '([^']+)'",x['globals_used']),actual_global_code_B=len(x['globals_used'].encode()),actual_definition_code_B=len(x['definitions'].encode()),actual_inline_code_B=len(x['inline_code'].encode()),sampler_uniforms=[r for r in x['uniforms'] if r['type']=='sampler2D'],actual_output_value=x['output_values'],actual_uniform_count=len(x['uniforms']),actual_loop_lines=[l.strip() for l in x['globals_used'].splitlines() if 'for (' in l or 'while (' in l])
out=dict(actual_stock_compiler_sha=sha(C/'material_maker.exe'),actual_stock_compiler_sections_sha=sha(capture),actual_stock_compiler_sections_B=capture.stat().st_size,actual_stock_compiler_sections_Zstd_B=zcap.stat().st_size,actual_stock_compiler_sections_Zstd_sha=sha(zcap),actual_stock_capture_log_sha=sha(C/'actual_capture.log'),attempt1_missing_external_release_nodes_log_sha=sha(C/'attempt1_missing_release_nodes.log'),capture_wrapper_sha=sha(C/'capture.gd'),capture_runner_sha=sha(C/'capture_runner.py'),actual_backend='SwiftShader Device (Subzero), CPU only',actual_capture_entries=entry,actual_stock_node_file_parity=parity,actual_exact_release_semantic_node_sources_with_io_types_and_common_archive=dict(actual_raw_B=sum(len(v) for k,v in members),actual_headered_B=len(body),actual_zstd_B=archive.stat().st_size,actual_sha=sha(archive),note='includes exact stock release nodes and io_types.mmt, source checkout common shader_functions.tres and license; no compiled runtime. Source common not directly extracted from embedded executable.'),actual_required_full_stock_runtime_extra_release_nodes_B=sum(p.stat().st_size for p in R.rglob('*') if p.is_file()),actual_D_full_stock_tool_and_external_nodes_B=base['actual_original_tool_support_B']+sum(p.stat().st_size for p in R.rglob('*') if p.is_file()),scope='Actual stock loader and compiler emitted used shader code; native D original full export already independently measured. The capture introspects get_shader_code without running a local region. Original CLI incidental 32px export was interrupted by intended capture quit and logged data.tree null; never treated as successful raster or compared. No claim independent bounded GPU/Mip/BC or complete product runtime.' )
(W/'actual_stock_shader_capture_receipt.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print('actual capture',capture.stat().st_size,'packed',zcap.stat().st_size,'SHA',sha(capture))
print(out['actual_exact_release_semantic_node_sources_with_io_types_and_common_archive'])
print('stock external nodes',out['actual_required_full_stock_runtime_extra_release_nodes_B'],'stock all',out['actual_D_full_stock_tool_and_external_nodes_B'])
for k,x in entry.items():print(k,x)
