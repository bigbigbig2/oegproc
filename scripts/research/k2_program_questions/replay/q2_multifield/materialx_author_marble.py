import argparse,os,pathlib,json,hashlib,time,struct,zlib,xml.etree.ElementTree as ET
import numpy as np,zstandard as zstd,MaterialX as mx,MaterialX.PyMaterialXGenShader as gs,MaterialX.PyMaterialXGenGlsl as gg,moderngl
ROOT=pathlib.Path(__file__).resolve().parent
N=512
def sha(b):return hashlib.sha256(b).hexdigest()
def gen(raw,out):
 t=time.perf_counter()
 doc=mx.createDocument(); mx.readFromXmlString(doc,raw.decode('utf8'))
 sp=mx.getDefaultDataSearchPath();lib=mx.createDocument();mx.loadLibraries(mx.getDefaultDataLibraryFolders(),sp,lib);doc.setDataLibrary(lib)
 valid,msg=doc.validate();assert valid,msg
 xml=ET.fromstring(raw)
 assert not [e.attrib for e in xml.iter() if e.get('type')=='filename' or e.tag.endswith('include') or e.tag in ('image','tiledimage','hextiledimage','triplanarprojection')]
 graph=doc.getNodeGraph('NG_marble1'); surf=doc.getNode('SR_marble1');nd=surf.getNodeDef()
 field=surf.getInput('base_color');assert field.getNodeGraphString()==graph.getName() and field.getOutputString()=='out'
 def exact(name):
  i=surf.getInput(name)
  if i is None:i=nd.getActiveInput(name)
  return i.getValueString(),i.getDefaultGeomPropString()
 assert exact('base')==('1','') and float(exact('metalness')[0])==0 and float(exact('specular_roughness')[0])==.1
 assert exact('normal')==('','Nworld') and exact('opacity')[0]=='1, 1, 1'
 assert float(exact('subsurface')[0])==.4
 g=gg.GlslShaderGenerator.create();con=gs.GenContext(g);con.registerSourceCodeSearchPath(sp);g.registerTypeDefs(doc)
 sh=g.generate('marble_color',graph.getOutput('out'),con)
 vs=sh.getSourceCode(gs.VERTEX_STAGE);fs=sh.getSourceCode(gs.PIXEL_STAGE);assert 'sampler2D' not in fs and 'sampler3D' not in fs and 'samplerCube' not in fs
 (out/'author_generated.vert').write_text(vs);(out/'author_generated.frag').write_text(fs)
 t_gen=time.perf_counter()-t;t0=time.perf_counter()
 c=moderngl.create_standalone_context(backend='egl',require=430);assert 'llvmpipe' in c.info['GL_RENDERER'].lower();info=dict(vendor=c.info['GL_VENDOR'],renderer=c.info['GL_RENDERER'],version=c.info['GL_VERSION'])
 p=c.program(vertex_shader=vs,fragment_shader=fs)
 vertices=np.asarray([[-1,-1,0],[1,-1,0],[-1,1,0],[1,1,0]],dtype=np.float32)
 b=c.buffer(vertices.tobytes());vao=c.vertex_array(p,[(b,'3f','i_position')]);tex=c.texture((N,N),4,dtype='f4');fbo=c.framebuffer(color_attachments=[tex]);fbo.use();c.viewport=(0,0,N,N);c.clear(0,0,0,0);vao.render(mode=moderngl.TRIANGLE_STRIP);c.finish()
 arr=np.frombuffer(tex.read(alignment=1),np.float32).reshape(N,N,4)[::-1].copy();assert np.isfinite(arr).all() and np.all(arr[:,:,3]==1) and arr[:,:,:3].std()>.05
 t_gl=time.perf_counter()-t0
 # Source explicit material fields on planar Nworld=(0,0,1), T=(1,0,0), B=(0,1,0).
 # These are raw linear graph fields, not rendered BRDF. AO is not a StandardSurface parameter; neutral AO/Aux are integration defaults only.
 packed=np.empty((N,N,9),dtype=np.float32);packed[:,:,:3]=arr[:,:,:3];packed[:,:,3:5]=0;packed[:,:,5]=.1;packed[:,:,6]=0;packed[:,:,7:]=1
 np.save(out/'raw_author_graph_basecolor_linear.npy',arr[:,:,:3]);np.save(out/'physical9_projection.npy',packed)
 np.save(out/'source_subsurface_color_linear.npy',arr[:,:,:3]);np.save(out/'source_subsurface_weight.npy',np.full((N,N),.4,np.float32))
 from PIL import Image
 srgb=np.where(arr[:,:,:3]<=.0031308,arr[:,:,:3]*12.92,1.055*np.maximum(arr[:,:,:3],0)**(1/2.4)-.055)
 Image.fromarray(np.round(np.clip(srgb,0,1)*255).astype('uint8')).save(out/'basecolor_srgb.png')
 fbo.release();tex.release();vao.release();b.release();p.release();c.release()
 receipt=dict(resolution=[N,N],input_source_sha=sha(raw),gpu=info,source_graph='NG_marble1/out',source_fields={k:exact(k) for k in ['base','base_color','normal','metalness','specular_roughness','opacity','subsurface','specular_IOR']},coordinates='plane object position (-1,-1,0)..(1,1,0), identity matrices, pixel centers; output row 0 = top',output9='linear RGB, tangent normal XY on explicit plane, roughness, metalness, integration AO=1, Aux=1 (opacity also 1); subsurface=0.4 outside nine channels, preserve separately; not full equivalent BRDF',no_texture_dependencies=True,gen_seconds=t_gen,context_compile_draw_read_seconds=t_gl,field_array_sha=sha(packed.tobytes()),range_min=packed.min(axis=(0,1)).tolist(),range_max=packed.max(axis=(0,1)).tolist(),std=packed.std(axis=(0,1)).tolist(),files={x.name:dict(bytes=x.stat().st_size,sha256=sha(x.read_bytes())) for x in out.iterdir() if x.is_file()})
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
def main():
 a=argparse.ArgumentParser();a.add_argument('--source');a.add_argument('--packet');a.add_argument('--out',required=True);args=a.parse_args();out=pathlib.Path(args.out);out.mkdir()
 if args.source:
  raw=pathlib.Path(args.source).read_bytes();body=zstd.ZstdCompressor(level=12).compress(raw);packet=struct.pack('<8sHHII',b'OEGMX01\0',N,N,len(raw),len(body))+body;packet+=struct.pack('<I',zlib.crc32(packet));(out/'actual.oegmx').write_bytes(packet)
 else:
  packet=pathlib.Path(args.packet).read_bytes();magic,w,h,rawlen,clen=struct.unpack('<8sHHII',packet[:20]);assert magic==b'OEGMX01\0' and w==h==N and len(packet)==24+clen and zlib.crc32(packet[:-4])==struct.unpack('<I',packet[-4:])[0];raw=zstd.ZstdDecompressor().decompress(packet[20:-4],max_output_size=rawlen);assert len(raw)==rawlen
 gen(raw,out)
if __name__=='__main__':main()

