"""Blender native Cycles bake bridge for the author's emitted ShaderAgent graph.

No texture synthesis implementation. Given the compiler-emitted material code,
Blender evaluates all original procedural shader nodes in its actual renderer.
Coordinates remain source-independent plane object-space; bake outputs are IO.
"""
from pathlib import Path
import argparse,json,sys,time,runpy
import bpy
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('program');p.add_argument('out');p.add_argument('native',type=int);p.add_argument('--region',nargs=4,type=int);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    n=a.native;x0,y0,w,h=a.region or (0,0,n,n)
    if not(0<=x0<x0+w<=n and 0<=y0<y0+h<=n):raise ValueError('Out-of-domain requested region')
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    # This exact source-independent coordinate convention is identical for a full bake and a subregion.
    xl=2*x0/n-1;xh=2*(x0+w)/n-1;yh=1-2*y0/n;yl=1-2*(y0+h)/n
    mesh=bpy.data.meshes.new('OEGNativePlane');mesh.from_pydata([(xl,yl,0),(xh,yl,0),(xh,yh,0),(xl,yh,0)],[],[(0,1,2,3)]);mesh.update()
    uv=mesh.uv_layers.new(name='UVMap')
    for i,v in enumerate([(0,0),(1,0),(1,1),(0,1)]):uv.data[i].uv=v
    obj=bpy.data.objects.new('OEGNativePlane',mesh);bpy.context.collection.objects.link(obj);obj.select_set(True);bpy.context.view_layer.objects.active=obj
    # Only exact output of pinned source ShaderGraphParser.to_bpy, not arbitrary source code.
    ns=runpy.run_path(a.program,run_name='shaderagent_compiled');mat=ns['create_material']();obj.data.materials.append(mat)
    nodes=mat.node_tree.nodes;links=mat.node_tree.links
    bs=[x for x in nodes if x.bl_idname=='ShaderNodeBsdfPrincipled'];outputs=[x for x in nodes if x.bl_idname=='ShaderNodeOutputMaterial']
    if len(bs)!=1 or len(outputs)!=1:raise RuntimeError('Canonical material expects one Principled and Output')
    bs=bs[0];output=outputs[0];surface=output.inputs['Surface']
    if len(surface.links)!=1 or surface.links[0].from_node!=bs or output.inputs['Displacement'].is_linked:raise RuntimeError('Material not directly representable in canonical PBR outputs')
    orig=surface.links[0].from_socket
    # No hidden file/reference or image. Confirm actual compiled topology.
    if any(x.bl_idname in {'ShaderNodeTexImage','ShaderNodeTexEnvironment','ShaderNodeScript','ShaderNodeGroup'} for x in nodes):raise RuntimeError('External image/script/group nodes prohibited')
    scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.samples=4;scene.cycles.use_denoising=False
    scene.render.threads_mode='FIXED';scene.render.threads=a.threads;scene.render.bake.margin=0;scene.render.bake.use_clear=True
    scene.render.bake.normal_space='TANGENT';scene.render.bake.normal_r='POS_X';scene.render.bake.normal_g='POS_Y';scene.render.bake.normal_b='POS_Z'
    scene.cycles.device='CPU'
    if a.device=='cuda':
        prefs=bpy.context.preferences.addons['cycles'].preferences;prefs.compute_device_type='CUDA';prefs.get_devices()
        chosen=[]
        for d in prefs.devices:
            d.use=d.type=='CUDA' and '5060' in d.name
            if d.use:chosen.append(d.name)
        if not chosen:raise RuntimeError('Authorized RTX5060 CUDA device unavailable to Blender')
        scene.cycles.device='GPU'
    records={};t0=time.perf_counter()
    for label,field,kind in [('basecolor','Base Color','EMIT'),('roughness','Roughness','EMIT'),('metallic','Metallic','EMIT'),('normal','Normal','NORMAL')]:
        start=time.perf_counter()
        image=bpy.data.images.new('OEG_'+label,width=w,height=h,alpha=True,float_buffer=True,is_data=True)
        image.colorspace_settings.name='Non-Color';target=nodes.new('ShaderNodeTexImage');target.image=image
        em=None
        if kind=='EMIT':
            em=nodes.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.0;inp=bs.inputs[field]
            if inp.is_linked:links.new(inp.links[0].from_socket,em.inputs['Color'])
            else:
                val=inp.default_value
                if isinstance(val,(float,int)):val=(float(val),float(val),float(val),1.0)
                em.inputs['Color'].default_value=tuple(val)
            links.remove(surface.links[0]);links.new(em.outputs['Emission'],surface)
        for nd in nodes:nd.select=False
        nodes.active=target;target.select=True
        bpy.ops.object.bake(type=kind,save_mode='INTERNAL')
        pix=np.empty(w*h*4,dtype=np.float32);image.pixels.foreach_get(pix);pix=pix.reshape(h,w,4)[::-1]
        if not np.all(np.isfinite(pix)):raise RuntimeError('Nonfinite native bake')
        if label in {'roughness','metallic'}:data=pix[...,0].copy()
        else:data=pix[...,:3].copy()
        np.save(out/(label+'.npy'),data,allow_pickle=False)
        records[label]={'seconds':time.perf_counter()-start,'shape':data.shape,'min':float(data.min()),'max':float(data.max()),'mean':np.mean(data,axis=(0,1),dtype=np.float64).tolist(),'std':np.std(data,axis=(0,1),dtype=np.float64).tolist()}
        print(label,records[label],flush=True)
        del pix,data
        if em is not None:nodes.remove(em);links.new(orig,surface)
        nodes.remove(target);bpy.data.images.remove(image)
    rt={'blender':bpy.app.version_string,'engine':scene.render.engine,'device':scene.cycles.device,'native':[n,n],'region_xywh':[x0,y0,w,h],'seconds':time.perf_counter()-t0,'bake':records,'graph_nodes':[{"type":v.bl_idname,"label":v.label} for v in nodes],'graph_links':len(links)}
    (out/'bake_receipt.json').write_text(json.dumps(rt,indent=2)+'\n','utf-8')
    print('SUCCESS_NATIVE_GRAPH_BAKE',flush=True)

if __name__=='__main__':main()
