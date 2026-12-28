"""C42 actual distinct source physical alias bases and exact original source references."""
from pathlib import Path
import json,subprocess,hashlib,shutil
import numpy as np,cv2
import codec as cc,source_correspondence as corr,chart_data_fix as fix,prepare_mesh as pm
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C42_artist_bark/pair_package';R=cc.R/'C42_artist_bark';REG='1a3eeea'
def original():
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{cc.audit.DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/cc.audit.DOC).read_bytes().startswith(old);R.mkdir(exist_ok=True);W.mkdir(parents=True,exist_ok=True);(R/'preregistered_protocol.md').write_bytes(old)
def cp(a,b,h=None):
    if h:assert sha(a)==h
    if b.exists():assert sha(a)==sha(b)
    else:shutil.copyfile(a,b);assert sha(a)==sha(b)
    return sha(b)
def one(mi):
    w=W/f'mat{mi}';r=R/f'mat{mi}';w.mkdir(exist_ok=True);r.mkdir(exist_ok=True)
    sr=w/'mesh_render';rr=r/'mesh_render';sr.mkdir(exist_ok=True);rr.mkdir(exist_ok=True)
    sc,md,src=canonical_source(mi);h,ww=src['nx'].shape;assert (h,ww)==(2048,2048)
    s=[cc.c.rgb8(corr.box(src[k],ww//16,h//16)) for k in ('rough','ao','metal','aux')]
    q=[('physical1',fix.fixed_group(np.stack(s[:3],axis=2),w/'paid_source_numeric',(1,1,2))),('physical2',fix.fixed_scalar(s[3],1,w/'paid_source_aux')[0])]
    rows=[]
    for name,blob in q:
        p=w/f'{name}.dat';p.write_bytes(blob);rows.append(dict(name=name,actual_B=len(blob),sha=sha(p),path=str(p)))
    hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in src.items()}
    src_scope=dict(material=mi,source_scope=md['slots'],canonical_source_hashes=hashes,actual_paid_numeric_fields=rows,actual_B=sum(x['actual_B'] for x in rows))
    write_json(r/'physical_alias_base.json',src_scope)
    del src
    from_w=cc.W/('mat105' if mi==105 else 'shared_105_106')/'mesh_render';from_r=cc.R/('mat105' if mi==105 else 'shared_105_106')/'mesh_render'
    info=json.loads((from_r/'inputs.json').read_text('utf8'));mid=info['mesh'];meshsha=info.get('source_geometry_sha256',info.get('source_mesh_sha256'))
    cp(from_w/f'source_mesh{mid}.npz',sr/f'source_mesh{mid}.npz',meshsha)
    hsh=info.get('source_texture_sha256',info.get('source_texture_hashes'))
    assert hsh is not None
    for k,d in hsh.items():cp(from_w/f'source_{k}.png',sr/f'source_{k}.png',d['sha256'])
    views=info['views'].copy();refs={}
    config=json.loads((from_r/'render_config.json').read_text('utf8'))
    for k in views:
        assert views[k]==config['camera_views'][k]
        refs[k]=cp(from_r/f'{k}_source.png',rr/f'{k}_source.png')
    if mi==105:
        focus=json.loads((from_r/'focus_render_config.json').read_text('utf8'))['camera_views']['focus'];views['focus']=focus;refs['focus']=cp(from_r/'focus_source.png',rr/'focus_source.png')
        target=np.asarray(focus['target']);delta=np.asarray(focus['cam'])-target;axis=np.cross(delta,[0.,0.,1.])
        if np.linalg.norm(axis)<.001:axis=np.cross(delta,[1.,0.,0.])
        axis/=np.linalg.norm(axis)
        views['focus_challenge']=dict(focus,key=(target+delta*.32+2.3*axis).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25)
    write_json(rr/'inputs.json',dict(mesh=mid,node=info['node'],source_geometry_sha256=meshsha,actual_source_texture_hashes=hsh,views=views,actual_source_reused_hashes=refs,actual_source_old_inputs_sha=sha(from_r/'inputs.json'),source_only_actual_view=True))
    print('C42_ALIAS_BASE',mi,src_scope['actual_B'],mid,flush=True)
    return src_scope
if __name__=='__main__':
    original();a,b=one(105),one(106);assert all(a['canonical_source_hashes'][k]==b['canonical_source_hashes'][k] for k in ('nx','ny'))
    write_json(R/'actual_pair_source_alias.json',dict(actual_shared_source_normal_identity=True,actual_closed_source_slot_ids=[325,327],actual_old_unique_B=773606,actual_native_shared_texels=2048**2,actual_alias_data=[a,b],actual_numeric_fields_total_B=a['actual_B']+b['actual_B']))
