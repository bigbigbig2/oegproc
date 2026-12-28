"""C44 actual paid complete pair, auxiliary full native and real original mesh perceptual evidence."""
import json,hashlib
import numpy as np
from material_graph_packet import idle
import artist_brick_pair as bp, codec as cc,source_correspondence as corr
from common import canonical_source,sha,write_json,restrict_cpu
from score_views import pair,sheet
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu()
def verify():
    a=json.loads((bp.R/'actual_independent_full_pair_decode.json').read_text('utf8'))
    b=json.loads((bp.R/'actual_source_free_original_cli.json').read_text('utf8'))
    ft=bp.W.parent
    c=json.loads((ft/'final_graph_fit_receipt.json').read_text('utf8'))
    graph=bp.unpack(bp.W/'actual.oegbrk')[1]
    assert hashlib.sha256(graph).hexdigest()==c['graph_sha256']
    raw={r['name'].split('_')[1].split('.')[0]:r['sha'] for r in b['actual_raw_author_outputs']}
    for k,x in c['actual_source_author_graph_raw_files'].items():assert raw[k]==x['sha256']
    rec=[];sharednormal=None
    for mi in bp.ALIASES:
        p=bp.W/f'mat{mi}/reconstructed_u8.npy';_,_,s=canonical_source(mi)
        u=np.load(p,mmap_mode='r');raw_target=[]
        for k,j in zip(('rough','ao','metal','aux'),(1,1,2,1)):
            grid=cc.c.rgb8(corr.box(s[k],256,256))
            dec=np.minimum(((grid.astype(np.uint16)+j//2)//j)*j,255).astype(np.uint8)
            raw_target.append(dec)
        expected_grid=np.stack(raw_target,axis=2)
        expected=corr.grid_sample(expected_grid,(0,0,4096,4096),4096,4096)
        delta=np.abs(u[:,:,5:].astype(np.int16)-expected.astype(np.int16))
        assert not np.any(delta)
        normal=hashlib.sha256(np.ascontiguousarray(u[:,:,3:5]).tobytes()).hexdigest()
        if sharednormal is not None:assert normal==sharednormal
        sharednormal=normal
        rec.append(dict(material=mi,actual_9field_shape=list(u.shape),actual_nine_sha=sha(p),actual_independent_numeric_reduced_quantized_grid_decode_exact=True,actual_upsampled_numeric_code_max_deltas=delta.max(axis=(0,1)).tolist(),scope='Against actual paid source-specific 256x256 reduced independently quantized four field grid, not against full original source'))
    write_json(bp.R/'actual_independent_source_audit.json',dict(actual_graph_and_three_author_raw_output_hashes_exact=True,actual_alias_quantized_reduced_grid_checks=rec,source_access_only_for_postdecode_verify=True,actual_shared_normal_sha=sharednormal))
    a['numeric_four_fields_scope']='Exact paid independently quantized reduced-grid target codes, not exact original native source codes; verified in separate source-only postdecode audit.'
    write_json(bp.R/'actual_independent_full_pair_decode.json',a)
def score():
    ledger=json.loads((bp.R/'actual_pair_packet_ledger.json').read_text('utf8'));device='cuda' if idle()[0] else 'cpu';rows=[]
    with dists_evaluator(device=device,cpu_threads=2) as model:
        for mi in bp.ALIASES:
            r=bp.R/f'mat{mi}';m=r/'mesh_render';geo=json.loads((m/'inputs.json').read_text('utf8'))
            for v in ('ordinary','grazing82'):
                q=pair(model,r/f'{v}_original_display.png',r/f'{v}_reconstruction_display.png',v,'Native source and actual full paid source-independent nine-field pair, both displayed equally at fixed 1024 square')
                rows.append(dict(q,consumer='flat',material=mi))
            for v in geo['views']:
                q=pair(model,m/f'{v}_source.png',m/f'{v}_reconstruction.png',v,'Same original authored source mesh TBN at 768-square source-only camera/light; for source reuse bytes verified')
                rows.append(dict(q,consumer='actual authored mesh',material=mi));sheet([m/f'{v}_source.png',m/f'{v}_reconstruction.png'],['Original authored source',f'Actual shared pair {ledger["actual_bytes"]:,} B'],m/f'{v}_actual_paid_artist_brick_AB.png')
                print('C44_REAL_VIEW',mi,v,q['score'],device,flush=True)
    write_json(bp.R/'actual_quality_diagnostic.json',dict(actual_pair_B=ledger['actual_bytes'],actual_bpp=ledger['actual_bpp'],actual_sha=ledger['actual_packet_sha'],measurements=rows,scope='Auxiliary DISTS only, no visual verdict or random-access/runtime certification.'))
if __name__=='__main__':verify();score()
