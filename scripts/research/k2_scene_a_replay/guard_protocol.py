"""Replay-only historical protocol binding, independent of appended current document."""
import hashlib,json,subprocess
from pathlib import Path
COMMIT='4dbf7246b08655450f2ee26982279abdb1ba5409'
DOC='docs/research/20261229-k2-scene-specialized-compiler.md'
DIGEST='daffc163c2cdcc6472244738ac2974a0180a6d77cf36ed7e45bf1b99dc2807d1'
def verify(root,authorization):
    if authorization.get('status')!='AUTHORIZED' or (authorization.get('commit'),authorization.get('protocol'),authorization.get('protocol_sha256'))!=(COMMIT,DOC,DIGEST):
        raise ValueError('authorization does not identify the frozen protocol')
    data=subprocess.check_output(['git','-c',f'safe.directory={Path(root).as_posix()}','show',f'{COMMIT}:{DOC}'],cwd=root)
    if hashlib.sha256(data).hexdigest()!=DIGEST:raise ValueError('frozen protocol blob SHA mismatch')
    return dict(commit=COMMIT,protocol=DOC,blob_sha256=DIGEST,blob_B=len(data),current_worktree_doc_not_used=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('authorization',type=Path);a=p.parse_args()
    x=json.loads(a.authorization.read_text('utf-8-sig'));proof=verify(a.root,x)
    tampered=dict(x,protocol_sha256='0'*64)
    try:verify(a.root,tampered)
    except ValueError:proof['tamper_rejected']=True
    else:raise RuntimeError('tampered authorization accepted')
    print(json.dumps(proof,indent=2))
