"""Recreate exact corrected original author source port from clean pinned source and actual patch.

The original clone and all measured results are never modified. Use the isolated
Python versions in label_author_requirements.txt; the separately recorded
actual_port_manifest.json provides per-file parity with the measured port.
"""
from pathlib import Path
import argparse, hashlib, io, json, os, subprocess, tarfile
ROOT=Path(__file__).resolve().parents[3]
W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228'
A=W/'multiscale_label_map_author'
P=W/'multiscale_label_map_port'
REV='adde38ce238e48075e049971f6031412aaaab0b2'
PATCH=Path(__file__).with_name('label_author_compat.patch')
PATCH_SHA='5237d1da9eaa149b251f3b37668b25ddddecacbd501ca74d6d60201cdbdededc'
REQ_SHA='0a3d5b873358dc8413fd6184a1763e08897f2dd6550a6a038bcbe86e7b8df122'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*args,cwd=A):
    return subprocess.check_output(['git','-c',f'safe.directory={cwd.as_posix()}','-C',str(cwd),*args])
def setup():
    assert git('rev-parse','HEAD').decode().strip()==REV
    assert not git('diff','--name-only').strip()
    assert sha(PATCH)==PATCH_SHA and sha(PATCH.with_name('label_author_requirements.txt'))==REQ_SHA
    git('apply','--check',str(PATCH))
    manifest=json.loads((P/'actual_port_manifest.json').read_text('utf8'))
    assert manifest['actual_git_format_patch_sha256']==PATCH_SHA
    for row in manifest['original_and_port_python_sha256']:
        assert sha(A/row['file'])==row['upstream_sha256']
        assert sha(P/row['file'])==row['port_sha256']
    return manifest
def reconstruct(manifest):
    # Fixed new destination only, never overwrite any measured artifact.
    i=1
    dest=W/f'multiscale_label_map_port_repro{i}'
    while dest.exists():
        i+=1
        dest=W/f'multiscale_label_map_port_repro{i}'
    dest.mkdir()
    raw=git('archive','--format=tar',REV)
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:') as t:
        t.extractall(dest,filter='data')
    # Prevent git from interpreting archive paths relative to the parent OEGPROC checkout.
    subprocess.check_call(['git','-C',str(dest),'apply',str(PATCH)],env=dict(os.environ,GIT_CEILING_DIRECTORIES=str(W)))
    # Original Windows-produced diff has CRLF on added lines; measured Python port is LF.
    for row in manifest['original_and_port_python_sha256']:
        file=dest/row['file']
        raw=file.read_bytes()
        if sha(file)!=row['port_sha256']:
            lf=raw.replace(bytes([13,10]),bytes([10]))
            variants=(lf,lf.replace(bytes([10]),bytes([13,10])))
            matches=[v for v in variants if hashlib.sha256(v).hexdigest()==row['port_sha256']]
            assert matches,row['file']
            file.write_bytes(matches[0])
        assert sha(file)==row['port_sha256'],row['file']
    print('EXACT_RECREATED_AUTHOR_SOURCE',dest,len(manifest['original_and_port_python_sha256']))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--reconstruct',action='store_true')
    opts=ap.parse_args()
    manifest=setup()
    print('FIXED_UPSTREAM_PATCH_AND_MEASURED_SOURCE_VERIFIED',REV,len(manifest['original_and_port_python_sha256']))
    if opts.reconstruct:
        reconstruct(manifest)
