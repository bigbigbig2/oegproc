"""Reproduce the exact pinned MapSynth author build; no source modification."""
from pathlib import Path
import os,shutil,subprocess,tarfile
from common import ROOT,WORK,setup,restrict_cpu,sha,write_json

REV='f214b8ba8571c7a2834779e0368d5d0a961302d5'

def main():
    setup();restrict_cpu()
    repo=ROOT/'open_source_refs/Mapsynth';base=WORK/'upstream_mapsynth'
    tar=WORK/'mapsynth_author.tar'
    if subprocess.check_output(['git','rev-parse',REV],cwd=repo,text=True).strip()!=REV:
        raise RuntimeError('Expected pinned author revision')
    # Existing outputs are preserved; source extraction will only target a new isolated folder.
    if base.exists():raise FileExistsError(f'Preserve existing author source/fit data; use existing built binaries: {base}')
    subprocess.run(['git','archive','--format=tar','--output',str(tar),REV],cwd=repo,check=True)
    base.mkdir()
    with tarfile.open(tar) as f:f.extractall(base,filter='data')
    shutil.copyfile(Path(__file__).with_name('mapsynth_adapter.rs'),base/'src/bin/upv_adapter.rs')
    env={**os.environ,'CARGO_TARGET_DIR':str(WORK/'mapsynth_target')}
    subprocess.run(['cargo','build','--release','--locked','-j','2','--bin','mapsynth','--bin','upv_adapter'],cwd=base,env=env,check=True)
    print('Pinned author archive SHA256:',sha(tar))

if __name__=='__main__':main()
