"""Stage a closed material slice with exact code and data charges per arm."""
from anchor import A, D, Path, sha, save, require, json
import shutil
import subprocess
import sys

HERE = Path(__file__).parent.resolve()
for arm in ('local', 'global'):
    out = D / ('periodic_' + arm)
    out.mkdir(exist_ok=False)
    pay = {}
    for mid in (105, 215):
        fit = json.loads((D / f'fit{mid}.json').read_bytes())
        for name, digest in fit['code'].items():
            require(sha(HERE / name) == digest, 'encoder code changed')
        blob = D / f'{arm}{mid}.cst'
        require(sha(blob) == fit['arms'][arm]['sha'], 'fit identity')
        pay[f'{mid}.cst'] = blob
        for role, digest in json.loads((D / f'base{mid}.json').read_bytes())['dependency'].items():
            name = 'shared.oeghtprior' if role == 'shared_receiver_F16' else role.split(':')[1]+'.oeghtg'
            require(sha(A / name) == digest, role)
            pay[name] = A / name
    for code in ('anchor.py', 'cold.py', 'receiver.py'):
        pay[code] = HERE / code
    # Preserve receiver import root by launching the verified research checkout.
    for name, path in pay.items():
        shutil.copyfile(path, out / name)
    index = out / 'directory.json'
    save(index, {name: sha(out / name) for name in pay})
    ledger = {p.name: p.stat().st_size for p in out.iterdir()}
    save(D / f'{arm}_bill.json', dict(ledger=ledger, total=sum(ledger.values()), directory=sha(index)))
    print('bill', arm, ledger, flush=True)
    subprocess.run([sys.executable, '-B', str(HERE / 'cold.py'), str(out)], timeout=360, check=True)
    for mid in (105, 215):
        row = json.loads((out / f'cold{mid}.json').read_bytes())
        require(row['native_sha'] == json.loads((D / f'base{mid}.json').read_bytes())['native_sha'], 'base recovery mismatch')
