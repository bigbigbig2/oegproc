"""Assemble per-stream receipts after independent optical evaluation."""
from anchor import D, EXPORT, TMP, PROTOCOL, sha, save, require, np, json, Path
from receiver import parse, cv2
from PIL import Image
import sklearn
import sys

result = dict(protocol=sha(PROTOCOL), python=sys.version, numpy=np.__version__, sklearn=sklearn.__version__,
              cv2=cv2.__version__, code={f.name: sha(f) for f in Path(__file__).parent.glob('*.py')},
              receipts={}, views={}, paid={}, verification={}, scores={})
for arm in ('global', 'local'):
    folder = D / ('periodic_' + arm)
    bill = json.loads((D / f'{arm}_bill.json').read_bytes())
    require(sha(folder / 'directory.json') == bill['directory'], 'manifest changed')
    require(sum((folder / name).stat().st_size for name in bill['ledger']) == bill['total'], 'total fee')
    result['paid'][arm] = bill
    for m in (105, 215):
        rec = json.loads((folder / f'cold{m}.json').read_bytes())
        raw = (folder / f'{m}.cst').read_bytes()
        parse(raw, m, sha(folder / f'{m}.oeghtg'))
        require(sha(folder / f'{m}.cst') == rec['packet'] and sha(folder / f'xy{m}.npy') == rec['xy'], 'table/native')
        for bad in [raw[:-1], raw+b'?', bytes([raw[0]^1])+raw[1:]]:
            try:
                parse(bad, m, sha(folder / f'{m}.oeghtg'))
            except ValueError:
                continue
            raise ValueError('bad packet accepted')
        result['receipts'][f'{arm}{m}'] = rec
for m in (105, 215):
    path = D / f'mat{m}'
    old = TMP / 'k2_scene_shared_independent_private_20261229' / f'mat{m}'
    src = np.load(EXPORT / 'source' / f'mat_{m:03}.npy', mmap_mode='r')
    arm = np.load(D / 'periodic_local' / f'base{m}.npy', mmap_mode='r')
    fields = {}
    for field in ('normal', 'color', 'arm', 'alpha'):
        a = cv2.imread(str(path / f'source_{field}.png'), -1)
        error = 0
        for i in range(0, len(a), 128):
            v = src[i:i+128]
            x, y = v[..., 3], v[..., 4]
            z = np.sqrt(np.maximum(1e-8, 1 - x*x - y*y))
            normal = np.stack([z, y, x], -1)/np.sqrt(x*x+y*y+z*z)[..., None]
            target = dict(normal=normal*.5+.5, color=v[..., 2::-1], arm=v[..., 7:4:-1], alpha=v[..., 8])[field]
            error = max(error, int(np.abs(a[i:i+128].astype(np.int32) - np.rint(np.clip(target, 0, 1)*65535)).max()))
        fields[field] = error
    require(max(fields.values()) == 0, 'original canonical reference')
    result['views'][m] = json.loads((path / 'images.json').read_bytes())
    replay = {}
    for view in ('ordinary', 'detail', 'challenge'):
        p = f'{view}_source.png'
        im = np.array(Image.open(path/p).convert('RGB'))
        replay[view] = int(np.max(np.abs(im.astype('i2') - np.array(Image.open(old/p).convert('RGB')))))
    result['verification'][m] = dict(max_rgb_replay=replay, source_u16=fields,
        base=json.loads((D / f'base{m}.json').read_bytes()), source=sha(EXPORT / 'source' / f'mat_{m:03}.npy'),
        fit=sha(D / f'fit{m}.json'), source_xy=np.mean(src[..., 3:5], axis=(0, 1), dtype=float).tolist(),
        paid_xy=(np.mean(arm[..., 3:5], axis=(0, 1), dtype=float)/127.5 - 1).tolist())
for name, val in json.loads((D / 'whole.json').read_bytes()).items():
    require(val['mode'] == 'WHOLE_IMAGE' and val['size_wh'] == [768, 768], 'DISTS extent')
    result['scores'][name] = val['score']
require(len(result['scores']) == 18, 'incomplete views')
result['dists_sha'] = sha(D / 'whole.json')
result['evidence'] = {str(p.relative_to(D)):sha(p) for p in D.rglob('*') if p.is_file() and p != D/'evidence.json'}
save(D / 'evidence.json', result)
print(sha(D / 'evidence.json'), result['verification'][105]['max_rgb_replay'],result['verification'][215]['max_rgb_replay'])
