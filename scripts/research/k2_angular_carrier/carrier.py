"""Compile and immediately read the frozen angular representation. No evaluation inputs."""
from analysis import D, W, sha, require, save, np, TEST, PROTOCOL, json, Path
from reader import table, normal_uv, HEADER, ENTRY, zlib

HERE = Path(__file__).parent.resolve()
ARMS = ('dc', 'shared', 'private')


def emit(rows, shared, program):
    lut = []
    prior = sha(D / 'periodic_local' / 'shared.oeghtprior')
    for m in TEST:
        pack = D / 'periodic_local' / f'{m}.oeghtg'
        require(sha(pack) == rows[str(m)]['binding'], 'parent group binding')
        f = W / f'term{m}.npy'
        require(sha(f) == rows[str(m)]['term_sha'], 'source representation')
        lut.append(np.load(f))
    dc = np.mean(lut, axis=(1,2))
    for mode, arm in enumerate(ARMS):
        raw = bytearray(HEADER.pack(b'AC01', mode, len(TEST), bytes.fromhex(prior), bytes.fromhex(program)))
        for mid in TEST:
            raw.extend(ENTRY.pack(mid, bytes.fromhex(rows[str(mid)]['binding'])))
        for data in ((dc,), (dc, shared), (lut,))[mode]:
            q = np.rint(np.asarray(data) * 16384)
            require(np.isfinite(q).all() and q.min() >= -32768 and q.max() <= 32767, 'carrier overflow')
            raw.extend(q.astype('<i2').tobytes())
        raw.extend(zlib.crc32(raw).to_bytes(4, 'little'))
        (W / f'{arm}.ac').write_bytes(raw)


def decode(rows, arm, mid):
    packet = W / f'{arm}.ac'
    base = D / 'periodic_local' / f'base{mid}.npy'
    require(sha(base) == rows[str(mid)]['cpu_sha'], 'original paid decoder replay')
    blob = D / 'periodic_local' / f'{mid}.oeghtg'
    screen = table(packet.read_bytes(), mid, sha(blob), sha(blob.parent / 'shared.oeghtprior'))
    paid = np.load(base, mmap_mode='r')
    xy = normal_uv(paid, screen)
    for y,x in [(0, 0), (256, 0), (0, 256), (paid.shape[0]-256, paid.shape[1]-256)]:
        iy, ix = np.arange(y-16,y+272)%len(paid), np.arange(x-16,x+272)%paid.shape[1]
        page = normal_uv(paid[np.ix_(iy, ix)], screen, y-16, x-16)
        require(np.array_equal(page, xy[np.ix_(iy, ix)]), 'phase mismatch')
    require(np.isfinite(xy).all(), 'normal range')
    dest = W / f'{arm}{mid}.npy'
    np.save(dest, xy)
    return dict(sha=sha(dest), pages=4, overlap=0, binding=sha(blob), native_shape=list(xy.shape))


if __name__ == '__main__':
    data = json.loads((W/'survey.json').read_bytes())
    require(data['protocol'] == sha(PROTOCOL) and data['shared'] == sha(W/'shared.npy'), 'discovery identity')
    rows = data['rows']
    require(len(rows) == 28 and np.median([r['grid_xy_fraction'] for r in rows.values() if 'cpu' not in r]) > 0,
            'no grid beyond two')
    code = HERE / 'reader.py'
    emit(rows, np.load(W/'shared.npy'), sha(code))
    bill = json.loads((D/'local_bill.json').read_bytes())['ledger']
    base = {k: b for k,b in bill.items() if k.startswith(('105.', '106.', '215.', 'shared.')) and not k.endswith('.cst')}
    record = dict(survey=sha(W/'survey.json'), compiler=sha(Path(__file__)), reader=sha(code), base=base, arms={})
    for arm in ARMS:
        packet = W / f'{arm}.ac'
        charge = packet.stat().st_size + code.stat().st_size
        record['arms'][arm] = dict(sha=sha(packet), B=packet.stat().st_size, additional=charge,
                                   total=charge + sum(base.values()), outputs={m:decode(rows, arm, m) for m in TEST})
        print(arm, record['arms'][arm]['total'], flush=True)
    save(W/'paid.json', record)
