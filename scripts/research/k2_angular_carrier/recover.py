"""AC2 source-free complete cohort through paid-only bounded native pages."""
from elements import np, json, digest, check, Path, GroupPacket, load, native, synthesize
import hashlib
import sys
import time


def replay(root, mid, table, binding):
    path = root / f'{mid}.oeghtg'
    p = GroupPacket(path, binding)
    h, w = p.height,p.width
    out = np.empty((h,w,9), np.uint8)
    peak = 0
    for y, stripe, cost in native(p, table):
        out[y:y+256] = stripe
        peak = max(peak,cost)
    for y,x in [(0,0),(0,256),(256,0),(h-256,w-256),(h//512*256,w//512*256)]:
        page = synthesize(p,table,x,y)
        expected = out[np.ix_(np.arange(y-16,y+272)%h, np.arange(x-16,x+272)%w)]
        check(np.array_equal(page, expected), 'native overlap conflict')
    check(np.array_equal(out[...,p.constant],np.broadcast_to(p.base[p.constant],out[...,p.constant].shape)), 'constant')
    return dict(codes=hashlib.sha256(out).hexdigest(), native=list(out.shape),
                pack=digest(path), max_stream_read=peak, pages=h*w//65536, verified=5), out


if __name__ == '__main__':
    start = time.monotonic()
    root = Path(sys.argv[1]).resolve()
    directory = root / 'manifest.json'
    check(digest(directory) == sys.argv[2], 'directory identity')
    manifest = json.loads(directory.read_bytes())
    for f,h in manifest.items():
        check(Path(f).name == f and digest(root / f) == h, 'charged program identity')
    program = root/'elements.dat'
    table = load(program)
    rows = {}
    for key in sorted(manifest):
        if not key.endswith('.oeghtg'):
            continue
        mid = int(key.split('.')[0])
        row, out = replay(root, mid, table, digest(program))
        rows[mid] = row
        if mid in (105,215):
            np.save(root.parent/f'element{mid}.npy', out)
            row['file'] = digest(root.parent/f'element{mid}.npy')
        print(mid, row['pages'], row['max_stream_read'], flush=True)
        del out
    check(len(rows) == 28 and sum(r['pages'] for r in rows.values()) == 4352, 'coverage')
    info = dict(seconds=time.monotonic()-start, directory=digest(directory), decoder=digest(Path(__file__)), rows=rows)
    p = root.parent/'restored.json'
    with p.open('x') as dst:
        json.dump(info, dst, indent=2)
