"""Compile the author's area response using the exact categorical Gram system."""
from analysis import W, D, EXPORT, sha, require, np, Path, save, json, PROTOCOL, META, SOURCE
from anchor import A, MODEL
from elements import GroupPacket, HEADER, CRC, ENTRY, old, INFO, N, NCOARSE, lattice
from scipy.linalg import solve
import cv2
import time

OUT = W / 'elements'
SURVEY = '2b1d6d4acddb7d6eae315fd5523808f07734a95623623658790388a73e4f3886'


def rebind(blob, new):
    raw = bytearray(blob.read_bytes())
    attrs = list(HEADER.unpack_from(raw))
    require(attrs[-2].hex() == MODEL, 'parent dependency')
    attrs[-2] = bytes.fromhex(new)
    HEADER.pack_into(raw, 0, *attrs)
    tail = HEADER.size + attrs[-1]*ENTRY.size
    require(old._crc(blob.read_bytes()[:tail]) == CRC.unpack_from(raw,tail)[0], 'anchor crc')
    CRC.pack_into(raw, tail, old._crc(raw[:tail]))
    return raw


def accumulate(mid, item, counts, rhs, gram):
    stream = A / f'{mid}.oeghtg'
    origin = EXPORT / 'source' / f'mat_{mid:03}.npy'
    require(sha(stream) == item['binding'] and sha(origin) == item['source'], 'closed input')
    p = GroupPacket(stream, MODEL)
    src = np.load(origin, mmap_mode='r')
    require(src.shape == (p.height,p.width,9), 'native layout')
    for y in range(0, p.height, 256):
        # Box decimation by an exact integer factor at the original area centres.
        grid = cv2.resize(src[y:y+256], (p.width//8,32), interpolation=cv2.INTER_AREA)
        grid[...,3:5] = grid[...,3:5] * .5 + .5
        grid -= p.base.astype(np.float32) / 255
        grid[..., p.constant] = 0
        for x in range(0, p.width, 256):
            c, f, mask = p.read_record(x//256,y//256)
            ci, fi = lattice(c,f,mask)
            values = grid[:,x//8:x//8+32].reshape(-1,9)
            ci, fi = ci.ravel(), fi.ravel()
            valid = fi < N
            np.add.at(counts, ci, 1)
            np.add.at(rhs, ci, values)
            np.add.at(counts, fi[valid], 1)
            np.add.at(rhs, fi[valid], values[valid])
            np.add.at(gram, (ci[valid],fi[valid]-NCOARSE), 1)
    print('measured', mid, p.height, p.width, flush=True)
    return stream


def project():
    start = time.monotonic()
    require(sha(W/'survey.json') == SURVEY, 'cohort')
    rows = json.loads((W/'survey.json').read_bytes())['rows']
    require(len(rows) == 28, 'cohort size')
    files = {}
    counts = np.zeros(N, np.int64)
    rhs = np.zeros((N,9), np.float64)
    cross = np.zeros((NCOARSE, N-NCOARSE), np.int32)
    for m, row in rows.items():
        files[m] = accumulate(int(m), row, counts, rhs, cross)
    require((counts[:NCOARSE].sum(), counts[NCOARSE:].sum()) == (272*2**20//64, 272*2**20//256), 'true support')
    # Block elimination of the diagonal coarse mass matrix. The remaining solve is 1024 square.
    dc = counts[:NCOARSE,None]+1.
    df = counts[NCOARSE:]+1.
    b = cross.astype(np.float64)
    schur = np.diag(df) - b.T @ (b / dc)
    fine = solve(schur, rhs[NCOARSE:] - b.T @ (rhs[:NCOARSE]/dc), assume_a='pos')
    coarse = (rhs[:NCOARSE]-b@fine)/dc
    err = np.vstack((dc*coarse+b@fine, b.T@coarse+df[:,None]*fine))-rhs
    require(float(np.max(np.abs(err))) < 1e-6, 'normal equations')
    table = np.vstack([coarse,fine])
    scales = np.maximum(1e-9,np.max(np.abs(table), axis=0)/127).astype('<f4')
    q = np.rint(table/scales).clip(-127,127).astype(np.int8)
    dest = OUT/'elements.dat'
    dest.write_bytes(INFO.pack(b'AC2EM001', *scales)+q.tobytes())
    paths = [dest]
    for m, path in files.items():
        dst = OUT/path.name
        dst.write_bytes(rebind(path, sha(dest)))
        paths.append(dst)
    programs = [Path(__file__).with_name('elements.py'), Path(old.__file__),
                Path(__import__('actual_independent_entropy_supertile').__file__)]
    for p in programs:
        target = OUT/p.name
        target.write_bytes(p.read_bytes())
        paths.append(target)
    save(OUT/'manifest.json', {p.name:sha(p) for p in paths})
    paths.append(OUT/'manifest.json')
    ledger = {p.name:p.stat().st_size for p in paths}
    require(sha(A/'shared.oeghtprior') == MODEL, 'historical reference')
    cost = sum(p.stat().st_size for p in files.values()) + (A/'shared.oeghtprior').stat().st_size
    save(W/'compiled.json', dict(ledger=ledger, total=sum(ledger.values()), original=cost, seconds=time.monotonic()-start,
        protocol=sha(PROTOCOL), survey=SURVEY, compiler=sha(Path(__file__)), old=MODEL, manifest=sha(OUT/'manifest.json'),
        payload=sha(dest), active_controls=int(np.count_nonzero(counts)), maximum_abs_equation_error=float(np.abs(err).max())))
    print('actual original, new', cost, sum(ledger.values()), 'populated', np.count_nonzero(counts))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    project()
