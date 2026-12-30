"""Author coordinate discovery. Emitter consumes only original fields and paid canonical reconstruction."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'k2_angular_carrier'))
from analysis import D, W, TMP, EXPORT, TEST, require, json, sha, save, np
import line
import zlib
import cv2

OUT = TMP/'k2_reflection_address_20261230'
ROOT = Path(__file__).resolve().parents[3]
PROTO = ROOT/'docs/research/20261230-k2-reflection-address.md'
PHASE = '2b1d6d4acddb7d6eae315fd5523808f07734a95623623658790388a73e4f3886'
cv2.setNumThreads(1)


def fit(mid, row):
    s = EXPORT / 'source' / f'mat_{mid:03}.npy'
    a = D / 'periodic_local' / f'base{mid}.npy'
    require(sha(s)==row['source'] and sha(a)==row['cpu_sha'], 'source and paid array')
    paid = np.load(a, mmap_mode='r')
    source = np.load(s,mmap_mode='r')
    h,w = paid.shape[:2]
    residual = np.ascontiguousarray(source[...,3:5]) - (paid[...,3:5].astype(np.float32)/127.5-1.)
    require(np.isfinite(residual).all(), 'source normals')
    wrap = np.pad(residual, ((4,4),(4,4),(0,0)), mode='wrap')
    best = np.zeros((h,w),np.float32)
    symbol = np.full((h,w), 4<<13, np.uint16)
    for axis in range(8):
        kernel = line.basis(axis)
        strength = np.square(kernel).sum(dtype=float)
        proj = np.zeros_like(best)
        for ch in range(2):
            proj += cv2.filter2D(wrap[...,ch],cv2.CV_32F,kernel[...,ch])[4:-4,4:-4]
        q = np.clip(np.rint(proj*(4./float(strength))),-4,3).astype(np.int16)
        improvement = (.5*q)*proj - (.0625*float(strength))*np.square(q)
        mask = improvement > best
        symbol[mask] = ((q[mask].astype(np.int32)+4)*8192 + axis*1024).astype(np.uint16)
        best[mask] = improvement[mask]
    gains = best.reshape(h//32,32,w//32,32).transpose(0,2,1,3).reshape(-1,1024)
    atoms = symbol.reshape(h//32,32,w//32,32).transpose(0,2,1,3).reshape(-1,1024)
    head = line.HEAD.pack(b'RA01',mid,h,w,bytes.fromhex(row['binding']),bytes.fromhex(sha(Path(line.__file__))))
    result = dict(source=sha(s), native=sha(a), binding=row['binding'], size=[h,w], arms={})
    for arm, address in [('centre',np.full(len(atoms),528)), ('event',gains.argmax(1))]:
        word = atoms[np.arange(len(atoms)),address] | address.astype(np.uint16)
        stream = head + word.astype('<u2').tobytes()
        blob = stream + zlib.crc32(stream).to_bytes(4,'little')
        path = OUT / f'{arm}{mid}.ra'
        path.write_bytes(blob)
        result['arms'][arm] = dict(sha=sha(path), B=len(blob), active=int(np.count_nonzero((word>>13)!=4)),
                                   isolated_linear_gain=float(gains[np.arange(len(atoms)),address].sum(dtype=float)))
    print(mid, {k:(r['B'],r['active']) for k,r in result['arms'].items()},flush=True)
    return result


if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    require(sha(W/'survey.json') == PHASE, 'source commitment')
    ri = json.loads((W/'survey.json').read_bytes())['rows']
    result = {m:fit(m,ri[str(m)]) for m in TEST}
    save(OUT/'bindings.json', dict(rows=result, reader=sha(Path(line.__file__)), compiler=sha(Path(__file__)),
                                   protocol=sha(PROTO), survey=PHASE))
