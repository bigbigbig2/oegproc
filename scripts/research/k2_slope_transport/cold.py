"""Independent source-free process for the paired material slice. No encoder imports."""
from anchor import Path, require, save, sha, replay, MODEL, D
import json
import sys
import numpy as np
from receiver import parse, restore


def local(tile, y, x, dim):
    h, w = tile.shape[:2]
    return tile[np.ix_(np.arange(y, y+dim) % h, np.arange(x, x+dim) % w)]


def verify(base, full, program):
    h, w = base.shape[:2]
    rng = np.random.default_rng(30)
    origins = [(0, 0), (256, 0), (0, 256), (h-256, w-256),
               (int(rng.integers(h//256))*256, int(rng.integers(w//256))*256)]
    for y, x in origins:
        page = local(base, y-16, x-16, 288)
        # Only the two 144-wide output spans (plus 8px of guard) need to agree.
        produced = restore(page, program)[8:280, 8:280]
        require(np.array_equal(produced, local(full, y-8, x-8, 272)), 'local overlap mismatch')
    return origins


def receive(root, mid):
    baseline = root / f'{mid}.oeghtg'
    dest = root / f'base{mid}.npy'
    receipt = replay(root / 'shared.oeghtprior', baseline, dest, sha(baseline))
    packet = root / f'{mid}.cst'
    raw = packet.read_bytes()
    program = parse(raw, mid, sha(baseline))
    base = np.load(dest, mmap_mode='r')
    # Use the material's original periodic addressing at the four outer borders too.
    padded = np.pad(base, ((4, 4), (4, 4), (0, 0)), mode='wrap')
    xy = restore(padded, program)[4:-4, 4:-4].copy()
    pages = verify(base, xy, program)
    out = root / f'xy{mid}.npy'
    np.save(out, xy)
    receipt.update(xy=sha(out), packet=sha(packet), pages=pages, page_error=0)
    return receipt


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    manifest = json.loads((folder / 'directory.json').read_bytes())
    for name, expected in manifest.items():
        require(Path(name).name == name and sha(folder / name) == expected, 'component integrity')
    require(sha(folder / 'shared.oeghtprior') == MODEL, 'model')
    for mid in (105, 215):
        row = receive(folder, mid)
        save(folder / f'cold{mid}.json', row)
        print('cold', mid, row, flush=True)
