"""Source-only orthogonal decomposition on a frozen native cohort."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'k2_slope_transport'))
from anchor import TMP, EXPORT, META, D, sha, save, require, json, np

W = TMP / 'k2_angular_carrier_20261230'
SOURCE = '5d4c2d1bc31769f3bcbaddb306f577d723182bdbb6a82486a21da3ab1d8754da'
PROTOCOL = Path(__file__).resolve().parents[3] / 'docs/research/20261230-k2-angular-carrier.md'
TEST = (105, 215)


def components(source, paid):
    h, w, k = source.shape
    require(k == 9 and paid.shape == source.shape and not (h % 16 or w % 16), 'canonical dimensions')
    sums = np.zeros((2, 16, 16, 6), np.float64)
    total = np.zeros(6)
    for y in range(0, h, 128):
        u = paid[y:y+128, :, :7].astype(np.float32)/255
        u[..., 3:5] = 2*u[..., 3:5]-1
        s = source[y:y+128, :, :7]
        for j, v in enumerate([s, u]):
            block = v[..., [0, 1, 2, 3, 4, 6]]
            sums[j] += block.reshape(-1,16,w//16,16,6).sum((0, 2), dtype=float)
        total += np.square((s-u)[..., [0, 1, 2, 3, 4, 6]]).sum((0, 1), dtype=float)
    means = sums/(h*w//256)
    residual = means[0]-means[1]
    dc = residual.mean((0, 1))
    ac = residual - dc
    power = (ac*ac).mean((0, 1))
    total /= h*w
    require(np.all(total + 1e-10 >= dc*dc + power), 'inconsistent energy partition')
    carriers = means[..., 3:5] - means[..., 3:5].mean((1, 2), keepdims=True)
    rec = dict(shape=list(source.shape), dc=dc.tolist(), mse=total.tolist(), grid=power.tolist(),
               grid_xy_fraction=float(power[3:5].sum()/max(total[3:5].sum(), 1e-20)),
               rms_author_paid=np.sqrt(np.square(carriers).mean((1,2,3))).tolist(),
               mean_y_source_paid=means[...,4].mean((1,2)).tolist(),
               stride4_y_source_paid=means[:, ::4, ::4, 4].mean((1,2)).tolist())
    return residual[...,3:5], rec


def inputs():
    paid = EXPORT / 'actual_A_native_directory.json'
    ref = EXPORT / 'actual_source_directory_verified_receipts.json'
    require(sha(paid) == META and sha(ref) == SOURCE, 'input roster identity')
    truth = {r['material']: r for r in json.loads(ref.read_bytes())['rows']}
    for r in json.loads(paid.read_bytes())['rows']:
        m = r['material']
        orig, candidate = Path(truth[m]['path']), Path(r['path'])
        require(sha(orig) == truth[m]['file_sha256'] and sha(candidate) == r['file_sha256'], 'source or paid array')
        yield m, orig, candidate, r['actual_paid_group_packet_sha']


if __name__ == '__main__':
    W.mkdir(exist_ok=False)
    rows = {}
    terms = []
    for m, orig, path, binding in inputs():
        s = np.load(orig, mmap_mode='r')
        term, result = components(s, np.load(path, mmap_mode='r'))
        if m in TEST:
            base = D / 'periodic_local' / f'base{m}.npy'
            rec = json.loads((D / f'base{m}.json').read_bytes())
            require(sha(base) == rec['native_sha'] and binding in rec['dependency'].values(), 'CPU anchor lineage')
            term, result['cpu'] = components(s, np.load(base, mmap_mode='r'))
            result['cpu_sha'] = sha(base)
        else:
            terms.append(term - term.mean((0, 1)))
        result.update(source=sha(orig), paid=sha(path), binding=binding)
        np.save(W / f'term{m}.npy', term)
        result['term_sha'] = sha(W / f'term{m}.npy')
        rows[m] = result
        print(m, round(result['grid_xy_fraction'], 4), np.round(result['rms_author_paid'], 5), flush=True)
    require(len(rows) == 28 and len(terms) == 26, 'coverage')
    shared = np.mean(terms, axis=0)
    for m, r in rows.items():
        t = np.load(W / f'term{m}.npy')
        t -= t.mean((0, 1))
        r['shared_energy_delta'] = float(np.mean(t*t - np.square(t-shared)))
    np.save(W / 'shared.npy', shared)
    save(W / 'survey.json', dict(rows=rows, protocol=sha(PROTOCOL), code=sha(Path(__file__)),
                                 source=SOURCE, paid=META, shared=sha(W/'shared.npy')))
