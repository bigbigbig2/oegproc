"""Check native cohort closure and aggregate research artifacts without copying source pixels."""
from analysis import W, D, TEST, sha, np, require, json, save, Path, PROTOCOL
import hashlib
import scipy
import cv2
import zstandard
from PIL import Image

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def main():
    folder = W / 'elements'
    survey = read(W/'survey.json')
    controls = read(W/'paid.json')
    payload = read(W/'compiled.json')
    restored = read(W/'restored.json')
    require(sha(W/'survey.json') == controls['survey'] == payload['survey'], 'cohort')
    require(sha(PROTOCOL) == payload['protocol'], 'AC2 preregistration')
    require(sha(folder/'manifest.json') == payload['manifest'] == restored['directory'], 'manifest')
    billed = read(folder/'manifest.json')
    for name,h in billed.items():
        require(sha(folder/name) == h and (folder/name).stat().st_size == payload['ledger'][name], 'stream integrity')
    require(payload['total'] == sum(payload['ledger'].values()), 'cost')
    require(len(restored['rows']) == len(survey['rows']) == 28, 'frozen cohort')
    energy = [r['grid_xy_fraction'] for r in survey['rows'].values() if 'cpu' not in r]
    pages = sum(r['pages'] for r in restored['rows'].values())
    peak = max(r['max_stream_read'] for r in restored['rows'].values())
    require(pages == 4352 and len(energy)==26, 'coverage')
    paths = [W/'survey.json', W/'compiled.json', W/'restored.json', W/'paid.json', W/'scores_complete.json',
             folder/'scores_complete.json', D/'evidence.json', D/'whole.json']
    rows = read(W/'scores_complete.json')
    rows.update(read(folder/'scores_complete.json'))
    require(len(rows)==30, 'frozen image count')
    for m in TEST:
        for root in (W,folder):
            d = root / f'mat{m}'
            log = d/'rendered.json'
            paths.append(log)
            for name,h in read(log)['images'].items():
                require(sha(d/name)==h, 'render SHA')
                with Image.open(d/name) as im:
                    require(im.size == (768,768), 'native image dimensions')
        for v in ('ordinary','detail','challenge'):
            for a in ('source','anchor'):
                name = f'mat{m}/{v}_{a}.png'
                require(sha(folder/name)==sha(D/name)==sha(W/name), 'source and anchor control')
    for r in rows.values():
        require(r['size_wh']==[768,768] and r['mode']=='WHOLE_IMAGE', 'native DISTS')
    meter = dict(paths={str(p.relative_to(W.parent)):sha(p) for p in paths},
                 scripts={p.name:sha(p) for p in HERE.glob('*.py')}, original=payload['original'],
                 paid=payload['total'], packet_delta=payload['original']-payload['total'],
                 native=pages*65536, views={k:v['score'] for k,v in rows.items()},
                 largest_stream_read=peak, table=payload['ledger']['elements.dat'],
                 checks=sum(r['verified'] for r in restored['rows'].values()),
                 median26=float(np.median(energy)), protocol=sha(PROTOCOL),
                 libs=dict(numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__, zstd=zstandard.__version__))
    meter['cohort_bpp'] = 8*meter['paid']/meter['native']
    meter['receipt_files'] = {str(p.relative_to(W)):sha(p) for p in W.rglob('*') if p.is_file() and p.name!='summary.json'}
    save(W/'summary.json',meter)
    print('summary',sha(W/'summary.json'), meter['libs'], meter['cohort_bpp'], meter['checks'], peak)


if __name__ == '__main__':
    main()
