"""Aggregate genuine paid placement results and guard rendering provenance."""
from measure import D, TEST, VIEWS, OUT, json, sha, require, save, Path, np, line, ARMS
import cv2
import zlib


def summarise():
    records = json.loads((OUT/'bindings.json').read_bytes())
    require(records['reader']==sha(Path(line.__file__)), 'position program')
    require(records['compiler']==sha(Path(__file__).with_name('encode.py')), 'source program')
    cost = json.loads((D/'local_bill.json').read_bytes())['ledger']
    deps = {k:v for k,v in cost.items() if k.endswith(('oeghtg','oeghtprior'))}
    data = dict(bindings=sha(OUT/'bindings.json'), assets=deps, new_program=Path(line.__file__).stat().st_size,
                delta={}, scores={}, pages={}, identity={}, addresses={}, support={}, rejected=0)
    history = json.loads((D/'whole.json').read_bytes())
    current = json.loads((OUT/'verified_scores.json').read_bytes())
    require(len(current)==12, 'complete comparison')
    for m in TEST:
        root = OUT/f'mat{m}'
        rendering = json.loads((root/'physical.json').read_bytes())
        data['identity'][m] = rendering['control']
        for name,h in rendering['images'].items():
            require(sha(root/name)==h, 'image')
        require((root/'verified.log').read_text(errors='replace').count('RA1_UPLOAD')==2+int(m==105), 'surface upload')
        row = records['rows'][str(m)]
        native = json.loads((OUT/f'native{m}.json').read_bytes())
        data['pages'][m] = native
        for arm in ARMS:
            packet = OUT / f'{arm}{m}.ra'
            require(sha(packet)==row['arms'][arm]['sha'], 'location program')
            raw = packet.read_bytes()
            codes = line.program(raw,row['binding'],m,row['size'],records['reader'])
            data['addresses'][f'{m}-{arm}'] = len(raw)
            data['support'][f'{m}-{arm}'] = int(np.count_nonzero((codes>>13)!=4))
            def recheck(data):
                return data+zlib.crc32(data).to_bytes(4,'little')
            for bad in [raw[:-1],raw+b'!',recheck(raw[0:10]+bytes(32)+raw[42:-4]),recheck(raw[:-6])]:
                try:
                    line.program(bad,row['binding'],m,row['size'],records['reader'])
                except ValueError:
                    data['rejected'] += 1
                    continue
                raise ValueError('unbound address accepted')
        for view in VIEWS:
            key = f'{m}-{view}'
            for arm in ('source','anchor'):
                require(sha(root/f'{view}_{arm}.png')==sha(D/f'mat{m}/{view}_{arm}.png'), 'reference')
            prior = history[f'{key}-anchor']
            data['scores'][key] = dict(anchor=prior['score'])
            for arm in ARMS:
                item = current[f'{key}-{arm}']
                require(item['size_wh']==[768,768] and item['mode']=='WHOLE_IMAGE' and
                        item['provenance']==prior['provenance'], 'native official comparison')
                data['scores'][key][arm] = item['score']
                data['delta'][f'{key}-{arm}'] = item['score']-prior['score']
    data['total_without_directory'] = sum(deps.values())+data['new_program']+sum(data['addresses'][f'{m}-event'] for m in TEST)
    data['hashes'] = {str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='evidence.json'}
    data['code'] = {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    save(OUT/'evidence.json',data)
    print(sha(OUT/'evidence.json'), data['identity'], data['scores'], data['rejected'], data['total_without_directory'])


if __name__ == '__main__':
    summarise()
