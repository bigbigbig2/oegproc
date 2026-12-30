"""Preserve historical optical arm scores, finish interrupted CPU scoring."""
from views import W, VIEWS, ARMS, TEST, require, save, sha, json
from PIL import Image
from oegproc.judge.dists_metric import dists_evaluator


def measure(where, arms, prior):
    for mid in TEST:
        root = where / f'mat{mid}'
        log = json.loads((root/'rendered.json').read_bytes())
        for name, identity in log['images'].items():
            require(sha(root/name) == identity, 'optical change')
    with dists_evaluator(device='cpu', cpu_threads=2) as scorer:
        for m in TEST:
            root = where / f'mat{m}'
            for v in VIEWS:
                ref = Image.open(root / f'{v}_source.png').convert('RGB')
                for arm in arms:
                    key = f'{m}-{v}-{arm}'
                    if key in prior:
                        require(prior[key]['view'] == key and prior[key]['size_wh'] == [768,768], 'partial view')
                        continue
                    img = Image.open(root / f'{v}_{arm}.png').convert('RGB')
                    prior[key] = scorer.compare(ref, img, view=key, display_scale='native 768x768')
                    print(key, prior[key]['score'], flush=True)
    save(where/'scores_complete.json',prior)


if __name__ == '__main__':
    whole = json.loads((W/'whole.json').read_bytes())
    pending = json.loads((W/'whole.partial').read_bytes())
    require(all(pending[k] == val for k,val in whole.items()), 'interrupted at score write')
    measure(W, ('anchor', *ARMS), pending)
