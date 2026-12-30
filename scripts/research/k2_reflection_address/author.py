"""Real full support, correlated physical sections, one actual cost-constrained compilation."""
from encode import OUT, D, sha, save, require, TEST, Path, np, json, EXPORT, cv2, zlib
import contour as r
import time

PATH = OUT/'traces'
DOC = Path(__file__).resolve().parents[3]/'docs/research/20261230-k2-reflection-address.md'


def section(line, residue):
    a,b,c,d = line
    dist = np.hypot(c-a,d-b)
    t = np.linspace(0,1,1+int(dist))[:,None]
    offsets = np.arange(-8,9,2)
    y = np.rint(b+(d-b)*t+offsets*(c-a)/dist).astype(int)
    x = np.rint(a+(c-a)*t-offsets*(d-b)/dist).astype(int)
    profile = residue[y%len(residue),x%residue.shape[1]].mean(axis=0)
    bins = np.clip(np.rint(profile * .5), -128,127).astype('i1')
    return bins


def merit(seg, values, residue):
    x0,y0,x1,y1 = seg
    start, stop = min(y0,y1)-8, max(y0,y1)+9
    score = 0.
    for y in range(start,stop,128):
        ys = np.arange(y,min(stop,y+128))
        xs = np.arange(min(x0,x1)-8,max(x0,x1)+9)
        t,u = r.distance(ys[:,None],xs,seg)
        iy,ix = np.nonzero((np.abs(u)<8)&(t>=0)&(t<=1))
        data = residue[ys[iy]%len(residue),xs[ix]%residue.shape[1]]
        update = values[np.rint(.5*u[iy,ix]).astype(int)+4].astype(np.float32)*2
        score += float(np.sum((2*data-update)*update,dtype=np.float64))
    return score


def real(m, meta):
    q = meta['rows'][str(m)]
    src = EXPORT/'source'/f'mat_{m:03}.npy'
    base = D/'periodic_local'/f'base{m}.npy'
    require(sha(src)==q['source'] and sha(base)==q['native'], 'authored input')
    require(sha(OUT/f'event{m}.ra')==q['arms']['event']['sha'], 'locked position control')
    raw = np.load(src, mmap_mode='r')
    paid = np.load(base,mmap_mode='r')
    h,w = paid.shape[:2]
    res = np.empty_like(paid, dtype=np.int16)
    for y in range(0,h,128):
        v = raw[y:y+128].copy()
        v[...,3:5] = v[...,3:5]*.5+.5
        res[y:y+128] = np.rint(255*np.clip(v,0,1)).astype(np.int16)-paid[y:y+128]
    energy = np.empty((h,w), np.uint8)
    for y in range(0,h,128):
        v = res[y:y+128].astype(np.float32)
        energy[y:y+128] = np.rint(np.minimum(255,np.linalg.norm(v,axis=2)))
    ls = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    candidates, _, _, _ = ls.detect(energy)
    ranking = []
    for coords in (() if candidates is None else candidates.reshape(-1,4)):
        x0,y0,x1,y1 = np.rint(coords).astype(int).tolist()
        if min(x0,y0,x1,y1)<0 or max(x0,x1)>=w or max(y0,y1)>=h or (x0-x1)**2+(y0-y1)**2<1024:
            continue
        seg = (x0,y0,x1,y1)
        code = section(seg,res)
        benefit = merit(seg, code, res)
        if benefit <= 0:
            continue
        footprint = sorted(set((v,u) for v,u,_,_ in r.pages_for(seg,h,w)))
        cost = r.STROKE.size + 2*len(footprint)
        ranking.append((benefit/cost, seg, code, footprint, cost))
    refs = {(a,b):[] for a in range(h//256) for b in range(w//256)}
    cap = q['arms']['event']['B']
    size = r.HEADER.size+len(refs)*r.ENTRY.size+4
    records = bytearray()
    spans = []
    energies = []
    for density,seg,program,pages,cost in sorted(ranking,key=lambda el:-el[0]):
        if size+cost>cap or any(len(refs[p])>=16 for p in pages):
            continue
        for key in pages:
            refs[key].append(len(spans))
        size += cost
        records += r.STROKE.pack(*seg,*program.ravel())
        spans.append(float(np.hypot(seg[0]-seg[2],seg[1]-seg[3])))
        energies.append(density*cost)
    record = r.HEADER.pack(b'RA02',m,h,w,len(spans),bytes.fromhex(q['binding']),bytes.fromhex(sha(Path(r.__file__))))
    idx = bytearray()
    dependencies = bytearray()
    cursor = len(record)+len(records)+r.ENTRY.size*len(refs)
    for addresses in refs.values():
        idx += r.ENTRY.pack(cursor+len(dependencies),len(addresses))
        dependencies += np.asarray(addresses, '<u2').tobytes()
    blob = record + records + idx + dependencies
    blob += zlib.crc32(blob).to_bytes(4,'little')
    require(len(blob)==size and size<=cap, 'charged contour cost')
    fp = PATH / f'{m}.arc'
    fp.write_bytes(blob)
    row = dict(binding=q['binding'],native=q['native'],source=q['source'],size=[h,w],sha=sha(fp),B=len(blob),
               arm_cap=cap, positives=len(ranking), lines=len(spans), headers=len(record)+4, index=len(idx),
               records=len(records), links=len(dependencies), worst=max(map(len,refs.values())),
               span_total=sum(spans), max_line=max(spans,default=0), expected_drop=sum(energies))
    print(m,row['B'],row['lines'],row['span_total'],flush=True)
    return row


if __name__=='__main__':
    start = time.monotonic()
    PATH.mkdir(exist_ok=True)
    require(not any(PATH.iterdir()), 'preserve frozen packet identities')
    require(sha(OUT/'bindings.json') == json.loads((OUT/'evidence.json').read_bytes())['bindings'], 'legacy identity')
    prior = json.loads((OUT/'bindings.json').read_bytes())
    receipts = {m:real(m,prior) for m in TEST}
    save(PATH/'packet.json',dict(rows=receipts,reader=sha(Path(r.__file__)),encoder=sha(Path(__file__)),
                                 dependencies=sha(OUT/'bindings.json'),protocol=sha(DOC), start_to_finish=time.monotonic()-start))
