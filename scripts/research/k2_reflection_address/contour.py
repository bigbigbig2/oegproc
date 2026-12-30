"""Pure bounded receiver for paid nine-field author profiles. Integer repeat addresses."""
import struct
import zlib
import numpy as np

HEADER = struct.Struct('<4sHHHH32s32s')
STROKE = struct.Struct('<4H81b')
ENTRY = struct.Struct('<IH')


def distance(y,x,line):
    ax, ay, bx, by = line[:4]
    dx,dy = bx-ax,by-ay
    r2 = dx*dx+dy*dy
    s = ((x-ax)*dx+(y-ay)*dy)/r2
    u = ((y-ay)*dx-(x-ax)*dy)/np.sqrt(r2)
    return s, u


def pages_for(line,h,w):
    x0,y0,x1,y1 = line[:4]
    for ty in range((min(y0,y1)-24)//256,(max(y0,y1)+24)//256+1):
        for tx in range((min(x0,x1)-24)//256,(max(x0,x1)+24)//256+1):
            yield ty%(h//256),tx%(w//256),ty*256,tx*256


def parse(raw, mid, hw, parent, program):
    if len(raw) < HEADER.size+4 or zlib.crc32(raw[:-4]) != int.from_bytes(raw[-4:],'little'):
        raise ValueError('contour CRC')
    magic, m, h, w, n, binding, reader = HEADER.unpack_from(raw)
    if (magic,m,h,w,binding.hex(),reader.hex()) != (b'RA02',mid,*hw,parent,program):
        raise ValueError('contour lineage')
    if min(h,w) < 256 or (h|w)%256 or n > 4096:
        raise ValueError('address range')
    start = HEADER.size
    cursor = start+n*STROKE.size + h*w//65536*ENTRY.size
    if len(raw) < cursor+4:
        raise ValueError('directory extent')
    segments = list(STROKE.iter_unpack(raw[start:start+n*STROKE.size]))
    for l in segments:
        a,b,c,d = l[:4]
        if max(a,c)>=w or max(b,d)>=h or (a-c)**2+(b-d)**2<32**2:
            raise ValueError('segment extent')
    refs = {}
    for page in range(h*w//65536):
        off,count = ENTRY.unpack_from(raw,start+n*STROKE.size+page*ENTRY.size)
        if count>16 or off!=cursor or off+count*2>len(raw)-4:
            raise ValueError('directory range')
        refs[divmod(page,w//256)] = struct.unpack_from(f'<{count}H',raw,off)
        if any(i>=n for i in refs[divmod(page,w//256)]):
            raise ValueError('segment ID')
        cursor += count*2
    if cursor != len(raw)-4:
        raise ValueError('packet closure')
    return segments, refs


def tile(base, data, y,x):
    h,w = base.shape[:2]
    yv,xv = np.arange(y-16,y+272), np.arange(x-16,x+272)
    original = base[np.ix_(yv%h,xv%w)]
    result = original.copy()
    best = np.full((288,288),9.,np.float32)
    strokes, queries = data
    for key in queries[y//256,x//256]:
        line = strokes[key]
        table = np.asarray(line[4:],np.int16).reshape(9,9)*2
        for by,bx,j,i in pages_for(line,h,w):
            if by != y//256 or bx != x//256:
                continue
            s,u = distance(np.arange(j-16,j+272)[:,None],np.arange(i-16,i+272),line)
            band = np.abs(u)
            use = (s>=0)&(s<=1)&(band<8)&(band<best)
            best[use] = band[use]
            r = np.rint(u[use]*.5).astype(np.int32)+4
            result[use] = np.clip(original[use].astype(np.int16)+table[r],0,255)
    return result
