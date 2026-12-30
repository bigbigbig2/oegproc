"""RA1 point-addressed analytic material receiver; no source access."""
import struct
import zlib
import numpy as np

HEAD = struct.Struct('<4sHHH32s32s')


def basis(axis):
    theta = np.pi*axis/8
    n = np.asarray([np.cos(theta), np.sin(theta)])
    y,x = np.mgrid[-4:5,-4:5]
    u = x*n[0] + y*n[1]
    v = y*n[0] - x*n[1]
    k = (u/1.5) * np.exp(.5-.5*((u/1.5)**2 + (v/2.25)**2))
    return (k[...,None] * n).astype(np.float32)


def program(data, paid, mid, physical, binding):
    if len(data) < HEAD.size + 4 or int.from_bytes(data[-4:],'little') != zlib.crc32(data[:-4]):
        raise ValueError('ridge packet length or CRC')
    magic, material, h, w, parent, code = HEAD.unpack_from(data)
    if (magic, material, h, w, parent.hex(), code.hex()) != (b'RA01', mid, *physical, paid, binding):
        raise ValueError('ridge dependency')
    if min(w,h) < 256 or (w|h)%256 or len(data) != HEAD.size+2*(w//32)*(h//32)+4:
        raise ValueError('native shape or address')
    return np.frombuffer(data, '<u2', offset=HEAD.size, count=w*h//1024).reshape(h//32,w//32)


def restore(base, codes, y, x, h=288, w=288):
    height,width = base.shape[:2]
    if base.dtype != np.uint8 or base.shape[2:] != (9,) or codes.shape != (height//32,width//32):
        raise ValueError('carrier and payment grid')
    iy,ix = np.arange(y,y+h)%height, np.arange(x,x+w)%width
    xy = base[np.ix_(iy,ix,[3,4])].astype(np.float32)/127.5-1.
    kernels = [basis(i) for i in range(8)]
    for by in range((y-4)//32, (y+h-1+4)//32+1):
        for bx in range((x-4)//32, (x+w-1+4)//32+1):
            a = int(codes[by%len(codes), bx%codes.shape[1]])
            gain = (a>>13)-4
            if not gain:
                continue
            j = 32*by + ((a>>5)&31) - y - 4
            i = 32*bx + (a&31) - x - 4
            top, left, bottom, right = max(0,j), max(0,i), min(h,j+9), min(w,i+9)
            if top < bottom and left < right:
                patch = kernels[(a>>10)&7][top-j:bottom-j,left-i:right-i]
                xy[top:bottom,left:right] += patch*(.25*gain)
    xy /= np.maximum(1., np.linalg.norm(xy,axis=-1,keepdims=True))
    return xy
