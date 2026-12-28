"""Shared unchanged GDAL cell codec from B1; reused for B2."""
import struct
import numpy as np
from rasterio import features
import zstandard as zstd
N=128
MAX_VECTOR_RAW=524288

def encode_poly(tile):
    """GDAL full categorical polygonization (not RDP/simplified contour)."""
    tile=np.ascontiguousarray(tile,np.int32)
    if tile.shape!=(N,N) or tile.min()<0 or tile.max()>65535:raise ValueError("Tile contract")
    if np.all(tile==tile.flat[0]):return struct.pack("<BH",0,int(tile.flat[0])),0,0
    # Background zero is implicit; nonzero polygons include their holes.
    raw=bytearray(b"\0\0");count=0;vertices=0
    for shape,rid in features.shapes(tile,mask=tile!=0,connectivity=4):
        if shape["type"]!="Polygon" or not 0<int(rid)<=65535:
            raise ValueError("Unexpected GDAL polygon")
        rings=shape["coordinates"]
        raw.extend(struct.pack("<HH",int(rid),len(rings)))
        for ring in rings:
            xy=np.asarray(ring,np.float64)
            if not np.all(xy==np.rint(xy)) or np.any(xy<0) or np.any(xy>N) or not np.array_equal(xy[0],xy[-1]):
                raise ValueError("Non-grid GDAL polygon in categorical array")
            coords=xy[:-1].astype(np.uint8)
            if not 3<=len(coords)<=65535:raise ValueError("Invalid ring")
            raw.extend(struct.pack("<H",len(coords)));raw.extend(coords.tobytes());vertices+=len(coords)
        count+=1
    if count>65535 or len(raw)>MAX_VECTOR_RAW:raise ValueError("Bounded vector budget")
    struct.pack_into("<H",raw,0,count)
    return b"\x01"+zstd.ZstdCompressor(level=19).compress(raw),count,vertices

def decode_vector(payload):
    if payload[0]==0:
        if len(payload)!=3:raise ValueError("Invalid constant")
        return np.full((N,N),struct.unpack("<H",payload[1:])[0],np.int32)
    if payload[0]!=1:raise ValueError("Not a vector payload")
    raw=zstd.ZstdDecompressor().decompress(payload[1:],max_output_size=MAX_VECTOR_RAW)
    if len(raw)<2:raise ValueError("Vector header")
    count=struct.unpack_from("<H",raw,0)[0];off=2;geoms=[]
    for _ in range(count):
        if off+4>len(raw):raise ValueError("Truncated polygon")
        rid,nring=struct.unpack_from("<HH",raw,off);off+=4
        if not rid or not nring:raise ValueError("Invalid polygon header")
        rings=[]
        for _ in range(nring):
            if off+2>len(raw):raise ValueError("Truncated ring")
            n=struct.unpack_from("<H",raw,off)[0];off+=2
            if n<3 or off+2*n>len(raw):raise ValueError("Invalid ring")
            pts=np.frombuffer(raw[off:off+2*n],np.uint8).reshape(n,2);off+=2*n
            if pts.max()>N:raise ValueError("Ring outside cell")
            ring=[(int(x),int(y)) for x,y in pts];ring.append(ring[0]);rings.append(ring)
        geoms.append(({"type":"Polygon","coordinates":rings},int(rid)))
    if off!=len(raw):raise ValueError("Vector trailing data")
    if not geoms:return np.zeros((N,N),np.int32)
    return features.rasterize(geoms,out_shape=(N,N),fill=0,all_touched=False,dtype="int32")
