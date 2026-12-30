"""Actual selected scene exact wrapper; fixed mature Zstd, no material fitting or visual claim."""
from pathlib import Path
import struct,hashlib,zlib,json,sys,subprocess,time
import zstandard as z
R=Path("D:/oegproc")
W=R/"artifacts/tmp_probes/k2_scene_external_program_capacity_20261230"
P=W/"actual_scene_joint_entropy_preregister.json"
H=struct.Struct("<8sIIIQ32s"); I=struct.Struct("<QIIIB")
MAG=b"OEGJED01"; BLOCK=65536
def sha(a):return hashlib.sha256(a).hexdigest()
def encode(raw,dictionary,path):
    chunks=[raw[i:i+BLOCK] for i in range(0,len(raw),BLOCK)]
    d=z.ZstdCompressionDict(dictionary) if dictionary else None
    comp=z.ZstdCompressor(level=19,dict_data=d,write_checksum=True,write_content_size=True,threads=0)
    index=[];payload=[];off=H.size+len(dictionary)+I.size*len(chunks)
    for c in chunks:
      b=comp.compress(c);mode=int(len(b)<len(c));b=b if mode else c
      index.append(I.pack(off,len(b),len(c),zlib.crc32(c),mode));payload.append(b);off+=len(b)
    stream=H.pack(MAG,BLOCK,len(chunks),len(dictionary),len(raw),bytes.fromhex(sha(raw)))+dictionary+b"".join(index)+b"".join(payload)
    assert len(stream)==off
    path.write_bytes(stream)
    return {"B":len(stream),"header_B":H.size,"dictionary_B":len(dictionary),"index_B":I.size*len(chunks),"payload_B":sum(map(len,payload)),"compressed_chunks":sum(I.unpack(i)[-1] for i in index),"raw_chunks":len(chunks)-sum(I.unpack(i)[-1] for i in index),"SHA":sha(stream)}
def cold(path):
    with path.open("rb") as f:
      magic,bs,n,ds,total,expected=H.unpack(f.read(H.size));assert magic==MAG and bs==BLOCK and 0<n<10000 and ds<=65536
      db=f.read(ds);d=z.ZstdCompressionDict(db) if ds else None;dec=z.ZstdDecompressor(dict_data=d)
      ix=[I.unpack(f.read(I.size)) for _ in range(n)]
      off=f.tell(); out=hashlib.sha256();count=0;max_read=0
      for p,cl,ul,crc,mode in ix:
       assert p==off and mode in (0,1) and 0<ul<=BLOCK and 0<cl<=ul
       f.seek(p); b=f.read(cl);c=dec.decompress(b,max_output_size=ul) if mode else b
       assert len(c)==ul and zlib.crc32(c)==crc
       out.update(c);count+=len(c);off+=cl;max_read=max(max_read,cl)
      assert off==path.stat().st_size and count==total and out.digest()==expected
      # Independent nonsequential isolated chunk reads using just paid dictionary/index, compare CRC.
      for j in dict.fromkeys([n-1,n//2,0]):
       p,cl,ul,crc,mode=ix[j];f.seek(p);b=f.read(cl);c=dec.decompress(b,max_output_size=ul) if mode else b
       assert len(c)==ul and zlib.crc32(c)==crc
      return {"actual_source_SHA":out.hexdigest(),"actual_decoded_B":count,"actual_checked_chunks":n,"nonsequential_chunk_smoke":min(3,n),"max_stored_chunk_B":max_read,"dictionary_B":ds}
def main():
    prereg=json.loads(P.read_text());raw=Path(prereg["original_path"]).read_bytes()
    assert len(raw)==prereg["original_B"] and sha(raw)==prereg["original_SHA"] and list(z.ZSTD_VERSION)==[1,6,0]
    a=z.ZstdCompressor(level=19,write_checksum=True,write_content_size=True,threads=0).compress(raw)
    whole=W/"actual_171_whole_file_lexical_diagnostic.zst";whole.write_bytes(a);assert z.ZstdDecompressor().decompress(a)==raw
    chunks=[raw[i:i+BLOCK] for i in range(0,len(raw),BLOCK)]
    rows=[];errors=[]
    for label,db in [("independent_no_dictionary",b"")]:
      p=W/("actual_171_"+label+".oegjed");row=encode(raw,db,p);row["mode"]=label;row["cold_independent"]=json.loads(subprocess.check_output([sys.executable,"-B",__file__,"--verify",str(p)]));rows.append(row)
    try:db=z.train_dictionary(65536,chunks,threads=2).as_bytes()
    except z.ZstdError as ex:errors.append(str(ex));db=None
    if db is not None:
      label="independent_paid_scene_dictionary";p=W/("actual_171_"+label+".oegjed");row=encode(raw,db,p);row["mode"]=label;row["cold_independent"]=json.loads(subprocess.check_output([sys.executable,"-B",__file__,"--verify",str(p)]));rows.append(row)
    v={"status":"ACTUAL_SCENE_POST_ENTROPY_LEXICAL_DIAGNOSTIC","scope":prereg["scope"],"protocol_SHA":sha(P.read_bytes()),"actual_original_B":len(raw),"actual_original_SHA":sha(raw),"target_0025_B":prereg["target_B"],"actual_whole_file_Zstd_B":len(a),"actual_whole_file_Zstd_SHA":sha(a),"actual_whole_file_Zstd_gain_B":len(raw)-len(a),"actual_independent_wrappers":rows,"errors":errors}
    for r in rows:r["net_gain_B"]=len(raw)-r["B"];r["target_0025_gap_B"]=r["B"]-prereg["target_B"]
    (W/"actual_scene_joint_entropy_diagnostic.json").write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(v,indent=2))
if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--verify":print(json.dumps(cold(Path(sys.argv[2]))))
    else:main()
