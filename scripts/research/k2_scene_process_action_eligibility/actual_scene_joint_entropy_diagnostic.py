"""Actual selected scene exact wrapper; fixed mature Zstd, no material fitting or visual claim."""
from pathlib import Path
import struct,hashlib,zlib,json,sys,subprocess,time,os
import zstandard as z
R=Path("D:/oegproc")
W=R/"artifacts/tmp_probes/k2_scene_external_program_capacity_20261230"
P=W/"actual_scene_joint_entropy_preregister.json"
H=struct.Struct("<8sIIIQ32s"); I=struct.Struct("<QIIIB")
MAG=b"OEGJED01"; BLOCK=65536
def sha(a):return hashlib.sha256(a).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)
def exact(f,n):
    b=f.read(n);require(len(b)==n,"Truncated actual wrapper");return b
def encode(raw,dictionary,path):
    require(isinstance(raw,bytes)and 0<len(raw)<BLOCK*10000 and len(dictionary)<=65536,"Bad actual wrapper source/dictionary extent")
    chunks=[raw[i:i+BLOCK]for i in range(0,len(raw),BLOCK)]
    d=z.ZstdCompressionDict(dictionary)if dictionary else None
    comp=z.ZstdCompressor(level=19,dict_data=d,write_checksum=True,write_content_size=True,threads=0)
    index=[];payload=[];off=H.size+len(dictionary)+I.size*len(chunks)
    for c in chunks:
      b=comp.compress(c);mode=int(len(b)<len(c));b=b if mode else c
      index.append(I.pack(off,len(b),len(c),zlib.crc32(c),mode));payload.append(b);off+=len(b)
    stream=H.pack(MAG,BLOCK,len(chunks),len(dictionary),len(raw),bytes.fromhex(sha(raw)))+dictionary+b"".join(index)+b"".join(payload)
    require(len(stream)==off,"Actual wrapper accounting mismatch")
    with path.open("xb")as f:f.write(stream);f.flush();os.fsync(f.fileno())
    return {"B":len(stream),"header_B":H.size,"dictionary_B":len(dictionary),"index_B":I.size*len(chunks),"payload_B":sum(map(len,payload)),"compressed_chunks":sum(I.unpack(i)[-1]for i in index),"raw_chunks":len(chunks)-sum(I.unpack(i)[-1]for i in index),"SHA":sha(stream)}
def decode_verified(path,sink=None):
    # Generic structure+CRC+raw digest check; the exact selected scene replay
    # separately pins its outer wrapper SHA and restored inner scene SHA.
    size=path.stat().st_size
    with path.open("rb")as f:
      magic,bs,n,ds,total,expected=H.unpack(exact(f,H.size))
      require(magic==MAG and bs==BLOCK and 0<n<10000 and 0<=ds<=65536 and 0<total<=n*BLOCK and n==(total+BLOCK-1)//BLOCK,"Invalid wrapper header/count/decoded extent")
      require(H.size+ds+I.size*n<=size,"Wrapper index/dictionary extent out of file")
      db=exact(f,ds);d=z.ZstdCompressionDict(db)if ds else None;dec=z.ZstdDecompressor(dict_data=d)
      ix=[I.unpack(exact(f,I.size))for _ in range(n)];off=f.tell();out=hashlib.sha256();count=0;max_read=0
      for j,(p,cl,ul,crc,mode)in enumerate(ix):
       want=min(BLOCK,total-j*BLOCK);require(p==off and mode in(0,1)and ul==want and 0<cl<=ul and (mode==1 or cl==ul)and p+cl<=size,"Invalid wrapper chunk index/length/mode")
       f.seek(p);b=exact(f,cl);c=dec.decompress(b,max_output_size=ul)if mode else b
       require(len(c)==ul and zlib.crc32(c)==crc,"Wrapper chunk CRC or exact decoded length mismatch")
       if sink is not None:sink.write(c)
       out.update(c);count+=ul;off+=cl;max_read=max(max_read,cl)
      require(off==size and count==total and out.digest()==expected and not f.read(1),"Wrapper complete raw SHA/extent mismatch")
      for j in dict.fromkeys([n-1,n//2,0]):
       p,cl,ul,crc,mode=ix[j];f.seek(p);b=exact(f,cl);c=dec.decompress(b,max_output_size=ul)if mode else b
       require(len(c)==ul and zlib.crc32(c)==crc,"Independent nonsequential wrapper chunk CRC mismatch")
      return {"actual_source_SHA":out.hexdigest(),"actual_decoded_B":count,"actual_checked_chunks":n,"nonsequential_chunk_smoke":min(3,n),"max_stored_chunk_B":max_read,"dictionary_B":ds}
def cold(path):return decode_verified(path)
def main():
    prereg=json.loads(P.read_text("utf8"));require(not (W/"actual_scene_joint_entropy_diagnostic.json").exists(),"Historical actual transport experiment is frozen; do not rerun/overwrite. Use --verify.");raw=Path(prereg["original_path"]).read_bytes()
    require(len(raw)==prereg["original_B"] and sha(raw)==prereg["original_SHA"] and list(z.ZSTD_VERSION)==[1,6,0],"Original real scene/source/version mismatch")
    a=z.ZstdCompressor(level=19,write_checksum=True,write_content_size=True,threads=0).compress(raw)
    whole=W/"actual_171_whole_file_lexical_diagnostic.zst";require(not whole.exists(),"Prior whole-stream evidence exists");whole.write_bytes(a);require(z.ZstdDecompressor().decompress(a)==raw,"Original whole-file Zstd exact roundtrip mismatch")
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
