"""Research-only one fixed 4x4 macro entropy restart. Source-free exact reformat
of existing real OEGHTK01 Q64 packets with original token codec helpers and
mature Zstandard. No source/decoder fitting, no new latent/quality decisions.
"""
import sys,os,pathlib,struct,zlib,hashlib,json,time
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import numpy as np,zstandard as zstd
ROOT=pathlib.Path(r"D:\oegproc")
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"scripts/research/k2_hierarchical_tokens"))
import packet as old
MAG=b"OEGHTG01";G=4;Q=64
HEADER=old.HEADER;ENTRY=old.ENTRY;CRC=old.CRC
SIZE=old.COARSE_BYTES+old.MASK_BYTES+Q
MAXRAW=G*G*SIZE;MAXREC=1+MAXRAW+CRC.size
Z=zstd.ZstdCompressor(level=12);D=zstd.ZstdDecompressor()
def sha(p):return hashlib.file_digest(pathlib.Path(p).open("rb"),"sha256").hexdigest()
def pack_group(rows):
    c=[];m=[];f=[]
    for cc,ff,mm in rows:
        assert int(mm.sum())==Q
        c.append(old._pack_coarse(cc));m.append(np.packbits(mm,axis=None,bitorder="big").tobytes());f.append(ff[mm].tobytes())
    raw=b"".join(c+m+f);assert len(raw)==len(rows)*SIZE
    comp=Z.compress(raw)
    v=(b"\x01"+comp) if len(comp)<len(raw) else (b"\x00"+raw)
    return v+CRC.pack(old._crc(v))
def encode(src,dest):
    assert src.qp_index==1
    ncol=(src.macro_cols+G-1)//G;nrow=(src.macro_rows+G-1)//G;n=ncol*nrow
    cbits=sum(int(v)<<i for i,v in enumerate(src.constant))
    h=HEADER.pack(MAG,old.VERSION,3,src.width,src.height,src.base.tobytes(),cbits,bytes.fromhex(src.model_sha),n)
    off=HEADER.size+n*ENTRY.size+CRC.size;idx=[];groups=[]
    with src.path.open("rb") as f:
        for gy in range(nrow):
            for gx in range(ncol):
                data=[src._read(f,mx,my)[0] for my in range(gy*G,min(src.macro_rows,(gy+1)*G)) for mx in range(gx*G,min(src.macro_cols,(gx+1)*G))]
                v=pack_group(data);idx.append(ENTRY.pack(off,len(v)));off+=len(v);groups.append(v)
    meta=h+b"".join(idx);dest.write_bytes(meta+CRC.pack(old._crc(meta))+b"".join(groups))
    assert dest.stat().st_size==off
class GroupPacket(old.Packet):
    """Same page-token assembly as original. Only independent entropy restart
    extent differs; per-page transient group cache resets with every request.
    """
    def __init__(self,path,modelsha):
        self.path=pathlib.Path(path);self.size=self.path.stat().st_size
        with self.path.open("rb") as f:
            h=f.read(HEADER.size)
            mg,v,flag,w,hh,base,cbits,digest,n=HEADER.unpack(h)
            assert mg==MAG and v==1 and flag==3 and cbits&~0x1ff==0
            old._validate_hw(w,hh)
            self.width=w;self.height=hh;self.macro_cols=w//256;self.macro_rows=hh//256;self.macro_count=self.macro_cols*self.macro_rows
            self.gcols=(self.macro_cols+G-1)//G;self.grows=(self.macro_rows+G-1)//G
            assert n==self.gcols*self.grows
            raw=f.read(n*ENTRY.size);crc=f.read(CRC.size)
            assert len(raw)==n*ENTRY.size and old._crc(h+raw)==CRC.unpack(crc)[0]
        self.qp_index=1;self.model_sha=digest.hex();self.model_sha256=self.model_sha
        assert self.model_sha==modelsha
        self.base=np.frombuffer(base,np.uint8).copy();self.constant=np.asarray([(cbits>>i)&1 for i in range(9)],dtype=bool)
        self.entries=tuple(ENTRY.iter_unpack(raw));self.index_read_bytes=HEADER.size+len(raw)+CRC.size
        pos=self.index_read_bytes
        for a,n in self.entries:assert a==pos and 5<=n<=MAXREC;pos+=n
        assert pos==self.size
        self.gcache={};self.granges={}
    def _entry(self,mx,my):
        assert 0<=mx<self.macro_cols and 0<=my<self.macro_rows
        return self.entries[(my//G)*self.gcols+mx//G]
    def _read(self,stream,mx,my):
        gx,gy=mx//G,my//G;key=(gx,gy);nb=0
        gw=min(G,self.macro_cols-gx*G);gh=min(G,self.macro_rows-gy*G);nc=gw*gh
        if key not in self.gcache:
            off,n=self._entry(mx,my);stream.seek(off);v=stream.read(n);nb=n
            assert len(v)==n and old._crc(v[:-4])==CRC.unpack(v[-4:])[0]
            if v[0]==0:raw=v[1:-4]
            elif v[0]==1:
                assert zstd.frame_content_size(v[1:-4])==nc*SIZE<=MAXRAW
                raw=D.decompress(v[1:-4],max_output_size=MAXRAW,allow_extra_data=False)
            else:raise ValueError("invalid group mode")
            assert len(raw)==nc*SIZE
            self.gcache[key]=raw;self.granges[key]=(off,n)
        raw=self.gcache[key];i=(my-gy*G)*gw+mx-gx*G
        c=old._unpack_coarse(raw[i*80:(i+1)*80])
        mask=np.unpackbits(np.frombuffer(raw[nc*80+i*32:nc*80+(i+1)*32],np.uint8),bitorder="big").reshape(16,16).astype(bool)
        assert int(mask.sum())==Q
        f=np.zeros((16,16),np.uint8);f[mask]=np.frombuffer(raw[nc*112+i*Q:nc*112+(i+1)*Q],np.uint8)
        return (c,f,mask),nb
    def read_record(self,mx,my):
        self.gcache={};self.granges={}
        return super().read_record(mx,my)
    def page_tokens(self,x,y):
        self.gcache={};self.granges={}
        out=super().page_tokens(x,y)
        self.last_page_stats.update({"actual_unique_group_records":len(self.gcache),"actual_decompressed_group_payload_bytes":sum(map(len,self.gcache.values())),"actual_read_group_ranges":list(self.granges.values())})
        assert len(self.gcache)<=4
        return out
def run(arm):
    a=json.loads((R/("actual_"+arm+"_scene_paid_packet_audit.json")).read_text("utf-8"))
    O=R/("actual_4x4_entropy_"+arm);O.mkdir(exist_ok=False)
    model=a["actual_scene_shared_model"]
    rows=[];reads=[];deps=[];uncompressed=[];t0=time.perf_counter()
    for rr in a["actual_rows"]:
        p=pathlib.Path(rr["packet"]["path"]);assert sha(p)==rr["packet"]["sha256"]
        src=old.Packet(p,expected_model_sha=model["sha256"])
        d=O/(str(rr["mi"])+".oeghtg");encode(src,d)
        gp=GroupPacket(d,model["sha256"]);f=0;local_read=0;local_dep=0
        assert np.array_equal(gp.base,src.base) and np.array_equal(gp.constant,src.constant)
        for my in range(src.macro_rows):
            for mx in range(src.macro_cols):
                # Original page assembler fed exactly same paid token values.
                aa=src.page_tokens(mx*256,my*256);bb=gp.page_tokens(mx*256,my*256)
                assert all(np.array_equal(x,y) for x,y in zip(aa,bb))
                f+=1
                z=gp.last_page_stats;n=z["actual_cold_page_read_bytes"];g=z["actual_unique_group_records"];u=z["actual_decompressed_group_payload_bytes"]
                reads.append(n);deps.append(g);uncompressed.append(u);local_read=max(local_read,n);local_dep=max(local_dep,g)
        rows.append({"mi":rr["mi"],"original_packet":{"B":p.stat().st_size,"SHA":sha(p)},"actual_group_packet":{"path":str(d),"B":d.stat().st_size,"SHA":sha(d)},"actual_pages_exact":f,"actual_groups":gp.gcols*gp.grows,"actual_max_group_page_read_B":local_read,"actual_max_group_dependencies":local_dep,"actual_native_hw":[gp.height,gp.width]})
    assert len(rows)==45 and sum(r["actual_pages_exact"] for r in rows)==6400
    # A fully paid scene-material locator for this alternative, actual model bytes unchanged.
    H=struct.Struct("<8sHIQ32s");E=struct.Struct("<IHHQ32s")
    idxrows=[]
    for r in rows:
        h,w=r["actual_native_hw"];p=r["actual_group_packet"];idxrows.append(E.pack(r["mi"],w,h,p["B"],bytes.fromhex(p["SHA"])))
    raw=H.pack(b"OEGSGIX1",1,len(rows),model["bytes"],bytes.fromhex(model["sha256"]))+b"".join(idxrows)
    idx=O/"actual_group_scene_index.oegscix";idx.write_bytes(raw+CRC.pack(old._crc(raw)))
    with idx.open("rb") as f:hh=f.read(H.size);ix=f.read(len(rows)*E.size);cc=f.read(4);assert f.read()==b"" and old._crc(hh+ix)==CRC.unpack(cc)[0]
    mg,v,n,b,sh=H.unpack(hh);assert mg==b"OEGSGIX1" and v==1 and n==45 and b==model["bytes"] and sh.hex()==model["sha256"]
    assert all(entry[0]==r["mi"] and entry[3]==r["actual_group_packet"]["B"] and entry[4].hex()==r["actual_group_packet"]["SHA"] for entry,r in zip(E.iter_unpack(ix),rows))
    orig=a["actual_paid_private_packet_B"];gg=sum(r["actual_group_packet"]["B"] for r in rows);full=gg+model["bytes"]+idx.stat().st_size
    d={"status":"ACTUAL_SOURCE_FREE_FIXED_4x4_ENTROPY_RESTART_EQUAL_ALL45_PAGE_TOKENS","arm":arm,"actual_original_scene_packet_audit_sha":sha(R/("actual_"+arm+"_scene_paid_packet_audit.json")),"actual_packets":len(rows),"actual_page_context_exact_count":6400,"actual_original_private_packet_B":orig,"actual_new_grouped_private_packet_B":gg,"actual_private_net_byte_delta_B":gg-orig,"actual_private_reduction_fraction":1-gg/orig,"actual_group_scene_index_B":idx.stat().st_size,"actual_group_scene_index_sha":sha(idx),"actual_same_paid_model_B":model["bytes"],"actual_same_paid_model_sha":model["sha256"],"actual_new_M0_total_B":full,"actual_with_existing_full_scene_binding_index_B":full+a["actual_old_scene_binding_index_B_retained_for_conservative_group_accounting"],"actual_M0_bpp_on_cohort_logical_texels":full*8/a["actual_cohort_native_logical_texels"],"actual_max_group_dependencies_in_independent_page":max(deps),"actual_max_page_cold_read_B_excluding_model":max(reads),"actual_page_cold_read_B_quantiles":np.quantile(reads,[0,.5,.95,1]).tolist(),"actual_max_bounded_group_uncompressed_bytes_per_page":max(uncompressed),"actual_elapsed_CPU_seconds":time.perf_counter()-t0,"scope":"Real all45 packet entropy reformat of same paid tokens, not a new learning/quality result. One independent 4x4 macro group codec with mature Zstd, actual paid directory/header/CRC and actual model fee. All6400 native macro context tokens identical to original; no neural output/BC/Mip target runtime claim, source or evaluation input not accessed. Only if actual material appearance qualified can this be considered a useful alternative." ,"actual_rows":rows}
    p=R/("actual_"+arm+"_4x4_entropy_restart_receipt.json");assert not p.exists();p.write_text(json.dumps(d,indent=2),"utf-8")
    print(json.dumps({k:v for k,v in d.items() if k!="actual_rows"},indent=2));print("SHA",sha(p))
if __name__=="__main__":run(sys.argv[1])
