"""CPU byte-format tests only. No reconstruction/model/visual claim."""
from pathlib import Path
import hashlib
import json
import struct
import tempfile
import unittest

import numpy as np

import packet as p


MODEL = hashlib.sha256(b"research codec model identity test").hexdigest()


def example(w, h, ratio, *, repeated=False):
    rng = np.random.default_rng(109)
    c = np.zeros((h//32,w//32), np.uint16) if repeated else rng.integers(
        0,1024,(h//32,w//32),dtype=np.uint16)
    f = np.zeros((h//16,w//16), np.uint8) if repeated else rng.integers(
        0,256,(h//16,w//16),dtype=np.uint8)
    m = np.zeros_like(f,dtype=bool)
    for j in range(0,m.shape[0],16):
        for i in range(0,m.shape[1],16):
            ids = rng.choice(256,int(256*ratio),replace=False)
            tile = np.zeros(256,bool)
            tile[ids] = True
            m[j:j+16,i:i+16] = tile.reshape(16,16)
    return c,f,m,np.arange(9,dtype=np.uint8),np.arange(9)%2==0


def reference(c,f,m,x,y):
    def gather(v,stride):
        xx=np.arange((x-64)//stride,(x-64)//stride+384//stride)%v.shape[1]
        yy=np.arange((y-64)//stride,(y-64)//stride+384//stride)%v.shape[0]
        return v[yy[:,None],xx[None,:]]
    return gather(c,32),gather(np.where(m,f,0),16),gather(m,16)


class TestPacket(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.dir=Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self,name,w,h,ratio,**kwargs):
        c,f,m,base,constant=example(w,h,ratio,**kwargs)
        path=self.dir/name
        ledger=p.write_packet(path,c,f,m,base,constant,MODEL)
        self.assertEqual(path.stat().st_size,ledger["actual_bytes"])
        self.assertEqual(ledger["actual_bytes"],
                         ledger["header_bytes"]+ledger["directory_bytes"]+
                         ledger["header_crc_bytes"]+ledger["actual_record_bytes"])
        return path,ledger,(c,f,m,base,constant)

    def assert_page(self,pack,c,f,m,x,y):
        actual=pack.page_tokens(x,y)
        for q,r in zip(actual,reference(c,f,m,x,y)):
            np.testing.assert_array_equal(q,r)
        stats=pack.last_page_stats
        self.assertEqual(stats["distinct_macro_records"],len(stats["read_ranges"]))
        self.assertEqual(stats["actual_record_read_bytes"],
                         sum(x["length"] for x in stats["read_ranges"]))
        self.assertLessEqual(stats["distinct_macro_records"],9)
        self.assertEqual(stats["actual_cold_page_read_bytes"],
                         pack.index_read_bytes+stats["actual_record_read_bytes"])
        self.assertEqual(stats["crop_xyxy"],[48,48,336,336])

    def test_masks_rates_and_actual_indices(self):
        for ratio in (0,.25,.75,1):
            with self.subTest(ratio=ratio):
                path,ledger,(c,f,m,base,constant)=self.write(str(ratio),1024,768,ratio)
                pack=p.Packet(path,expected_model_sha=MODEL)
                np.testing.assert_array_equal(pack.base,base)
                np.testing.assert_array_equal(pack.constant,constant)
                self.assertEqual(pack.model_sha,MODEL)
                self.assertEqual(ledger["pre_storage_raw_coarse_bytes"],pack.macro_count*80)
                self.assertEqual(ledger["pre_storage_raw_fine_mask_bytes"],pack.macro_count*32)
                self.assertEqual(ledger["pre_storage_raw_active_fine_bytes"],int(m.sum()))
                for my in range(pack.macro_rows):
                    for mx in range(pack.macro_cols):
                        a,b,k=pack.read_record(mx,my)
                        np.testing.assert_array_equal(a,c[my*8:my*8+8,mx*8:mx*8+8])
                        np.testing.assert_array_equal(k,m[my*16:my*16+16,mx*16:mx*16+16])
                        np.testing.assert_array_equal(b,np.where(k,f[my*16:my*16+16,mx*16:mx*16+16],0))
                for x,y in [(0,0),(256,256),(768,512),(-256,-256),(1024,768)]:
                    self.assert_page(pack,c,f,m,x,y)

    def test_single_macro_wrap_and_zstd(self):
        path,ledger,(c,f,m,*_)=self.write("one",256,256,0,repeated=True)
        self.assertEqual(ledger["zstd_records"],1)
        pack=p.Packet(path)
        self.assert_page(pack,c,f,m,0,0)
        self.assertEqual(pack.last_page_stats["distinct_macro_records"],1)
        self.assert_page(pack,c,f,m,256,-256)

    def test_large_packet_reads_only_local_records(self):
        path,ledger,(c,f,m,*_)=self.write("large",4096,4096,.75)
        pack=p.Packet(path)
        self.assert_page(pack,c,f,m,1024,1024)
        self.assertEqual(pack.last_page_stats["distinct_macro_records"],9)
        self.assertLess(pack.last_page_stats["actual_record_read_bytes"],
                        ledger["actual_record_bytes"]//10)
        self.assertLess(pack.last_page_stats["actual_cold_page_read_bytes"],ledger["actual_bytes"])

    def test_corrupt_header_model_offset_payload_trailing(self):
        path,ledger,_=self.write("base",512,512,.25)
        data=path.read_bytes() # tests only; runtime reader never uses this
        pack=p.Packet(path)
        with self.assertRaisesRegex(ValueError,"model SHA"):
            p.Packet(path,expected_model_sha="00"*32)
        q=bytearray(data);q[20]^=1
        (self.dir/"header").write_bytes(q)
        with self.assertRaisesRegex(ValueError,"header/directory"):
            p.Packet(self.dir/"header")
        q=bytearray(data);off,length=pack.entries[0];q[off+1]^=1
        (self.dir/"payload").write_bytes(q)
        a=p.Packet(self.dir/"payload") # header and unrelated payload unaffected
        with self.assertRaisesRegex(ValueError,"record CRC"):
            a.read_record(0,0)
        a.read_record(1,1)
        q=bytearray(data);q[p.HEADER.size:p.HEADER.size+8]=struct.pack("<Q",0)
        j=p.HEADER.size+pack.directory_bytes
        q[j:j+4]=p.CRC.pack(p._crc(q[:j]))
        (self.dir/"offset").write_bytes(q)
        with self.assertRaisesRegex(ValueError,"out-of-bounds"):
            p.Packet(self.dir/"offset")
        (self.dir/"trailing").write_bytes(data+b"x")
        with self.assertRaisesRegex(ValueError,"trailing"):
            p.Packet(self.dir/"trailing")

    def test_invalid_tokens_and_page_origins(self):
        c,f,m,b,k=example(512,512,.25)
        q=c.copy();q[0,0]=1024
        with self.assertRaises(ValueError):
            p.write_packet(self.dir/"bad",q,f,m,b,k,MODEL)
        with self.assertRaises(ValueError):
            p.write_packet(self.dir/"bad",c,f,m.astype(np.uint8),b,k,MODEL)
        path,_,_=self.write("p",512,512,.25)
        pack=p.Packet(path)
        with self.assertRaises(ValueError):
            pack.page_tokens(16,0)
        with self.assertRaises(ValueError):
            pack.read_record(2,0)

    def test_paid_decoder_qp(self):
        c,f,m,b,k=example(512,512,.25)
        m[:]=False
        for y in range(0,m.shape[0],16):
            for x in range(0,m.shape[1],16):m[y:y+4,x:x+16]=True
        a=self.dir/'paid_qp'
        ledger=p.write_packet(a,c,f,m,b,k,MODEL,qp_index=1);pack=p.Packet(a,expected_model_sha=MODEL)
        self.assertEqual(pack.qp_index,1);self.assertEqual(ledger['paid_decoder_qp'],1)
        np.testing.assert_array_equal(pack.read_record(0,0)[2],m[:16,:16])
        with self.assertRaisesRegex(ValueError,'paid material QP'):
            p.write_packet(self.dir/'bad_qp',c,f,m,b,k,MODEL,qp_index=2)

    def test_coarse_all_boundary_codes(self):
        a=np.resize(np.array([0,1,255,256,511,512,1022,1023],np.uint16),(8,8))
        self.assertEqual(len(p._pack_coarse(a)),80)
        np.testing.assert_array_equal(p._unpack_coarse(p._pack_coarse(a)),a)


if __name__=="__main__":
    unittest.main(verbosity=2)
