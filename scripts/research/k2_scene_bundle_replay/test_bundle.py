"""Container/allowlist negative controls only; artificial bytes are not material evidence."""
import hashlib
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from bundle import Bundle,HEAD,ENTRY,MAGIC,validate_binding_closure
from basis_replay import BasisReplay,selected,CheckAssertions
import ast


def fixture():
    blobs=[b"binding validation fixture",b"not a native codec payload"]
    h=[hashlib.sha256(x).hexdigest() for x in blobs]
    m=dict(version=1,complete_closed_scene=True,full_scene_logical_texels=1,
           binding_sha=h[0],recipes=[dict(id="test",decoder="not_executed",groups=[0],materials=[0],slots=[],
                                         components=[dict(role="payload",sha256=h[1],B=len(blobs[1]))])])
    return m,blobs


def pack(meta,blobs,*,meta_bytes=None,offset_delta=0,magic=MAGIC,count_override=None):
    m=meta_bytes if meta_bytes is not None else json.dumps(meta,separators=(",",":")).encode()
    off=HEAD.size+len(blobs)*ENTRY.size+len(m)
    entries=[]
    for i,x in enumerate(blobs):
        entries.append(ENTRY.pack(hashlib.sha256(x).digest(),off+(offset_delta if i==0 else 0),len(x),zlib.crc32(x)))
        off+=len(x)
    dr=b"".join(entries)
    return HEAD.pack(magic,1,len(blobs) if count_override is None else count_override,
                     len(meta["recipes"]),len(m),zlib.crc32(dr+m))+dr+m+b"".join(blobs)


class TestContainer(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.p=Path(self.tmp.name)/"test.oegsc"
        self.m,self.b=fixture()
    def tearDown(self):self.tmp.cleanup()
    def put(self,x):
        self.p.write_bytes(x);return self.p
    def test_valid_container_empty_slots_and_paid_closure(self):
        b=Bundle(self.put(pack(self.m,self.b)))
        self.assertEqual(b.slots,set())
        self.assertEqual(b.blob(self.m["binding_sha"]),self.b[0])
        self.assertEqual(validate_binding_closure(b,{0:{"slots":{}}}),dict(groups=1,materials=1,slots=0))
    def test_short_header(self):
        with self.assertRaises(ValueError):Bundle(self.put(b"short"))
    def test_bad_magic(self):
        with self.assertRaises(ValueError):Bundle(self.put(pack(self.m,self.b,magic=b"BADMAGIC")))
    def test_directory_count_bound(self):
        with self.assertRaises(ValueError):Bundle(self.put(pack(self.m,self.b,count_override=4097)))
    def test_metadata_crc(self):
        x=bytearray(pack(self.m,self.b));x[HEAD.size+len(self.b)*ENTRY.size+1]^=1
        with self.assertRaises(ValueError):Bundle(self.put(x))
    def test_directory_extent(self):
        with self.assertRaises(ValueError):Bundle(self.put(pack(self.m,self.b,offset_delta=1)))
    def test_payload_sha_crc(self):
        x=bytearray(pack(self.m,self.b));x[-1]^=1
        b=Bundle(self.put(x))
        h=self.m["recipes"][0]["components"][0]["sha256"]
        with self.assertRaises(ValueError):b.blob(h)
        with self.assertRaises(ValueError):b.verify_blob(h)
    def test_unknown_component(self):
        self.m["recipes"][0]["components"][0]["sha256"]="0"*64
        with self.assertRaises(ValueError):Bundle(self.put(pack(self.m,self.b)))
    def test_duplicate_role(self):
        self.m["recipes"][0]["components"]*=2
        with self.assertRaises(ValueError):Bundle(self.put(pack(self.m,self.b)))
    def test_duplicate_json_member(self):
        raw=json.dumps(self.m,separators=(",",":")).encode().replace(b'"version":1',b'"version":1,"version":1',1)
        with self.assertRaises(ValueError):Bundle(self.put(pack(self.m,self.b,meta_bytes=raw)))
    def test_wrong_complete_binding_closure(self):
        b=Bundle(self.put(pack(self.m,self.b)))
        with self.assertRaises(ValueError):validate_binding_closure(b,{0:{"slots":{}},1:{"slots":{}}})
    def test_untrusted_code_rejected_before_read_or_execution(self):
        b=Bundle(self.put(pack(self.m,self.b)))
        with self.assertRaises(ValueError):selected(b,"f"*64,{"0"*64},{"anything"},{})
    def test_untrusted_full_sha_rejected_before_native_codec(self):
        b=Bundle(self.put(pack(self.m,self.b)))
        with self.assertRaisesRegex(ValueError,"Untrusted exact package SHA"):
            BasisReplay(b,Path(self.tmp.name)/"no_runtime", "0"*64)
    def test_original_assert_lift_under_optimize(self):
        # Pure boundary control, not a codec or generated material.
        mod=CheckAssertions().visit(ast.parse("def check(x):\n assert x == 1\n return x\n"))
        ast.fix_missing_locations(mod);ns={};exec(compile(mod,"<validation>","exec",optimize=2),ns)
        self.assertEqual(ns["check"](1),1)
        with self.assertRaises(ValueError):ns["check"](2)


if __name__=="__main__":unittest.main()
