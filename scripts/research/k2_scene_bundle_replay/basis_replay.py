"""Source-free actual OEGHSC basis-family replay (M0 research, no production claims).

Trusted, SHA-allowlisted packed source is parsed into only the original decode
functions, constants, and classes; original asserts are mechanically elevated to
ValueError so validation remains active under python -O. No arbitrary package code,
catalog, source asset, native cache or original receiver source path is consulted.
Generic LERC runtime is explicit and version/hash pinned.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import io
import json
import math
import sys
import struct
import time
import zlib
from pathlib import Path
import numpy as np
import cv2
import PIL
from PIL import Image, features
import zstandard as zstd
from bundle import Bundle, require, validate_binding_closure

BIND = "d0ad81509e1608971d97eb2d655a19f23a25867ba936a1ba547dcbf7562d17e4"
BASIS = "f93b2ed6ce0396cf622b335f866f66183a7c034e1b01da839fb1ad94940786ee"
SLOT = {"0732d71d97e0e7327ea0b3c3616578d3883ca63201229e0333269c521e2b425c",
        "ea970b45e90c79c6f98875decb9977ef07767f09b1aec01c86d8f87cafe29aaa"}
BIND_CODE = "8b4daf1380113982040c58df49f47031ce4329f76c4e81fbe491b3830bb89434"
MAP_CODE = "df3b353ded1d4081ac98f4827a95333b5144c7c9913cbff879bcb9be0a54f699"
GLTF_CODE = "a45e17c07e5cf32aa48b56866609741fd62ec9df74125f06d2401dc036e6d19d"
DDNA_CODE = "426dd17bc0a943a85440574153bd09b6a50d5d921d10ecb9389893b94debf252"
TILED = "80572758fa9a3b6c56a73360dcd89e00f5ddc98f4b186febf02c470e26c1eb61"
TILED_RX = "f2ef3091a035d7aaf3ce44a60c634e136c55c49af7cb4708b9b919456aecdb0f"
LERC_FILES = {
    "__init__.py": "40ded0a8dc13621ea8c63eb63a7b2e7f832fc58a2f3935cc8dff6172e73869ce",
    "_lerc.py": "f034b7f504334bcdaae856fd6936d7e837e397bfccf5593eac07ea84795ca3cb",
    "Lerc.dll": "10b119718fbd5c3f73c31c1284245642d77804c123d8b72443753cd567fe3b82",
}
FAMILIES = ("oeg_hbs_source_slot_v1", "oeg_hbs_tiled_source_slot_v1")


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class CheckAssertions(ast.NodeTransformer):
    def visit_Assert(self, node):
        # Same test and message semantics for immutable original code. Preserve
        # expression evaluation exactly once, independent of Python optimize flag.
        msg = node.msg or ast.Constant("Original decoder validation failed")
        out = ast.If(test=ast.UnaryOp(op=ast.Not(), operand=node.test),
                     body=[ast.Raise(exc=ast.Call(func=ast.Name(id="ValueError", ctx=ast.Load()),
                                                 args=[msg], keywords=[]), cause=None)],
                     orelse=[])
        return ast.copy_location(out, node)


def selected(bundle, digest, allowed, names, namespace):
    require(digest in allowed, "Unapproved decoder source digest")
    raw = bundle.blob(digest)
    tree = ast.parse(raw, filename=f"<paid:{digest}>")
    statements = []
    got = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            n = {node.name}
        elif isinstance(node, ast.Assign):
            n = {t.id for t in node.targets if isinstance(t, ast.Name)}
        else:
            continue
        if n & names:
            require(n <= names and not got & n, "Unexpected selected source definition")
            got |= n
            statements.append(node)
    require(got == names, "Missing selected source definitions")
    mod = ast.Module(body=statements, type_ignores=[])
    mod = CheckAssertions().visit(mod)
    ast.fix_missing_locations(mod)
    require(not any(isinstance(n, ast.Assert) for n in ast.walk(mod)), "Unexpected unconverted assertion")
    exec(compile(mod, f"<paid:{digest}>", "exec", optimize=0), namespace)
    return namespace


def fixed_lerc(folder):
    p = Path(folder).resolve()
    entries = {}
    for name, expected in LERC_FILES.items():
        f = p / name
        got = sha_file(f)
        require(got == expected, f"Unapproved LERC runtime file: {name}")
        entries[name] = {"B": f.stat().st_size, "sha256": got}
    name = "_oeg_bundle_trusted_lerc"
    spec = importlib.util.spec_from_file_location(name, p / "__init__.py",
                                                   submodule_search_locations=[str(p)])
    require(spec is not None and spec.loader is not None, "LERC runtime loader")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    require(module.__version__ == "4.1.1", "Unexpected LERC runtime version")
    require(features.version("jpg_2000") == "2.5.4", "Unexpected OpenJPEG runtime")
    require(zstd.__version__ == "0.26.0", "Unexpected Zstandard runtime version")
    require(np.__version__ == "2.5.5" and cv2.__version__ == "5.1.0"
            and PIL.__version__ == "13.0.0", "Unexpected qualified numeric runtime version")
    return module, {"lerc": module.__version__, "lerc_files": entries,
                    "openjpeg": features.version("jpg_2000"), "zstandard": zstd.__version__,
                    "numpy": np.__version__, "opencv": cv2.__version__, "pillow": PIL.__version__,
                    "python": sys.version}


class BasisReplay:
    def __init__(self, bundle, lerc_folder, expected_package_sha):
        self.bundle = bundle
        require(type(expected_package_sha) is str and len(expected_package_sha)==64 and
                sha_file(bundle.path)==expected_package_sha,"Untrusted exact package SHA: native parser not called")
        # Fixed shared conversion source is not optional collateral of another route.
        for h,n in ((GLTF_CODE,75212),(DDNA_CODE,6218),(BIND_CODE,67099),(MAP_CODE,65983)):
            require(h in bundle.blobs and bundle.blobs[h][1]==n,
                    "Missing required_basis_global_resource_SHA "+h)
        self.lerc, self.runtime = fixed_lerc(lerc_folder)
        # The current actual scene binding is an immutable paid source-free input,
        # not a free prior or source manifest. Other binding revisions need explicit registration.
        require(bundle.metadata["binding_sha"] == BIND, "Unqualified paid binding revision")
        self.binding = bundle.blob(BIND)
        ns = dict(np=np, cv2=cv2, json=json, struct=struct, zstd=zstd, zlib=zlib,
                  MAGIC_BISTRO_SG=b"OEGBSG01", crc32_u32=lambda b: zlib.crc32(b) & 0xffffffff)
        # Current full bundle already pays the exact original shared conversion code
        # blobs; load only these three pure functions from their paid identities.
        selected(bundle, GLTF_CODE, {GLTF_CODE}, {"_linear_to_srgb", "_srgb_to_linear"}, ns)
        selected(bundle, DDNA_CODE, {DDNA_CODE}, {"specgloss_to_metalrough"}, ns)
        selected(bundle, BIND_CODE, {BIND_CODE}, {"decode_bistro_material_bindings_independent",
                                                   "resize_slot_strip_u8", "eval_strip_sg2mr_f32"}, ns)
        selected(bundle, MAP_CODE, {MAP_CODE}, {"_eval_bistro_crop_maps"}, ns)
        self.physical = ns
        md = ns["decode_bistro_material_bindings_independent"](self.binding)
        self.md = {v["mat_index"]: v for v in md}
        require(len(md) == len(self.md), "Duplicate paid binding material")
        for mi, q in self.md.items():
            h,w = q["display_hw_svbrdf"]
            require(type(mi) is int and 0 <= mi <= 65535 and type(h) is int and type(w) is int
                    and 0 < h <= 16384 and 0 < w <= 16384 and h*w <= 67108864, "Binding shape bounds")
        require(set(bundle.routes) <= set(self.md), "Unknown material in route")
        if bundle.metadata["complete_closed_scene"]:
            require(set(bundle.routes) == set(self.md), "Incomplete complete-scene material routes")
            texels = sum(v["display_hw_svbrdf"][0] * v["display_hw_svbrdf"][1] for v in self.md.values())
            require(texels == bundle.metadata["full_scene_logical_texels"], "Logical source texel mismatch")
        self.closure = validate_binding_closure(bundle,self.md)
        self.decoder_cache = {}
        self.code_used = {GLTF_CODE, DDNA_CODE, BIND_CODE, MAP_CODE}

    def _role(self, c, role, allowed):
        require(role in c and c[role]["sha256"] in allowed, f"Unknown/missing {role} revision")
        return c[role]["sha256"]

    def _decoders(self, mi):
        q = self.bundle.routes[mi]
        dec = q["decoder"]
        require(dec in FAMILIES, f"Unregistered family {dec}")
        c = self.bundle.components(mi)
        require(c.get("shared_sg2mr_binding", {}).get("sha256") == BIND, "Wrong paid shared binding")
        self._role(c,"reference_original_binding.py",{BIND_CODE})
        self._role(c,"reference_original_maps.py",{MAP_CODE})
        if dec == FAMILIES[0]:
            sh = self._role(c,"reference_slot_decoder.py",SLOT)
            ba = self._role(c,"reference_basis_decoder.py",{BASIS})
        else:
            sh = self._role(c,"reference_tiled_inner.py",SLOT)
            ba = self._role(c,"reference_tiled_sg2mr.py",{BASIS})
        th = self._role(c,"reference_tiled_slot.py",{TILED}) if dec == FAMILIES[1] else None
        rh = self._role(c,"reference_tiled_receiver.py",{TILED_RX}) if dec == FAMILIES[1] else None
        key = dec, sh, ba, th, rh
        if key in self.decoder_cache:return self.decoder_cache[key]
        ns = dict(np=np, zstd=zstd, lerc=self.lerc, Image=Image, io=io, struct=struct,
                  zlib=zlib, hashlib=hashlib)
        names = {"MAGIC","HEADER","ENTRY","CRC","CONSTANT","ZSTD","PNG","LERC_MODE","J2K",
                 "BOUNDED_CONSTANT","MASK_PALETTE_PNG","MODES","crc","channels","decode_field","decode_slot"}
        selected(self.bundle,sh,SLOT,names,ns)
        bs = dict(np=np, ns=self.physical,decode_slot=ns["decode_slot"])
        selected(self.bundle,ba,{BASIS},{"canonical_fields","material_strips"},bs)
        self.code_used.update((sh,ba))
        if dec == FAMILIES[0]:
            result = bs, None, None
        else:
            th = self._role(c,"reference_tiled_slot.py",{TILED})
            rh = self._role(c,"reference_tiled_receiver.py",{TILED_RX})
            ts = dict(Path=Path,np=np,struct=struct,math=math,hashlib=hashlib,zlib=zlib,
                      decode_slot=ns["decode_slot"],crc=ns["crc"],channels=ns["channels"])
            selected(self.bundle,th,{TILED},{"MAGIC","T","H","E","C","TiledSlot"},ts)
            tr = dict(np=np,ns=self.physical,canonical_fields=bs["canonical_fields"],TiledSlot=ts["TiledSlot"])
            selected(self.bundle,rh,{TILED_RX},{"material_desc","expected","quant","canonical_strip","Material"},tr)
            self.code_used.update((th,rh))
            result = bs, ts, tr
        self.decoder_cache[key] = result
        return result

    def _slots(self, mi, tiled=False):
        q = self.bundle.routes[mi]
        c = self.bundle.components(mi)
        expect = {int(i) for role,i in self.md[mi]["slots"].items() if role in ("bc","nm","mr","oc")}
        ids = {int(role.split(":")[1]):v for role,v in c.items()
               if role.startswith("slot:") and len(role.split(":")) == 2
               and role.split(":")[1].isdigit()}
        require(set(ids) == set(q["slots"]) and expect <= set(ids), "Wrong paid slot closure")
        if not tiled:
            return {i:self.bundle.blob(ids[i]["sha256"]) for i in expect}
        _,ts,_ = self._decoders(mi)
        out={}
        for i in expect:
            h=ids[i]["sha256"]
            self.bundle.verify_blob(h)   # explicit whole-component startup trust, not local page fee
            o,n,_=self.bundle.blobs[h]
            out[i]=ts["TiledSlot"](self.bundle.path,o,n)
        return out

    def stripes(self, mi):
        require(type(mi) is int and mi in self.bundle.routes,"Unknown material")
        bs,ts,tr = self._decoders(mi)
        try:
            if ts is None:
                yield from bs["material_strips"](mi,self.binding,self._slots(mi))
            else:
                yield from tr["Material"](mi,self.binding,self._slots(mi,tiled=True)).full_strips()
        except (IndexError, KeyError, struct.error, OverflowError, TypeError, zstd.ZstdError) as exc:
            raise ValueError("Invalid selected paid component") from exc

    def native_hash(self, mi):
        require(type(mi) is int and mi in self.bundle.routes,"Unknown material")
        shape=(*self.md[mi]["display_hw_svbrdf"],9)
        at=0; h=hashlib.sha256();start=time.monotonic()
        for a in self.stripes(mi):
            require(a.dtype==np.uint8 and a.ndim==3 and a.shape[1:]==shape[1:]
                    and 0<len(a)<=512 and at+len(a)<=shape[0],"Unexpected native strip")
            h.update(np.ascontiguousarray(a).tobytes());at+=len(a)
        require(at==shape[0],"Incomplete native output")
        return dict(material=mi,decoder=self.bundle.routes[mi]["decoder"],actual_native_shape=list(shape),
                    actual_native_code_SHA=h.hexdigest(),actual_native_bytes=shape[0]*shape[1]*9,
                    actual_seconds=time.monotonic()-start)

    def page(self, mi,x,y):
        _,ts,tr=self._decoders(mi)
        require(ts is not None,"Whole-slot family has no bounded page API")
        return tr["Material"](mi,self.binding,self._slots(mi,tiled=True)).page(x,y)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path,required=True);p.add_argument("--lerc-package",type=Path,required=True)
    p.add_argument("--expected-package-sha",required=True,help="Explicit trusted exact full package digest, not a digest chosen by the package")
    p.add_argument("--materials",type=int,nargs="+");p.add_argument("--all",action="store_true")
    args=p.parse_args();require(bool(args.materials)!=args.all,"Choose --materials or --all")
    cv2.setNumThreads(2);b=Bundle(args.pack);rx=BasisReplay(b,args.lerc_package,args.expected_package_sha)
    mats=sorted(mi for mi,q in b.routes.items() if q["decoder"] in FAMILIES) if args.all else args.materials
    print(json.dumps({"status":"ACTUAL_SOURCE_FREE_BASIS_REPLAY_BEGIN","actual_package_SHA":sha_file(args.pack),
                      "actual_package_B":b.size,"runtime":rx.runtime,"materials":mats}),flush=True)
    for mi in mats:print(json.dumps(rx.native_hash(mi)),flush=True)
    print(json.dumps({"status":"ACTUAL_SOURCE_FREE_BASIS_REPLAY_COMPLETE","actual_materials":len(mats),
                      "actual_trusted_paid_code_sha":sorted(rx.code_used),
                      "actual_distinct_component_verified":len(b.verified),
                      "scope":"M0 native CPU hashes, no Mip/BC/target GPU or visual product proof."}),flush=True)

if __name__=="__main__":main()
