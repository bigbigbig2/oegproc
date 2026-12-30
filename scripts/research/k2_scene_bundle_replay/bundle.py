"""Read-only OEGHSC01 research container reader. No catalog, source, or decoder imports.

This validates the serialized container; it is not a production ABI or GPU receiver.
Only callers' explicitly registered decoder IDs may be executed.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import re
import struct
import zlib

HEAD = struct.Struct("<8sHIIQI")
ENTRY = struct.Struct("<32sQQI")
MAGIC = b"OEGHSC01"
VERSION = 1
MAX_BLOBS = 4096
MAX_RECIPES = 512
MAX_METADATA = 4 << 20
MAX_BLOB = 512 << 20
MAX_SCENE = 1 << 30
HEX = re.compile(r"[0-9a-f]{64}\Z")
ROLE = re.compile(r"[A-Za-z0-9_.:-]{1,192}\Z")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact_read(f, n):
    data = f.read(n)
    require(len(data) == n, "Truncated container")
    return data


def unique_object(pairs):
    d = {}
    for key, value in pairs:
        require(key not in d, "Duplicate JSON member")
        d[key] = value
    return d


def integers(x, label):
    require(type(x) is list and (bool(x) or label == "slots")
            and all(type(i) is int and 0 <= i <= 65535 for i in x)
            and x == sorted(set(x)), f"Invalid {label}")
    return x


class Bundle:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.size = self.path.stat().st_size
        require(HEAD.size <= self.size <= MAX_SCENE, "Invalid scene size")
        with self.path.open("rb") as f:
            hd = exact_read(f, HEAD.size)
            magic, version, nb, nr, nm, crc = HEAD.unpack(hd)
            require(magic == MAGIC and version == VERSION, "Invalid magic/version")
            require(1 <= nb <= MAX_BLOBS and 1 <= nr <= MAX_RECIPES
                    and 1 <= nm <= MAX_METADATA, "Directory bounds")
            require(HEAD.size + nb * ENTRY.size + nm <= self.size, "Directory exceeds file")
            d = exact_read(f, nb * ENTRY.size)
            raw = exact_read(f, nm)
            require(zlib.crc32(d + raw) == crc, "Metadata/directory CRC")
            try:
                self.metadata = json.loads(raw, object_pairs_hook=unique_object,
                                           parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
            except (UnicodeError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid metadata") from exc
            self.prefix = f.tell()
        self.blobs = {}
        at = self.prefix
        for h, o, n, c in ENTRY.iter_unpack(d):
            require(o == at and 0 < n <= MAX_BLOB and o + n <= self.size,
                    "Invalid blob extent/offset")
            require(h.hex() not in self.blobs, "Duplicate blob digest")
            self.blobs[h.hex()] = (o, n, c)
            at += n
        require(at == self.size, "Trailing or missing blob bytes")
        m = self.metadata
        require(type(m) is dict and set(m) == {"version", "complete_closed_scene",
                                               "full_scene_logical_texels", "binding_sha", "recipes"},
                "Unknown scene metadata keys")
        require(type(m["version"]) is int and m["version"] == VERSION
                and type(m["complete_closed_scene"]) is bool
                and type(m["full_scene_logical_texels"]) is int
                and 0 < m["full_scene_logical_texels"] <= (1 << 40), "Invalid scene metadata values")
        binding = m["binding_sha"]
        require(type(binding) is str and bool(HEX.fullmatch(binding)) and binding in self.blobs,
                "Invalid or missing binding digest")
        require(type(m["recipes"]) is list and len(m["recipes"]) == nr, "Recipe count")
        self.routes = {}
        self.groups = set()
        self.slots = set()
        ids = set()
        refs = {binding}
        for q in m["recipes"]:
            require(type(q) is dict and set(q) == {"id", "decoder", "groups", "materials", "slots", "components"},
                    "Invalid recipe schema")
            require(type(q["id"]) is str and 0 < len(q["id"]) <= 192 and q["id"] not in ids,
                    "Invalid/duplicate recipe ID")
            ids.add(q["id"])
            require(type(q["decoder"]) is str and 0 < len(q["decoder"]) <= 192, "Invalid decoder ID")
            gs, ms, ss = (integers(q[k], k) for k in ("groups", "materials", "slots"))
            require(not (self.groups & set(gs) or self.slots & set(ss) or set(self.routes) & set(ms)),
                    "Overlapping group/material/slot")
            self.groups.update(gs)
            self.slots.update(ss)
            self.routes.update({mi: q for mi in ms})
            require(type(q["components"]) is list and 0 < len(q["components"]) <= MAX_BLOBS,
                    "Invalid component list")
            role_set = set()
            for c in q["components"]:
                require(type(c) is dict and set(c) == {"role", "sha256", "B"}, "Invalid component schema")
                role, h, n = c["role"], c["sha256"], c["B"]
                require(type(role) is str and bool(ROLE.fullmatch(role)) and role not in (".", "..")
                        and role not in role_set, "Invalid/duplicate component role")
                role_set.add(role)
                require(type(h) is str and bool(HEX.fullmatch(h)) and h in self.blobs
                        and type(n) is int and n == self.blobs[h][1], "Invalid/missing component")
                refs.add(h)
        require(refs == set(self.blobs), "Unreferenced blob")
        self.verified = set()

    def verify_blob(self, digest):
        require(type(digest) is str and digest in self.blobs, "Unknown blob")
        o, n, c = self.blobs[digest]
        sha = hashlib.sha256()
        crc = 0
        with self.path.open("rb") as f:
            f.seek(o)
            left = n
            while left:
                x = exact_read(f, min(left, 1 << 20))
                sha.update(x)
                crc = zlib.crc32(x, crc)
                left -= len(x)
        require(sha.hexdigest() == digest and crc == c, "Blob SHA/CRC mismatch")
        self.verified.add(digest)

    def blob(self, digest):
        require(type(digest) is str and digest in self.blobs, "Unknown blob")
        o, n, c = self.blobs[digest]
        with self.path.open("rb") as f:
            f.seek(o)
            x = exact_read(f, n)
        require(zlib.crc32(x) == c and hashlib.sha256(x).hexdigest() == digest, "Blob SHA/CRC mismatch")
        self.verified.add(digest)
        return x

    def components(self, mi):
        require(type(mi) is int and mi in self.routes, "Unknown material")
        return {v["role"]: v for v in self.routes[mi]["components"]}


def validate_binding_closure(bundle, md):
    """Validate actual closed-group routing from the already PAID binding, no source ledger.

    The qualified Bistro binding groups are connected components of material/live
    (bc,nm,mr,oc) source-slot sharing, with canonical minimum material ID.
    """
    require(type(md) is dict and bool(md), "Invalid binding material map")
    live = {}
    for mi, v in md.items():
        require(type(mi) is int and type(v) is dict and type(v.get("slots")) is dict,
                "Invalid paid binding descriptor")
        slots = {i for k,i in v["slots"].items() if k in ("bc","nm","mr","oc")}
        require(all(type(i) is int and 0 <= i <= 65535 for i in slots), "Invalid binding slot")
        live[mi] = slots
    parent = {mi:mi for mi in live}
    seen = {}
    def find(mi):
        while parent[mi] != mi:
            parent[mi] = parent[parent[mi]]
            mi = parent[mi]
        return mi
    for mi, slots in live.items():
        for s in slots:
            if s in seen:parent[find(mi)] = find(seen[s])
            else:seen[s] = mi
    comp = {}
    for mi in live:comp.setdefault(find(mi),set()).add(mi)
    groups = {min(g):g for g in comp.values()}
    for q in bundle.metadata["recipes"]:
        require(set(q["groups"]) <= set(groups), "Unknown paid binding closure group")
        members = set().union(*(groups[g] for g in q["groups"]))
        require(members == set(q["materials"]), "Recipe material closure mismatch")
        slots = set().union(*(live[mi] for mi in members))
        require(slots == set(q["slots"]), "Recipe live-slot closure mismatch")
    complete = set(bundle.routes) == set(md)
    require(bundle.metadata["complete_closed_scene"] == complete, "Incorrect complete-scene flag")
    if complete:require(set(groups)==bundle.groups and set(seen)==bundle.slots, "Incomplete paid binding closure")
    return dict(groups=len(groups),materials=len(md),slots=len(seen))
