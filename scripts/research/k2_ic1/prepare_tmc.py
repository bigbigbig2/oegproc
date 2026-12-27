"""Fetch only pinned BSD reference code and compile isolated CPU test executable."""
import hashlib
import os
from pathlib import Path
import re
import subprocess

from common import WORK, REPORT, file_hash, put, save, started

REVISION = "f891c019fea86e46bed367532248eb25e2c49503"
TMC = WORK / "tmc"


def fetch(path):
    target = TMC / Path(path).name
    if not target.exists():
        endpoint = "repos/MPEGGroup/mpeg-pcc-tmc2/contents/" + path + "?ref=" + REVISION
        env = dict(os.environ, GH_PROMPT_DISABLED="1", GH_PAGER="cat", GH_NO_UPDATE_NOTIFIER="1")
        raw = subprocess.check_output(["gh", "api", "-X", "GET", "-H",
                                      "Accept: application/vnd.github.raw+json", endpoint],
                                     env=env, timeout=60)
        put(target, raw)
    return target


def prepare():
    started()
    license_file = fetch("COPYING")
    assert b"Redistribution and use" in license_file.read_bytes()
    src = fetch("source/lib/PccLibEncoder/source/PCCEncoder.cpp")
    code = b"".join(src.read_bytes().splitlines(keepends=True)[6156:6615])
    cpp = code.decode("utf-8")
    assert cpp.strip().endswith("}") and cpp.count("PCCEncoder::") == 7
    declarations = re.findall(r"template <typename T>\s+(?:void|int) PCCEncoder::[^{]+", cpp)
    assert len(declarations) == 7
    put(TMC / "declarations.inc", "".join(d.replace("PCCEncoder::", "").strip() + ";\n"
                                         for d in declarations).encode())
    put(TMC / "upstream.inc", code)
    exe = TMC / "fill.exe"
    adapter = Path(__file__).with_name("tmc_adapter.cpp")
    # The installed MinGW 8 names the draft C++20 dialect c++2a.
    args = ["g++", "-std=c++2a", "-O2", "-I", str(TMC), str(adapter), "-o", str(exe)]
    if not exe.exists():
        subprocess.run(args, env=dict(os.environ, TMP=str(TMC), TEMP=str(TMC)), check=True, timeout=90)
    save(REPORT / "tmc_source.json", dict(revision=REVISION, lines=[6157, 6615],
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        flags=args[1:3], source=src.name, source_sha256=file_hash(src),
        adapter_sha256=file_hash(adapter), upstream_sha256=hashlib.sha256(code).hexdigest(),
        executable_sha256=file_hash(exe), license_sha256=file_hash(license_file)))
    print("MPEG upstream kernels ready", exe)


if __name__ == "__main__":
    prepare()
