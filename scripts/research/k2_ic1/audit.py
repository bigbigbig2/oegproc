"""Read-only recomputation of K2-IC1 costs and paired measurements; publish a single summary."""
from collections import Counter
from pathlib import Path
import csv
import io
import statistics
import struct
import zlib

from common import (np, ROOT, REPORT, WORK, REG, LOCK, NREF, previous, read, save, put,
                    file_hash, sha, started, slot_meta, original)
from direct import SAMPLE, MATERIALS, ARMS, slot_arm
from study import PACKS, NAMES, CASES
from capacity import MODES
from measure import groups

N = 1050988544
P = 512 ** 2
MEAN = statistics.fmean


def check_measures(entry):
    assert len(entry["probes"]) == 10 and all(0 <= x <= 1 for x in entry["probes"])
    assert entry["active"] == groups(entry["probes"])
    if entry["dielectric_texels"] < 32:
        assert entry["metal_p99"] is None


def uv():
    rates = read(previous.REPORT_DIR / "final_decision.json")["stage2a_whole_scene_configurations"]
    target = rates["s2a_uv_only_target"]
    assert target["B_total_bytes"] == target["B_slot_packets_total_bytes"] + 21183 == 32601747
    assert round(8 * target["B_total_bytes"] / N, 6) == target["bpp_vs_svbrdf_display_1051M"]
    mats = {i:read(REPORT / f"direct_mat_{i}.json") for i in MATERIALS}
    assert {s for m in mats.values() for s in m["slots"]} == set(SAMPLE)
    results = {}
    frozen = read(REPORT / "direct_frozen.json")
    for arm in ARMS:
        sizes = {}
        for s in SAMPLE:
            path = slot_arm(s, arm)
            row = read(REPORT / f"direct_slot_{s}.json")["arms"][arm]
            assert file_hash(path) == row["sha"] == frozen[path.name]
            assert path.stat().st_size == row["bytes"] == len(original(s)) + row["delta_bytes"]
            assert row["protected_input_changes"] == 0
            sizes[s] = row["bytes"]
        saved = sum(len(original(s)) for s in SAMPLE) - sum(sizes.values())
        derived = target["B_total_bytes"] - saved
        item = dict(slot_sizes=sizes, total=sum(sizes.values()), saved=saved,
                    substitute_only_bytes=derived, substitute_only_bpp=8 * derived / N)
        for scope in ("native", "box_mip1"):
            entries = [m["results"][arm][scope] for m in mats.values()]
            for e in entries:
                check_measures(e)
            metrics = {k:MEAN(e["active"][k] for e in entries) for k in ("ordinary", "grazing", "specular")}
            metrics["rswd"] = MEAN(e["rswd"] for e in entries)
            for k in ("ordinary", "grazing"):
                diffs = {i:m["results"][arm][scope]["active"][k] -
                         m["results"]["original"][scope]["active"][k] for i, m in mats.items()}
                metrics["delta_" + k] = diffs
                metrics["rim_" + k] = MEAN(e["rim"][k] for e in entries if e["rim"])
            item[scope] = metrics
        results[arm] = item
    return results


def paired(rows, new, old):
    result = {}
    for key in ("ordinary", "grazing", "motion", "edge32", "rswd"):
        diffs = [r[new][key] - r[old][key] for r in rows]
        result[key] = dict(mean=MEAN(diffs), median=statistics.median(diffs),
                           better=sum(x < 0 for x in diffs), tied=sum(x == 0 for x in diffs),
                           worse=sum(x > 0 for x in diffs))
    result["consistent"] = (all(result[m]["better"] * 2 > len(rows) and result[m]["mean"] < 0
                                for m in ("ordinary", "grazing")) and result["motion"]["mean"] <= 0)
    return result


def main_rows():
    rows = []
    frozen = read(REPORT / "capacity_frozen.json")
    for key in CASES:
        path = REPORT / f"capacity_{key}.json"
        assert frozen[key] == file_hash(path)
        info = read(path)
        views = read(REPORT / f"views_{key}.json")
        assert info["key"] == views["key"] == key and info["malformed_rejected"] == 4
        directory = PACKS / key
        assert file_hash(directory / "base.oegk2b3") == info["base_sha"]
        assert (directory / "c9.zst").stat().st_size == info["zstd_bytes"]
        assert sum((directory / p).stat().st_size for p in views["bc"]) == views["bc_dds_bytes"]
        assert all(file_hash(directory / p) == h for p, h in views["bc"].items())
        for i, mode in enumerate(MODES):
            packet = (directory / (mode + ".ic1")).read_bytes()
            desc = info["packets"][mode]
            # Check independently of the codec: fixed 8-byte prefix, 12 lengths, trailing CRC.
            assert packet[:5] == b"IC1\0" + bytes([i]) and int.from_bytes(packet[6:8], "little") == 512
            sizes = struct.unpack_from("<12I", packet, 8)
            assert sha(packet) == desc["sha"] and sha(packet[56:56 + sizes[0]]) == info["base_sha"]
            assert len(packet) == desc["size"] == sum(sizes) + 60 == sum(desc["costs"].values())
            assert zlib.crc32(packet[:-4]) == int.from_bytes(packet[-4:], "little")
        assert info["packets"]["exact"]["decoded"] == info["source"]
        rates = {m:obj["size"] * 8 / P for m, obj in info["packets"].items()}
        rates.update(direct=8*info["base_bytes"]/P, zstd=8*info["zstd_bytes"]/P, BC=8*views["bc_dds_bytes"]/P)
        measurements = {}
        for name, entry in views["results"].items():
            check_measures(entry)
            label = "prior" if name in ("router", "S2A") else name
            measurements[label] = dict(**entry["active"], rswd=entry["rswd"], motion=entry["motion"],
                                       edge32=entry["edge32"], full_ordinary=entry["full"]["ordinary"],
                                       full_grazing=entry["full"]["grazing"])
        assert len(measurements) == 10
        rows.append(dict(key=key, info=info, rates=rates, metrics=measurements))
    return rows


def cohort(rows):
    metrics = [r["metrics"] for r in rows]
    mean_values = {m:{k:MEAN(r[m][k] for r in metrics) for k in metrics[0][m]} for m in metrics[0]}
    rates = {k:MEAN(r["rates"][k] for r in rows) for k in rows[0]["rates"]}
    rates["locator_only"] = MEAN(r["info"]["packets"]["band"]["costs"]["locator"]*8/P for r in rows)
    incremental = {}
    for mode in ("exact", "select"):
        total = Counter()
        for row in rows:
            total.update(row["info"]["packets"][mode]["costs"])
        incremental[mode] = {k:v * 8 / (P*len(rows)) for k, v in total.items()}
        assert abs(sum(incremental[mode].values()) - rates[mode]) < 1e-9
    comparisons = [("band", "shift"), ("band", "direct"), ("select", "fixed"),
                   ("select", "band"), ("swap", "C9"), ("mean", "C9"), ("swap", "mean")]
    return dict(n=len(rows), nonempty=sum(r["info"]["band_texels"] > 0 for r in rows),
                mean_metrics=mean_values, bpp=rates, sections_bpp=incremental,
                paired={new + "-" + old:paired(metrics, new, old) for new, old in comparisons})


def publish():
    started()
    rows = main_rows()
    groups_out = {"NREF":cohort(rows[:len(NAMES)]), "Bistro":cohort(rows[len(NAMES):]), "pool":cohort(rows)}
    report = dict(commit=REG, protocol_sha=LOCK, capacity=groups_out, direct=uv(),
                  packet_count=len(rows)*len(MODES), direct_count=len(SAMPLE)*len(ARMS),
                  flip_pairs=len(rows)*10*10+len(MATERIALS)*len(ARMS)*2*10,
                  exact_closures=len(rows), malformed_rejected=sum(r["info"]["malformed_rejected"] for r in rows))
    table = io.StringIO()
    fields = ["key","case","bpp","band_fraction","locator_B", *rows[0]["metrics"]["C9"].keys()]
    writer = csv.DictWriter(table, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        for name, metrics in row["metrics"].items():
            writer.writerow(dict(key=row["key"], case=name, bpp=row["rates"].get(name),
                band_fraction=row["info"]["band_texels"]/P,
                locator_B=row["info"]["packets"]["band"]["costs"]["locator"], **metrics))
    put(REPORT / "paired.csv", table.getvalue().encode())
    save(REPORT / "summary.json", report)
    paths = [p for folder in (WORK, REPORT, Path(__file__).resolve().parent)
             for p in folder.rglob("*") if p.is_file() and p.name != "manifest.json"]
    # Include each bound input once, even when two materials share a slot.
    from common import BIND, SLOTS, sg, paths as project_paths
    inputs = {NREF / "manifest.json", BIND}
    for key in NAMES:
        inputs.add(previous.STEP1_PROBE_DIR / "nref_packets" / (key + "_b3_router.oegk2b3"))
        entry = read(NREF / "manifest.json")["assets"][key]
        inputs.update(ROOT / entry[field]["path"] for field in ("P_f32", "C_u8"))
    materials = set(MATERIALS) | {int(k[3:]) for k in CASES if k.startswith("mat")}
    bindings = sg.decode_bistro_material_bindings_independent(BIND.read_bytes())
    images = {i for md in bindings if md["mat_index"] in materials
              for role,i in md["slots"].items() if role in ("nm", "bc", "mr", "oc")}
    for i in sorted(images):
        meta = slot_meta(i)
        src = project_paths.BISTRO_DIR / meta["uri"]
        inputs.update((src, SLOTS / "meta" / f"im_{i:03d}.json",
                       SLOTS / "s2a_uv_only_target" / f"im_{i:03d}.oegbs2a"))
        if i in SAMPLE:
            uv_path = SLOTS / "uv_masks" / f"uv_{i:03d}.npz"
            info = read(REPORT / f"direct_slot_{i}.json")
            assert file_hash(src) == info["source_sha"] and file_hash(uv_path) == info["uv_sha"]
            inputs.add(uv_path)
    inputs.add(previous.STEP1_DECISION_PATH)
    def label(p):
        # External dataset roots are referenced by their configured relative names.
        if p.is_relative_to(project_paths.DATASETS_ROOT):
            return "datasets/" + p.relative_to(project_paths.DATASETS_ROOT).as_posix()
        return p.relative_to(ROOT).as_posix()
    save(REPORT / "manifest.json", {label(p):[p.stat().st_size,file_hash(p)]
                                   for p in sorted(set(paths) | inputs)})
    print("Packets, cost sections, hashes, masks and comparisons verified", REPORT)


if __name__ == "__main__":
    publish()
