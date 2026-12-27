"""Contact sheets for manual inspection only. Blacked-out background is excluded by actual mesh UV."""
from pathlib import Path
import tempfile
from common import np, WORK, REPORT, read, started, scene_data, render_slots, source_mask, previous, k2, sha
from direct import slot_arm, SAMPLE, ARMS, MATERIALS
from measure import sheet


def main():
    started()
    frozen = read(REPORT / "direct_frozen.json")
    scene, materials, meshes, _ = scene_data()
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        for mi in MATERIALS:
            md = materials[mi]
            valid = source_mask(scene, meshes, md)
            assert int(valid.sum()) == read(REPORT / f"direct_mat_{mi}.json")["native_texels"]
            panels = []
            for arm in ("GT", *ARMS):
                if arm == "GT":
                    maps = previous._load_bistro_canonical_gt_crop(scene, md, 0, 0, 1024, 1024)
                else:
                    replacements = {}
                    for i in SAMPLE:
                        path = slot_arm(i, arm)
                        data = path.read_bytes()
                        assert sha(data) == frozen[path.name]
                        replacements[i] = data
                    maps, _ = render_slots(md, Path(tmp), replacements, 1024)
                pair = k2.render_10probe_ldr(maps, maps["aux"])[0][[6, 9]]
                pair[:, ~valid] = 0
                panels.append(pair)
            sheet(f"valid_{mi}", ["GT", *ARMS], panels)
            print("valid UV", mi, flush=True)


if __name__ == "__main__":
    main()
