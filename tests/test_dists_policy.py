import pytest
from oegproc.judge.dists_metric import comparison_regions
from oegproc.judge.visual_quality import assess_quality


def test_no_hidden_resize_and_bounded_explicit_tiles():
    assert comparison_regions(1024, 1024, None) == [(0,0,1024,1024)]
    with pytest.raises(ValueError):
        comparison_regions(4096, 4096, None)
    w, h = 4111, 4099
    regions = comparison_regions(w, h, 512)
    assert sum((x1-x0)*(y1-y0) for x0,y0,x1,y1 in regions) == w*h
    assert all(32 <= x1-x0 <= 512 and 32 <= y1-y0 <= 512 for x0,y0,x1,y1 in regions)


def test_dists_does_not_auto_certify_or_veto():
    record = dict(metric="DISTS", status="MEASURED", score=0.5, view="matched render",
                  display_scale="1024 pixels", size_wh=[1024,1024], mode="WHOLE_IMAGE")
    r = assess_quality(dists_measurements=[record])
    assert r["primary_perceptual_metric"]["status"] == "MEASURED"
    assert r["primary_perceptual_metric"]["threshold"] is None
    assert r["visual"]["verdict"] == "NOT_REVIEWED"
    assert r["product_certification"] == "NOT_CERTIFIED"
    r = assess_quality(dists_measurements=[record],
                       visual_review={"verdict":"EQUIVALENT", "scope":"actual views", "evidence":["A/B"]})
    assert r["visual"]["verdict"] == "EQUIVALENT"
    assert not r["primary_perceptual_metric"]["human_verdict_inferred"]


def test_metric_missing_or_malformed():
    assert assess_quality()["primary_perceptual_metric"]["status"] == "NOT_MEASURED"
    with pytest.raises(ValueError):
        assess_quality(dists_measurements=[{"metric":"FLIP", "score":0}])
    with pytest.raises(ValueError):
        assess_quality(dists_measurements=[{"metric":"DISTS","status":"MEASURED","score":float("nan")}])


def test_adapter_rejects_mismatch_and_preserves_native_tile_pixels():
    from PIL import Image
    from oegproc.judge.dists_metric import DistsEvaluator
    import torch
    calls = []
    class Recorder:
        def __call__(self, a, b):
            calls.append((tuple(a.shape), tuple(b.shape), a.dtype))
            return torch.tensor(0.25)
    evaluate = DistsEvaluator(Recorder(), torch, "cpu", {})
    args = dict(view="normal", display_scale="native test", tile_side=64)
    with pytest.raises(ValueError):
        evaluate.compare(Image.new("RGB",(128,96)),Image.new("RGB",(64,96)),**args)
    with pytest.raises(ValueError):
        evaluate.compare(Image.new("RGBA",(128,96)),Image.new("RGBA",(128,96)),**args)
    a = Image.new("RGB",(129,97))
    r = evaluate.compare(a,a,**args)
    assert r["mode"] == "TILE_AREA_WEIGHTED_DISTS"
    assert r["score"] == .25
    assert sum(row["pixels"] for row in r["tile_scores"]) == 129*97
    assert all(v[0]==v[1] and v[0][2]<=64 and v[0][3]<=64 and v[2]==torch.float32 for v in calls)
