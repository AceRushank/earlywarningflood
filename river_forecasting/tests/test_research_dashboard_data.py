import json

import pytest

from scripts.verify_ui_numbers import ROOT, verify


def test_exact_research_bundle_parity():
    bundle = verify()
    assert len(bundle["stations"]) == 7
    assert [frame["hour"] for frame in bundle["replay"]["frames"]] == list(range(48))
    assert all(len(frame["history_m"]) == 12 for frame in bundle["replay"]["frames"])
    assert bundle["replay"]["frames"][-1]["actual_m"] == [None] * 3


def test_verifier_rejects_changed_mae(tmp_path):
    for name in (
        "ui/research_data.json",
        "river_forecasting/outputs/m08_benchmark_results.json",
        "data/historical/comprehensive_model_comparison_results.json",
    ):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    path = tmp_path / "ui/research_data.json"
    bundle = json.loads(path.read_text(encoding="utf-8"))
    bundle["benchmark"]["pooled"]["M01"]["+1h"]["mae_mm"] += 0.001
    path.write_text(json.dumps(bundle), encoding="utf-8")
    with pytest.raises(AssertionError, match="benchmark differs"):
        verify(tmp_path)
