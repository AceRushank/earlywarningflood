"""Verify lossless parity between the UI bundle and computed research artifacts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(root=ROOT):
    def read(path):
        return json.loads((root / path).read_text(encoding="utf-8"))

    bundle = read("ui/research_data.json")
    sources = {
        "benchmark": read("river_forecasting/outputs/m08_benchmark_results.json"),
        "poster": read("data/historical/comprehensive_model_comparison_results.json")["evaluations"],
    }
    for key, computed in sources.items():
        if json.dumps(bundle[key], sort_keys=True) != json.dumps(computed, sort_keys=True):
            raise AssertionError(f"{key} differs from its computed artifact. Rebuild ui/research_data.json.")
    return bundle


if __name__ == "__main__":
    verify()
    print("Exact benchmark and seven-model comparison parity verified.")
