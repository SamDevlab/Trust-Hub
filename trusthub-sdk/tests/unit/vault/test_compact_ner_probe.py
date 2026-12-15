"""Model provenance checks require an explicitly permissive license."""

import importlib.util
import sys
from pathlib import Path

import pytest

BENCHMARK_DIR = Path(__file__).resolve().parents[3] / "benchmarks"
sys.path.insert(0, str(BENCHMARK_DIR))
SCRIPT = BENCHMARK_DIR / "compact_ner_probe.py"
SPEC = importlib.util.spec_from_file_location("compact_ner_probe", SCRIPT)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


@pytest.mark.parametrize("license_name", ["Apache-2.0", "MIT", "BSD-3-Clause"])
def test_declared_commercial_licenses_are_accepted(license_name):
    card = f"---\nlicense: {license_name}\n---\nModel card text.\n"

    assert PROBE.declared_license(card) == license_name.lower()


@pytest.mark.parametrize(
    "card",
    [
        "Model card without metadata.\n",
        "---\npipeline_tag: token-classification\n---\n",
        "---\nlicense: cc-by-nc-4.0\n---\n",
    ],
)
def test_missing_or_noncommercial_license_is_rejected(card):
    with pytest.raises(ValueError, match="commercial-use license|YAML metadata"):
        PROBE.declared_license(card)
