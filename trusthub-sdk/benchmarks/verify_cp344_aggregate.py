"""Verify arithmetic of frozen aggregate records (no corpus or model access)."""
import json
from pathlib import Path


def main():
    data = json.loads(Path(__file__).with_name("cp344_paired_aggregate.json").read_text(encoding="utf-8"))
    pairs = data["pairs"]
    assert len(pairs) == len({p["shard"] for p in pairs}) == 10
    assert len({p["inputs_sha256"] for p in pairs}) == 10
    assert sum(p["labels"] for p in pairs) == 175
    for pair in pairs:
        for side in ("qwen", "gliner"):
            row = pair[side]
            assert row["official_total"] == pair["labels"]
            assert 0 <= row["fully_hidden_values"] <= row["official_hidden"] <= row["official_total"]
            assert 0 <= row["sensitive_chars_hidden"] <= row["sensitive_chars_total"]
        assert pair["qwen"]["sensitive_chars_total"] == pair["gliner"]["sensitive_chars_total"]
    for key, expected in data["stats"].items():
        diffs = [p["gliner"][key] - p["qwen"][key] for p in pairs]
        assert diffs == [p["delta"][key] for p in pairs]
        total = sum(diffs)
        remaining = [total - value for value in diffs]
        actual = {
            "sum": total,
            "positive": sum(v > 0 for v in diffs),
            "zero": sum(v == 0 for v in diffs),
            "negative": sum(v < 0 for v in diffs),
            "leave_one_shard_out_min": min(remaining),
            "leave_one_shard_out_max": max(remaining),
        }
        assert actual == expected, key
    print("Ten paired aggregate rows and five metric summaries verified.")


if __name__ == "__main__":
    main()
