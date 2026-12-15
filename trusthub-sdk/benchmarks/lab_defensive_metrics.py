"""Shared defensive evaluation helpers from the Codex development branch."""
import re
import statistics
import time
from collections import Counter
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.tokens import TOKEN

def _redaction_mask(text: str, output: str, vault: TokenVault) -> bytearray:
    """Map actual vault substitutions back to source character offsets."""
    mask = bytearray(len(text))
    source_pos = output_pos = 0
    for match in TOKEN.finditer(output):
        literal = output[output_pos : match.start()]
        if text[source_pos : source_pos + len(literal)] != literal:
            raise ValueError("Round-trip mismatch")
        source_pos += len(literal)
        value = vault.value_of(match.group())
        is_vault_value = value is not None
        if value is None:
            value = match.group()
        if text[source_pos : source_pos + len(value)] != value:
            raise ValueError("Round-trip mismatch")
        if is_vault_value:
            mask[source_pos : source_pos + len(value)] = bytes([1]) * len(value)
        source_pos += len(value)
        output_pos = match.end()
    if text[source_pos:] != output[output_pos:] or len(mask) != len(text):
        raise ValueError("Round-trip mismatch")
    return mask


def redaction_metrics(document: dict, text: str, output: str, vault: TokenVault) -> dict:
    """Keep the published substring count and add complete value and character coverage."""
    visible = TOKEN.sub(" ", output)
    labels = document["sensitive"]
    statuses = tuple(item["value"] not in visible for item in labels)
    kind_statuses = tuple(
        (item["kind"], item["value"] not in visible)
        for item in labels
    )
    mask = _redaction_mask(text, output, vault)
    gold = bytearray(len(text))
    fully_hidden = 0
    for item in labels:
        value = item["value"]
        if not value:
            raise ValueError("Empty benchmark annotation")
        positions = [match.span() for match in re.finditer(re.escape(value), text)]
        if not positions:
            raise ValueError("Benchmark annotation is absent from its input")
        fully_hidden += int(
            all(
                mask[pos] or text[pos].isspace()
                for start, end in positions
                for pos in range(start, end)
            )
        )
        for start, end in positions:
            for pos in range(start, end):
                if not text[pos].isspace():
                    gold[pos] = 1
    expected_values = [item["value"] for item in labels]
    return {
        "official_hidden": sum(statuses),
        "official_total": len(labels),
        "fully_hidden_values": fully_hidden,
        "sensitive_chars_total": sum(gold),
        "sensitive_chars_hidden": sum(
            is_hidden and is_sensitive for is_hidden, is_sensitive in zip(mask, gold, strict=True)
        ),
        "extra_values": sum(
            not any(value in label or label in value for label in expected_values)
            for _, value in vault.known_values()
        ),
        "extra_nonspace_chars": sum(
            is_hidden and not is_sensitive and not char.isspace()
            for is_hidden, is_sensitive, char in zip(mask, gold, text, strict=True)
        ),
        "statuses": statuses,
        "kind_statuses": kind_statuses,
        "_redaction_mask": bytes(mask),
    }


def _run(text: str, resolver, pattern_resolver: PatternResolver) -> dict:
    vault = TokenVault()
    started = time.perf_counter()
    output = SemanticTokenizer(vault, [pattern_resolver, resolver]).tokenize(text)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {"output": output, "vault": vault, "elapsed_ms": elapsed_ms}


def _summary(records: list[dict]) -> dict:
    totals = Counter()
    times = []
    for record in records:
        totals.update(
            {
                key: value
                for key, value in record.items()
                if key not in ("statuses", "kind_statuses", "elapsed_ms")
                and not key.startswith("_")
            }
        )
        times.append(record["elapsed_ms"])
    return {
        "documents": len(records),
        "metrics": dict(totals),
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "p95_ms": statistics.quantiles(times, n=20)[18] if len(times) > 1 else times[0],
    }


def _lost_protected_chars(document: dict, source_text: str, source_mask: bytes,
                          attacked_text: str, attacked_mask: bytes, source_offset: int) -> int:
    lost = 0
    for item in document["sensitive"]:
        value = item["value"]
        for match in re.finditer(re.escape(value), source_text):
            for source_pos in range(*match.span()):
                if (
                    not source_text[source_pos].isspace()
                    and source_mask[source_pos]
                    and not attacked_mask[source_offset + source_pos]
                ):
                    lost += 1
    return lost


def retention_by_kind(clean_rows: list[tuple], attack_records: list[dict]) -> dict:
    counts_by_kind = {}
    for clean_row, attack_record in zip(clean_rows, attack_records, strict=True):
        for (kind, was_hidden), (attack_kind, remains_hidden) in zip(
            clean_row,
            attack_record["kind_statuses"],
            strict=True,
        ):
            if kind != attack_kind:
                raise ValueError("Sensitive label ordering changed")
            counts = counts_by_kind.setdefault(
                kind,
                {"retained_normally_hidden": 0, "normally_hidden_total": 0},
            )
            counts["normally_hidden_total"] += int(was_hidden)
            counts["retained_normally_hidden"] += int(was_hidden and remains_hidden)
    return {
        kind: {
            **counts,
            "retention_percent": (
                100 * counts["retained_normally_hidden"] / counts["normally_hidden_total"]
                if counts["normally_hidden_total"]
                else None
            ),
        }
        for kind, counts in counts_by_kind.items()
    }


