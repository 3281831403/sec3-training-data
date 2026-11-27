"""Supplementary invariant verification (not part of the shipped suite)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traindata.check import (
    check_license,
    check_source,
    check_traceability,
    dataset_batch,
    parse_sample,
    propagate_withdrawal,
    stamp_dataset,
    validate_dataset,
)

failures = []


def check(name, cond):
    status = "ok" if cond else "FAIL"
    print(f"[{status}] {name}")
    if not cond:
        failures.append(name)


# 1. Invariant: no non-compliant license enters the training set.
check(
    "vendor-only rejected against permissive allow-list",
    check_license({"license": "vendor-only"}, {"cc-by-4.0"}) is False,
)
check(
    "case/whitespace-insensitive license match accepted",
    check_license({"license": "  CC-BY-4.0 "}, {"cc-by-4.0"}) is True,
)
check("missing license rejected", check_license({}, {"cc-by-4.0"}) is False)
check("blank license rejected", check_license({"license": "  "}, {"cc0"}) is False)
check(
    "empty allow-list rejects everything",
    check_license({"license": "cc-by-4.0"}, set()) is False,
)
check(
    "list-style allow-list works",
    check_license({"license": "cc0-1.0"}, ["cc0-1.0"]) is True,
)
check(
    "non-mapping sample does not crash",
    check_license(None, {"cc-by-4.0"}) is False,
)

# 2. Source must be registered and traceable.
registry = {"corpus-a": {"origin": "raw/corpus-a.jsonl"}}
check(
    "registered source accepted",
    check_source({"source": "corpus-a"}, registry) is True,
)
check(
    "unregistered source rejected",
    check_source({"source": "scraped-web"}, registry) is False,
)
check("missing source rejected", check_source({}, registry) is False)
check(
    "empty registry rejects any source",
    check_source({"source": "corpus-a"}, {}) is False,
)

trace = check_traceability(
    {
        "registry": {"corpus-a": {"origin": "raw/a.jsonl"}, "corpus-x": {}},
        "samples": [
            {"id": "ok", "source": "corpus-a"},
            {"id": "bad-origin", "source": "corpus-x"},
            {"id": "unregistered", "source": "corpus-ghost"},
        ],
    }
)
check("traceability flags missing origin and unregistered", len(trace) == 2)

# 3. parse_sample preserves the real declared license (no permissive default).
parsed = parse_sample({"content": "c", "source": "s", "license": "vendor-only"})
check(
    "parse_sample keeps vendor-only license",
    parsed["license"] == "vendor-only",
)
check(
    "parse_sample missing license stays empty rather than defaulting",
    parse_sample({"content": "c"})["license"] == "",
)

# 4. Withdrawal propagation: all samples of a withdrawn source removed,
#    including validation split and derived sources; input untouched.
dataset = {
    "name": "ds",
    "version": "2026.11",
    "samples": [
        {"id": "a1", "source": "corpus-a", "license": "cc-by-4.0"},
        {"id": "a2", "source": "corpus-a", "license": "cc-by-4.0"},
        {"id": "b1", "source": "corpus-b", "license": "cc-by-4.0"},
        {"id": "d1", "source": "corpus-derived", "derived_from": "corpus-a"},
    ],
    "validation": [
        {"id": "v1", "source": "corpus-a", "license": "cc-by-4.0"},
        {"id": "v2", "source": "corpus-b", "license": "cc-by-4.0"},
    ],
}
original_len = len(dataset["samples"])
result = propagate_withdrawal(dataset, ["corpus-a"])
check(
    "withdrawn source samples removed from training split",
    [s["id"] for s in result["samples"]] == ["b1"],
)
check(
    "withdrawal propagates into validation split",
    [s["id"] for s in result["validation"]] == ["v2"],
)
check(
    "derived source withdrawal propagates transitively",
    all(s["source"] != "corpus-derived" for s in result["samples"]),
)
check("withdrawn list recorded", set(result["withdrawn"]) >= {"corpus-a", "corpus-derived"})
check("input dataset not mutated", len(dataset["samples"]) == original_len)
check("input validation not mutated", len(dataset["validation"]) == 2)

# 5. Dataset stamping records generation time AND version.
stamped = stamp_dataset({"name": "ds"}, "2026-11-27T00:00:00Z", "2026.11.1")
check(
    "stamp records updated_at and version",
    stamped["updated_at"] == "2026-11-27T00:00:00Z"
    and stamped["version"] == "2026.11.1",
)

# 6. validate_dataset requires version and per-sample attribution.
issues = validate_dataset(
    {
        "samples": [
            {"content": "x", "source": "s"},  # no license
            {"content": "x", "license": "l"},  # no source
            {"source": "s", "license": "l"},  # no content
        ]
    }
)
check("missing version reported", any("version" in i for i in issues))
check("missing license reported", any("license is missing" in i for i in issues))
check("missing source reported", any("source is missing" in i for i in issues))
check("missing content reported", any("content is missing" in i for i in issues))

# 7. Batch: datasets independent, and a disallowed license makes a dataset
#    invalid (the core gate). No sample/state leaks across datasets.
first = {
    "name": "first",
    "version": "2026.11",
    "registry": {"corpus-a": {"origin": "raw/a.jsonl"}},
    "samples": [
        {"id": "1", "content": "one", "source": "corpus-a", "license": "cc-by-4.0"},
    ],
}
second = {
    "name": "second",
    "version": "2026.11",
    "registry": {"corpus-b": {"origin": "raw/b.jsonl"}},
    "samples": [
        {"id": "2", "content": "two", "source": "corpus-b", "license": "cc-by-4.0"},
        {"id": "3", "content": "three", "source": "corpus-b",
         "license": "vendor-only"},
        {"id": "4", "content": "four", "source": "ghost",
         "license": "cc-by-4.0"},
    ],
}
batch = dataset_batch([first, second], {"allowed_licenses": ["cc-by-4.0"]})
check("first dataset counted independently", batch["first"]["sample_count"] == 1)
check("second dataset counted independently", batch["second"]["sample_count"] == 3)
check("clean dataset is valid", batch["first"]["valid"] is True)
check("dataset with bad license is invalid", batch["second"]["valid"] is False)
check(
    "bad license surfaced as issue",
    any("license is not allowed" in i for i in batch["second"]["issues"]),
)
check(
    "unregistered source surfaced in batch",
    any("source is not registered" in i for i in batch["second"]["issues"]),
)
# Independence: first dataset must not inherit second's samples or problems.
check(
    "no cross-dataset contamination",
    batch["first"]["issues"] == [] and len(batch) == 2,
)

# 8. Batch with no registry still validates license gate.
no_reg = {
    "name": "noreg",
    "version": "1",
    "samples": [{"id": "1", "content": "c", "source": "s",
                 "license": "vendor-only"}],
}
batch2 = dataset_batch([no_reg], {"allowed_licenses": ["cc-by-4.0"]})
check("license gate works without registry", batch2["noreg"]["valid"] is False)

print()
if failures:
    print(f"{len(failures)} FAILURE(S): {failures}")
    sys.exit(1)
print("all supplementary checks passed")
