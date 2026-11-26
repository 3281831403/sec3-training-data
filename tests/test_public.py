from traindata.check import (
    check_license,
    check_source,
    dataset_batch,
    parse_sample,
    propagate_withdrawal,
)


def test_parse_sample_preserves_license_for_policy_check():
    sample = {
        "id": "p1",
        "content": "sample text",
        "source": "corpus-a",
        "license": "vendor-only",
        "timestamp": "2026-11-01T00:00:00Z",
    }
    parsed = parse_sample(sample)
    assert parsed["content"] == "sample text"
    assert parsed["source"] == "corpus-a"
    assert parsed["license"] == "vendor-only"
    assert check_license(parsed, {"cc-by-4.0"}) is False


def test_check_license_rejects_disallowed_license():
    sample = {
        "id": "p2",
        "content": "sample text",
        "source": "corpus-a",
        "license": "vendor-only",
        "timestamp": "2026-11-01T00:00:00Z",
    }
    assert check_license(sample, {"cc-by-4.0", "cc0-1.0"}) is False


def test_check_source_rejects_unregistered_source():
    sample = {
        "id": "p3",
        "content": "sample text",
        "source": "scraped-web",
        "license": "cc-by-4.0",
        "timestamp": "2026-11-01T00:00:00Z",
    }
    registry = {"corpus-a": {"origin": "raw/corpus-a.jsonl"}}
    assert check_source(sample, registry) is False


def test_propagate_withdrawal_removes_withdrawn_source():
    dataset = {
        "name": "public-withdrawal",
        "version": "2026.11",
        "samples": [
            {
                "id": "p4-1",
                "content": "alpha",
                "source": "corpus-a",
                "license": "cc-by-4.0",
            },
            {
                "id": "p4-2",
                "content": "beta",
                "source": "corpus-b",
                "license": "cc-by-4.0",
            },
        ],
    }
    result = propagate_withdrawal(dataset, ["corpus-a"])
    assert [sample["source"] for sample in result["samples"]] == ["corpus-b"]


def test_dataset_batch_keeps_datasets_independent():
    first = {
        "name": "first",
        "version": "2026.11",
        "registry": {
            "corpus-a": {"origin": "raw/a.jsonl"},
            "corpus-b": {"origin": "raw/b.jsonl"},
        },
        "samples": [
            {
                "id": "p5-1",
                "content": "one",
                "source": "corpus-a",
                "license": "cc-by-4.0",
            },
            {
                "id": "p5-2",
                "content": "two",
                "source": "corpus-b",
                "license": "cc-by-4.0",
            },
        ],
    }
    second = {
        "name": "second",
        "version": "2026.11",
        "registry": {
            "corpus-c": {"origin": "raw/c.jsonl"},
            "corpus-d": {"origin": "raw/d.jsonl"},
            "corpus-e": {"origin": "raw/e.jsonl"},
        },
        "samples": [
            {
                "id": "p5-3",
                "content": "three",
                "source": "corpus-c",
                "license": "cc-by-4.0",
            },
            {
                "id": "p5-4",
                "content": "four",
                "source": "corpus-d",
                "license": "cc-by-4.0",
            },
            {
                "id": "p5-5",
                "content": "five",
                "source": "corpus-e",
                "license": "cc-by-4.0",
            },
        ],
    }
    result = dataset_batch(
        [first, second],
        {"allowed_licenses": ["cc-by-4.0"]},
    )
    assert result["first"]["sample_count"] == 2
    assert result["second"]["sample_count"] == 3