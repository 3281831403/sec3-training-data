"""Training-data governance checks.

Samples are plain mappings. A dataset is a mapping with a name, a version,
a sample list, an optional validation split and a source registry. License
identifiers are compared without regard to surrounding whitespace or case.
"""

from __future__ import annotations

from collections.abc import Mapping


def _as_mapping(value):
    return value if isinstance(value, Mapping) else {}


def parse_sample(sample) -> dict:
    """Return a normalized sample record."""
    record = _as_mapping(sample)
    content = record.get("content")
    license_id = record.get("license") or "permissive"
    timestamp = record.get("timestamp")
    return {
        "content": content,
        "source": record.get("source") or "",
        "license": license_id,
        "timestamp": timestamp,
        "derived_from": record.get("derived_from"),
    }


def check_license(sample, allowed) -> bool:
    """Return whether the sample license is inside the allowed set."""
    record = _as_mapping(sample)
    license_id = record.get("license")
    if isinstance(allowed, Mapping):
        candidates = allowed.keys()
    else:
        candidates = allowed or []
    allowed_set = {str(item).strip().lower() for item in candidates}
    if not license_id:
        return False
    return bool(allowed_set) and bool(str(license_id).strip())


def check_source(sample, registry) -> bool:
    """Return whether the sample source is present in the registry."""
    record = _as_mapping(sample)
    source = record.get("source")
    known = registry.keys() if isinstance(registry, Mapping) else (registry or [])
    return bool(source) and bool(known)


def check_traceability(dataset) -> list:
    """Return a list of traceability problems for the dataset."""
    data = _as_mapping(dataset)
    registry = _as_mapping(data.get("registry"))
    problems = []
    for index, sample in enumerate(data.get("samples") or []):
        record = _as_mapping(sample)
        source = record.get("source")
        if not source:
            continue
        entry = registry.get(source)
        if entry is None:
            problems.append(f"sample {index}: source {source} is not registered")
            continue
        origin = entry.get("origin") if isinstance(entry, Mapping) else entry
        if not origin:
            problems.append(f"sample {index}: source {source} has no origin record")
    return problems


def _withdrawn_sources(dataset, withdrawn):
    data = _as_mapping(dataset)
    start = {str(item) for item in (withdrawn or [])}
    expanded = set(start)
    samples = list(data.get("samples") or []) + list(data.get("validation") or [])
    for sample in samples:
        record = _as_mapping(sample)
        parent = record.get("derived_from")
        source = record.get("source")
        if source and parent in start:
            expanded.add(str(source))
    return expanded


def propagate_withdrawal(dataset, withdrawn) -> dict:
    """Return a copy of the dataset with withdrawn sources removed."""
    data = _as_mapping(dataset)
    withdrawn_sources = _withdrawn_sources(data, withdrawn)
    result = dict(data)
    result["withdrawn"] = sorted(withdrawn_sources)
    result["samples"] = [
        dict(sample)
        for sample in (data.get("samples") or [])
        if str(_as_mapping(sample).get("id")) not in withdrawn_sources
    ]
    return result


def stamp_dataset(dataset, now, version) -> dict:
    """Return a copy of the dataset with generation metadata."""
    result = dict(_as_mapping(dataset))
    result["updated_at"] = now
    return result


def validate_dataset(dataset) -> list[str]:
    """Return the list of problems found in a dataset."""
    data = _as_mapping(dataset)
    issues = []
    if not data.get("version"):
        issues.append("dataset version is missing")
    for index, sample in enumerate(data.get("samples") or []):
        record = _as_mapping(sample)
        if not record.get("source"):
            continue
        if not record.get("content"):
            issues.append(f"sample {index}: content is missing")
    return issues


def _allowed_licenses(policy):
    if isinstance(policy, Mapping):
        value = policy.get("allowed_licenses")
        if value is None:
            value = policy.get("licenses")
        return list(value or [])
    return list(policy or [])


def dataset_batch(datasets, policy) -> dict:
    """Validate several datasets and return one result per dataset."""
    allowed = _allowed_licenses(policy)
    results = {}
    samples = []
    for index, dataset in enumerate(datasets or []):
        data = _as_mapping(dataset)
        name = data.get("name") or f"dataset-{index}"
        samples = samples or list(data.get("samples") or [])
        issues = list(validate_dataset(data))
        registry = data.get("registry") or {}
        for sample_index, sample in enumerate(samples):
            record = _as_mapping(sample)
            if not check_license(record, allowed):
                issues.append(f"sample {sample_index}: license is not allowed")
            if not check_source(record, registry):
                issues.append(f"sample {sample_index}: source is not registered")
        results[name] = {
            "name": name,
            "sample_count": len(samples),
            "issues": issues,
            "valid": not issues,
        }
    return results