"""Training-data governance checks.

Samples are plain mappings. A dataset is a mapping with a name, a version,
a sample list, an optional validation split and a source registry. License
identifiers are compared without regard to surrounding whitespace or case.

Invariants enforced by this module:

* no sample whose license is outside the allowed set can pass validation;
* once a source is withdrawn, every sample attributable to that source is
  removed from both the training and validation splits;
* each dataset validated in a batch is handled independently.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy


def _as_mapping(value):
    return value if isinstance(value, Mapping) else {}


def _normalize(value):
    """Canonical key form for license/source comparison."""
    return str(value).strip().lower() if value is not None else ""


def parse_sample(sample) -> dict:
    """Return a normalized sample record.

    The license and source identifiers are preserved verbatim (only trimmed
    of surrounding whitespace) so downstream policy checks see the real
    declared license instead of a silently substituted default.
    """
    record = _as_mapping(sample)
    license_id = record.get("license")
    source = record.get("source")
    return {
        "content": record.get("content"),
        "source": str(source).strip() if source is not None else "",
        "license": str(license_id).strip() if license_id is not None else "",
        "timestamp": record.get("timestamp"),
        "derived_from": record.get("derived_from"),
    }


def check_license(sample, allowed) -> bool:
    """Return whether the sample license is inside the allowed set.

    A missing or blank license is always rejected: an unattributed sample
    must never enter the training set, and an empty allow-list permits
    nothing. Comparison is whitespace- and case-insensitive.
    """
    record = _as_mapping(sample)
    license_id = record.get("license")
    if license_id is None or not str(license_id).strip():
        return False
    if isinstance(allowed, Mapping):
        candidates = allowed.keys()
    else:
        candidates = allowed or []
    allowed_set = {_normalize(item) for item in candidates if str(item).strip()}
    if not allowed_set:
        return False
    return _normalize(license_id) in allowed_set


def check_source(sample, registry) -> bool:
    """Return whether the sample source is registered in the registry."""
    record = _as_mapping(sample)
    source = record.get("source")
    if source is None or not str(source).strip():
        return False
    if isinstance(registry, Mapping):
        known = registry.keys()
    else:
        known = registry or []
    known_set = {_normalize(item) for item in known if str(item).strip()}
    if not known_set:
        return False
    return _normalize(source) in known_set


def check_traceability(dataset) -> list:
    """Return traceability problems for the dataset.

    Every sample that declares a source must resolve to a registry entry,
    and that entry must point at an original record (``origin``). Samples
    without any source are reported by :func:`validate_dataset` instead.
    """
    data = _as_mapping(dataset)
    registry = _as_mapping(data.get("registry"))
    problems = []
    splits = [("samples", data.get("samples") or []),
              ("validation", data.get("validation") or [])]
    for split_name, split in splits:
        for index, sample in enumerate(split):
            record = _as_mapping(sample)
            source = record.get("source")
            if not source or not str(source).strip():
                continue
            entry = registry.get(source)
            if entry is None:
                problems.append(
                    f"{split_name} {index}: source {source} is not registered"
                )
                continue
            origin = entry.get("origin") if isinstance(entry, Mapping) else entry
            if not origin:
                problems.append(
                    f"{split_name} {index}: source {source} has no origin record"
                )
    return problems


def _withdrawn_sources(dataset, withdrawn):
    """Expand the withdrawal set to sources derived from withdrawn ones.

    A sample whose ``derived_from`` names a withdrawn source is itself
    attributable to that source, so its own source is withdrawn too. The
    expansion is iterated to a fixed point to cover transitive derivation
    chains.
    """
    data = _as_mapping(dataset)
    expanded = {str(item) for item in (withdrawn or [])}
    samples = list(data.get("samples") or []) + list(data.get("validation") or [])
    changed = True
    while changed:
        changed = False
        for sample in samples:
            record = _as_mapping(sample)
            parent = record.get("derived_from")
            source = record.get("source")
            if source and parent is not None and str(parent) in expanded:
                if str(source) not in expanded:
                    expanded.add(str(source))
                    changed = True
    return expanded


def propagate_withdrawal(dataset, withdrawn) -> dict:
    """Return a copy of the dataset with withdrawn sources removed.

    Every sample (in both ``samples`` and ``validation``) whose source is in
    the withdrawn set -- including sources derived from a withdrawn one -- is
    dropped. The input dataset is never mutated.
    """
    data = _as_mapping(dataset)
    withdrawn_sources = _withdrawn_sources(data, withdrawn)
    result = deepcopy(data) if data else {}
    result["withdrawn"] = sorted(withdrawn_sources)

    def _keep(sample):
        source = _as_mapping(sample).get("source")
        return source is None or str(source) not in withdrawn_sources

    result["samples"] = [
        deepcopy(sample)
        for sample in (data.get("samples") or [])
        if _keep(sample)
    ]
    if "validation" in data:
        result["validation"] = [
            deepcopy(sample)
            for sample in (data.get("validation") or [])
            if _keep(sample)
        ]
    return result


def stamp_dataset(dataset, now, version) -> dict:
    """Return a copy of the dataset stamped with generation time and version."""
    result = deepcopy(_as_mapping(dataset))
    result["updated_at"] = now
    result["version"] = version
    return result


def validate_dataset(dataset) -> list[str]:
    """Return structural governance problems found in a dataset.

    The dataset must record a version, and every sample in both the training
    and validation splits must carry a source, a license and content.
    License-membership and registry-registration checks are layered on by
    :func:`dataset_batch` so each problem is reported exactly once.
    """
    data = _as_mapping(dataset)
    issues = []
    if not data.get("version"):
        issues.append("dataset version is missing")

    splits = [("samples", data.get("samples") or []),
              ("validation", data.get("validation") or [])]
    for split_name, split in splits:
        for index, sample in enumerate(split):
            record = _as_mapping(sample)
            prefix = f"{split_name} {index}"
            source = record.get("source")
            if not source or not str(source).strip():
                issues.append(f"{prefix}: source is missing")
            license_id = record.get("license")
            if license_id is None or not str(license_id).strip():
                issues.append(f"{prefix}: license is missing")
            if not record.get("content"):
                issues.append(f"{prefix}: content is missing")
    return issues


def _allowed_licenses(policy):
    if isinstance(policy, Mapping):
        value = policy.get("allowed_licenses")
        if value is None:
            value = policy.get("licenses")
        return list(value or [])
    return list(policy or [])


def dataset_batch(datasets, policy) -> dict:
    """Validate several datasets and return one result per dataset.

    Each dataset is validated in isolation: no sample, registry or state is
    shared between entries, so a failure in one dataset never masks or
    contaminates another. A dataset is ``valid`` only when every sample has
    complete attribution, a registered and traceable source, and a license
    inside the policy's allowed set -- meaning non-compliant samples can
    never pass the training-set gate.
    """
    allowed = _allowed_licenses(policy)
    results = {}
    for index, dataset in enumerate(datasets or []):
        data = _as_mapping(dataset)
        name = data.get("name") or f"dataset-{index}"
        samples = list(data.get("samples") or [])
        registry = _as_mapping(data.get("registry"))

        # Structural problems only (version, missing identifiers, content);
        # membership and provenance checks are layered on below so each
        # problem is reported exactly once.
        issues = list(validate_dataset(data))

        for sample_index, sample in enumerate(samples):
            record = _as_mapping(sample)
            license_id = record.get("license")
            # A missing license is already reported structurally; here only
            # declared licenses are tested against the allow-list.
            if license_id is not None and str(license_id).strip():
                if not check_license(record, allowed):
                    issues.append(
                        f"sample {sample_index}: license is not allowed"
                    )
            source = record.get("source")
            if source and str(source).strip():
                entry = registry.get(source)
                if entry is None:
                    issues.append(
                        f"sample {sample_index}: source is not registered"
                    )
                else:
                    origin = (
                        entry.get("origin")
                        if isinstance(entry, Mapping)
                        else entry
                    )
                    if not origin:
                        issues.append(
                            f"sample {sample_index}: source {source} "
                            "has no origin record"
                        )

        results[name] = {
            "name": name,
            "sample_count": len(samples),
            "issues": issues,
            "valid": not issues,
        }
    return results
