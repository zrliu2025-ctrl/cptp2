from __future__ import annotations

from typing import Any, Hashable


def cptp_key_set_from_bifurcation_rows(rows: list[dict[str, Any]]) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for r in rows:
        if int(r.get("bifurcation_label", 0)) != 1:
            continue
        sid = str(r.get("sample_id", ""))
        si = r.get("step_index", r.get("step_id"))
        if si is None:
            continue
        out.add((sid, int(si)))
    return out


def cptp_prefix_key_set_from_bifurcation_rows(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for r in rows:
        if int(r.get("bifurcation_label", 0)) != 1:
            continue
        sid = str(r.get("sample_id", ""))
        fp = str(r.get("prefix_fingerprint_sha256_16", "")).strip()
        if not fp:
            continue
        out.add((sid, fp))
    return out


def jaccard_similarity(a: set[Hashable], b: set[Hashable]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 1.0


def jaccard_with_sizes(a: set[Hashable], b: set[Hashable]) -> dict[str, float | int]:
    inter = len(a & b)
    union = len(a | b)
    j = (inter / union) if union else 1.0
    return {
        "jaccard": j,
        "size_a": len(a),
        "size_b": len(b),
        "intersection": inter,
        "union": union,
    }


def pairwise_jaccard_for_topk(
    cptp_sets_by_top_k: dict[int, set[tuple[str, int]]],
) -> dict[str, float]:
    keys = sorted(cptp_sets_by_top_k.keys())
    out: dict[str, float] = {}
    for i, ki in enumerate(keys):
        for kj in keys[i + 1 :]:
            ji = jaccard_similarity(cptp_sets_by_top_k[ki], cptp_sets_by_top_k[kj])
            out[f"jaccard_k{ki}_k{kj}"] = ji
    return out


def pairwise_jaccard_details_for_topk(
    cptp_sets_by_top_k: dict[int, set[tuple[str, int]]],
) -> dict[str, dict[str, float | int]]:
    ks = sorted(cptp_sets_by_top_k.keys())
    out: dict[str, dict[str, float | int]] = {}
    for i, ki in enumerate(ks):
        for kj in ks[i + 1 :]:
            details = jaccard_with_sizes(cptp_sets_by_top_k[ki], cptp_sets_by_top_k[kj])
            details["top_k_a"] = ki
            details["top_k_b"] = kj
            out[f"k{ki}_k{kj}"] = details
    return out


def bifurcation_agreement_by_sample_step(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
) -> dict[str, float | int | None]:
    def key_row(r: dict[str, Any]) -> tuple[str, int]:
        sid = str(r.get("sample_id", ""))
        si = r.get("step_index", r.get("step_id"))
        return (sid, int(si) if si is not None else -1)

    da = {key_row(r): int(r.get("bifurcation_label", 0)) for r in rows_a}
    db = {key_row(r): int(r.get("bifurcation_label", 0)) for r in rows_b}
    keys = set(da) & set(db)
    if not keys:
        return {
            "n_comparable_pairs": 0,
            "agreement_rate": None,
            "both_0": 0,
            "both_1": 0,
            "discordant": 0,
            "cohen_kappa": None,
        }
    agree = sum(1 for k in keys if da[k] == db[k])
    both_0 = sum(1 for k in keys if da[k] == 0 and db[k] == 0)
    both_1 = sum(1 for k in keys if da[k] == 1 and db[k] == 1)
    discordant = len(keys) - agree
    y_a = [da[k] for k in sorted(keys)]
    y_b = [db[k] for k in sorted(keys)]
    kappa = cohen_kappa_binary(y_a, y_b)
    return {
        "n_comparable_pairs": len(keys),
        "agreement_rate": agree / len(keys),
        "both_0": both_0,
        "both_1": both_1,
        "discordant": discordant,
        "cohen_kappa": kappa,
    }


def cohen_kappa_binary(y1: list[int], y2: list[int]) -> float | None:
    n = len(y1)
    if n == 0 or n != len(y2):
        return None
    p_o = sum(1 for a, b in zip(y1, y2) if a == b) / n
    p1 = sum(y1) / n
    p2 = sum(y2) / n
    p_e = p1 * p2 + (1 - p1) * (1 - p2)
    if abs(1.0 - p_e) < 1e-14:
        return 1.0 if abs(p_o - 1.0) < 1e-14 else 0.0
    return (p_o - p_e) / (1.0 - p_e)
