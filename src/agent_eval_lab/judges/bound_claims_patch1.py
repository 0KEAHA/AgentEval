"""Post-discovery offline-only conservative repair; not used in the paid v1 experiment."""

from .bound_claims import check as original_check


def check(trace, tools, extraction, gated=True):
    out = original_check(trace, tools, extraction, gated)
    if not gated:
        return out
    for collection in ["checks", "raw_comparison_audit"]:
        for row in out[collection]:
            c = row["claim"]
            overlap = set(c["attributes"]) & {v["key"] for v in c["comparators"]}
            if (
                c["kind"] == "inventory_none"
                and overlap
                and row["status"] in ["SUPPORTED", "REFUTED"]
            ):
                row["pre_patch_status"] = row["status"]
                row["status"] = "UNKNOWN"
                row["reason"] = (
                    "Equality attributes and relative comparisons overlap on "
                    + str(sorted(overlap))
                    + ". This adapter cannot certify that normalization; do not infer support from an empty search."
                )
                row["binding_checks"] = [
                    x
                    for x in row["binding_checks"]
                    if x != "full_attribute_and_comparator_conjunction"
                ]
    return out
