"""Resolve HIT-Data metadata paths relative to the DIG launch directory."""

_HIT_ROOTS = {"H2R_organized_fix_new", "H2R_organized_H256", "H2R_organized_H256_unseen"}


def local_hit_path(path: str) -> str:
    """Discard the producer's absolute prefix, keeping the dataset and episode names."""
    if not path.startswith("/"):
        return path
    parts = path.split("/")
    for i, part in enumerate(parts):
        if part in _HIT_ROOTS:
            return "/".join(["data", *parts[i:]])
    return path
