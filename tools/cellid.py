"""Spec-driven matrix expansion for the KB-MUSA v3 control plane.

Every dimension (source, arms, seeds, input transforms, reference) comes from the
release spec's selection_sets. The builder and validator must not hardcode these
dimensions; an independent implementation lives in the test suite.
"""
from __future__ import annotations

VALID_REFERENCES = {"cpu_fp32", "musa_upstream_parity"}
VALID_TRANSFORMS = {"none"}


def cell_id(level: int, problem_id: int, arm: str, seed: int, transform: str, reference: str) -> str:
    return f"{level}-{problem_id:03d}-{arm}-s{seed}-{transform}-{reference}"


def _validate_set(sset: dict) -> None:
    for key in ("id", "seeds", "input_transforms", "reference"):
        if key not in sset:
            raise ValueError(f"selection set missing {key}: {sset!r}")
    seeds = sset["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) and s >= 0 for s in seeds):
        raise ValueError(f"invalid seeds in set {sset['id']}: {seeds!r}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in set {sset['id']}")
    transforms = sset["input_transforms"]
    if not isinstance(transforms, list) or not transforms:
        raise ValueError(f"invalid input_transforms in set {sset['id']}")
    for transform in transforms:
        if transform not in VALID_TRANSFORMS:
            raise ValueError(f"unsupported transform {transform!r} in set {sset['id']}")
    if sset["reference"] not in VALID_REFERENCES:
        raise ValueError(f"unknown reference {sset['reference']!r} in set {sset['id']}")


def expand_cells(spec: dict, selected: dict) -> list[dict]:
    tasks = {(e["level"], e["problem_id"]): e for e in selected["selected"]}
    library = {(e["level"], e["problem_id"]): e for e in selected["library"]}
    for e in selected["selected"]:
        if e["arm"] not in ("primary", "repair"):
            raise ValueError(f"unknown selected task arm: {e['arm']}")
    for e in selected["library"]:
        if e["arm"] != "library":
            raise ValueError(f"unknown selected library arm: {e['arm']}")
    cells: list[dict] = []
    seen: set[str] = set()
    covered_tasks: set[tuple[int, int]] = set()
    covered_library: set[tuple[int, int]] = set()

    def add(level, pid, arm, seed, transform, reference, candidate):
        cid = cell_id(level, pid, arm, seed, transform, reference)
        if cid in seen:
            raise ValueError(f"duplicate cell {cid}")
        seen.add(cid)
        cells.append({"cell_id": cid, "level": level, "problem_id": pid, "arm": arm,
                      "seed": seed, "input_transform": transform, "reference": reference,
                      "candidate_path": candidate["path"], "candidate_sha256": candidate["sha256"],
                      "object_type": candidate["object_type"] if "object_type" in candidate else None})

    for sset in spec["matrix"]["selection_sets"]:
        _validate_set(sset)
        sid = sset["id"]
        if sid == "task":
            arms = set(sset["arms"])
            for (level, pid), entry in sorted(tasks.items()):
                if entry["arm"] not in arms:
                    continue
                covered_tasks.add((level, pid))
                for seed in sset["seeds"]:
                    for transform in sset["input_transforms"]:
                        add(level, pid, entry["arm"], seed, transform, sset["reference"], entry)
        elif sid == "library":
            for (level, pid), entry in sorted(library.items()):
                covered_library.add((level, pid))
                for seed in sset["seeds"]:
                    for transform in sset["input_transforms"]:
                        add(level, pid, "library", seed, transform, sset["reference"], entry)
        elif sid == "parity":
            for pid in sset.get("problems", []):
                for label in sset["arms"]:
                    if label == "primary":
                        entry = tasks.get((3, pid))
                    elif label == "library":
                        entry = library.get((3, pid))
                    else:
                        raise ValueError(f"unknown parity arm {label!r}")
                    if entry is None:
                        raise ValueError(f"parity problem {pid} missing selected {label} candidate")
                    for seed in sset["seeds"]:
                        for transform in sset["input_transforms"]:
                            add(3, pid, f"parity-{label}", seed, transform, sset["reference"], entry)
        else:
            raise ValueError(f"unknown selection set id: {sid}")
    if set(tasks) - covered_tasks:
        raise ValueError(f"task selections not covered by any set: {sorted(set(tasks) - covered_tasks)[:5]}")
    if set(library) - covered_library:
        raise ValueError(f"library selections not covered: {sorted(set(library) - covered_library)[:5]}")
    cells.sort(key=lambda c: c["cell_id"])
    expected = spec["matrix"]["expected_cells"]
    if len(cells) != expected:
        raise ValueError(f"expanded {len(cells)} cells != spec expected {expected}")
    return cells
