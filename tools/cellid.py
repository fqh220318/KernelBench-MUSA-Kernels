"""Shared cell identity and matrix expansion for the KB-MUSA v2 control plane."""
from __future__ import annotations


def cell_id(level: int, problem_id: int, arm: str, seed: int, transform: str, reference: str) -> str:
    return f"{level}-{problem_id:03d}-{arm}-s{seed}-{transform}-{reference}"


def expand_cells(spec: dict, selected: dict) -> list[dict]:
    """Expand the release spec into the required matrix cells (deterministic order)."""
    tasks = {(s["level"], s["problem_id"]): s for s in selected["selected"]}
    library = {(s["level"], s["problem_id"]): s for s in selected["library"]}
    cells = []
    seen = set()

    def add(level, pid, arm, seed, transform, reference, candidate):
        cid = cell_id(level, pid, arm, seed, transform, reference)
        if cid in seen:
            raise ValueError(f"duplicate cell {cid}")
        seen.add(cid)
        cells.append({"cell_id": cid, "level": level, "problem_id": pid, "arm": arm,
                      "seed": seed, "input_transform": transform, "reference": reference,
                      "candidate_path": candidate["path"], "candidate_sha256": candidate["sha256"]})

    for entry in selected["selected"]:
        for seed in (0, 1):
            add(entry["level"], entry["problem_id"], entry["arm"], seed, "none", "cpu_fp32", entry)
    for entry in selected["library"]:
        for seed in (0, 1):
            add(entry["level"], entry["problem_id"], "library", seed, "none", "cpu_fp32", entry)
    parity_spec = next(s for s in spec["matrix"]["selection_sets"] if s["id"] == "parity")
    for pid in parity_spec["problems"]:
        primary = tasks.get((3, pid))
        lib = library.get((3, pid))
        if primary is None or lib is None:
            raise ValueError(f"parity problem {pid} missing selected candidate")
        add(3, pid, "parity-primary", 0, "none", "musa_upstream_parity", primary)
        add(3, pid, "parity-library", 0, "none", "musa_upstream_parity", lib)
    cells.sort(key=lambda c: c["cell_id"])
    expected = spec["matrix"]["expected_cells"]
    if len(cells) != expected:
        raise ValueError(f"expanded {len(cells)} cells != spec expected {expected}")
    return cells
