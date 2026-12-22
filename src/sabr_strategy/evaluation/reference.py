"""Verify the original fit receipt against preserved source and unchanged data."""

from pathlib import Path
import json
from ..data import sha256_file


def verify_fit_inputs(root):
    root = Path(root)
    receipt = json.loads((root / "results/fit_inputs.json").read_text())
    verified = {}
    for name, expected in receipt["started_from_hashes"].items():
        archive = root / "baselines/e50f7b1/source" / name
        path = archive if archive.is_file() and sha256_file(archive) == expected else root / name
        if sha256_file(path) != expected:
            raise AssertionError("Frozen fit input differs: " + name)
        verified[name] = path.relative_to(root).as_posix()
    return verified
