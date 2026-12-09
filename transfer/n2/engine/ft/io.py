"""Small atomic I/O helpers; inputs are read only."""
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checked(path, expected):
    path = Path(path)
    require(path.is_file(), "Missing input: " + str(path))
    actual = sha256(path)
    require(actual == expected, "SHA256 mismatch: %s (expected %s, got %s)" % (path, expected, actual))
    return path


def read_json(path):
    path = Path(path)
    require(path.stat().st_size <= 16 * 1024**2, "Unexpectedly large JSON: " + str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
    os.replace(str(temp), str(path))


def read_table(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_table(path, rows):
    rows = list(rows)
    require(bool(rows), "Cannot write an empty table without a schema")
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def outside_inputs(path, protected):
    p = Path(path).expanduser().resolve()
    for source in protected:
        s = Path(source).expanduser().resolve()
        require(p != s and s not in p.parents, "Output would modify an input directory: " + str(s))
    return p


def code_identity():
    lock = ROOT / "package_files.json"
    files = read_json(lock)
    for relative, digest in files.items():
        checked(ROOT / relative, digest)
    return {"package_manifest_sha256": sha256(lock), "files": files}


def runtime():
    import numpy as np
    import torch
    return {"python": platform.python_version(), "python_executable": sys.executable,
            "numpy": str(np.__version__), "torch": str(torch.__version__),
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV"), "hostname": platform.node(),
            "slurm": {k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID",
                "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK") if k in os.environ}}


def save_weights(path, model):
    import torch
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, str(temp))
    os.replace(str(temp), str(path))
    return sha256(path)


def read_weights(path):
    import inspect
    import torch
    require("weights_only" in inspect.signature(torch.load).parameters,
            "This experiment requires torch.load(weights_only=True); activate liujie_rebuild")
    value = torch.load(str(path), map_location="cpu", weights_only=True)
    require(isinstance(value, dict) and bool(value) and
            all(isinstance(v, torch.Tensor) for v in value.values()), "Expected a tensor-only state_dict: " + str(path))
    require(all(torch.isfinite(v).all().item() for v in value.values() if v.is_floating_point()),
            "Nonfinite checkpoint tensor: " + str(path))
    return value
