"""Commit model files by renaming a private directory after writing its manifest.

Interrupted writes leave a .tmp directory. Recovery skips it and checks the
size and SHA-256 of every file in a completed checkpoint.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import uuid
from dataclasses import dataclass

import numpy as np


_MODEL_FILES = {"params.npz", "optim.npz", "state.json"}


def _valid_files(files: dict) -> bool:
    return (
        isinstance(files, dict)
        and _MODEL_FILES <= files.keys()
        and all(
            name and name == os.path.basename(name) and name not in (".", "..", "MANIFEST.json")
            for name in files
        )
    )


class CheckpointWriter:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def commit(
        self,
        *,
        step: int,
        files: dict[str, bytes],
        fail_after_files: int | None = None,
    ) -> str:
        """Pass fail_after_files to simulate an interrupted write in tests."""
        if type(step) is not int or step < 0 or not _valid_files(files):
            raise ValueError("invalid checkpoint step or model files")
        name = f"ckpt-{step:08d}-{uuid.uuid4().hex[:8]}"
        tmp = os.path.join(self.root, name + ".tmp")
        os.makedirs(tmp, exist_ok=False)
        manifest: dict[str, dict] = {}
        for written, (fname, blob) in enumerate(files.items(), start=1):
            p = os.path.join(tmp, fname)
            with open(p, "wb") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            manifest[fname] = {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}
            if fail_after_files is not None and written >= fail_after_files:
                raise RuntimeError(f"synthetic mid-write crash after {written} files")
        mpath = os.path.join(tmp, "MANIFEST.json")
        with open(mpath, "wb") as fh:
            fh.write(
                json.dumps(
                    {"step": step, "files": manifest, "created_utc": time.time()}, sort_keys=True
                ).encode()
            )
            fh.flush()
            os.fsync(fh.fileno())
        final = os.path.join(self.root, name)
        os.rename(tmp, final)
        return final


@dataclass
class Checkpoint:
    step: int
    path: str
    manifest: dict

    def read_file(self, name: str) -> bytes:
        want = self.manifest["files"][name]
        with open(os.path.join(self.path, name), "rb") as fh:
            data = fh.read()
        if hashlib.sha256(data).hexdigest() != want["sha256"]:
            raise ValueError(f"checkpoint file {name} hash mismatch")
        return data

    def npz(self, name: str) -> dict[str, np.ndarray]:
        with np.load(io.BytesIO(self.read_file(name))) as z:
            return {k: z[k] for k in z.files}

    def state(self) -> dict:
        return json.loads(self.read_file("state.json"))


def _verify_dir(path: str) -> Checkpoint | None:
    mpath = os.path.join(path, "MANIFEST.json")
    try:
        with open(mpath) as fh:
            manifest = json.load(fh)
        step, files = manifest["step"], manifest["files"]
        if type(step) is not int or step < 0 or not _valid_files(files):
            return None
        for fname, meta in files.items():
            fp = os.path.join(path, fname)
            if os.path.islink(fp) or not os.path.isfile(fp) or os.path.getsize(fp) != meta["bytes"]:
                return None
            with open(fp, "rb") as fh:
                if hashlib.file_digest(fh, "sha256").hexdigest() != meta["sha256"]:
                    return None
        return Checkpoint(step=step, path=path, manifest=manifest)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_latest(root: str) -> Checkpoint | None:
    """Return the highest verified step, or None."""
    if not os.path.isdir(root):
        return None
    best: Checkpoint | None = None
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if name.endswith(".tmp") or os.path.islink(path) or not os.path.isdir(path):
            continue
        ck = _verify_dir(path)
        if ck is not None and (best is None or ck.step > best.step):
            best = ck
    return best


def save_model_checkpoint(
    root: str,
    *,
    step: int,
    params: dict[str, np.ndarray],
    optim: dict[str, np.ndarray],
    state: dict,
    fail_after_files: int | None = None,
) -> str:
    """Convenience wrapper: params/optim npz + state.json + manifest."""
    pb = io.BytesIO()
    np.savez(pb, **params)
    ob = io.BytesIO()
    np.savez(ob, **optim, _step=np.int64(step))
    files = {
        "params.npz": pb.getvalue(),
        "optim.npz": ob.getvalue(),
        "state.json": json.dumps(state, sort_keys=True).encode(),
    }
    return CheckpointWriter(root).commit(step=step, files=files, fail_after_files=fail_after_files)
