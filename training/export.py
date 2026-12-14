"""Fold sparse feature tables and export a hash-checked RXF1 container.

Training stores dense weights by output. The runtime format stores them by
input, so each matrix is transposed once in each direction.
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import TYPE_CHECKING

import numpy as np

from engine.model_io import (
    FLAG_PACKED,
    payload_accounting,
    read_model,
    write_model,
    unpack_signed,
)
from training.feature_spec import SPEC, FeatureSpec
from training.int_eval import IntegerModel
from training.model import fq

if TYPE_CHECKING:
    from training.features import FeatureEncoder

MAGIC = b"RXF1"
EXPORT_VERSION = 1


def integerize(
    params: dict[str, np.ndarray],
    enc: FeatureEncoder,
    spec: FeatureSpec = SPEC,
    factorized: bool = True,
) -> IntegerModel:
    """Fold the same row factors used by the forward pass."""
    for name, weights in params.items():
        if not np.isfinite(weights).all():
            raise ValueError(f"non-finite weights in {name}")
    lim = {
        "psq": spec.psq.coefficient_abs_limit,
        "thr": spec.threats.coefficient_abs_limit,
        "pp": spec.pawn_pairs.coefficient_abs_limit,
    }

    def fold_rows(wkey: str, fkey: str, row_to_fac: np.ndarray, limit: int) -> np.ndarray:
        # Add in the same dtype as the training pass. Promoting to float64
        # before addition can move a coefficient across a half-integer.
        w = params[wkey]
        if factorized:
            w = w + params[fkey][row_to_fac]
        return fq(w, limit)

    psq = fold_rows("psq_w", "psq_fac", enc.psq_row_to_fac, lim["psq"]).astype(np.int16)
    thr = fold_rows("thr_w", "thr_fac", enc.thr_row_to_fac, lim["thr"]).astype(np.int8)
    pp = fold_rows("pp_w", "pp_fac", enc.pp_row_to_fac, lim["pp"]).astype(np.int8)
    return IntegerModel(
        psq_w=psq,
        thr_w=thr,
        pp_w=pp,
        ft_b=fq(params["ft_b"], spec.bias_limit).astype(np.int16),
        w1=fq(params["w1"], 127).astype(np.int8),
        b1=fq(params["b1"], 2**31 - 1).astype(np.int32),
        w2=fq(params["w2"], 127).astype(np.int8),
        b2=fq(params["b2"], 2**31 - 1).astype(np.int32),
        w3=fq(params["w3"], 127).astype(np.int8),
        b3=fq(params["b3"], 2**31 - 1).astype(np.int32),
        psqt_w=fq(params["psqt_w"], spec.psqt_abs_limit).astype(np.int16),
        psqt_b=fq(params["psqt_b"], 2**31 - 1).astype(np.int32),
    )


def int_model_sections(model: IntegerModel) -> dict:
    """IntegerModel ([out][in] heads) -> model_io section dict ([in][out])."""
    return {
        "bias": model.ft_b,
        "psq": model.psq_w,
        "thr": model.thr_w,
        "pp": model.pp_w,
        "head_w1": np.ascontiguousarray(model.w1.transpose(0, 2, 1)),
        "head_b1": model.b1,
        "head_w2": np.ascontiguousarray(model.w2.transpose(0, 2, 1)),
        "head_b2": model.b2,
        "head_w3": np.ascontiguousarray(model.w3.transpose(0, 2, 1)),
        "head_b3": model.b3,
        "psqt_w": model.psqt_w,
        "psqt_b": model.psqt_b,
    }


def sections_to_int_model(d: dict) -> IntegerModel:
    """model_io decoded sections ([in][out]) -> IntegerModel ([out][in])."""
    return IntegerModel(
        psq_w=d["psq"],
        thr_w=d["thr"],
        pp_w=d["pp"],
        ft_b=d["bias"],
        w1=np.ascontiguousarray(d["head_w1"].transpose(0, 2, 1)),
        b1=d["head_b1"],
        w2=np.ascontiguousarray(d["head_w2"].transpose(0, 2, 1)),
        b2=d["head_b2"],
        w3=np.ascontiguousarray(d["head_w3"].transpose(0, 2, 1)),
        b3=d["head_b3"],
        psqt_w=d["psqt_w"],
        psqt_b=d["psqt_b"],
    )


def _numeric_meta(spec: FeatureSpec) -> dict:
    n = spec.numeric
    return {
        "ft_operand_clip": list(n.ft_operand_clip),
        "paired_product_shift": n.paired_product_shift,
        "hidden_clip": list(n.hidden_clip),
        "hidden_affine_shift": n.hidden_affine_shift,
        "square_activation_shift": n.square_activation_shift,
        "scalar_u_log2_divisor": n.scalar_u_log2_divisor,
        "cp_num": n.cp_num,
        "cp_shift": n.cp_shift,
        "score_bound": n.score_bound,
        "mate_band_start": n.mate_band_start,
    }


def _export_meta(spec: FeatureSpec, extra_meta: dict | None) -> dict:
    return {
        "format": "RXF1",
        "version": EXPORT_VERSION,
        "model_name": spec.name,
        "feature_schema_version": spec.schema_version,
        "feature_schema_id": spec.schema_id,
        "channels": spec.channels,
        "numeric": _numeric_meta(spec),
        "scale_num": spec.numeric.cp_num,
        "scale_shift": spec.numeric.cp_shift,
        "neural_bound": spec.numeric.score_bound,
        "meta": dict(extra_meta or {}),
    }


def _payload(blob: bytes) -> memoryview:
    """Use the validated RXF1 payload size regardless of JSON formatting."""
    flags = struct.unpack_from("<H", blob, 6)[0]
    size = payload_accounting(packed=bool(flags & FLAG_PACKED))["numeric_payload_bytes"]
    return memoryview(blob)[-size:]


def write_export(
    model: IntegerModel, path: str, spec: FeatureSpec = SPEC, extra_meta: dict | None = None
) -> dict:
    """Emit the canonical deployed container for ``model``."""
    meta = _export_meta(spec, extra_meta)
    blob = write_model(int_model_sections(model), packed=True, meta=meta)
    with open(path, "wb") as fh:
        fh.write(blob)
    payload = _payload(blob)
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "path": path,
        "payload_bytes": len(payload),
        "payload_sha256": digest,
        "total_bytes": len(blob),
    }


def read_export(path: str) -> tuple[dict, IntegerModel]:
    with open(path, "rb") as fh:
        blob = fh.read()
    return read_export_bytes(blob)


def read_export_bytes(blob: bytes) -> tuple[dict, IntegerModel]:
    """Decode a runtime container or a legacy trainer export."""
    # The legacy layout starts with the length of a JSON object at byte
    # six. A corrupt canonical model must retain its original error.
    if (
        len(blob) >= 11
        and blob[:4] == MAGIC
        and blob[10:11] == b"{"
        and blob[6:8] not in (b"\x00\x00", b"\x01\x00")
    ):
        return _read_export_bytes_legacy(blob)
    d = read_model(blob)
    meta = d.get("_meta", {})
    payload = _payload(blob)
    header = {
        "format": "RXF1",
        "version": meta.get("version", EXPORT_VERSION),
        "model_name": meta.get("model_name"),
        "feature_schema_version": meta.get("feature_schema_version"),
        "feature_schema_id": meta.get("feature_schema_id"),
        "channels": meta.get("channels"),
        "numeric": meta.get("numeric", {}),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "meta": meta.get("meta", {}),
        "container": "canonical",
        "sections": [s for s in d if not s.startswith("_")],
    }
    return header, sections_to_int_model(d)


def _read_export_bytes_legacy(blob: bytes) -> tuple[dict, IntegerModel]:
    """Legacy exports store heads by output and append a SHA-256 trailer."""
    if blob[:4] != MAGIC:
        raise ValueError("bad magic")
    version, hlen = struct.unpack("<HI", blob[4:10])
    if version != EXPORT_VERSION:
        raise ValueError(f"unsupported export version {version}")
    header = json.loads(blob[10 : 10 + hlen])
    payload = blob[10 + hlen : -32]
    trailer = blob[-32:].hex()
    if not (hashlib.sha256(payload).hexdigest() == trailer == header["payload_sha256"]):
        raise ValueError("export sha256 mismatch")
    arrs: dict[str, np.ndarray] = {}
    for s in header["sections"]:
        sec = payload[s["offset"] : s["offset"] + s["bytes"]]
        if s["kind"] == "packed":
            count = int(np.prod(s["shape"]))
            a = unpack_signed(sec, count, s["bits"])
            dtype = {"psq": np.int16, "thr": np.int8, "pp": np.int8}[s["name"]]
            arrs[s["name"]] = a.astype(dtype).reshape(s["shape"])
        else:
            arrs[s["name"]] = np.frombuffer(sec, dtype=s["kind"]).reshape(s["shape"]).copy()
    model = IntegerModel(
        psq_w=arrs["psq"],
        thr_w=arrs["thr"],
        pp_w=arrs["pp"],
        ft_b=arrs["ft_b"],
        w1=arrs["w1"],
        b1=arrs["b1"],
        w2=arrs["w2"],
        b2=arrs["b2"],
        w3=arrs["w3"],
        b3=arrs["b3"],
        psqt_w=arrs["psqt_w"],
        psqt_b=arrs["psqt_b"],
    )
    header = dict(header)
    header["container"] = "legacy"
    return header, model
