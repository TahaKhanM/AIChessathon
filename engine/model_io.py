"""Read and write hash-checked RXF1 integer models.

File layout (all integers little-endian)::

    header  = magic "RXF1" | u16 version | u16 flags | u16 channels
            | u32 psq_rows | u32 threat_rows | u32 pp_rows
            | u8 head_stacks | u8 head_outputs | u32 meta_len
            | u64 payload_len | 32-byte sha256(meta || payload)
    meta    = UTF-8 JSON object with the score transform and export metadata
    payload = concatenated arrays in SECTIONS order

Packed sections use signed 9-, 7- or 6-bit fields in little-endian bit
order. Raw sections use the corresponding little-endian runtime integers.
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any

import numpy as np

from engine.features import (
    BIAS_ABS_LIMIT,
    CHANNELS,
    HEAD_INPUTS,
    HEAD_L1,
    HEAD_L2,
    HEAD_OUT,
    HEAD_STACKS,
    LEAF_NEURAL_BOUND,
    PP_COEF_ABS_LIMIT,
    PP_ROWS,
    PP_RUNTIME_DTYPE,
    PP_STORAGE_BITS,
    PSQ_COEF_ABS_LIMIT,
    PSQ_MAX_ACTIVE,
    PSQ_ROWS,
    PSQ_RUNTIME_DTYPE,
    PSQ_STORAGE_BITS,
    THREAT_COEF_ABS_LIMIT,
    THREAT_ROWS,
    THREAT_RUNTIME_DTYPE,
    THREAT_STORAGE_BITS,
)

MAGIC = b"RXF1"
FORMAT_VERSION = 1
FLAG_PACKED = 1

_HEADER = struct.Struct("<4sHHHIIIBBIQ32s")
HEADER_BYTES = _HEADER.size


class ModelFormatError(ValueError):
    """Raised when a model blob fails header, hash or range validation."""


# Signed fixed-width codec (little-endian bit stream, two's complement)


def _check_bits(bits: int) -> None:
    if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 16:
        raise ValueError("bits must be an integer in [2, 16]")


def _field_range(bits: int) -> tuple[int, int]:
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


# Multiples of eight keep all chunk boundaries byte-aligned. Only the last
# chunk can need padding, even for the 30.6 million seven-bit threat weights.
DECODE_CHUNK_FIELDS = 1 << 20


def pack_signed(values: Any, bits: int) -> bytes:
    """Pack signed integers in two's complement, least significant bit first."""
    _check_bits(bits)
    v = np.asarray(values)
    if not v.size:
        return b""
    if not np.issubdtype(v.dtype, np.integer):
        raise TypeError("values must be integers")
    v = v.ravel()
    lo, hi = _field_range(bits)
    if int(v.min()) < lo or int(v.max()) > hi:
        raise ValueError(f"value outside the signed {bits}-bit range")
    shifts = np.arange(bits, dtype=np.uint16)
    out = bytearray()
    for start in range(0, v.size, DECODE_CHUNK_FIELDS):
        chunk = v[start : start + DECODE_CHUNK_FIELDS].astype(np.uint16)
        planes = (chunk[:, None] >> shifts) & 1
        out.extend(np.packbits(planes, bitorder="little").tobytes())
    return bytes(out)


def _unpack_chunk(data: memoryview, count: int, bits: int) -> np.ndarray:
    raw = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    if raw[count * bits :].any():
        raise ValueError("nonzero terminal padding")
    # A negative weight on the sign bit decodes two's complement directly.
    weights = 1 << np.arange(bits, dtype=np.int32)
    weights[-1] *= -1
    return raw[: count * bits].reshape(count, bits) @ weights


def unpack_signed(data: bytes, count: int, bits: int) -> np.ndarray:
    """Decode signed fields and reject nonzero padding in the last byte."""
    _check_bits(bits)
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes")
    if len(data) != (count * bits + 7) // 8:
        raise ValueError("packed byte length does not match count and bits")
    view = memoryview(data)
    out = np.empty(count, dtype=np.int64)
    for start in range(0, count, DECODE_CHUNK_FIELDS):
        c = min(DECODE_CHUNK_FIELDS, count - start)
        b0 = start * bits // 8
        b1 = ((start + c) * bits + 7) // 8
        out[start : start + c] = _unpack_chunk(view[b0:b1], c, bits)
    return out


def pack_signed_slow(values, bits: int) -> bytes:
    """Scalar reference for the vectorized codec."""
    _check_bits(bits)
    lo, hi = _field_range(bits)
    mask = (1 << bits) - 1
    out = bytearray()
    buffer = available = 0
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("values must be Python integers")
        if not lo <= value <= hi:
            raise ValueError(f"{value} is outside the signed {bits}-bit range")
        buffer |= (value & mask) << available
        available += bits
        while available >= 8:
            out.append(buffer & 255)
            buffer >>= 8
            available -= 8
    if available:
        out.append(buffer)
    return bytes(out)


def unpack_signed_slow(data: bytes, count: int, bits: int) -> list[int]:
    """Scalar reference for the vectorized codec."""
    _check_bits(bits)
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")
    if len(data) != (count * bits + 7) // 8:
        raise ValueError("packed byte length does not match count and bits")
    mask, sign, modulus = (1 << bits) - 1, 1 << (bits - 1), 1 << bits
    out: list[int] = []
    buffer = available = offset = 0
    for _ in range(count):
        while available < bits:
            buffer |= data[offset] << available
            available += 8
            offset += 1
        value = buffer & mask
        buffer >>= bits
        available -= bits
        out.append(value - modulus if value & sign else value)
    if buffer:
        raise ValueError("nonzero terminal padding")
    return out


# Model container

# (field name, kind, shape, coefficient bound). ``pK`` packs at K bits when
# FLAG_PACKED is set and stores the runtime dtype raw otherwise.
SECTIONS: tuple[tuple[str, str, tuple[int, ...], int | None], ...] = (
    ("bias", "i16", (CHANNELS,), BIAS_ABS_LIMIT),
    ("psq", "p9", (PSQ_ROWS, CHANNELS), PSQ_COEF_ABS_LIMIT),
    ("thr", "p7", (THREAT_ROWS, CHANNELS), THREAT_COEF_ABS_LIMIT),
    ("pp", "p6", (PP_ROWS, CHANNELS), PP_COEF_ABS_LIMIT),
    ("head_w1", "i8", (HEAD_STACKS, HEAD_INPUTS, HEAD_L1), 127),
    ("head_b1", "i32", (HEAD_STACKS, HEAD_L1), None),
    ("head_w2", "i8", (HEAD_STACKS, HEAD_L2, HEAD_L2), 127),
    ("head_b2", "i32", (HEAD_STACKS, HEAD_L2), None),
    ("head_w3", "i8", (HEAD_STACKS, HEAD_L1 * 2 + HEAD_L2 * 2, HEAD_OUT), 127),
    ("head_b3", "i32", (HEAD_STACKS, HEAD_OUT), None),
    ("psqt_w", "i16", (PSQ_ROWS, HEAD_STACKS), None),
    ("psqt_b", "i32", (HEAD_STACKS,), None),
)

_KIND_RUNTIME = {
    "p9": PSQ_RUNTIME_DTYPE,
    "p7": THREAT_RUNTIME_DTYPE,
    "p6": PP_RUNTIME_DTYPE,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
}
_KIND_BITS = {"p9": PSQ_STORAGE_BITS, "p7": THREAT_STORAGE_BITS, "p6": PP_STORAGE_BITS}

# Two int32 biases, the final dot product and half the PSQT difference.
_MAX_RAW = 2 * (1 << 31) + (HEAD_L1 + HEAD_L2) * 2 * 127**2 + PSQ_MAX_ACTIVE * (1 << 15)
_MAX_SCALE = (2**63 - 1) // _MAX_RAW


def _check_meta(meta: dict) -> None:
    if not isinstance(meta, dict):
        raise ModelFormatError("metadata must be a JSON object")
    for key, lo, hi in (
        ("scale_num", -_MAX_SCALE, _MAX_SCALE),
        ("scale_shift", 0, 63),
        ("neural_bound", 0, LEAF_NEURAL_BOUND),
    ):
        if key in meta and (type(meta[key]) is not int or not lo <= meta[key] <= hi):
            raise ModelFormatError(f"{key} must be an integer in [{lo}, {hi}]")


class Model(dict):
    """A dict of named runtime arrays plus a ``_meta`` export record."""


def _encode_section(arr: np.ndarray, kind: str, packed: bool) -> bytes:
    if kind in _KIND_BITS and packed:
        return pack_signed(arr.ravel(), _KIND_BITS[kind])
    dtype = np.dtype(_KIND_RUNTIME[kind]).newbyteorder("<")
    return np.ascontiguousarray(arr, dtype=dtype).tobytes()


def _decode_section(
    buf: memoryview,
    name: str,
    kind: str,
    count: int,
    packed: bool,
    limit: int | None,
) -> tuple[np.ndarray, int]:
    """Decode into native, writable arrays. Check each chunk before narrowing."""
    dtype = np.dtype(_KIND_RUNTIME[kind])
    if kind in _KIND_BITS and packed:
        bits = _KIND_BITS[kind]
        nbytes = (count * bits + 7) // 8
        out = np.empty(count, dtype=dtype)
        for start in range(0, count, DECODE_CHUNK_FIELDS):
            c = min(DECODE_CHUNK_FIELDS, count - start)
            b0 = start * bits // 8
            b1 = ((start + c) * bits + 7) // 8
            flat = _unpack_chunk(buf[b0:b1], c, bits)
            if limit is not None:
                peak = int(np.abs(flat).max()) if flat.size else 0
                if peak > limit:
                    raise ModelFormatError(f"section {name}: |{peak}| exceeds bound {limit}")
            out[start : start + c] = flat
        return out, nbytes
    nbytes = count * dtype.itemsize
    flat = np.frombuffer(buf[:nbytes], dtype=dtype.newbyteorder("<"))
    if limit is not None and (int(flat.min()) < -limit or int(flat.max()) > limit):
        raise ModelFormatError(f"section {name}: coefficient outside [{-limit}, {limit}]")
    return flat.astype(dtype), nbytes


def validate_model(model: dict, meta: dict | None = None) -> None:
    """Check in-memory sections before converting any coefficients to narrower types."""
    _check_meta(model.get("_meta", {}) if meta is None else meta)
    for name, kind, shape, limit in SECTIONS:
        arr = np.asarray(model[name])
        if arr.shape != shape:
            raise ModelFormatError(f"section {name}: shape {arr.shape} != {shape}")
        if not np.issubdtype(arr.dtype, np.integer):
            raise ModelFormatError(f"section {name}: expected integer coefficients")
        dtype = np.iinfo(_KIND_RUNTIME[kind])
        lo, hi = (dtype.min, dtype.max) if limit is None else (-limit, limit)
        if int(arr.min()) < lo or int(arr.max()) > hi:
            raise ModelFormatError(f"section {name}: coefficient outside [{lo}, {hi}]")


def _weight_fields(bias_name: str):
    # Both evaluators store heads by output. RXF1 stores them by input.
    fields = {"bias": bias_name, "psq": "psq_w", "thr": "thr_w", "pp": "pp_w"}
    for name, kind, _, _ in SECTIONS:
        yield name, fields.get(name, name.removeprefix("head_")), _KIND_RUNTIME[kind]


def _transpose_head(name: str, array: np.ndarray) -> np.ndarray:
    # The second layer is square, so its shape alone cannot tell us to transpose.
    return array.swapaxes(1, 2) if name.startswith("head_w") else array


def model_sections(weights, *, bias_name: str = "bias") -> dict[str, np.ndarray]:
    """Preserve source widths until write_model checks the coefficient ranges."""
    return {
        name: np.ascontiguousarray(_transpose_head(name, getattr(weights, field)))
        for name, field, _ in _weight_fields(bias_name)
    }


def weight_arrays(model: dict, *, bias_name: str = "bias") -> dict[str, np.ndarray]:
    """Return validated, contiguous arrays in evaluator order."""
    validate_model(model)
    return {
        field: np.ascontiguousarray(_transpose_head(name, np.asarray(model[name])), dtype=dtype)
        for name, field, dtype in _weight_fields(bias_name)
    }


def write_model(model: dict, *, packed: bool = True, meta: dict | None = None) -> bytes:
    """Serialize a model in canonical section order."""
    if meta is None:
        meta = model.get("_meta", {})
    validate_model(model, meta)
    meta_json = json.dumps(meta, sort_keys=True, allow_nan=False).encode()
    payload = bytearray()
    for name, kind, _, _ in SECTIONS:
        payload += _encode_section(np.asarray(model[name]), kind, packed)
    flags = FLAG_PACKED if packed else 0
    digest = hashlib.sha256(meta_json)
    digest.update(payload)
    header = _HEADER.pack(
        MAGIC,
        FORMAT_VERSION,
        flags,
        CHANNELS,
        PSQ_ROWS,
        THREAT_ROWS,
        PP_ROWS,
        HEAD_STACKS,
        HEAD_OUT,
        len(meta_json),
        len(payload),
        digest.digest(),
    )
    return header + meta_json + payload


def read_model(blob: bytes, *, require_canonical: bool = True) -> Model:
    """Decode once at init: header validation, hash check, range checks."""
    if len(blob) < HEADER_BYTES:
        raise ModelFormatError("model shorter than header")
    (
        magic,
        version,
        flags,
        channels,
        psq_rows,
        threat_rows,
        pp_rows,
        stacks,
        outputs,
        meta_len,
        payload_len,
        digest,
    ) = _HEADER.unpack(blob[:HEADER_BYTES])
    if magic != MAGIC:
        raise ModelFormatError("bad magic")
    if version != FORMAT_VERSION:
        raise ModelFormatError(f"unsupported format version {version}")
    if flags & ~FLAG_PACKED:
        raise ModelFormatError(f"unknown flag bits {flags:#x}")
    if require_canonical and (channels, psq_rows, threat_rows, pp_rows, stacks, outputs) != (
        CHANNELS,
        PSQ_ROWS,
        THREAT_ROWS,
        PP_ROWS,
        HEAD_STACKS,
        HEAD_OUT,
    ):
        raise ModelFormatError("model dimensions do not match the canonical F512 schema")
    if len(blob) != HEADER_BYTES + meta_len + payload_len:
        raise ModelFormatError("model length does not match header")
    packed = bool(flags & FLAG_PACKED)
    if payload_len != payload_accounting(packed=packed)["numeric_payload_bytes"]:
        raise ModelFormatError("payload length does not match model dimensions")
    body = memoryview(blob)[HEADER_BYTES:]
    if hashlib.sha256(body).digest() != digest:
        raise ModelFormatError("payload hash mismatch")
    try:
        meta = json.loads(bytes(body[:meta_len]) or b"{}")
    except (ValueError, RecursionError) as exc:
        raise ModelFormatError("invalid model metadata") from exc
    _check_meta(meta)

    model = Model()
    view = body[meta_len:]
    offset = 0
    for name, kind, shape, limit in SECTIONS:
        count = int(np.prod(shape))
        flat, nbytes = _decode_section(view[offset:], name, kind, count, packed, limit)
        model[name] = flat.reshape(shape)
        offset += nbytes
    if offset != payload_len:
        raise ModelFormatError("trailing bytes after last section")
    model["_meta"] = meta
    return model


def payload_accounting(
    channels: int = CHANNELS,
    *,
    packed: bool = True,
    threat_width: int | None = None,
    threat_bits: int | None = None,
    routes: int = 0,
) -> dict:
    """Numeric payload accounting for width `channels` (F512 default)."""
    h = channels
    r = h if threat_width is None else threat_width
    tbits = (7 if packed else 8) if threat_bits is None else threat_bits
    psq = (9216 * h * (9 if packed else 16)) // 8
    thr = (59808 * r * tbits) // 8
    pp = (1488 * h * (6 if packed else 8)) // 8
    head_w = 8 * (h * 16 + 32 * 32 + 96 * 4)
    head_b = 8 * (16 + 32 + 4) * 4
    tbias = 2 * h
    psqt = 9216 * 8 * 2 + 8 * 4
    total = psq + thr + pp + head_w + head_b + tbias + psqt + routes
    return {
        "psq_bytes": psq,
        "threat_bytes": thr,
        "pawn_pair_bytes": pp,
        "routing_bytes": routes,
        "head_weight_bytes": head_w,
        "head_bias_bytes": head_b,
        "transform_bias_bytes": tbias,
        "psqt_bytes": psqt,
        "numeric_payload_bytes": total,
        "scalar_dense_head_macs": h * 16 + 32 * 32 + 96,
    }


if __name__ == "__main__":
    for p in (False, True):
        acc = payload_accounting(512, packed=p)
        print(f"packed={p}: {acc}")
