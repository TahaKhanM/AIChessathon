"""Differential tests for the RXF1 codec, sizes and input validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from engine import model_io as M
from engine import features as F

ARCH = json.loads((Path(__file__).resolve().parents[1] / "training/architecture.json").read_text())


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(np.random.PCG64(seed))


def _numeric(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, int)}


def test_golden_vectors() -> None:
    assert M.pack_signed([-1], 6) == b"\x3f"
    assert M.pack_signed([-1], 7) == b"\x7f"
    assert M.pack_signed([-1], 9) == b"\xff\x01"
    assert M.pack_signed([0, 1], 9) == b"\x00\x02\x00"
    assert M.pack_signed_slow([-1], 6) == b"\x3f"
    assert M.unpack_signed(b"\x3f", 1, 6).tolist() == [-1]
    assert M.unpack_signed_slow(b"\x3f", 1, 6) == [-1]


@pytest.mark.parametrize("bits", [6, 7])
def test_exhaustive_small_widths(bits: int) -> None:
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    full = list(range(lo, hi + 1))
    # every value, single-field round-trips
    for v in full:
        blob = M.pack_signed([v], bits)
        assert blob == M.pack_signed_slow([v], bits)
        assert M.unpack_signed(blob, 1, bits).tolist() == [v]
        assert M.unpack_signed_slow(blob, 1, bits) == [v]
    # every ordered pair
    pairs = [v for a in full for b in full for v in (a, b)]
    blob = M.pack_signed(pairs, bits)
    assert blob == M.pack_signed_slow(pairs, bits)
    assert M.unpack_signed(blob, len(pairs), bits).tolist() == pairs
    # Follow each ordered pair with a boundary value or zero.
    triples = [v for a in full for b in full for c in (lo, 0, hi) for v in (a, b, c)]
    blob = M.pack_signed(triples, bits)
    assert blob == M.pack_signed_slow(triples, bits)
    assert M.unpack_signed(blob, len(triples), bits).tolist() == triples


def test_random_9bit_ten_million() -> None:
    rng = _rng(20260911)
    total = 0
    for _ in range(20):  # 20 x 500,001 = 10,000,020 values
        vals = rng.integers(-256, 256, size=500_001)
        ours = M.pack_signed(vals, 9)
        expected = vals.tolist()
        assert ours == M.pack_signed_slow(expected, 9)
        assert M.unpack_signed(ours, vals.size, 9).tolist() == expected
        assert M.unpack_signed_slow(ours, vals.size, 9) == expected
        total += vals.size
    assert total >= 10_000_000


def test_codec_rejects() -> None:
    for bits, bad in ((6, -33), (6, 32), (7, -65), (7, 64), (9, -257), (9, 256)):
        with pytest.raises(ValueError):
            M.pack_signed([bad], bits)
        with pytest.raises(ValueError):
            M.pack_signed_slow([bad], bits)
    with pytest.raises(ValueError):
        M.unpack_signed(b"", 1, 6)  # too short
    with pytest.raises(ValueError):
        M.unpack_signed(b"\x00\x00", 1, 6)  # too long
    for unpack in (M.unpack_signed, M.unpack_signed_slow):
        with pytest.raises(ValueError, match="padding"):
            unpack(b"\xff", 1, 6)
    with pytest.raises(TypeError):
        M.pack_signed([1.5], 9)
    with pytest.raises(ValueError):
        M.pack_signed([0], 1)  # bits out of [2, 16]


def test_codec_contract_limits_are_tighter_than_field() -> None:
    """9-bit fields hold [-256,255] but the contract allows only |v|<=255."""
    blob = M.pack_signed([-256], 9)  # representable
    assert M.unpack_signed(blob, 1, 9).tolist() == [-256]
    bad = _zeroed_model()
    bad["psq"] = np.full((F.PSQ_ROWS, F.CHANNELS), -256, np.int16)
    with pytest.raises(M.ModelFormatError):
        M.write_model(bad)


def test_byte_accounting_matches_architecture_json() -> None:
    assert M.payload_accounting(512, packed=False) == _numeric(ARCH["reference_raw_accounting"])
    assert M.payload_accounting(512, packed=True) == _numeric(ARCH["reference_packed_accounting"])
    # Alternative widths exercise the general byte accounting formula.
    for width, raw_size, packed_size in (
        (384, 30825888, 24715680),
        (640, 51269536, 41085856),
        (768, 61491360, 49270944),
    ):
        assert M.payload_accounting(width, packed=False)["numeric_payload_bytes"] == raw_size
        assert M.payload_accounting(width)["numeric_payload_bytes"] == packed_size
    assert M.payload_accounting(768, threat_bits=4)["numeric_payload_bytes"] == 32046240
    assert (
        M.payload_accounting(768, threat_width=128, routes=59808)["numeric_payload_bytes"]
        == 15838272
    )


def _zeroed_model(**overrides) -> dict:
    model = {
        "bias": np.zeros(F.CHANNELS, np.int16),
        "psq": np.zeros((F.PSQ_ROWS, F.CHANNELS), np.int16),
        "thr": np.zeros((F.THREAT_ROWS, F.CHANNELS), np.int8),
        "pp": np.zeros((F.PP_ROWS, F.CHANNELS), np.int8),
        "head_w1": np.zeros((8, 512, 16), np.int8),
        "head_b1": np.zeros((8, 16), np.int32),
        "head_w2": np.zeros((8, 32, 32), np.int8),
        "head_b2": np.zeros((8, 32), np.int32),
        "head_w3": np.zeros((8, 96, 4), np.int8),
        "head_b3": np.zeros((8, 4), np.int32),
        "psqt_w": np.zeros((9216, 8), np.int16),
        "psqt_b": np.zeros((8,), np.int32),
        "_meta": {"name": "w02-zero", "scale_num": 1, "scale_shift": 0},
    }
    return model | overrides


@pytest.mark.parametrize("packed", [False, True])
def test_model_roundtrip_sizes(packed: bool) -> None:
    model = _zeroed_model()
    model["bias"].fill(-2040)
    model["psq"].fill(255)
    model["thr"].fill(-63)
    model["pp"].fill(31)
    blob = M.write_model(model, packed=packed)
    accounting = "reference_packed_accounting" if packed else "reference_raw_accounting"
    meta = json.dumps(model["_meta"], sort_keys=True).encode()
    assert len(blob) == M.HEADER_BYTES + len(meta) + ARCH[accounting]["numeric_payload_bytes"]
    decoded = M.read_model(blob)
    assert decoded["_meta"] == model["_meta"]
    for name in ("psq", "thr", "pp", "bias", "head_w3", "psqt_w"):
        np.testing.assert_array_equal(decoded[name], model[name], strict=True)


def test_model_random_roundtrip() -> None:
    rng = _rng(11)
    m = _zeroed_model()
    m["bias"] = rng.integers(-2040, 2041, 512).astype(np.int16)
    m["psq"] = rng.integers(-255, 256, (9216, 512)).astype(np.int16)
    # only a slice randomized to keep the 30M-value pack quick
    m["thr"][:1024] = rng.integers(-63, 64, (1024, 512)).astype(np.int8)
    m["pp"] = rng.integers(-31, 32, (1488, 512)).astype(np.int8)
    blob = M.write_model(m, packed=True)
    back = M.read_model(blob)
    for name in ("bias", "psq", "thr", "pp", "head_w1", "head_b3", "psqt_w"):
        np.testing.assert_array_equal(back[name], m[name])


def test_model_header_and_hash_validation() -> None:
    blob = M.write_model(_zeroed_model(), packed=True)
    M.read_model(blob)
    for offset, error in (
        (0, "magic"),
        (4, "version"),
        (8, "dimensions"),  # channels
        (10, "dimensions"),  # PSQ rows
        (-1, "hash"),
        (M.HEADER_BYTES + 1000, "hash"),
    ):
        bad = bytearray(blob)
        bad[offset] ^= 1
        with pytest.raises(M.ModelFormatError, match=error):
            M.read_model(bytes(bad))
    for truncated in (blob[:-5], blob[: M.HEADER_BYTES // 2]):
        with pytest.raises(M.ModelFormatError):
            M.read_model(truncated)

    bad = bytearray(blob)
    bad[M.HEADER_BYTES - 32 : M.HEADER_BYTES] = hashlib.sha256(b"forgery").digest()
    with pytest.raises(M.ModelFormatError, match="hash"):
        M.read_model(bytes(bad))


@pytest.mark.parametrize(
    "meta",
    [
        {"scale_shift": -1},
        {"scale_shift": 64},
        {"neural_bound": 27952},
        {"scale_num": 2**62},
        {"scale_num": 1.5},
    ],
)
def test_model_rejects_invalid_output_transform(meta):
    with pytest.raises(M.ModelFormatError):
        M.write_model(_zeroed_model(_meta=meta))


def test_pack_chunks_and_unsigned_overflow(monkeypatch):
    monkeypatch.setattr(M, "DECODE_CHUNK_FIELDS", 8)
    for bits in (6, 7, 9, 16):
        values = np.arange(-10, 11, dtype=np.int32)
        blob = M.pack_signed(values, bits)
        assert blob == M.pack_signed_slow(values.tolist(), bits)
        np.testing.assert_array_equal(M.unpack_signed(blob, len(values), bits), values)
    with pytest.raises(ValueError):
        M.pack_signed(np.array([2**64 - 1], dtype=np.uint64), 9)


def test_model_rejects_out_of_range_before_narrowing():
    model = _zeroed_model()
    model["bias"] = np.full(F.CHANNELS, 0.5)
    with pytest.raises(M.ModelFormatError, match="integer"):
        M.write_model(model)
    model = _zeroed_model()
    model["head_b1"] = np.full((8, 16), 2**31, dtype=np.int64)
    with pytest.raises(M.ModelFormatError, match="head_b1"):
        M.write_model(model, packed=False)


@pytest.mark.parametrize("bits", [6, 7, 9, 16])
def test_vector_packing_matches_scalar(bits):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    values = [0, 1, -1, lo, hi, *range(lo, lo + 40), *_rng(7).integers(lo, hi + 1, 1000).tolist()]
    packed = M.pack_signed(values, bits)
    assert packed == M.pack_signed_slow(values, bits)
    assert M.unpack_signed_slow(packed, len(values), bits) == values
    assert M.unpack_signed(packed, len(values), bits).tolist() == values
