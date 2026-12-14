"""Validate training records and publish immutable JSONL shards with checksums."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

RECORD_SCHEMA_VERSION = "rx-final-1"
SHARD_FORMAT_VERSION = "rx-final-shard-1"

OBS_KINDS = {
    "direct_neural",
    "searched",
    "action_searched",
    "game_outcome",
    "tablebase",
    "policy_visits",
    "counterfactual",
}
PERSPECTIVES = {"white", "black", "side_to_move", "parent_side_to_move"}
SCORE_KINDS = {
    "cp",
    "mate",
    "wdl",
    "expected_score",
    "interval",
    "visits",
    "outcome",
    "operation_result",
}
BOUND_KINDS = {"none", "search_exact", "lower", "upper", "interval", "unknown"}
SPLITS = {"train", "development", "sealed", "quarantine"}
VARIANTS = {"standard", "chess960", "other"}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def make_position(
    *,
    fen4: str,
    variant: str,
    halfmove_clock: int | None,
    fullmove_number: int | None,
    history_complete: bool,
    unknown_prefix: bool,
    absolute_ply: int | None = None,
    observed_reversible_history_keys: list[str] | None = None,
    known_fields: list[str] | None = None,
    chosen_relabel_context: dict | None = None,
) -> dict:
    return {
        "fen4": fen4,
        "variant": variant,
        "halfmove_clock": halfmove_clock,
        "fullmove_number": fullmove_number,
        "absolute_ply": absolute_ply,
        "history_complete": history_complete,
        "unknown_prefix": unknown_prefix,
        "observed_reversible_history_keys": observed_reversible_history_keys or [],
        "known_fields": known_fields or [],
        "chosen_relabel_context": chosen_relabel_context,
    }


def make_source(
    *,
    corpus: str,
    object_sha256: str,
    decoder_revision: str,
    lineage_family: str,
    original_position_id: str,
    original_game_id: str | None = None,
    licence_record_id: str | None = None,
    derivation_chain: list[dict] | None = None,
    split_group: str | None = None,
) -> dict:
    return {
        "corpus": corpus,
        "object_sha256": object_sha256,
        "decoder_revision": decoder_revision,
        "original_game_id": original_game_id,
        "original_position_id": original_position_id,
        "lineage_family": lineage_family,
        "licence_record_id": licence_record_id,
        "derivation_chain": derivation_chain or [],
        "split_group": split_group,
    }


def make_observation(
    *,
    kind: str,
    perspective: str,
    score_kind: str,
    bound_kind: str = "none",
    context_known: bool = True,
    cp: float | None = None,
    mate_plies: int | None = None,
    wdl: list[float] | None = None,
    expected_score: float | None = None,
    raw_payload: Any = None,
    teacher_id: str | None = None,
    nodes: int | None = None,
    depth: int | None = None,
    uncached_neural_evaluations: int | None = None,
    elapsed_ms: float | None = None,
    parent_record_id: str | None = None,
    action_uci: str | None = None,
    termination: str | None = None,
    interrupted: bool = False,
    right_censored: bool = False,
    calibration_id: str | None = None,
) -> dict:
    return {
        "kind": kind,
        "perspective": perspective,
        "score_kind": score_kind,
        "bound_kind": bound_kind,
        "context_known": context_known,
        "cp": cp,
        "mate_plies": mate_plies,
        "wdl": wdl,
        "expected_score": expected_score,
        "raw_payload": raw_payload,
        "teacher_id": teacher_id,
        "nodes": nodes,
        "depth": depth,
        "uncached_neural_evaluations": uncached_neural_evaluations,
        "elapsed_ms": elapsed_ms,
        "parent_record_id": parent_record_id,
        "action_uci": action_uci,
        "termination": termination,
        "interrupted": interrupted,
        "right_censored": right_censored,
        "calibration_id": calibration_id,
    }


def make_record(
    *,
    record_id: str,
    position: dict,
    source: dict,
    observations: list[dict],
    legal_actions_enumerated: bool = False,
    split: str | None = None,
) -> dict:
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "record_id": record_id,
        "position": position,
        "source": source,
        "observations": observations,
        "legal_actions_enumerated": legal_actions_enumerated,
        "split": split,
    }


def _number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def validate_wdl(values: list[float]) -> None:
    if not (
        isinstance(values, list)
        and len(values) == 3
        and all(_number(v) and 0 <= v <= 1 for v in values)
    ):
        raise ValueError("wdl must be [W,D,L] probabilities in [0,1]")
    if abs(sum(values) - 1.0) > 1e-6:
        raise ValueError("wdl does not sum to 1")


def validate_record(rec: dict) -> list[str]:
    """Return schema and label errors without mutating the record."""
    if not isinstance(rec, dict):
        return ["record must be an object"]
    errs: list[str] = []
    for key in ("schema_version", "record_id", "position", "source", "observations"):
        if key not in rec:
            errs.append(f"missing top-level field {key}")
    if errs:
        return errs
    if rec["schema_version"] != RECORD_SCHEMA_VERSION:
        errs.append(f"schema_version {rec['schema_version']!r} != {RECORD_SCHEMA_VERSION!r}")
    if not isinstance(rec["record_id"], str) or not rec["record_id"]:
        errs.append("record_id must be a nonempty string")
    split = rec.get("split")
    if split is not None and (not isinstance(split, str) or split not in SPLITS):
        errs.append(f"bad split {split!r}")
    if not isinstance(rec.get("legal_actions_enumerated", False), bool):
        errs.append("legal_actions_enumerated must be boolean")

    pos, src = rec["position"], rec["source"]
    if not isinstance(pos, dict) or not isinstance(src, dict):
        return [*errs, "position and source must be objects"]
    if not isinstance(pos.get("variant"), str) or pos["variant"] not in VARIANTS:
        errs.append(f"bad variant {pos.get('variant')!r}")
    for key in ("history_complete", "unknown_prefix"):
        if not isinstance(pos.get(key), bool):
            errs.append(f"position.{key} must be boolean")
    for key, minimum in (("halfmove_clock", 0), ("fullmove_number", 1), ("absolute_ply", 0)):
        value = pos.get(key)
        if key not in pos and key != "absolute_ply":
            errs.append(f"position missing {key}")
        elif value is not None and (type(value) is not int or value < minimum):
            errs.append(f"{key} must be int >= {minimum} or null")
    fen = pos.get("fen4")
    fields = fen.split(" ") if isinstance(fen, str) else []
    if len(fields) != 4 or not all(fields) or fields[1] not in ("w", "b"):
        errs.append("fen4 must have four fields (pieces side castling ep)")

    for key in ("known_fields", "observed_reversible_history_keys"):
        values = pos.get(key, [])
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            errs.append(f"position.{key} must be an array of strings")
    context = pos.get("chosen_relabel_context")
    if context is not None and not isinstance(context, dict):
        errs.append("position.chosen_relabel_context must be an object or null")

    for key in ("corpus", "decoder_revision", "lineage_family", "original_position_id"):
        if not isinstance(src.get(key), str):
            errs.append(f"source.{key} must be a string")
    for key in ("original_game_id", "split_group", "licence_record_id"):
        if src.get(key) is not None and not isinstance(src[key], str):
            errs.append(f"source.{key} must be a string or null")
    digest = src.get("object_sha256")
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
        errs.append("source.object_sha256 must be 64 lowercase hex")
    chain = src.get("derivation_chain", [])
    if not isinstance(chain, list) or not all(isinstance(link, dict) for link in chain):
        errs.append("source.derivation_chain must be an array of objects")

    obs = rec["observations"]
    if not isinstance(obs, list) or not obs:
        return [*errs, "observations must be a nonempty array"]
    for i, o in enumerate(obs):
        tag = f"observations[{i}]"
        if not isinstance(o, dict):
            errs.append(f"{tag} must be an object")
            continue
        for key, options in (
            ("kind", OBS_KINDS),
            ("perspective", PERSPECTIVES),
            ("score_kind", SCORE_KINDS),
            ("bound_kind", BOUND_KINDS),
        ):
            if not isinstance(o.get(key), str) or o[key] not in options:
                errs.append(f"{tag}.{key} {o.get(key)!r} not in enum")
        for key in ("context_known", "interrupted", "right_censored"):
            if (key in o or key == "context_known") and not isinstance(o.get(key), bool):
                errs.append(f"{tag}.{key} must be boolean")
        for key in ("nodes", "depth", "uncached_neural_evaluations", "mate_plies"):
            v = o.get(key)
            if v is not None and (type(v) is not int or (key != "mate_plies" and v < 0)):
                errs.append(f"{tag}.{key} must be an integer in range")
        for key in (
            "calibration_id",
            "teacher_id",
            "parent_record_id",
            "action_uci",
            "termination",
        ):
            if o.get(key) is not None and not isinstance(o[key], str):
                errs.append(f"{tag}.{key} must be a string or null")
        if o.get("raw_payload") is not None and not isinstance(o["raw_payload"], (dict, str)):
            errs.append(f"{tag}.raw_payload must be an object, string or null")
        if o.get("cp") is not None and not _number(o["cp"]):
            errs.append(f"{tag}.cp must be a finite number")
        elapsed = o.get("elapsed_ms")
        if elapsed is not None and (not _number(elapsed) or elapsed < 0):
            errs.append(f"{tag}.elapsed_ms must be finite and nonnegative")
        w = o.get("wdl")
        if w is not None:
            try:
                validate_wdl(w)
            except ValueError as exc:
                errs.append(f"{tag}.{exc}")
        es = o.get("expected_score")
        if es is not None and (not _number(es) or not 0 <= es <= 1):
            errs.append(f"{tag}.expected_score out of [0,1]")
        censored = bool(o.get("interrupted") or o.get("right_censored"))
        sk = o.get("score_kind")
        if not censored:
            if sk == "cp" and o.get("cp") is None:
                errs.append(f"{tag}: score_kind=cp but cp is null")
            if sk == "mate" and o.get("mate_plies") is None:
                errs.append(f"{tag}: score_kind=mate but mate_plies is null")
            if sk == "wdl" and w is None:
                errs.append(f"{tag}: score_kind=wdl but wdl is null")
            if sk in ("expected_score", "outcome") and es is None and w is None:
                errs.append(f"{tag}: score_kind={sk} needs expected_score or wdl")
        if o.get("bound_kind") in ("lower", "upper", "interval", "unknown") and sk in (
            "mate",
            "outcome",
        ):
            errs.append(f"{tag}: bound_kind {o['bound_kind']!r} incompatible with {sk}")
        if o.get("interrupted") and not o.get("right_censored"):
            errs.append(f"{tag}: interrupted trials must be marked right_censored")
    return errs


def shard_manifest(
    *,
    shard_id: str,
    feature_schema_id: str,
    payload_sha256: str,
    record_count: int,
    records: list[dict],
) -> dict:
    splits: dict[str, int] = {}
    games: set[str] = set()
    families: set[str] = set()
    kinds: dict[str, int] = {}
    for r in records:
        splits[str(r.get("split"))] = splits.get(str(r.get("split")), 0) + 1
        if r["source"].get("original_game_id"):
            games.add(r["source"]["original_game_id"])
        families.add(r["source"]["lineage_family"])
        for o in r["observations"]:
            kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
    return {
        "shard_format": SHARD_FORMAT_VERSION,
        "record_schema_version": RECORD_SCHEMA_VERSION,
        "feature_schema_id": feature_schema_id,
        "shard_id": shard_id,
        "record_count": record_count,
        "payload_sha256": payload_sha256,
        "split_counts": splits,
        "game_ids": sorted(games),
        "lineage_families": sorted(families),
        "observation_kinds": kinds,
    }


def write_shard(
    shard_dir: str, records: list[dict], *, shard_id: str, feature_schema_id: str
) -> dict:
    """Stream records to a private directory and publish only after validation."""
    if os.path.exists(shard_dir):
        raise FileExistsError(f"shard {shard_dir} already exists (shards are immutable)")
    parent = os.path.dirname(os.path.abspath(shard_dir))
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, suffix=".tmp") as tmp_dir:
        digest = hashlib.sha256()
        with open(os.path.join(tmp_dir, "records.jsonl"), "wb") as fh:
            for index, record in enumerate(records):
                if errs := validate_record(record):
                    raise ValueError(f"record {index}: {errs}")
                line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
                data = (line + "\n").encode()
                fh.write(data)
                digest.update(data)
            fh.flush()
            os.fsync(fh.fileno())
        manifest = shard_manifest(
            shard_id=shard_id,
            feature_schema_id=feature_schema_id,
            payload_sha256=digest.hexdigest(),
            record_count=len(records),
            records=records,
        )
        with open(os.path.join(tmp_dir, "manifest.json"), "wb") as fh:
            fh.write(json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.rename(tmp_dir, shard_dir)
    return manifest


@dataclass
class Shard:
    manifest: dict
    path: str

    def records(self) -> Iterator[dict]:
        with open(os.path.join(self.path, "records.jsonl")) as fh:
            for line in fh:
                yield json.loads(line)


def load_shard(shard_dir: str, verify: bool = True) -> Shard:
    with open(os.path.join(shard_dir, "manifest.json")) as fh:
        manifest = json.load(fh)
    if verify:
        with open(os.path.join(shard_dir, "records.jsonl"), "rb") as fh:
            h = hashlib.file_digest(fh, "sha256")
        if h.hexdigest() != manifest["payload_sha256"]:
            raise ValueError(f"shard {shard_dir} payload hash mismatch")
    return Shard(manifest=manifest, path=shard_dir)
