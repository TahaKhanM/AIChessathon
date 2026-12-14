"""Run a small CPU experiment from typed position shards through RXF1 export."""

from __future__ import annotations

import math
import os
import time
from collections import Counter

import chess
import numpy as np

from training.checkpoint import save_model_checkpoint, load_latest
from training.export import integerize, write_export
from training.features import FeatureEncoder, Encoded
from training.feature_spec import SPEC
from training.labels import record_targets
from training.model import Batch, F512Model, LR_QAT, TrainConfig
from training.records import RECORD_SCHEMA_VERSION, load_shard
from training.sampler import MixtureSampler
from training.splits import assert_no_leakage, assign_splits


def board_of(rec: dict) -> chess.Board:
    pos = rec["position"]
    hm = pos.get("halfmove_clock")
    fm = pos.get("fullmove_number")
    fen = pos["fen4"] + f" {hm if hm is not None else 0} {fm if fm is not None else 1}"
    variant = pos.get("variant", "standard")
    if variant not in ("standard", "chess960"):
        raise ValueError(f"unsupported chess variant {variant!r}")
    return chess.Board(fen, chess960=variant == "chess960")


def build_batch(
    records: list[dict],
    encoder: FeatureEncoder,
    enc_cache: dict[str, Encoded] | None = None,
) -> Batch:
    enc_list: list[Encoded] = []
    u_targets: list[list[float]] = []
    u_bounds: list[list[tuple[float | None, float | None]]] = []
    wdl_targets: list[list[list[float]]] = []
    result_targets: list[float | None] = []
    heads = np.zeros(len(records), dtype=np.int64)
    parent_groups: dict[str, list[tuple[int, float]]] = {}
    for i, rec in enumerate(records):
        b = board_of(rec)
        if enc_cache is not None and rec["record_id"] in enc_cache:
            enc = enc_cache[rec["record_id"]]
        else:
            enc = encoder.encode(b)
            if enc_cache is not None:
                enc_cache[rec["record_id"]] = enc
        enc_list.append(enc)
        heads[i] = enc.head
        stm_white = b.turn == chess.WHITE
        tgts = record_targets(rec, stm_white)
        # Avoid counting an outcome twice in the scalar loss.
        u_targets.append([t.u for t in tgts if t.u is not None and not t.is_result])
        u_bounds.append([(t.u_lo, t.u_hi) for t in tgts if t.is_bound])
        wdl_targets.append([t.wdl for t in tgts if t.wdl is not None])
        res = [t.u for t in tgts if t.is_result and t.u is not None]
        result_targets.append(res[0] if res else None)
        # action bank: children of a shared parent form regret pairs
        for t in tgts:
            if t.obs_kind == "action_searched" and t.parent_record_id and t.u is not None:
                parent_groups.setdefault(t.parent_record_id, []).append((i, t.u))
    rank_pairs: list[tuple[int, int, float]] = []
    for members in parent_groups.values():
        members.sort(key=lambda x: x[1])
        for a in range(len(members)):
            for c in range(a + 1, len(members)):
                i_lo, u_lo = members[a]
                i_hi, u_hi = members[c]
                # parent-POV delta = (1-u_hi_child) - (1-u_lo_child) = u_lo-u_hi
                rank_pairs.append((i_hi, i_lo, u_lo - u_hi))
    return Batch(
        enc=enc_list,
        u_targets=u_targets,
        u_bounds=u_bounds,
        wdl_targets=wdl_targets,
        result_targets=result_targets,
        rank_pairs=rank_pairs,
        head=heads,
    )


def run_pilot(
    shard_dirs: list[str],
    *,
    out_dir: str,
    config: TrainConfig | None = None,
    checkpoint_every: int | None = 25,
    export_name: str = "pilot.rxf1",
    resume: bool = True,
) -> dict:
    """Train and export. Pass checkpoint_every=None for a disposable run."""
    config = config or TrainConfig()
    if config.batch_size < 1 or config.epochs < 1 or not (0 < config.lr < math.inf):
        raise ValueError("epochs, batch size and learning rate must be positive and finite")
    if checkpoint_every is not None and checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive or None")
    os.makedirs(out_dir, exist_ok=True)
    ckpt_root = os.path.join(out_dir, "checkpoints")

    records: list[dict] = []
    shard_manifests = []
    for d in shard_dirs:
        shard = load_shard(d)
        if (
            shard.manifest["feature_schema_id"] != SPEC.schema_id
            or shard.manifest["record_schema_version"] != RECORD_SCHEMA_VERSION
        ):
            raise ValueError(f"incompatible shard schema: {d}")
        shard_manifests.append(shard.manifest)
        records.extend(shard.records())
    split_res = assign_splits(records)
    assert_no_leakage(split_res.kept)
    train_recs = [r for r in split_res.kept if r["split"] == "train"]
    if not train_recs:
        raise ValueError("no training records after split assignment")
    dev_recs = [r for r in split_res.kept if r["split"] == "development"]

    steps_per_epoch = math.ceil(len(train_recs) / config.batch_size)
    total_steps = steps_per_epoch * config.epochs
    run_identity = {
        "training_version": 3,  # pawn threat factors now preserve attack direction
        "feature_schema_id": SPEC.schema_id,
        "feature_schema_version": SPEC.schema_version,
        "record_schema_version": RECORD_SCHEMA_VERSION,
        "data_manifest": [m["payload_sha256"] for m in shard_manifests],
        "export_revision": "RXF1/1",
        "loss_weights": vars(config.loss_weights),
        "batch_size": config.batch_size,
        "lr": config.lr,
        "seed": config.seed,
    }
    ck = load_latest(ckpt_root) if resume else None
    start_step = 0
    history: list[dict] = []
    terms, counts = Counter(), Counter()
    if ck is not None:
        state = ck.state()
        for key, value in run_identity.items():
            if state.get(key) != value:
                raise ValueError(f"checkpoint mismatch: {key}")
        if state["step"] != ck.step or ck.step > total_steps:
            raise ValueError("checkpoint step is inconsistent with the requested run")
        start_step = ck.step
        history = state["history"]
        terms.update(state["epoch_terms"])
        counts.update(state["epoch_counts"])

    encoder = FeatureEncoder()
    t0 = time.perf_counter()
    enc_cache = {r["record_id"]: encoder.encode(board_of(r)) for r in train_recs}
    encode_s = time.perf_counter() - t0
    families = [r["source"]["lineage_family"] for r in train_recs]
    model = F512Model(SPEC, seed=config.seed)
    sampler = MixtureSampler(families, seed=config.seed)
    if ck is not None:
        params = ck.npz("params.npz")
        optim = ck.npz("optim.npz")
        if int(optim["_step"]) != ck.step:
            raise ValueError("checkpoint optimizer step mismatch")
        for k in model.params:
            model.params[k] = params[k]
            model.m[k] = optim[f"m::{k}"]
            model.v[k] = optim[f"v::{k}"]
        model.step_count = start_step
        sampler.set_state(state["sampler"])
        epoch, batch_offset = divmod(start_step, steps_per_epoch)
        if (sampler.epoch, sampler.offset) != (epoch, batch_offset * config.batch_size):
            raise ValueError("checkpoint sampler position does not match the optimizer step")

    for step in range(start_step, total_steps):
        # Keep the partial batch in its own epoch, including after a restart.
        idx = sampler.next_batch(min(config.batch_size, len(train_recs) - sampler.offset))
        batch = build_batch([train_recs[i] for i in idx], encoder, enc_cache)
        fwd = model.forward(batch, need_grad=True)
        _, grads = model.losses(fwd, batch, config.loss_weights)
        g = model.backward(fwd, batch, grads)
        model.apply_grads(g, config.lr, config.loss_weights)
        terms.update(grads["term_loss"])
        counts.update(grads["term_counts"])
        if sampler.offset == 0:
            coeff = config.loss_weights.coefficients(counts)
            history.append(
                {
                    "epoch": sampler.epoch,
                    "loss": float(sum(coeff[k] * terms[k] for k in coeff)),
                    "terms": dict(terms),
                    "counts": dict(counts),
                }
            )
            terms.clear()
            counts.clear()
        if checkpoint_every is not None and (
            (step + 1) % checkpoint_every == 0 or step + 1 == total_steps
        ):
            optim = {f"m::{k}": v for k, v in model.m.items()}
            optim.update({f"v::{k}": v for k, v in model.v.items()})
            save_model_checkpoint(
                ckpt_root,
                step=step + 1,
                params=model.params,
                optim=optim,
                state={
                    "step": step + 1,
                    "sampler": sampler.get_state(),
                    "history": history,
                    "epoch_terms": dict(terms),
                    "epoch_counts": dict(counts),
                    **run_identity,
                },
            )

    int_model = integerize(model.params, encoder, SPEC, model.factorized)
    export_path = os.path.join(out_dir, export_name)
    export_info = write_export(
        int_model, export_path, SPEC, extra_meta={"stage": "A-pilot", "steps": total_steps}
    )

    return {
        "history": history,
        "export": export_info,
        "n_train": len(train_recs),
        "n_dev": len(dev_recs),
        "n_dropped_dups": len(split_res.dropped_duplicates),
        "n_clusters": len(split_res.clusters),
        "dedup_report": split_res.dedup_report,
        "encode_seconds": encode_s,
        "ckpt_root": ckpt_root,
        "encoder": encoder,
        "model": model,
        "train_recs": train_recs,
        "dev_recs": dev_recs,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument(
        "--lr",
        type=float,
        default=LR_QAT,
        help="AdamW learning rate in quantization grid units",
    )
    args = ap.parse_args()
    rep = run_pilot(
        args.shards,
        out_dir=args.out,
        config=TrainConfig(epochs=args.epochs, batch_size=args.batch, lr=args.lr),
    )
    for h in rep["history"]:
        print(f"epoch {h['epoch']:3d}  loss {h['loss']:.6f}")
    print("export:", rep["export"])
