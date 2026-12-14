"""Training, serialization, checkpoint recovery and split isolation."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from functools import cache
from pathlib import Path

import chess
import numpy as np
import pytest

from training import records as rec_mod
from training.augment import augment_record, colour_swap, mirror_files
from training.checkpoint import load_latest, save_model_checkpoint
from training.export import integerize, read_export, write_export
from training.extract_pgn import extract_pgn_bytes, extract_pgn_file
from training.feature_spec import SPEC, load_spec, sanity_check
from training.features import FeatureEncoder, canonical_board_key
from training.int_eval import evaluate_int
from training.labels import resolve_observation
from training.model import F512Model, LossWeights, TrainConfig
from training.numba_rt import NumbaRuntime
from training.records import make_observation, make_position, make_record, make_source, write_shard
from training.sampler import MixtureSampler
from training.splits import assert_no_leakage, assign_splits
from training.train import board_of, build_batch, run_pilot

GAMES = Path(__file__).with_name("games.pgn")
RECORD_SCHEMA = GAMES.parents[1] / "training/records.schema.json"


@cache
def encoder() -> FeatureEncoder:
    return FeatureEncoder()


def _pilot_records(n_games: int = 8) -> list[dict]:
    return extract_pgn_file(str(GAMES), corpus="aichessathon_rated_pgns", max_games=n_games)


def test_schema_sanity_and_artifact(tmp_path):
    sanity_check(load_spec())
    out = SPEC.write_artifact(tmp_path / "schema")
    with open(out) as fh:
        art = json.load(fh)
    assert art["schema_id"] == SPEC.schema_id
    assert art == SPEC.schema_dict()
    assert SPEC.schema_id == "94c084407a1a237b"


def test_encoder_dimensions_and_startpos():
    enc = encoder()
    assert enc.threats.total_dimensions == SPEC.threats.rows == 59808
    assert len(enc.pp_factor_map) == SPEC.pawn_pairs.factorizer_rows == 372
    b = chess.Board()
    e = enc.encode(b)
    assert len(e.psq[0]) == 32 and len(e.psq[1]) == 32
    # startpos threats: each side Nx2->P, Bx2->2P, Rx2->(N+P), Q->(2P+B)
    assert len(e.threats[0]) == len(e.threats[1]) == 28
    assert len(e.pawn_pairs[0]) == 36
    assert e.head == 7  # (32-2)//4
    # all factor rows valid
    assert e.threats_fac[0].max() < SPEC.threats.factorizer_rows
    assert e.psq_fac[0].max() < SPEC.psq.factorizer_rows


def test_pawn_threat_factors_preserve_attack_direction():
    enc = encoder()
    index = enc.threats.make_index_unoriented
    row = index(chess.PAWN, chess.A5, chess.B6, chess.KNIGHT)
    mirror = index(chess.PAWN, chess.H5, chess.G6, chess.KNIGHT)
    assert enc.thr_row_to_fac[row] == enc.thr_row_to_fac[mirror] == min(row, mirror)


def test_colour_swap_is_feature_isomorphism():
    enc = encoder()
    for fen in (
        chess.STARTING_FEN,
        "r1bqk1nr/pp2ppbp/2np2p1/2p5/4P3/2NPB1P1/PPP2PBP/R2QK1NR b KQkq - 1 6",
        "8/8/4k3/8/8/4K3/8/8 w - - 0 1",
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
        "4k3/8/8/2pP4/8/8/8/4K3 w - c6 0 2",
    ):
        b = chess.Board(fen)
        e1 = enc.encode(b)
        e2 = enc.encode(colour_swap(b))
        # Encoded is stm-first; colour swap flips stm, so index i on the
        # mirrored board == index i on the original.
        for attr in ("psq", "threats", "pawn_pairs", "psq_fac", "threats_fac", "pawn_pairs_fac"):
            a, m = getattr(e1, attr), getattr(e2, attr)
            assert np.array_equal(a[0], m[0]) and np.array_equal(a[1], m[1]), (
                f"{attr} not colour-swap invariant on {fen}"
            )
        assert e1.head == e2.head


def test_mirror_files_gating():
    b = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    assert mirror_files(b) is None  # live castling -> refused
    b2 = chess.Board("4k3/8/8/2pP4/8/8/8/4K3 w - c6 0 2")
    assert mirror_files(b2) is None  # live EP -> refused
    b3 = chess.Board("4k3/8/3p4/8/8/8/4P3/4K3 w - - 5 40")
    m = mirror_files(b3)
    assert m is not None and m.is_valid()
    # file mirror maps e1->d1, e8->d8, d6->e6, e2->d2, same side to move
    assert canonical_board_key(m).split(" ")[0] == "3k4/8/4p3/8/8/8/3P4/3K4"
    assert m.turn == b3.turn


def test_record_validation_against_json_contract():
    with RECORD_SCHEMA.open() as fh:
        contract = json.load(fh)
    recs = _pilot_records(1)
    rec = recs[0]
    assert rec_mod.validate_record(rec) == []
    for k in contract["required"]:
        assert k in rec
    for k in contract["properties"]["position"]["required"]:
        assert k in rec["position"]
    for k in contract["properties"]["source"]["required"]:
        assert k in rec["source"]
    for k in contract["properties"]["observations"]["items"]["required"]:
        assert k in rec["observations"][0]
    # tamper -> invalid
    bad = deepcopy(rec)
    bad["observations"][0]["wdl"] = [0.5, 0.6, 0.1]
    assert rec_mod.validate_record(bad)
    bad2 = deepcopy(rec)
    bad2["observations"][0]["bound_kind"] = "lower"
    assert rec_mod.validate_record(bad2)
    props = contract["properties"]
    assert rec["split"] in props["split"]["enum"]
    assert "null" in props["source"]["properties"]["licence_record_id"]["type"]


@pytest.mark.parametrize(
    ("key", "value"), [("cp", float("nan")), ("expected_score", "1"), ("wdl", [True, 0, 0])]
)
def test_malformed_labels_cannot_publish_a_shard(tmp_path, key, value):
    rec = _pilot_records(1)[0]
    rec["observations"][0][key] = value
    with pytest.raises(ValueError, match=key):
        write_shard(tmp_path / "bad", [rec], shard_id="bad", feature_schema_id=SPEC.schema_id)
    assert not list(tmp_path.iterdir())


def test_pilot_trains(tmp_path):
    recs = _pilot_records(10)
    shard_dir = tmp_path / "shard-a"
    write_shard(shard_dir, recs, shard_id="pgn-a", feature_schema_id=SPEC.schema_id)
    out = tmp_path / "run"
    rep = run_pilot(
        [shard_dir],
        out_dir=out,
        config=TrainConfig(epochs=30, batch_size=512, lr=3e-2, seed=0),
        checkpoint_every=None,
    )
    hist = rep["history"]
    assert len(hist) == 30
    assert all(h["counts"]["result"] == rep["n_train"] for h in hist)
    assert hist[-1]["loss"] < hist[0]["loss"], "loss did not decrease"
    # Compare thirds to avoid treating a single noisy batch as progress.
    third = len(hist) // 3
    early = sum(h["loss"] for h in hist[:third]) / third
    late = sum(h["loss"] for h in hist[-third:]) / third
    assert early - late >= 0.02, f"weak descent: {early:.4f} -> {late:.4f}"


def test_parity_chain(tmp_path):
    recs = _pilot_records(6)
    enc = encoder()
    model = F512Model(SPEC, seed=3)
    train_recs = [r for r in assign_splits(recs).kept if r["split"] == "train"]
    batch = build_batch(train_recs[:256], enc, {})
    lw = LossWeights()
    for _ in range(5):
        fwd = model.forward(batch, need_grad=True)
        _, grads = model.losses(fwd, batch, lw)
        model.apply_grads(model.backward(fwd, batch, grads), 2e-3, lw)

    # float32 rounds this sum to 0.5, float64 keeps it just below 0.5.
    row = int(batch.enc[0].psq[0][0])
    model.params["psq_w"][row, 0] = np.float32(0.5)
    model.params["psq_fac"][enc.psq_row_to_fac[row], 0] = np.float32(-1e-9)
    int_model = integerize(model.params, enc, SPEC, model.factorized)
    assert int_model.psq_w[row, 0] == 1
    path = tmp_path / "model.rxf1"
    info = write_export(int_model, path, SPEC)
    assert info["payload_bytes"] == 32_900_768  # authoritative packed payload

    header, rt_model = read_export(path)
    assert header["feature_schema_id"] == SPEC.schema_id
    assert header["payload_sha256"] == info["payload_sha256"]
    runtime = NumbaRuntime(path)

    for record in recs[:60]:
        features = enc.encode(board_of(record))
        forward = model.forward(build_batch([record], enc))
        expected = evaluate_int(int_model, features, features.head, SPEC)
        assert evaluate_int(rt_model, features, features.head, SPEC) == expected
        assert runtime.evaluate(features) == expected
        scalar, logits, peak = expected
        assert forward["scalar"][0] == scalar
        np.testing.assert_array_equal(forward["wdl_logits"][0], logits)
        assert peak <= SPEC.numeric.accumulator_proven_abs_bound

    # The bias fits in int32. Adding a positive dot product can overflow it.
    weights = runtime.model
    features = batch.enc[0]
    h = features.head
    for w in (weights.w1, weights.w2, weights.w3):
        w[h].fill(1)
    for b in (weights.b1, weights.b2):
        b[h].fill(np.iinfo(np.int32).max)
    assert runtime.evaluate(features) == evaluate_int(weights, features, h)


def test_checkpoint_kill(tmp_path):
    root = tmp_path / "ck"
    p1 = {"w": np.ones((4, 4), np.float32)}
    save_model_checkpoint(
        root,
        step=1,
        params=p1,
        optim={"m::w": np.zeros((4, 4))},
        state={"step": 1, "sampler": {"epoch": 0, "offset": 0}},
    )
    # kill step 2 mid-write: leaves ckpt-...tmp/ with partial files
    with pytest.raises(RuntimeError):
        save_model_checkpoint(
            root,
            step=2,
            params={"w": np.full((4, 4), 9.0, np.float32)},
            optim={"m::w": np.ones((4, 4))},
            state={"step": 2},
            fail_after_files=1,
        )
    assert any(root.glob("*.tmp"))
    ck = load_latest(root)
    assert ck is not None and ck.step == 1
    assert ck.npz("params.npz")["w"].tolist() == np.ones((4, 4)).tolist()
    # a complete later checkpoint still wins
    save_model_checkpoint(
        root,
        step=3,
        params={"w": np.full((4, 4), 5.0, np.float32)},
        optim={"m::w": np.zeros((4, 4))},
        state={"step": 3},
    )
    ck = load_latest(root)
    assert ck.step == 3
    # A damaged manifest can still contain correct hashes for the files it lists.
    del ck.manifest["files"]["state.json"]
    (Path(ck.path) / "MANIFEST.json").write_text(json.dumps(ck.manifest))
    assert load_latest(root).step == 1


def _synthetic_rec(
    rid: str,
    fen4: str,
    game: str,
    *,
    u: float = 0.5,
    parent: str | None = None,
    opid: str | None = None,
    family: str = "fam-x",
) -> dict:
    wdl = [1.0, 0.0, 0.0] if u == 1.0 else ([0.0, 0.0, 1.0] if u == 0.0 else [0.0, 1.0, 0.0])
    obs = make_observation(
        kind="game_outcome",
        perspective="white",
        score_kind="outcome",
        expected_score=u,
        wdl=wdl,
        parent_record_id=parent,
    )
    return make_record(
        record_id=rid,
        position=make_position(
            fen4=fen4,
            variant="standard",
            halfmove_clock=0,
            fullmove_number=10,
            history_complete=True,
            unknown_prefix=False,
        ),
        source=make_source(
            corpus="synthetic",
            object_sha256=hashlib.sha256(rid.encode()).hexdigest(),
            decoder_revision="test",
            lineage_family=family,
            original_position_id=opid or rid,
            original_game_id=game,
            split_group=game,
        ),
        observations=[obs],
    )


def test_split_leakage():
    recs = _pilot_records(21)
    fen_shared = "r1bqk1nr/pp2ppbp/2np2p1/2p5/4P3/2NPB1P1/PPP2PBP/R2QK1NR b KQkq -"
    # A and its duplicate C agree. B and D disagree about the same position.
    dup_a = _synthetic_rec("dupA", fen_shared, "game-A", u=1.0)
    dup_b = _synthetic_rec("dupB", fen_shared, "game-B", u=0.0)
    twin = _synthetic_rec("twinC", fen_shared, "game-C", u=1.0, opid="dupA")
    sib = _synthetic_rec("sibD", fen_shared, "game-D")
    all_recs = [dup_a, dup_b, twin, sib] + recs
    res = assign_splits(all_recs)
    assert_no_leakage(res.kept)
    assert "twinC" in set(res.dropped_duplicates)  # identical board+label
    dr = res.dedup_report
    assert dr["records_absorbed_by_merge"] >= 2
    assert "dupB" not in res.record_split and "sibD" not in res.record_split
    merged = next(r for r in res.kept if r["record_id"] == "dupA")
    # A single position cannot have a unique game outcome after this merge.
    trail = merged["source"]["derivation_chain"][-1]
    assert trail.get("dropped_contradictory_outcomes", 0) >= 3
    assert set(trail.get("contradictory_classes", [])) >= {"-1", "0", "1"}
    assert merged["observations"], "merged record left with zero observations"
    assert all(resolve_observation(o, True) is None for o in merged["observations"])
    # zero shared game ids across splits
    seen: dict[str, str] = {}
    for r in res.kept:
        g = r["source"].get("original_game_id")
        if g:
            assert g not in seen or seen[g] == r["split"]
            seen[g] = r["split"]
    splits = {r["split"] for r in res.kept}
    assert "train" in splits and splits & {"development", "sealed"}


def test_absorbed_game_straddle():
    """An absorbed game's other positions must stay with the survivor."""
    fen_shared = "r1bqk1nr/pp2ppbp/2np2p1/2p5/4P3/2NPB1P1/PPP2PBP/R2QK1NR b KQkq -"
    fen_b2 = "4k3/8/8/8/8/8/8/3K4 b - -"
    ga = _synthetic_rec("ga1", fen_shared, "GAME-A", u=0.8, family="fam-A")
    gb1 = _synthetic_rec("gb1", fen_shared, "GAME-B", u=0.8, family="fam-B")
    gb2 = _synthetic_rec("gb2", fen_b2, "GAME-B", u=0.3, family="fam-B")
    # Put gb2 first so the audit encounters the absorbed game ID second.
    res = assign_splits([gb2, ga, gb1])
    assert res.record_split["gb2"] == res.record_split["ga1"]
    assert_no_leakage(res.kept)
    # Force an absorbed game across splits to check the independent audit.
    kept = res.kept
    flip = next(r for r in kept if r["record_id"] == "gb2")
    flip["split"] = "development" if flip["split"] != "development" else "train"
    with pytest.raises(AssertionError, match="absorbed"):
        assert_no_leakage(kept)


def test_conflicting_outcomes_keep_both_parent_links():
    fen = "4k3/8/8/8/8/8/8/3K4 b - -"
    a = _synthetic_rec("a", fen, "a", u=1, parent="p")
    b = _synthetic_rec("b", fen, "b", u=0, parent="q")
    p = _synthetic_rec("p", fen.replace(" b ", " w "), "p")
    q = _synthetic_rec("q", fen.replace("3K4", "4K3"), "q")
    res = assign_splits([a, b, p, q])
    assert len(res.clusters) == 1
    assert_no_leakage(res.kept)


def test_variant_records_honoured_or_rejected():
    position = {
        "fen4": "rknqbbnr/pppppppp/8/8/8/8/PPPPPPPP/RKNQBBNR w HAha -",
        "variant": "chess960",
        "halfmove_clock": 0,
        "fullmove_number": 1,
    }
    b = board_of({"position": position})
    assert b.chess960
    assert b.king(chess.WHITE) == chess.B1
    assert b.castling_rights
    assert b.fen().split()[2] == "KQkq"
    for bad in ("other", "crazyhouse", None):
        with pytest.raises(ValueError):
            board_of({"position": {**position, "variant": bad}})


def test_extract_pgn_rejects_nonstandard_variants():
    dfrc = (
        b'[Event "t"]\n[Variant "DFRC"]\n[FEN "qbbnrkrn/pppppppp/8/8/'
        b'8/8/PPPPPPPP/QBBNRKRN w DHdh - 0 1"]\n[SetUp "1"]\n\n'
        b"1. e4 e5 *\n"
    )
    with pytest.raises(ValueError):
        extract_pgn_bytes(dfrc, corpus="t")
    crazy = b'[Event "t"]\n[Variant "Crazyhouse"]\n\n1. e4 e5 2. Nf3 Nc6 *\n'
    with pytest.raises(ValueError, match="Variant"):
        extract_pgn_bytes(crazy, corpus="t")
    setup_frc = (
        b'[Event "t"]\n[SetUp "1"]\n'
        b'[FEN "qbbnrkrn/pppppppp/8/8/8/8/PPPPPPPP/'
        b'QBBNRKRN w DHdh - 0 1"]\n\n1. e4 *\n'
    )
    with pytest.raises(ValueError):
        extract_pgn_bytes(setup_frc, corpus="t")
    # Even with a king on e1, a castling rook on f1 requires Chess960.
    with pytest.raises(ValueError, match="Chess960"):
        extract_pgn_bytes(b'[FEN "4k3/8/8/8/8/8/8/4KR2 w F - 0 7"]\n\n*\n', corpus="t")
    c960 = (
        b'[Event "t"]\n[Variant "Chess960"]\n'
        b'[FEN "rknqbbnr/pppppppp/8/8/8/8/PPPPPPPP/RKNQBBNR w HAha - '
        b'0 1"]\n[SetUp "1"]\n\n1. c4 c5 *\n'
    )
    recs = extract_pgn_bytes(c960, corpus="t")
    assert recs and all(r["position"]["variant"] == "chess960" for r in recs)


def test_pgn_ids_and_incomplete_history():
    records = extract_pgn_bytes(b"1. e4 e5 *\n\n1. d4 d5 *\n", corpus="test", max_plies=1)
    assert len({r["record_id"] for r in records}) == len(records) == 4
    assert records[0]["position"]["history_complete"]
    position = _pilot_records(1)[0]["position"]
    assert position["unknown_prefix"] and not position["history_complete"]
    assert "history" not in position["known_fields"]


def test_colour_swap_preserves_resolved_labels():
    """Mirroring swaps both colours and the side to move, preserving utility."""
    recs = _pilot_records(3)
    for base in recs[:3]:
        b = board_of(base)
        aug = augment_record(base, b, "colour_swap")
        assert aug is not None
        assert rec_mod.validate_record(aug) == []
        b2 = colour_swap(b)
        assert aug["position"]["absolute_ply"] == b2.ply()
        for o1, o2 in zip(base["observations"], aug["observations"], strict=True):
            if o1["parent_record_id"]:
                assert o2["parent_record_id"] == o1["parent_record_id"] + "#colour_swap"
            t1 = resolve_observation(o1, b.turn == chess.WHITE)
            t2 = resolve_observation(o2, b2.turn == chess.WHITE)
            if t1 is None:
                assert t2 is None
                continue
            assert t2 is not None
            if t1.u is not None:
                assert t2.u == pytest.approx(t1.u), (o1["perspective"], t1, t2)
            if t1.u_lo is not None or t1.u_hi is not None:
                assert (t2.u_lo, t2.u_hi) == pytest.approx((t1.u_lo, t1.u_hi))


def test_augmented_records_stay_in_split():
    recs = _pilot_records(2)
    base = recs[0]
    b = board_of(base)
    aug = augment_record(base, b, "colour_swap")
    assert aug is not None
    assert rec_mod.validate_record(aug) == []
    # colour swap renames the fixed-colour perspective; the value itself
    # is invariant (flipping name AND value is the classic double-flip)
    o_base, o_aug = base["observations"][0], aug["observations"][0]
    assert o_aug["expected_score"] == pytest.approx(o_base["expected_score"])
    assert o_aug["perspective"] != o_base["perspective"]
    res = assign_splits([base, aug])
    assert res.record_split[base["record_id"]] == res.record_split[aug["record_id"]]


@pytest.mark.parametrize("weights", [None, {"a": 3, "b": 1}, {"a": 0, "b": 1}])
def test_sampler_resume_after_multiple_epoch_boundaries(weights):
    families = ["a", "b", "b", "b", "b"]
    sampler = MixtureSampler(families, weights, seed=7)
    sampler.next_batch(17)
    resumed = MixtureSampler(families, weights, seed=0)
    resumed.set_state(json.loads(json.dumps(sampler.get_state())))
    seq = sampler.next_batch(5000)
    np.testing.assert_array_equal(seq, resumed.next_batch(5000))
    expected = 0.5 if weights is None else weights["a"] / sum(weights.values())
    assert np.mean(seq == 0) == pytest.approx(expected, abs=0.03)
    if expected == 0:
        assert 0 not in seq


def test_split_isolates_absorbed_families_and_drops_quarantined_labels():
    fen = "4k3/8/8/8/8/8/8/3K4 b - -"
    a = _synthetic_rec("a", fen, "game-a", family="a")
    b = _synthetic_rec("b", fen, "game-b", family="b")
    c = _synthetic_rec("c", fen.replace(" b ", " w "), "game-c", family="b")
    d = _synthetic_rec("d", fen, "game-d", u=1, family="d")
    d["split"] = "quarantine"
    rows = [a, b, c, d]
    before = json.dumps(rows)
    splits = assign_splits(rows, family_isolated=True)
    assert json.dumps(rows) == before
    assert len(splits.clusters) == 1
    assert splits.record_split["d"] == "quarantine"
    assert splits.kept[0]["observations"] == a["observations"]
    assert_no_leakage(splits.kept)
    # Swapping representatives cannot reshuffle a held-out game.
    for salt in ("one", "two", "three", "four"):
        first = assign_splits([a, b, c], salt=salt)
        second = assign_splits([b, a, c], salt=salt)
        assert first.record_split["a"] == second.record_split["b"]


def test_exact_dedup_respects_variant_and_censoring():
    fen = "4k3/8/8/8/8/8/8/3K4 b - -"
    a, b, c = [_synthetic_rec(key, fen, key) for key in "abc"]
    b["position"]["variant"] = "chess960"
    a["observations"][0]["right_censored"] = True
    res = assign_splits([a, b, c])
    assert not res.dropped_duplicates
    assert len(res.kept) == 2
    assert len(res.kept[0]["observations"]) == 2
    assert len(res.dedup_report["per_family"]) == 1
