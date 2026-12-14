"""Incremental and full evaluation, arithmetic bounds and operation costs."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import engine.evaluate as E
from engine.agent_rx import model_dict_from_weights
from engine.board import (
    FLAG_CASTLE,
    FLAG_DOUBLE,
    FLAG_EP,
    FLAG_PROMO,
    FLAG_PROMO_CAP,
    FLAG_CAPTURE,
    Board,
    decode_move,
)
from engine.movegen import generate_legal

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ARCH_JSON = Path(__file__).resolve().parents[1] / "training" / "architecture.json"


def _rand_positions(rng: random.Random, n: int):
    """Yield each position until the caller requests the next move."""
    buf = [0] * 256
    got = 0
    while got < n:
        b = Board.from_fen(START)
        for _ in range(rng.randrange(1, 160)):
            cnt = generate_legal(b, buf)
            if cnt == 0:
                break
            b.make(buf[rng.randrange(cnt)])
            yield b
            got += 1
            if got >= n:
                return


def test_contract_constants():
    spec = json.loads(ARCH_JSON.read_text())
    f = spec["features"]
    assert f["perspectives"] == 2
    assert f["channels"] == E.CHANNELS
    assert f["psq"]["king_buckets"] == E.KING_BUCKETS
    assert f["psq"]["rows"] == E.PSQ_ROWS
    assert f["psq"]["runtime_dtype"] == "int16"
    assert f["psq"]["coefficient_abs_limit"] == E.PSQ_COEF_MAX
    assert f["threats"]["rows"] == E.THREAT_ROWS
    assert f["threats"]["runtime_dtype"] == "int8"
    assert f["threats"]["coefficient_abs_limit"] == E.THREAT_COEF_MAX
    assert f["threats"]["max_active_bound"] == E.MAX_ACTIVE_THREATS
    assert f["pawn_pairs"]["rows"] == E.PP_ROWS
    assert f["pawn_pairs"]["runtime_dtype"] == "int8"
    assert f["pawn_pairs"]["coefficient_abs_limit"] == E.PP_COEF_MAX
    assert f["pawn_pairs"]["max_active_bound"] == E.MAX_ACTIVE_PP
    assert f["bias"]["runtime_dtype"] == "int16"
    assert f["bias"]["coefficient_abs_limit"] == E.BIAS_COEF_MAX
    acc = f["accumulator"]
    assert acc["dtype"] == "int16"
    assert acc["proven_abs_bound"] == E.ACC_BOUND
    nc = spec["numeric_contract"]
    assert nc["ft_operand_clip"] == [0, E.FT_CLIP_HI]
    assert nc["paired_product_shift"] == E.PRODUCT_SHIFT
    assert nc["paired_product_max"] == E.PRODUCT_MAX
    assert nc["hidden_clip"] == [0, E.HIDDEN_CLIP]
    assert nc["hidden_affine_shift_reference"] == E.HIDDEN_SHIFT
    assert nc["square_activation_shift"] == E.SQUARE_SHIFT
    heads = spec["head"]
    assert heads["material_stacks"] == E.HEAD_STACKS
    assert heads["selection"] == "min(7,max(0,(piece_count-2)//4))"
    assert heads["input_count"] == E.HEAD_IN
    assert heads["first_affine_outputs"] == E.L1_OUT
    assert heads["first_activation_concat"] == E.L1_ACT
    assert heads["second_affine_outputs"] == E.L2_OUT
    assert heads["second_activation_concat"] == E.L2_ACT
    assert heads["skip_concat_outputs"] == E.SKIP
    assert heads["outputs"] == ["scalar", "W_logit", "D_logit", "L_logit"]
    assert heads["coefficient_dtype"] == "int8"
    assert heads["bias_and_dot_dtype"] == "int32"
    assert heads["rescale_dtype"] == "int64"
    assert spec["reference_raw_accounting"]["scalar_dense_head_macs"] == E.SCALAR_DENSE_MACS
    assert E.SCALAR_DENSE_MACS == 9312
    flat = [
        v for row in f["psq"]["king_bucket_map_by_rank_from_perspective_home_rank"] for v in row
    ]
    assert flat == [int(v) for v in E.K12_A]


def test_pp_dense_map():
    rows = E.PP_DENSE_A
    np.testing.assert_array_equal(rows[rows >= 0], np.arange(E.PP_ROWS))


def test_kernel_parity_random_positions():
    rng = random.Random(0xC0FFEE)
    w = E.EvalWeights.random(1234, sparse=True)
    w.check_bounds()
    n_pos = 100_000
    checked = 0
    evaluator = E.Evaluator(w)
    for b in _rand_positions(rng, n_pos):
        v_ref = E.evaluate_ref(w, b)
        v_opt = E.evaluate_fresh(w, b)
        assert v_ref == v_opt, (b.to_fen(), v_ref, v_opt)
        checked += 1
        if checked % 977 == 0:
            evaluator.set_root(b)
            np.testing.assert_array_equal(evaluator.evaluate_wdl(b), E.evaluate_wdl_ref(w, b))
    assert checked == n_pos


def test_canonical_features_parity():
    import engine.features as F

    rng = random.Random(4242)
    w = E.EvalWeights.random(31)
    model = model_dict_from_weights(w)
    buf = [0] * 256
    checked = 0
    for _ in range(4):
        b = Board.from_fen(START)
        for _ in range(60):
            n = generate_legal(b, buf)
            if n == 0:
                break
            mv = buf[rng.randrange(n)]
            b.make(mv)
            expected = F.evaluate_position(model, b)
            assert E.evaluate_ref(w, b) == E.evaluate_fresh(w, b) == expected, b.to_fen()
            checked += 1
    assert checked > 0


def test_kernel_parity_games():
    rng = random.Random(777)
    w = E.EvalWeights.random(99)
    ev = E.Evaluator(w)
    buf = [0] * 256
    for _ in range(200):
        b = Board.from_fen(START)
        ev.set_root(b)
        for _ in range(400):
            n = generate_legal(b, buf)
            if n == 0:
                break
            mv = buf[rng.randrange(n)]
            ev.push(b, mv)
            b.make(mv)
            assert ev.evaluate(b) == E.evaluate_ref(w, b), b.to_fen()


def test_incremental_million_moves():
    """Defer 15% of positions to exercise multi-ply replay. Check both
    perspectives at every materialized position and sample the Python reference.
    """
    rng = random.Random(31337)
    w = E.EvalWeights.random(2025)
    st = E.Stack(w, force_replay=True)
    buf = [0] * 256
    total = 1_000_000
    moves = 0
    checked = 0
    deferred = 0
    flags = {FLAG_CAPTURE: 0, FLAG_EP: 0, FLAG_CASTLE: 0, FLAG_PROMO: 0, FLAG_PROMO_CAP: 0}
    while moves < total:
        b = Board.from_fen(START)
        st.set_root(b)
        for _ in range(400):
            if moves >= total:
                break
            n = generate_legal(b, buf)
            if n == 0:
                break
            mv = buf[rng.randrange(n)]
            f = decode_move(mv)[3]
            if f in flags:
                flags[f] += 1
            st.push(b, mv)
            b.make(mv)
            moves += 1
            if rng.random() < 0.15:
                deferred += 1
                continue
            acc2, psqt8 = st.materialize(b)
            for p in (0, 1):
                assert np.array_equal(acc2[p], E.refresh_acc_nb(w, b, p)), (p, b.to_fen())
                if checked % 50_000 == 0:
                    assert np.array_equal(acc2[p], E.refresh_acc_ref(w, b, p)), (p, b.to_fen())
            assert np.array_equal(psqt8, E.psqt_nb(w, b)), b.to_fen()
            checked += 1
    assert all(v > 0 for v in flags.values()), f"missing special-move coverage: {flags}"
    assert st.stat_replays > 0
    assert deferred > total * 0.10
    assert checked >= total * 0.80


def test_incremental_chooser_path():
    rng = random.Random(555)
    w = E.EvalWeights.random(77)
    st = E.Stack(w)
    buf = [0] * 256
    moves = 0
    while moves < 60_000:
        b = Board.from_fen(START)
        st.set_root(b)
        st.materialize(b)  # valid root so replays can happen
        for _ in range(300):
            if moves >= 60_000:
                break
            n = generate_legal(b, buf)
            if n == 0:
                break
            mv = buf[rng.randrange(n)]
            st.push(b, mv)
            b.make(mv)
            acc2, _ = st.materialize(b)
            for p in (0, 1):
                assert np.array_equal(acc2[p], E.refresh_acc_nb(w, b, p)), b.to_fen()
            moves += 1
    assert st.stat_replays > 0 and st.stat_refresh_full > 0


def test_dirty_capacity_checks():
    w = E.EvalWeights.random(5)
    b = Board.from_fen("r1bqk2r/pp1nbppp/2n1p3/2ppP3/3P1P2/2N1BN2/PP2B1PP/R2QK2R w KQkq - 0 1")
    buf = [0] * 256
    n = generate_legal(b, buf)
    st = E.Stack(w)
    st.set_root(b)
    with pytest.raises(IndexError):
        st.pop()
    assert st.depth == 0

    worst_add = worst_rem = 0
    for move in buf[:n]:
        st.push(b, move)
        ops = st.tops[1][: st.tn[1]]
        additions = np.count_nonzero(ops >> 31)
        worst_add = max(worst_add, additions)
        worst_rem = max(worst_rem, len(ops) - additions)
        st.pop()
    assert 0 < worst_add <= E.THREAT_OP_CAP
    assert 0 < worst_rem <= E.THREAT_OP_CAP

    for limited in (E.Stack(w, threat_cap=1), E.Stack(w, psq_cap=0)):
        limited.set_root(b)
        with pytest.raises(E.AccumulatorOverflow):
            limited.push(b, buf[0])
        assert limited.depth == 0
        limited.assert_shadow(b)

    # Pawn-pair rows are resolved lazily when replaying a double push.
    b = Board.from_fen(START)
    n = generate_legal(b, buf)
    move = next(m for m in buf[:n] if decode_move(m)[3] == FLAG_DOUBLE)
    st = E.Stack(w, pp_cap=0, force_replay=True)
    st.set_root(b)
    st.materialize(b)
    st.push(b, move)
    b.make(move)
    with pytest.raises(E.AccumulatorOverflow):
        st.materialize(b)


def test_push_pop_consistency():
    rng = random.Random(202607)
    w = E.EvalWeights.random(44)
    st = E.Stack(w, force_replay=True)
    buf = [0] * 256
    checked = 0
    for _ in range(40):
        b = Board.from_fen(START)
        st.set_root(b)
        for ply in range(120):
            n = generate_legal(b, buf)
            if n == 0:
                break
            mv = buf[rng.randrange(n)]
            st.push(b, mv)
            b.make(mv)
            # occasionally rewind k moves then replay different ones
            if rng.random() < 0.3 and ply > 0:
                k = rng.randrange(1, min(4, ply + 1))
                for _ in range(k):
                    b.unmake()
                    st.pop()
                st.assert_shadow(b)
                for _ in range(k):
                    n2 = generate_legal(b, buf)
                    if n2 == 0:
                        break
                    mv2 = buf[rng.randrange(n2)]
                    st.push(b, mv2)
                    b.make(mv2)
                st.assert_shadow(b)
                acc2, _ = st.materialize(b)
                for p in (0, 1):
                    assert np.array_equal(acc2[p], E.refresh_acc_nb(w, b, p)), b.to_fen()
                checked += 1
    assert checked > 0


def test_threat_op_bound():
    """Check every legal move in 2,000 sampled positions."""
    w = E.EvalWeights.random(6)
    rng = random.Random(4242)
    buf = [0] * 256
    worst = 0
    for _ in range(2000):
        b = Board.from_fen(START)
        for _ in range(rng.randrange(1, 120)):
            n = generate_legal(b, buf)
            if n == 0:
                break
            b.make(buf[rng.randrange(n)])
        st = E.Stack(w)
        st.set_root(b)
        n = generate_legal(b, buf)
        for i in range(n):
            st.push(b, buf[i])
            worst = max(worst, int(st.tn[1]))
            st.pop()
    assert 0 < worst <= E.THREAT_OP_CAP


def test_measured_costs():
    rng = random.Random(1)
    w = E.EvalWeights.random(11)
    ev = E.Evaluator(w)
    ev.stack.force_replay = True  # measure the delta hot path
    buf = [0] * 256
    n_games = 60
    for _ in range(n_games):
        b = Board.from_fen(START)
        ev.set_root(b)
        for _ in range(160):
            n = generate_legal(b, buf)
            if n == 0:
                break
            mv = buf[rng.randrange(n)]
            ev.push(b, mv)
            b.make(mv)
            ev.evaluate(b)
    st = ev.stack
    assert st.stat_evals > 0
    assert st.stat_rows > 0 and st.stat_bytes > 0
    assert st.stat_geometry_ns > 0 and st.stat_update_ns > 0 and st.stat_head_ns > 0
    assert 0 < st.max_threat_ops <= E.THREAT_OP_CAP


def test_int16_bound_assertion_build():
    rng = random.Random(2024)
    buf = [0] * 256
    for seed, sparse in ((1, False), (2, True)):
        w = E.EvalWeights.random(seed, sparse=sparse)
        st = E.Stack(w, check_bounds=True)
        moves = 0
        for _ in range(8):
            b = Board.from_fen(START)
            st.set_root(b)
            for _ in range(140):
                n = generate_legal(b, buf)
                if n == 0:
                    break
                mv = buf[rng.randrange(n)]
                st.push(b, mv)
                b.make(mv)
                st.materialize(b)
                a = st.acc[st.depth]
                peak = int(np.abs(a.astype(np.int32)).max())
                assert peak <= E.ACC_BOUND, (peak, b.to_fen())
                moves += 1
        assert moves > 0


def test_int16_bound_worst_case():
    """Check the peak in int32 before narrowing the accumulator to int16."""
    w = E.EvalWeights()
    w.psq_w = np.full((E.PSQ_ROWS, E.CHANNELS), E.PSQ_COEF_MAX, np.int16)
    w.thr_w = np.full((E.THREAT_ROWS, E.CHANNELS), E.THREAT_COEF_MAX, np.int8)
    w.pp_w = np.full((E.PP_ROWS, E.CHANNELS), E.PP_COEF_MAX, np.int8)
    w.bias = np.full(E.CHANNELS, E.BIAS_COEF_MAX, np.int16)
    psq_rows = np.arange(E.MAX_PIECES, dtype=np.int32)
    thr_rows = np.arange(E.MAX_ACTIVE_THREATS, dtype=np.int32)
    pp_rows = np.arange(E.MAX_ACTIVE_PP, dtype=np.int32)

    acc32 = w.bias.astype(np.int32)
    E._acc_add_rows(acc32, w.psq_w, psq_rows, E.MAX_PIECES)
    E._acc_add_rows(acc32, w.thr_w, thr_rows, E.MAX_ACTIVE_THREATS)
    E._acc_add_rows(acc32, w.pp_w, pp_rows, E.MAX_ACTIVE_PP)
    expect = E.BIAS_COEF_MAX + 32 * 255 + 256 * 63 + 120 * 31
    assert expect == E.ACC_BOUND == 30048
    assert int(acc32[0]) == expect
    assert E._acc_peak(acc32) == E.ACC_BOUND
    E._check_acc("worst-case", acc32)
    assert acc32.astype(np.int16)[0] == expect

    bad = w.bias.copy()
    assert bad.dtype == np.int16
    with pytest.raises(TypeError):
        E._acc_add_rows(bad, w.psq_w, psq_rows, E.MAX_PIECES)
    with pytest.raises(TypeError):
        E._acc_sub_rows(bad, w.psq_w, psq_rows, E.MAX_PIECES)

    # 36,096 wraps to -29,440 in int16, which would pass a post-store check.
    E._acc_add_rows(acc32, w.thr_w, np.arange(256, 352, dtype=np.int32), 96)
    over = expect + 96 * 63
    assert over == 36096 > 32767 > E.ACC_BOUND
    assert int(acc32[0]) == over  # no wrap on int32
    assert E._acc_peak(acc32) == over
    with pytest.raises(E.BoundViolation):
        E._check_acc("over-bound", acc32)
    wrapped = np.asarray([over], np.int64).astype(np.int16)[0]
    assert abs(int(wrapped)) <= E.ACC_BOUND


def test_material_head_boundaries():
    fens = {
        2: "4k3/8/8/8/8/8/8/3K4 w - - 0 1",  # bare kings
        6: "4k3/8/8/8/8/8/8/3KQNRB w - - 0 1",  # kings + 4
        10: "4k3/8/8/8/8/8/P7/RNBKQBNR w - - 0 1",  # kings + 8
        32: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    }
    for pc, want in ((2, 0), (6, 1), (10, 2), (32, 7)):
        b = Board.from_fen(fens[pc])
        assert b._occ_all.bit_count() == pc
        got = E.material_bucket(b)
        assert got == want, (pc, got, want)


def _enum_sets(board, p):
    mb = np.asarray(board._sq, np.int8)
    bb = np.asarray(board._bb, np.uint64)
    occ = np.uint64(board._occ_all)
    f = E._frame(board._king[p], p)
    orient = ((f & 1) * 7) ^ (56 * p)
    psq = np.empty(40, np.int32)
    thr = np.empty(300, np.int32)
    pp = np.empty(160, np.int32)
    n1 = E._enum_psq(mb, p, f >> 1, orient, psq)
    n2 = E._enum_threats(mb, bb, occ, p, orient, thr)
    n3 = E._enum_pp(bb[0], bb[6], p, orient, pp)
    return set(psq[:n1].tolist()), set(thr[:n2].tolist()), set(pp[:n3].tolist())


def test_delta_vs_enumerated_sets():
    rng = random.Random(9)
    w = E.EvalWeights.random(3)
    st = E.Stack(w)
    buf = [0] * 256
    checked = 0
    for _ in range(30):
        b = Board.from_fen(START)
        st.set_root(b)
        for _ in range(80):
            n = generate_legal(b, buf)
            if n == 0:
                break
            mv = buf[rng.randrange(n)]
            sample = rng.random() < 0.25
            if sample:
                before = [_enum_sets(b, p) for p in (0, 1)]
            st.push(b, mv)
            b.make(mv)
            if sample:
                for p in (0, 1):
                    if st.refresh[st.depth, p]:
                        continue
                    psq_a, psq_r, thr_a, thr_r, pp_a, pp_r = st._diff_rows(st.depth, p)
                    after = _enum_sets(b, p)
                    for add_l, rem_l, bf, af, name in (
                        (psq_a, psq_r, before[p][0], after[0], "psq"),
                        (thr_a, thr_r, before[p][1], after[1], "thr"),
                        (pp_a, pp_r, before[p][2], after[2], "pp"),
                    ):
                        rem_c, add_c = Counter(rem_l.tolist()), Counter(add_l.tolist())
                        net_rem = rem_c - add_c
                        net_add = add_c - rem_c
                        # Transient removals and additions cancel. Count repeated rows too.
                        assert net_rem == Counter(bf - af), (name, b.to_fen())
                        assert net_add == Counter(af - bf), (name, b.to_fen())
                    checked += 1
    assert checked > 0
