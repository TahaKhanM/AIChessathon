"""Encode F512 features from the side to move, then from the opponent.

PSQ uses the king bucket, relative piece colour and normalised square.
Threats follow Stockfish FullThreats at 59aae690. Pawn pairs share a
file or adjacent files and use triangular order over 96 pawn identities.
Factor rows depend only on the stored row ID so export can fold them once.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from training.feature_spec import SPEC, FeatureSpec


def _pidx(color: chess.Color) -> int:
    """Stockfish numbers White as 0. python-chess uses True."""
    return 0 if color == chess.WHITE else 1


def _pseudo_attacks(piece: int, sq: int) -> int:
    """Empty-board targets for a Stockfish piece code."""
    pt = piece % 8
    if pt == chess.PAWN:
        return chess.BB_PAWN_ATTACKS[piece < 8][sq]
    if pt == chess.KNIGHT:
        return chess.BB_KNIGHT_ATTACKS[sq]
    if pt == chess.KING:
        return chess.BB_KING_ATTACKS[sq]
    diagonal = chess.BB_DIAG_ATTACKS[sq][0]
    straight = chess.BB_RANK_ATTACKS[sq][0] | chess.BB_FILE_ATTACKS[sq][0]
    if pt == chess.BISHOP:
        return diagonal
    if pt == chess.ROOK:
        return straight
    if pt == chess.QUEEN:
        return diagonal | straight
    raise ValueError(f"invalid piece code {piece}")


# Stockfish piece numbering: W_PAWN=1..W_KING=6, B_PAWN=9..B_KING=14.
def _sf_piece(color: chess.Color, pt: int) -> int:
    return pt if color == chess.WHITE else pt + 8


_NUM_VALID_TARGETS = {1: 4, 2: 10, 3: 8, 4: 8, 5: 10, 6: 0}

# map[attacker_pt-1][attacked_pt-1] from the pinned header.
_THREAT_MAP = (
    (-1, 0, -1, 1, -1, -1),  # pawn  -> N,R only
    (0, 1, 2, 3, 4, -1),  # knight-> P,N,B,R,Q
    (0, 1, 2, 3, -1, -1),  # bishop-> P,N,B,R
    (0, 1, 2, 3, -1, -1),  # rook  -> P,N,B,R
    (0, 1, 2, 3, 4, -1),  # queen -> P,N,B,R,Q
    (-1, -1, -1, -1, -1, -1),  # king  -> none
)

# OrientTBL from the pinned header: file a-d -> 0, file e-h -> 7.
_ORIENT_TBL = tuple(0 if sq % 8 < 4 else 7 for sq in range(64))


class _ThreatTables:
    """Stockfish FullThreats offsets and target indices."""

    def __init__(self, rows: int) -> None:
        self.rows = rows
        all_pieces = list(range(1, 7)) + list(range(9, 15))

        # index_lut2[piece][from][to]: rank of `to` among pseudo-attack targets
        lut2 = np.zeros((16, 64, 64), dtype=np.int32)
        for p in all_pieces:
            for frm in range(64):
                att = _pseudo_attacks(p, frm)
                for to in range(64):
                    lut2[p, frm, to] = (((1 << to) - 1) & att).bit_count()

        # offsets[piece][from] + helper_offsets[piece]
        offsets = np.zeros((16, 64), dtype=np.int64)
        helper_piece_offset = np.zeros(16, dtype=np.int64)
        helper_cum_offset = np.zeros(16, dtype=np.int64)
        cumulative = 0
        for p in all_pieces:
            piece_offset = 0
            for frm in range(64):
                offsets[p, frm] = piece_offset
                if p % 8 != chess.PAWN or 8 <= frm <= 55:
                    piece_offset += _pseudo_attacks(p, frm).bit_count()
            helper_piece_offset[p] = piece_offset
            helper_cum_offset[p] = cumulative
            cumulative += _NUM_VALID_TARGETS[pt_of(p)] * piece_offset

        self.total_dimensions = cumulative
        self.offsets = offsets

        # index_lut1[attacker][attacked][from<to]
        lut1 = np.full((16, 16, 2), rows, dtype=np.int64)
        for attacker in all_pieces:
            at_pt = pt_of(attacker)
            for attacked in all_pieces:
                ad_pt = pt_of(attacked)
                enemy = (attacker ^ attacked) == 8
                m = _THREAT_MAP[at_pt - 1][ad_pt - 1]
                semi_excluded = at_pt == ad_pt and (enemy or at_pt != chess.PAWN)
                feature = (
                    helper_cum_offset[attacker]
                    + ((1 if attacked >= 8 else 0) * (_NUM_VALID_TARGETS[at_pt] // 2) + m)
                    * helper_piece_offset[attacker]
                )
                excluded = m < 0
                lut1[attacker, attacked, 0] = rows if excluded else feature
                lut1[attacker, attacked, 1] = rows if (excluded or semi_excluded) else feature
        self.lut1 = lut1
        self.lut2 = lut2

    def make_index(
        self,
        perspective: chess.Color,
        attacker: int,
        frm: int,
        to: int,
        attacked: int,
        ksq: int,
    ) -> int:
        p = _pidx(perspective)
        orientation = _ORIENT_TBL[ksq] ^ (56 * p)
        swap = 8 * p
        return self.make_index_unoriented(
            attacker ^ swap, frm ^ orientation, to ^ orientation, attacked ^ swap
        )

    def make_index_unoriented(self, attacker: int, frm: int, to: int, attacked: int) -> int:
        """Same LUT arithmetic under identity orientation (no mirror/flip)."""
        return int(
            self.lut1[attacker, attacked, 1 if frm < to else 0]
            + self.offsets[attacker, frm]
            + self.lut2[attacker, frm, to]
        )

    def enumerate_relations(self) -> dict[int, tuple[int, int, int, int]]:
        """index -> (attacker, attacked, from, to) for every valid row.

        Inverts the LUT once at init so factorization can be a pure function
        of the stored row id (required for exact export folding).
        """
        inv: dict[int, tuple[int, int, int, int]] = {}
        all_pieces = list(range(1, 7)) + list(range(9, 15))
        for a in all_pieces:
            for frm in range(64):
                pt = pt_of(a)
                if pt == chess.PAWN and not (8 <= frm <= 55):
                    continue
                att = _pseudo_attacks(a, frm)
                for to in chess.scan_forward(att):
                    for d in all_pieces:
                        idx = self.make_index_unoriented(a, frm, to, d)
                        if idx >= self.rows:
                            continue
                        if idx in inv:
                            raise AssertionError(f"threat index collision {idx}")
                        inv[idx] = (a, d, frm, to)
        return inv

    def build_row_to_fac(self) -> np.ndarray:
        """Share a factor across the encodable reflections of each attack."""
        out = np.arange(self.rows, dtype=np.int64)
        for idx, (a, d, frm, to) in self.enumerate_relations().items():
            # A rank flip reverses a pawn's attack direction. The lookup
            # table is only defined for squares the attacker can reach.
            flips = (0, 7) if pt_of(a) == chess.PAWN else (0, 7, 56, 63)
            out[idx] = min(self.make_index_unoriented(a, frm ^ t, to ^ t, d) for t in flips)
        return out


def pt_of(sf_piece: int) -> int:
    return sf_piece % 8


# --- pawn-pair dense map
def _build_pp_maps(spec: FeatureSpec) -> tuple[np.ndarray, dict[tuple[int, int], int], np.ndarray]:
    """Map pawn identity pairs to rows and each row to a colourless factor."""
    row_to_fac = np.empty(spec.pawn_pairs.rows, dtype=np.int64)
    pair_map = np.full((96, 96), -1, dtype=np.int32)
    factor_map: dict[tuple[int, int], int] = {}
    next_idx = 0
    for b in range(96):
        sb = b % 48
        for a in range(b):
            sa = a % 48
            if sa == sb:
                continue  # distinct physical squares required
            if abs(sa % 8 - sb % 8) > 1:
                continue  # file distance <= 1
            # iteration order is exactly the triangular order b*(b-1)//2 + a
            pair_map[b, a] = next_idx
            pair = (sa, sb) if sa < sb else (sb, sa)
            row_to_fac[next_idx] = factor_map.setdefault(pair, len(factor_map))
            next_idx += 1
    assert next_idx == spec.pawn_pairs.rows == 1488
    assert len(factor_map) == spec.pawn_pairs.factorizer_rows == 372
    return pair_map, factor_map, row_to_fac


def _build_psq_row_to_fac(spec: FeatureSpec) -> np.ndarray:
    """PSQ row -> factor row: drop the king bucket, keep (rel, pt, nsq)."""
    return np.arange(spec.psq.rows, dtype=np.int64) % spec.psq.factorizer_rows


@dataclass
class Encoded:
    """Sparse rows for one position, both perspectives.

    Indices are int32 row ids within each row space; ``*_fac`` are the
    factorizer row ids within their own factorizer spaces.
    """

    psq: tuple[np.ndarray, np.ndarray]
    threats: tuple[np.ndarray, np.ndarray]
    pawn_pairs: tuple[np.ndarray, np.ndarray]
    psq_fac: tuple[np.ndarray, np.ndarray]
    threats_fac: tuple[np.ndarray, np.ndarray]
    pawn_pairs_fac: tuple[np.ndarray, np.ndarray]
    head: int
    piece_count: int

    def flat(self, space: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows_cat, fac_cat, segments) for space in
        {'psq','threats','pawn_pairs'}: concatenated row ids over both
        perspectives and segment starts [p0_end, total]."""
        rows = getattr(self, space)
        fac = getattr(self, space + "_fac")
        rows_cat = np.concatenate([rows[0], rows[1]]).astype(np.int64)
        fac_cat = np.concatenate([fac[0], fac[1]]).astype(np.int64)
        seg = np.array([len(rows[0]), len(rows[0]) + len(rows[1])], np.int64)
        return rows_cat, fac_cat, seg


class FeatureEncoder:
    """Board -> sparse row indices, generated from the FeatureSpec."""

    def __init__(self, spec: FeatureSpec = SPEC) -> None:
        self.spec = spec
        self.threats = _ThreatTables(spec.threats.rows)
        assert self.threats.total_dimensions == spec.threats.rows == 59808
        self.pp_map, self.pp_factor_map, self.pp_row_to_fac = _build_pp_maps(spec)
        self.king_map = np.asarray(spec.king_bucket_map, dtype=np.int32)
        # row -> factorizer-row maps (pure projections of the stored row id;
        # export folds fac[g(r)] into row r under the same maps)
        self.psq_row_to_fac = _build_psq_row_to_fac(spec)
        self.thr_row_to_fac = self.threats.build_row_to_fac()

    def material_head(self, board: chess.Board) -> int:
        n = board.occupied.bit_count()
        return min(7, max(0, (n - 2) // 4))

    def _norm(self, sq: int, perspective: chess.Color, mirror: int) -> int:
        return sq ^ (56 * _pidx(perspective)) ^ mirror

    def _king_frame(self, board: chess.Board, perspective: chess.Color) -> tuple[int, int, int]:
        """Return the file mirror mask, king square and bucket."""
        ksq = board.king(perspective)
        if ksq is None:
            raise ValueError("F512 encoding requires both kings")
        mirror = _ORIENT_TBL[ksq]
        nksq = self._norm(ksq, perspective, mirror)
        bucket = int(self.king_map[nksq // 8, nksq % 8])
        return mirror, ksq, bucket

    def encode(self, board: chess.Board) -> Encoded:
        out = []
        for perspective in (board.turn, not board.turn):
            out.append(self._encode_perspective(board, perspective))
        (psq, thr, pp, psq_f, thr_f, pp_f) = zip(*out, strict=True)
        return Encoded(
            psq=(psq[0], psq[1]),
            threats=(thr[0], thr[1]),
            pawn_pairs=(pp[0], pp[1]),
            psq_fac=(psq_f[0], psq_f[1]),
            threats_fac=(thr_f[0], thr_f[1]),
            pawn_pairs_fac=(pp_f[0], pp_f[1]),
            head=self.material_head(board),
            piece_count=board.occupied.bit_count(),
        )

    def _encode_perspective(
        self, board: chess.Board, perspective: chess.Color
    ) -> tuple[np.ndarray, ...]:
        mirror, ksq, bucket = self._king_frame(board, perspective)

        psq_rows: list[int] = []
        pawn_ids: list[int] = []
        thr_rows: list[int] = []
        pieces = board.piece_map()

        for sq, piece in pieces.items():
            pt = piece.piece_type
            rel = 0 if piece.color == perspective else 1
            nsq = self._norm(sq, perspective, mirror)
            psq_rows.append(((bucket * 2 + rel) * 6 + (pt - 1)) * 64 + nsq)
            if pt == chess.PAWN:
                nrank = nsq // 8
                if 1 <= nrank <= 6:  # normalised ranks 2..7 only
                    pawn_ids.append(rel * 48 + (nrank - 1) * 8 + nsq % 8)

            if pt == chess.KING:
                continue
            for to in chess.scan_forward(board.attacks_mask(sq) & board.occupied):
                target = pieces[to]
                idx = self.threats.make_index(
                    perspective,
                    _sf_piece(piece.color, pt),
                    sq,
                    to,
                    _sf_piece(target.color, target.piece_type),
                    ksq,
                )
                if idx < self.spec.threats.rows:
                    thr_rows.append(idx)

        # pawn pairs
        pp_rows: list[int] = []
        pawn_ids.sort()
        for j in range(len(pawn_ids)):
            b = pawn_ids[j]
            for i in range(j):
                idx = self.pp_map[b, pawn_ids[i]]
                if idx >= 0:
                    pp_rows.append(int(idx))

        psq_a = np.asarray(sorted(set(psq_rows)), dtype=np.int32)
        thr_a = np.asarray(sorted(set(thr_rows)), dtype=np.int32)
        pp_a = np.asarray(sorted(set(pp_rows)), dtype=np.int32)
        return (
            psq_a,
            thr_a,
            pp_a,
            self.psq_row_to_fac[psq_a].astype(np.int32),
            self.thr_row_to_fac[thr_a].astype(np.int32),
            self.pp_row_to_fac[pp_a].astype(np.int32),
        )


def canonical_board_key(board: chess.Board) -> str:
    """Canonical legal-EP board identity: pieces, side, castling, EP.

    EP is emitted only when a legal EP capture exists (``en_passant='legal'``),
    so positions differing only in an unusable EP flag share a key.
    """
    parts = board.fen(en_passant="legal").split(" ")
    return " ".join(parts[:4])


def legal_context_key(board: chess.Board, history_complete: bool, unknown_prefix: bool) -> str:
    """Extend a board key with move counters and history availability."""
    return "|".join(
        (
            canonical_board_key(board),
            f"hm={board.halfmove_clock}",
            f"fm={board.fullmove_number}",
            f"hc={int(history_complete)}",
            f"up={int(unknown_prefix)}",
        )
    )
