"""Deduplicate positions, then split connected groups of related records.

A transposition can link two games. Dropping a duplicate must preserve
those links, including parent records and the families of absorbed rows.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field as data_field


def canonical_board_key(rec: dict) -> tuple[str, str]:
    """Canonical BOARD identity of a record: (fen4, variant).

    This is the dedup/overlap key — counters, history flags and labels
    are *context*, not position identity.
    """
    pos = rec["position"]
    return (pos["fen4"], pos["variant"])


def board_context_key(rec: dict) -> tuple:
    pos = rec["position"]
    return (
        canonical_board_key(rec),
        f"hm={pos.get('halfmove_clock')}|fm={pos.get('fullmove_number')}"
        f"|hc={int(pos['history_complete'])}|up={int(pos['unknown_prefix'])}",
    )


def label_signature(rec: dict) -> str:
    """Keep censoring, calibration and parent metadata in the identity."""
    return hashlib.sha256(_obs_signature(rec["observations"]).encode()).hexdigest()


def _obs_signature(o: dict | list) -> str:
    return json.dumps(o, sort_keys=True, default=str)


def family_board_overlap(records: list[dict]) -> dict:
    """Pairwise shared canonical board keys between declared families."""
    fam_keys: dict[str, set] = {}
    for r in records:
        fam_keys.setdefault(r["source"]["lineage_family"], set()).add(canonical_board_key(r))
    fams = sorted(fam_keys)
    out: dict[str, int] = {}
    for i, a in enumerate(fams):
        for b in fams[i + 1 :]:
            n = len(fam_keys[a] & fam_keys[b])
            if n:
                out[f"{a} ∩ {b}"] = n
    return out


def _absorbed_sources(record: dict) -> list[dict]:
    source = record["source"]
    fields = ("corpus", "lineage_family", "original_game_id", "original_position_id", "split_group")
    entry = {field: source.get(field) for field in fields}
    entry["record_id"] = record["record_id"]
    chain = source.get("derivation_chain", ())
    entry["parent_ids"] = [
        link["parent_record_id"] for link in chain if link.get("parent_record_id")
    ]
    return [entry, *(item for link in chain for item in link.get("absorbed", ()))]


def dedup_records(records: list[dict]) -> tuple[list[dict], dict, list[str]]:
    """Merge observations into a copy of the first record for each board."""
    seen_sig: dict[tuple, dict] = {}
    uniq: list[dict] = []
    dropped_exact: list[str] = []
    for original in records:
        source = original["source"]
        r = {
            **original,
            "observations": list(original["observations"]),
            "source": {**source, "derivation_chain": list(source.get("derivation_chain", ()))},
        }
        sig = (board_context_key(r), label_signature(r))
        if sig in seen_sig:
            survivor = seen_sig[sig]
            survivor["source"]["derivation_chain"].append(
                {"step": "exact_duplicate_drop", "absorbed": _absorbed_sources(r)}
            )
            dropped_exact.append(r["record_id"])
            continue
        seen_sig[sig] = r
        uniq.append(r)

    # ---- pass 1: canonical board-key merge -----------------------------
    fams_in: dict[str, int] = {}
    keys_in: dict[str, set] = {}
    for r in records:
        fams_in[r["source"]["lineage_family"]] = fams_in.get(r["source"]["lineage_family"], 0) + 1
        keys_in.setdefault(r["source"]["lineage_family"], set()).add(canonical_board_key(r))
    overlap_pre = family_board_overlap(records)

    by_key: dict[tuple, dict] = {}
    order: list[tuple] = []
    absorbed: dict[tuple, list[dict]] = {}
    for r in uniq:
        k = canonical_board_key(r)
        if k not in by_key:
            by_key[k] = r
            order.append(k)
            absorbed[k] = []
            continue
        absorbed[k].append(r)

    kept: list[dict] = []
    for k in order:
        rep = by_key[k]
        members = absorbed[k]
        if members:
            rep_sigs = {_obs_signature(o) for o in rep["observations"]}
            trail = []
            for m in members:
                for o in m["observations"]:
                    s = _obs_signature(o)
                    if s not in rep_sigs:
                        rep["observations"].append(o)
                        rep_sigs.add(s)
                trail.extend(_absorbed_sources(m))
            merge_step = {
                "step": "cross_source_boardkey_merge",
                "absorbed": trail,
            }
            rep["source"].setdefault("derivation_chain", []).append(merge_step)
            # Conflicting game outcomes invalidate that channel only.
            # Keep a censored marker if no teacher observations remain.
            out_i = [i for i, o in enumerate(rep["observations"]) if o["kind"] == "game_outcome"]
            if len(out_i) > 1:
                from training.labels import resolve_observation
                from training.records import make_observation

                stm_w = rep["position"]["fen4"].split(" ")[1] == "w"
                classes = set()
                for i in out_i:
                    t = resolve_observation(rep["observations"][i], stm_w)
                    if t is not None and t.u is not None:
                        classes.add(1 if t.u > 0.6 else -1 if t.u < 0.4 else 0)
                if len(classes) > 1:
                    rep["observations"] = [
                        o for i, o in enumerate(rep["observations"]) if i not in out_i
                    ]
                    merge_step["dropped_contradictory_outcomes"] = len(out_i)
                    merge_step["contradictory_classes"] = sorted(str(c) for c in classes)
                    if not rep["observations"]:
                        rep["observations"] = [
                            make_observation(
                                kind="game_outcome",
                                perspective="white",
                                score_kind="operation_result",
                                bound_kind="unknown",
                                context_known=True,
                                interrupted=True,
                                right_censored=True,
                                raw_payload={
                                    "status": "contradictory_outcomes_unresolvable",
                                    "absorbed_outcome_classes": sorted(str(c) for c in classes),
                                },
                            )
                        ]
            if rep.get("split") != "quarantine":
                rep["split"] = None
        kept.append(rep)

    overlap_post = family_board_overlap(kept)
    fams_out: dict[str, int] = {}
    for r in kept:
        fam = r["source"]["lineage_family"]
        fams_out[fam] = fams_out.get(fam, 0) + 1

    report = {
        "records_in": len(records),
        "exact_duplicates_dropped": len(dropped_exact),
        "records_after_exact_dedup": len(uniq),
        "unique_parent_positions": len(kept),
        "records_absorbed_by_merge": len(uniq) - len(kept),
        "multi_member_groups": sum(1 for v in absorbed.values() if v),
        "per_family": {
            fam: {
                "records_in": fams_in[fam],
                "unique_board_keys_in_source": len(keys_in.get(fam, ())),
                "records_after_merge": fams_out.get(fam, 0),
            }
            for fam in sorted(fams_in)
        },
        "pairwise_shared_board_keys_pre_dedup": overlap_pre,
        "pairwise_shared_board_keys_post_dedup": overlap_post,
    }
    if overlap_post:
        raise AssertionError(f"cross-family board-key overlap survived dedup: {overlap_post}")
    return kept, report, dropped_exact


class _DSU:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        while self.parent.setdefault(x, x) != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


@dataclass
class SplitResult:
    record_split: dict[str, str]  # record_id -> split name
    clusters: dict[str, list[str]]  # cluster_id -> member record_ids
    dropped_duplicates: list[str] = data_field(default_factory=list)
    kept: list[dict] = data_field(default_factory=list)
    dedup_report: dict = data_field(default_factory=dict)


def assign_splits(
    records: list[dict],
    *,
    fractions: dict[str, float] | None = None,
    salt: str = "rx-final-split-v1",
    family_isolated: bool = False,
) -> SplitResult:
    if fractions is None:
        fractions = {"train": 0.85, "development": 0.10, "sealed": 0.05}
    if (
        not fractions.keys() <= SPLITS_VALUES
        or any(f < 0 for f in fractions.values())
        or not math.isclose(sum(fractions.values()), 1.0)
    ):
        raise ValueError("split fractions must be nonnegative and sum to one")
    if len({r["record_id"] for r in records}) != len(records):
        raise ValueError("record ids must be unique across input shards")

    # Quarantined observations must never be absorbed by a clean record.
    rejected = [r for r in records if r.get("split") == "quarantine"]
    kept, dedup_report, dropped = dedup_records(
        [r for r in records if r.get("split") != "quarantine"]
    )
    dedup_report["quarantined"] = len(rejected)
    dsu = _DSU()
    families = {}
    original_ids = {}
    for r in kept:
        rid = r["record_id"]
        node = f"rec:{rid}"
        families[rid] = set()
        source = r["source"]
        chain = source["derivation_chain"]
        sources = [source, *(item for link in chain for item in link.get("absorbed", ()))]
        original_ids[rid] = min([rid] + [s["record_id"] for s in sources if s.get("record_id")])
        for item in sources:
            for field, prefix in (
                ("record_id", "rec"),
                ("split_group", "grp"),
                ("original_game_id", "game"),
                ("original_position_id", "opid"),
            ):
                if item.get(field):
                    dsu.union(node, f"{prefix}:{item[field]}")
            for parent in item.get("parent_ids", ()):
                dsu.union(node, f"rec:{parent}")
            family = item["lineage_family"]
            families[rid].add(family)
            if family_isolated:
                dsu.union(node, f"family:{family}")
        for link in r["observations"] + chain:
            if link.get("parent_record_id"):
                dsu.union(node, f"rec:{link['parent_record_id']}")

    clusters: dict[str, list[str]] = {}
    for r in kept:
        rid = r["record_id"]
        clusters.setdefault(dsu.find(f"rec:{rid}"), []).append(rid)

    record_split = {r["record_id"]: "quarantine" for r in rejected}
    for cid, members in clusters.items():
        # Hash a stable family key. Its value must not depend on which
        # representative happened to appear first in the input.
        family = min(f for rid in members for f in families[rid])
        # Retain the original record-id salt for existing unmerged clusters.
        anchor = min(cid, min(original_ids[rid] for rid in members))
        key = f"{salt}|family|{family}" if family_isolated else f"{salt}|{family}|{anchor}"
        h = hashlib.sha256(key.encode()).digest()
        x = int.from_bytes(h[:8], "big") / (1 << 64)
        cumulative = 0.0
        split = next(reversed(fractions))
        for name, fraction in fractions.items():
            cumulative += fraction
            if x < cumulative:
                split = name
                break
        for rid in members:
            record_split[rid] = split
    for r in kept:
        r["split"] = record_split[r["record_id"]]
    kept.extend(rejected)
    return SplitResult(
        record_split=record_split,
        clusters=clusters,
        dropped_duplicates=dropped,
        kept=kept,
        dedup_report=dedup_report,
    )


def assert_no_leakage(records: list[dict]) -> None:
    """Hard assertions for the split-leakage gate.

    Checked invariants:
    * every record has an assigned split;
    * no ``split_group`` or ``original_game_id`` spans two splits
      (game/trajectory integrity — the train/dev/test gate) — including
      the ids of records ABSORBED by the cross-source merge (an absorbed
      game's leftovers must not land on the other side of the split);
    * no board+context or ``original_position_id`` spans two splits;
    * no canonical board key is shared between two declared families
      (cross-source dedup must have run first);
    * a record reachable via ``parent_record_id`` links must share its
      parent's split when both are present.
    """
    records = [r for r in records if r.get("split") != "quarantine"]
    split_of_group: dict[str, str] = {}
    posctx_split: dict[tuple, str] = {}
    boardkey_seen: dict[tuple, tuple[str, str]] = {}
    opid_split: dict[str, str] = {}
    split_of_rec: dict[str, str] = {}
    for r in records:
        s = r.get("split")
        assert s in SPLITS_VALUES, f"{r['record_id']} has no assigned split"
        split_of_rec[r["record_id"]] = s
        for field in ("split_group", "original_game_id"):
            key = r["source"].get(field)
            if key:
                prev = split_of_group.setdefault(f"{field}:{key}", s)
                assert prev == s, f"game/trajectory {key} spans splits {prev}/{s}"
        pc = board_context_key(r)
        prev = posctx_split.setdefault(pc, s)
        assert prev == s, f"near-duplicate position/context spans splits {prev}/{s}"
        opid = r["source"]["original_position_id"]
        prev = opid_split.setdefault(opid, s)
        assert prev == s, f"relabel twin {opid} spans splits {prev}/{s}"
        bk = canonical_board_key(r)
        fam = r["source"]["lineage_family"]
        prev_bk = boardkey_seen.setdefault(bk, (s, fam))
        assert prev_bk[1] == fam, (
            f"canonical board key {bk} shared across families "
            f"{prev_bk[1]!r}/{fam!r} — run dedup_records before splitting"
        )
        assert prev_bk[0] == s, f"canonical board key {bk} spans splits {prev_bk[0]}/{s}"
        # absorbed members inherit the survivor's cluster: their game,
        # split-group and position ids must all agree with that split —
        # the straddle case is an absorbed record whose game has records
        # on BOTH sides of the split boundary.
        for d in r["source"].get("derivation_chain", []):
            for a in d.get("absorbed", []):
                for field in ("split_group", "original_game_id"):
                    key = a.get(field)
                    if key:
                        prev = split_of_group.setdefault(f"{field}:{key}", s)
                        assert prev == s, f"absorbed game/trajectory {key} spans splits {prev}/{s}"
                aopid = a.get("original_position_id")
                if aopid:
                    prev = opid_split.setdefault(aopid, s)
                    assert prev == s, f"absorbed relabel twin {aopid} spans splits {prev}/{s}"
                if a.get("record_id"):
                    split_of_rec[a["record_id"]] = s
    # parent/child links must not straddle splits
    for r in records:
        s = r["split"]
        links = [o.get("parent_record_id") for o in r["observations"]]
        links += [d.get("parent_record_id") for d in r["source"].get("derivation_chain", [])]
        for link in r["source"].get("derivation_chain", ()):
            for source in link.get("absorbed", ()):
                links.extend(source.get("parent_ids", ()))
        for pr in links:
            if pr and pr in split_of_rec:
                assert split_of_rec[pr] == s, (
                    f"parent/child link {pr} -> {r['record_id']} spans splits "
                    f"{split_of_rec[pr]}/{s}"
                )


SPLITS_VALUES = {"train", "development", "sealed", "quarantine"}
