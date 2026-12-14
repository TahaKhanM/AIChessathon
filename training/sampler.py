"""Draw a fixed-size epoch with a specified mixture of source families."""

from __future__ import annotations

from collections import Counter

import numpy as np


class MixtureSampler:
    """Give each family its requested mass, shared equally among its records.

    Uniform record probabilities give a shuffled pass without replacement.
    Other mixtures sample with replacement. A permutation of all rows could
    change their order but could never change a family's share of an epoch.
    """

    def __init__(
        self,
        record_families: list[str],
        mixture_weights: dict[str, float] | None = None,
        *,
        seed: int = 0,
        epoch: int = 0,
        offset: int = 0,
        rng_state: dict | None = None,
    ) -> None:
        counts = Counter(record_families)
        if not counts:
            raise ValueError("no training records")
        if mixture_weights is None:
            mixture_weights = dict.fromkeys(counts, 1.0)
        w = np.array([mixture_weights.get(f, 0.0) / counts[f] for f in record_families])
        if not np.isfinite(w).all() or np.any(w < 0) or not w.max():
            raise ValueError("mixture weights must be finite, nonnegative and have positive mass")
        w /= w.max()
        self.weights = w / w.sum()
        self._uniform = np.all(w == w[0])
        self.rng = np.random.default_rng(seed)
        self._validate_position(epoch, offset)
        self.epoch = epoch
        self.offset = offset
        if rng_state is not None:
            self.rng.bit_generator.state = rng_state
        else:
            for _ in range(epoch):
                self._draw_epoch()
        self._draw_epoch()

    def _validate_position(self, epoch: int, offset: int) -> None:
        if epoch < 0 or not 0 <= offset < len(self.weights):
            raise ValueError("invalid sampler epoch or offset")

    def _draw_epoch(self) -> None:
        # Save the state before *each* draw so a mid-epoch restart can
        # reconstruct the current order without serializing the full array.
        self.epoch_rng_state = self.rng.bit_generator.state
        n = len(self.weights)
        if self._uniform:
            self._order = self.rng.permutation(n)
        else:
            self._order = self.rng.choice(n, size=n, replace=True, p=self.weights)

    def next_batch(self, n: int) -> np.ndarray:
        if n < 1:
            raise ValueError("batch size must be positive")
        out = np.empty(n, dtype=np.int64)
        i = 0
        while i < n:
            take = min(n - i, len(self._order) - self.offset)
            out[i : i + take] = self._order[self.offset : self.offset + take]
            self.offset += take
            i += take
            if self.offset == len(self._order):
                self.epoch += 1
                self.offset = 0
                self._draw_epoch()
        return out

    def get_state(self) -> dict:
        return {
            "epoch": self.epoch,
            "offset": self.offset,
            "epoch_rng_state": self.epoch_rng_state,
        }

    def set_state(self, s: dict) -> None:
        self._validate_position(s["epoch"], s["offset"])
        self.epoch = s["epoch"]
        self.offset = s["offset"]
        self.rng.bit_generator.state = s["epoch_rng_state"]
        self._draw_epoch()
