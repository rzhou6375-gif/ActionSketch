from numbers import Integral, Real

import numpy as np


class ActionTokenizer(object):

    QUANTIZER_KINDS = ("source_digitize_v1", "uniform_intervals_v1")

    def __init__(self, num_bins: int = 256, min_val: float = -1., max_val: float = 1., action_chunk_size: int = 5, action_dim: int = 7, quantizer_kind: str = "source_digitize_v1") -> None:
        for name, value, minimum in (("num_bins", num_bins, 2), ("action_chunk_size", action_chunk_size, 1), ("action_dim", action_dim, 1)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name, value in (("min_val", min_val), ("max_val", max_val)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if min_val >= max_val:
            raise ValueError("min_val must be smaller than max_val")
        if quantizer_kind not in self.QUANTIZER_KINDS:
            raise ValueError(f"quantizer_kind must be one of {self.QUANTIZER_KINDS}")
        self.num_bins, self.min_val, self.max_val = int(num_bins), float(min_val), float(max_val)
        self.action_chunk_size, self.action_dim = int(action_chunk_size), int(action_dim)
        self.quantizer_kind = quantizer_kind
        num_edges = self.num_bins if quantizer_kind == "source_digitize_v1" else self.num_bins + 1
        self.bins = np.linspace(self.min_val, self.max_val, num_edges)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0

    def __call__(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action)
        if action.ndim not in (2, 3) or action.shape[-2:] != (self.action_chunk_size, self.action_dim) or action.size == 0:
            raise ValueError(f"action must have nonempty shape ({self.action_chunk_size}, {self.action_dim}) or (B, {self.action_chunk_size}, {self.action_dim})")
        if action.dtype.kind not in "fiu" or not np.isfinite(action).all():
            raise ValueError("action must contain only finite real numeric values")
        action = np.clip(action, a_min=self.min_val, a_max=self.max_val)
        discretized_action = np.digitize(action, self.bins) - 1
        if self.quantizer_kind == "uniform_intervals_v1":
            discretized_action = np.minimum(discretized_action, self.num_bins - 1)
        action_ids = discretized_action.reshape(-1, self.action_chunk_size * self.action_dim)
        return action_ids

    def decode(self, action_ids: np.ndarray) -> np.ndarray:
        action_ids = np.asarray(action_ids)
        if action_ids.ndim == 0 or action_ids.size == 0:
            raise ValueError("action_ids must be a nonempty array")
        if action_ids.dtype.kind not in "iu":
            raise ValueError("action_ids must contain integers")
        if np.any(action_ids < 0) or np.any(action_ids >= self.num_bins):
            raise ValueError(f"action_ids must be in [0, {self.num_bins - 1}]")
        discretized_actions = np.clip(action_ids, a_min=0, a_max=self.bin_centers.shape[0] - 1)
        return self.bin_centers[discretized_actions]

    @property
    def vocab_size(self) -> int:
        return self.num_bins
