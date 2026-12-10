from hardware.utils.hadamard_transform import hadamard_transform
import hardware.utils.geometry as geometry
from typing import Sequence
import numpy.typing as npt
import numpy as np

class SamplesDistribution:
    def __init__(self, indices: Sequence[int], values: Sequence[float], bits: int):
        self._dict = {int(i): v for i, v in zip(indices, values) if v >= 0}
        self.bits = bits

    @classmethod
    def from_bits(cls, bits: npt.NDArray[np.bool_], counts: npt.NDArray[np.int64]) -> SamplesDistribution:
        n = bits.shape[-1]
        bits = bits.reshape(-1, n)
        unbits, counts = np.unique(bits, return_counts=True, axis=0)
        return cls(
            indices=[int.from_bytes(np.packbits(b).tobytes(), "big") >> (-n % 8) for b in unbits],
            values=counts,
            bits=n
        )

    @classmethod
    def from_dict(cls, d: dict[int, float], bits: int) -> SamplesDistribution:
        return cls(
            indices=list(d.keys()),
            values=list(d.values()),
            bits=bits
        )

    def __index__(self, idx: int) -> float:
        if idx < 0 or idx >= 2**self.bits:
            raise IndexError(f"Index {idx} out of bounds for SamplesDistribution of size {2**self.bits}")
        return self._dict.get(idx, 0.0)

    def __dict__(self) -> dict[int, float]:
        return self._dict

    def __len__(self) -> int:
        return 2**self.bits

    def to_dense(self) -> npt.NDArray[np.float64]:
        dense = np.zeros(2**self.bits, dtype=self.values.dtype)
        dense[list(self._dict.keys())] = list(self._dict.values())
        return dense

    def to_dense_prob(self) -> npt.NDArray[np.float64]:
        dense = np.zeros(2**self.bits, dtype=np.float64)
        dense[list(self._dict.keys())] = list(self._dict.values())
        return dense / dense.sum() if dense.sum() > 0 else dense

    def to_first_coord(self, measured_col_int: int = 0) -> SamplesDistribution:
        update_label = lambda idx: measured_col_int ^ idx
        return SamplesDistribution(
            indices=[update_label(i) for i in self._dict.keys()],
            values=list(self._dict.values()),
            bits=self.bits
        )

    def to_probabilities(self) -> SamplesDistribution:
        counts = sum(self._dict.values())
        return SamplesDistribution(
            indices=list(self._dict.keys()),
            values=[v / counts for v in self._dict.values()],
            bits=self.bits
        )

    def truncate(self, min_prob: float, max_support: int | None = None) -> SamplesDistribution:
        if max_support is not None and max_support < 1:
            raise ValueError(f"max_support must be at least 1, got {max_support}")
        if min_prob < 0 or min_prob > 1:
            raise ValueError(f"min_prob must take values between 0 and 1, got {min_prob}")
        prob_dist = self.to_probabilities()
        truncated_dict = {i: v for i, v in prob_dist._dict.items() if v >= min_prob}
        if max_support is not None and len(truncated_dict) > max_support:
            sorted_items = sorted(truncated_dict.items(), key=lambda item: item[1], reverse=True)
            truncated_dict = dict(sorted_items[:max_support])
        return SamplesDistribution(
            indices=list(truncated_dict.keys()),
            values=list(truncated_dict.values()),
            bits=self.bits
        )

    def marginal_dict(self, lattice: geometry.Lattice, region: list[geometry.Coords]) -> SamplesDistribution:
        if len(lattice) != self.bits:
            raise ValueError(f"SamplesDistribution has {self.bits} bits, but lattice has {len(lattice)} qubits")
        region_digit_indices = [self.bits - lattice.coords_to_logical_qb(c) - 1 for c in region]
        shifts = np.arange(self.bits - 1, -1, -1)
        marginal_dict = {}
        for key, val in self._dict.items():
            digits = ((key >> shifts) & 1).astype(np.bool)
            marginal_digits = digits[region_digit_indices]
            marginal_int = int.from_bytes(np.packbits(marginal_digits).tobytes(), "big") >> (-len(region) % 8)
            marginal_dict[marginal_int] = marginal_dict.get(marginal_int, 0) + val
        return SamplesDistribution.from_dict(marginal_dict, bits=len(region))