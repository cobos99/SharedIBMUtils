from hardware.utils.hadamard_transform import hadamard_transform
import hardware.utils.geometry as geometry
from collections.abc import Sequence
import numpy.typing as npt
import numpy as np

class SamplesDistribution:
    def __init__(self, indices: Sequence[int], values: Sequence[float], bits: int):
        self._dict = {int(i): v for i, v in zip(indices, values) if v != 0}
        self.bits = bits

    @classmethod
    def from_bits(cls, bits: npt.NDArray[np.bool_]) -> SamplesDistribution:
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

    def __getitem__(self, idx: int) -> float:
        if idx < 0 or idx >= 2**self.bits:
            raise IndexError(f"Index {idx} out of bounds for SamplesDistribution of size 2**{self.bits}")
        return self._dict.get(idx, 0.0)

    def to_dict(self) -> dict[int, float]:
        return self._dict

    def to_dense(self) -> npt.NDArray[np.int64 | np.float64]:
        values = np.array(list(self._dict.values()))
        dense = np.zeros(2**self.bits, dtype=values.dtype)
        dense[list(self._dict.keys())] = values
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
        region_digit_indices = [lattice.coords_to_logical_qb(c) for c in region]
        shifts = np.arange(self.bits - 1, -1, -1)
        marginal_dict = {}
        for key, val in self._dict.items():
            digits = ((key >> shifts) & 1).astype(np.bool)
            marginal_digits = digits[region_digit_indices]
            marginal_int = int.from_bytes(np.packbits(marginal_digits).tobytes(), "big") >> (-len(region) % 8)
            marginal_dict[marginal_int] = marginal_dict.get(marginal_int, 0) + val
        return SamplesDistribution.from_dict(marginal_dict, bits=len(region))

def nearest_probability_vectors(quasi: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    '''Nearest probability vectors, in the 2-norm, to the quasi-probability vectors along the last axis of `quasi` (each summing
    to 1), i.e. their Euclidean projections onto the probability simplex, x = max(q - theta, 0) with theta fixed by sum(x) = 1.
    It is the map of the Smolin-Gambetta-Smith algorithm [PRL 108, 070502 (2012)] of QuasiDistribution.nearest_probability_distribution
    (used by diag_obs_dec_dense), computed for a whole batch of dense vectors at once by sorting [Duchi et al., ICML 2008].'''
    quasi = np.asarray(quasi, dtype=float)
    d = quasi.shape[-1]
    sorted_quasi = -np.sort(-quasi, axis=-1)
    cumsum = np.cumsum(sorted_quasi, axis=-1) - 1
    # The kept entries are the rho + 1 largest ones, rho being the last index whose entry stays positive after the shift. The
    # condition holds for a prefix of the sorted entries, and always for the first one
    positive = sorted_quasi * np.arange(1, d + 1) > cumsum
    rho = d - 1 - np.argmax(positive[..., ::-1], axis=-1)
    theta = np.take_along_axis(cumsum, rho[..., None], axis=-1) / (rho[..., None] + 1)
    return np.maximum(quasi - theta, 0)

def mitigate(job_bits: npt.NDArray[np.bool_], cal_bits: npt.NDArray[np.bool_], cal_basis_state: int = 0, marginal_lattice: geometry.Lattice | None = None, marginal_region: list[geometry.Coords] | None = None, eps: float | None = None, project: bool=True):
    # cal_basis_state is the noiseless output bitstring of the calibration circuit as an integer, with qubit 0 as the most
    # significant bit, as in SamplesDistribution.from_bits
    job_bits = np.array(job_bits, dtype=np.bool_)
    cal_bits = np.array(cal_bits, dtype=np.bool_)
    if job_bits.ndim < 2 or cal_bits.ndim < 2:
        raise ValueError(f"job_bits and cal_bits must be at least 2D arrays, got {job_bits.ndim}D and {cal_bits.ndim}D")
    n = job_bits.shape[-1]
    if cal_bits.shape[-1] != n:
        raise ValueError(f"job_bits and cal_bits must have the same number of qubits, got {n} and {cal_bits.shape[-1]}")
    if not 0 <= cal_basis_state < 2**n:
        raise ValueError(f"cal_basis_state must be a basis state of {n} qubits, got {cal_basis_state}")
    if eps is not None and not 0 < eps < 1:
        raise ValueError(f"eps must be in (0, 1), got {eps}")
    job_samples = SamplesDistribution.from_bits(job_bits)
    cal_samples = SamplesDistribution.from_bits(cal_bits).to_first_coord(cal_basis_state)
    if marginal_region is not None:
        if marginal_lattice is None:
            raise ValueError("marginal_lattice must be provided when marginal_region is specified")
        job_samples = job_samples.marginal_dict(marginal_lattice, marginal_region)
        cal_samples = cal_samples.marginal_dict(marginal_lattice, marginal_region)
    job_pv = job_samples.to_dense_prob()
    cal_pv = cal_samples.to_dense_prob()
    fhwt_job = hadamard_transform(job_pv, inverse=False)
    fhwt_cal = hadamard_transform(cal_pv, inverse=False)
    if eps is not None:
        inv_fhwt_cal = 1 / np.maximum(fhwt_cal, eps)
    else:
        inv_fhwt_cal = np.divide(1, fhwt_cal, out=np.zeros_like(fhwt_cal), where=fhwt_cal != 0)
    fhwt_mitigated = fhwt_job * inv_fhwt_cal
    mitigated_pv = hadamard_transform(fhwt_mitigated, inverse=True)
    if project:
        mitigated_pv = nearest_probability_vectors(mitigated_pv)
    return SamplesDistribution.from_dict({i: v for i, v in enumerate(mitigated_pv) if v != 0}, bits=job_samples.bits)