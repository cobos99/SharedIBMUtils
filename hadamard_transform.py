from numba import njit, prange
import numpy.typing as npt
import numpy as np

# Blocks of _BLOCK elements stay in L1 cache, and column chunks of _CHUNK elements cover whole cache lines. Below
# _PARALLEL_SIZE elements the cost of starting the threads outweighs the work
_BLOCK = 2**10
_CHUNK = 32
_PARALLEL_SIZE = 2**17

@njit(cache=True)
def _transform_block(x, start, block):
    h = 1
    while h < block:
        for i in range(start, start + block, 2*h):
            for j in range(i, i + h):
                u, v = x[j], x[j + h]
                x[j], x[j + h] = u + v, u - v
        h *= 2

@njit(cache=True)
def _transform_columns(x, start, rows):
    # Transforms the _CHUNK columns that begin at start of a (rows, _BLOCK) row-major view of x
    h = 1
    while h < rows:
        for i in range(0, rows, 2*h):
            for j in range(i, i + h):
                p = start + j*_BLOCK
                q = p + h*_BLOCK
                for c in range(_CHUNK):
                    u, v = x[p + c], x[q + c]
                    x[p + c], x[q + c] = u + v, u - v
        h *= 2

# In-place transform of every length-d segment of the flat array x. For d > _BLOCK the transform factorizes as
# H_rows ⊗ H_BLOCK with rows = d/_BLOCK: first every contiguous block, then every column of the (rows, _BLOCK) view
# of each segment. The serial and parallel versions are the same loops with range and prange
@njit(cache=True)
def _transform_serial(x, d):
    block = min(d, _BLOCK)
    for k in range(x.size // block):
        _transform_block(x, k*block, block)
    rows, chunks = d // block, block // _CHUNK
    if rows > 1:
        for t in range(x.size // d * chunks):
            _transform_columns(x, (t // chunks)*d + (t % chunks)*_CHUNK, rows)

@njit(cache=True, parallel=True)
def _transform_parallel(x, d):
    block = min(d, _BLOCK)
    for k in prange(x.size // block):
        _transform_block(x, k*block, block)
    rows, chunks = d // block, block // _CHUNK
    if rows > 1:
        for t in prange(x.size // d * chunks):
            _transform_columns(x, (t // chunks)*d + (t % chunks)*_CHUNK, rows)

def hadamard_transform(data: npt.ArrayLike, inverse: bool = False) -> npt.NDArray[np.int64 | np.float64 | np.complex128]:
    # Unnormalized Walsh-Hadamard transform along the last axis, whose length d must be a power of two. inverse divides
    # by d. Boolean and integer data is transformed exactly in int64 (uint64 in float64), other data in float64 or
    # complex128, and the inverse always returns float64 or complex128
    data = np.asarray(data)
    if data.ndim < 1:
        raise ValueError("data must be at least a 1D array")
    d = data.shape[-1]
    if d < 1 or d & (d - 1):
        raise ValueError(f"The last axis of data must have a power of two length, not {d}")
    x = np.array(data, dtype=np.promote_types(data.dtype, np.float64 if inverse else np.int64), order="C")
    (_transform_parallel if x.size >= _PARALLEL_SIZE else _transform_serial)(x.reshape(-1), d)
    if inverse:
        x /= d
    return x
