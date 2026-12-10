from qiskit_ibm_runtime.results import QuantumProgramItemResult
import numpy.typing as npt
import numpy as np

def flipped_bits(result: QuantumProgramItemResult, register: str = "meas") -> npt.NDArray[np.bool_]:
    return result[register] ^ result[f"measurement_flips.{register}"]