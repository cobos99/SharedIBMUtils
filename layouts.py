from hardware.utils.geometry import Coords, Lattice
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.transpiler import CouplingMap, Target
from collections.abc import Callable, Iterable
from qiskit.providers import BackendV2
from collections import Counter
import numpy.typing as npt
from typing import Literal
import rustworkx as rx
import mapomatic as mm
import numpy as np

# mapomatic cost function: takes a circuit, layouts of its qubits and a backend, and returns each layout with its cost
type CostFunction = Callable[[QuantumCircuit, list[list[int]], BackendV2], list[tuple[list[int], float]]]

def logical_isa_circuit(lattice: Lattice, transpiled: QuantumCircuit) -> QuantumCircuit:
    """transpiled acting on the logical qubits of lattice instead of the physical qubits of its layout, without barriers and delays.
    Raises a ValueError if routing permuted the qubits or a two-qubit gate does not act on an edge of lattice.graph
    """
    if transpiled.layout is None:
        raise ValueError("transpiled has no layout")
    layout = transpiled.layout.initial_index_layout(filter_ancillas=True)
    if len(layout) != len(lattice):
        raise ValueError(f"transpiled has {len(layout)} logical qubits, but lattice has {len(lattice)}")
    if transpiled.layout.final_index_layout(filter_ancillas=True) != layout:
        raise ValueError("Routing permuted the qubits of transpiled")
    logical = {transpiled.qubits[physical]: i for i, physical in enumerate(layout)}
    circuit = QuantumCircuit(QuantumRegister(len(lattice), "q"), *transpiled.cregs)
    for instruction in transpiled.data:
        name = instruction.operation.name
        if name in ("barrier", "delay"):
            continue
        if not all(qubit in logical for qubit in instruction.qubits):
            raise ValueError(f"A {name} of transpiled acts on a physical qubit outside its layout")
        qubits = [logical[qubit] for qubit in instruction.qubits]
        if len(qubits) == 2 and not lattice.graph.has_edge(*qubits):
            raise ValueError(f"A {name} of transpiled acts on the logical qubits {qubits}, which are not neighbors in lattice")
        circuit.append(instruction.operation, qubits, instruction.clbits, copy=False)
    return circuit

def qubit_properties(target: Target) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Readout error, T1 and T2 of each physical qubit of target, NaN where target does not report them"""
    measure = target["measure"]
    properties = target.qubit_properties or [None]*target.num_qubits
    readout = [getattr(measure.get((q,)), "error", None) for q in range(target.num_qubits)]
    t1 = [getattr(p, "t1", None) for p in properties]
    t2 = [getattr(p, "t2", None) for p in properties]
    return np.array(readout, dtype=float), np.array(t1, dtype=float), np.array(t2, dtype=float)

def gate_errors(target: Target, name: str) -> npt.NDArray[np.float64]:
    """num_qubits x num_qubits matrix with the error of the two-qubit gate name on each pair of physical qubits, taken from the reverse
    pair when target only reports that direction, and NaN on the pairs without it
    """
    errors = np.full((target.num_qubits, target.num_qubits), np.nan)
    for (a, b), properties in target[name].items():
        errors[a, b] = np.nan if properties is None or properties.error is None else properties.error
    return np.where(np.isnan(errors), errors.T, errors)

def outlier_qubits(target: Target, readout_percentile: float | None = None, t1_percentile: float | None = None,
                   t2_percentile: float | None = None) -> list[int]:
    """Physical qubits of target whose readout error is above readout_percentile, or whose T1 or T2 is below t1_percentile or
    t2_percentile, among all its qubits. A percentile of None skips that check, and a qubit without the value of a check is an outlier
    """
    readout, t1, t2 = qubit_properties(target)
    outliers = np.zeros(target.num_qubits, dtype=bool)
    for values, percentile, above in ((readout, readout_percentile, True), (t1, t1_percentile, False), (t2, t2_percentile, False)):
        if percentile is not None:
            threshold = np.nanpercentile(values, percentile)
            outliers |= np.isnan(values) | (values > threshold if above else values < threshold)
    return np.flatnonzero(outliers).tolist()

def lattice_layouts(lattice: Lattice, coupling_map: CouplingMap, excluded: Iterable[int] = (), call_limit: int | None = None) -> list[list[int]]:
    """Every layout of lattice that puts each edge of lattice.graph on a coupler of coupling_map and avoids the excluded physical qubits,
    as the physical qubit of each logical qubit. A call_limit on the VF2 search may leave layouts out
    """
    device = coupling_map.graph.to_undirected(multigraph=False)
    device.remove_nodes_from(list(excluded))
    layouts = []
    for mapping in rx.vf2_mapping(device, lattice.graph, subgraph=True, induced=False, id_order=False, call_limit=call_limit):
        physical = {logical: physical for physical, logical in mapping.items()}
        layouts.append([physical[i] for i in range(len(lattice))])
    return layouts

def region_cost_function(region: Iterable[int], duration: float) -> CostFunction:
    """mapomatic cost function whose cost is the infidelity 1 - F of the logical qubits in region, where F multiplies
    - 1 - error of each two-qubit gate on a coupler inside region or on its boundary,
    - 1 - readout error of each measure or reset of a qubit of region,
    - the average fidelity (3 + exp(-duration/T1) + 2 exp(-duration/T2))/6 of the thermal relaxation of each qubit of region during the
      circuit, of duration in seconds
    """
    region = sorted(set(region))
    region_set = frozenset(region)

    def cost(circuit: QuantumCircuit, layouts: list[list[int]], backend: BackendV2) -> list[tuple[list[int], float]]:
        qbinds = {qubit: i for i, qubit in enumerate(circuit.qubits)}
        gates, readouts = Counter(), Counter()
        for instruction in circuit.data:
            name, qubits = instruction.operation.name, [qbinds[qubit] for qubit in instruction.qubits]
            if len(qubits) == 2 and not region_set.isdisjoint(qubits):
                gates[(name, *qubits)] += 1
            elif name in ("measure", "reset") and qubits[0] in region_set:
                readouts[qubits[0]] += 1

        target = backend.target
        readout, t1, t2 = qubit_properties(target)
        errors = {name: gate_errors(target, name) for name, _, _ in gates}
        # Physical qubit of each logical qubit, with shape (layouts, logical qubits)
        physical = np.asarray(layouts)
        log_fidelity = np.zeros(len(layouts))
        for (name, a, b), count in gates.items():
            log_fidelity += count*np.log1p(-errors[name][physical[:, a], physical[:, b]])
        if readouts:
            measured, counts = list(readouts), list(readouts.values())
            log_fidelity += np.log1p(-readout[physical[:, measured]]) @ counts
        t1_region, t2_region = t1[physical[:, region]], t2[physical[:, region]]
        log_fidelity += np.log((3 + np.exp(-duration/t1_region) + 2*np.exp(-duration/t2_region))/6).sum(axis=1)
        if np.isnan(log_fidelity).any():
            raise ValueError(f"{backend.name} does not report the gate errors, readout errors, T1 or T2 that the cost of region needs")
        return [(layout, float(-np.expm1(lf))) for layout, lf in zip(layouts, log_fidelity)]

    return cost

def outlier_distances(lattice: Lattice, region: Iterable[int], layouts: list[list[int]], outliers: Iterable[int]) -> npt.NDArray[np.float64]:
    """Distance, in edges of lattice.graph, from the logical qubits in region to the nearest logical qubit that each layout puts on one of
    the outlier physical qubits, inf when the layout puts none there
    """
    region_distances = rx.distance_matrix(lattice.graph, null_value=np.inf)[list(region)].min(axis=0, initial=np.inf)
    on_outlier = np.isin(np.asarray(layouts), list(outliers))
    return np.where(on_outlier, region_distances, np.inf).min(axis=1)

def region_layouts(lattice: Lattice, region: Iterable[Coords], transpiled: QuantumCircuit, backend: BackendV2, *,
                   readout_percentile: float | None = None, t1_percentile: float | None = None, t2_percentile: float | None = None,
                   outliers: Literal["exclude", "far"] = "exclude", call_limit: int | None = None) -> list[tuple[list[int], float, float]]:
    """Every layout of lattice on backend (see lattice_layouts), with the cost of the qubits of lattice at the coords in region in
    transpiled (see region_cost_function) and the distance from region to the nearest outlier qubit in it (see outlier_distances), with
    the outlier qubits given by the percentiles (see outlier_qubits). With outliers="exclude" the layouts avoid the outlier qubits, so
    every distance is inf, and they go from the lowest cost to the highest. With outliers="far" they may use them, and go from the
    farthest outlier to the nearest, and from the lowest cost to the highest at equal distance. transpiled is a circuit on lattice
    transpiled for backend without routing, and each layout is the physical qubit of each logical qubit, ready to be the initial_layout
    of the circuits on lattice
    """
    if outliers not in ("exclude", "far"):
        raise ValueError(f'outliers must be "exclude" or "far", not {outliers!r}')
    region = [(float(row), float(column)) for row, column in region]
    if missing := [coords for coords in region if coords not in lattice.coords]:
        raise ValueError(f"The region coords {missing} are not qubits of lattice, whose (row, column) coords go from "
                         f"({lattice.min_y}, {lattice.min_x}) to ({lattice.max_y}, {lattice.max_x})")
    region_qbinds = [lattice.coords_to_logical_qb(coords) for coords in region]
    circuit = logical_isa_circuit(lattice, transpiled)
    outlier_qbinds = outlier_qubits(backend.target, readout_percentile, t1_percentile, t2_percentile)
    layouts = lattice_layouts(lattice, backend.coupling_map, outlier_qbinds if outliers == "exclude" else (), call_limit)
    if not layouts:
        without = f" without its {len(outlier_qbinds)} outlier qubits" if outliers == "exclude" else ""
        raise ValueError(f"lattice does not fit in {backend.name}{without}")
    duration = transpiled.estimate_duration(backend.target, unit="s")
    ranked = mm.evaluate_layouts(circuit, layouts, backend, cost_function=region_cost_function(region_qbinds, duration))
    if not ranked:
        raise ValueError(f"mapomatic did not evaluate the layouts, because transpiled has gates outside the basis gates of {backend.name}")
    distances = outlier_distances(lattice, region_qbinds, [layout for layout, _ in ranked], outlier_qbinds)
    ranked = [(layout, cost, float(distance)) for (layout, cost), distance in zip(ranked, distances)]
    if outliers == "far":
        # Stable sort, so equal distances keep the order of the costs
        ranked.sort(key=lambda item: -item[2])
    return ranked
