"""Analytical Fault-Tolerant Logical Resource Estimator & LLVM QIR Exporter (Item 10).

Provides:
1. ``estimate_fault_tolerant_resources``: Scales analytically to **50–10,000+ qubit** Hamiltonians
   in milliseconds without building circuits or $2^n$ matrices—computing logical qubits, ancillas,
   Clifford count, Ross–Selinger T-gate count, Toffoli count, T-depth, and surface-code physical
   qubit + wall-clock runtime footprints!
2. ``ir_to_qir``: Exports any concrete ``QuantumIRCircuit`` to **LLVM QIR (Quantum Intermediate
   Representation, Base Profile ``.ll``)** compatible with QIR Alliance / Azure Quantum / Quantinuum tools.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.spec import (
    estimate_jacobi_anger_degree,
    estimate_qdrift_samples,
    estimate_trotter_steps,
)
from tqg.core.ir import QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian


@dataclass
class FaultTolerantResourceReport:
    """Logical and physical surface-code resource estimate for large-scale quantum subroutines."""

    method: str
    logical_data_qubits: int
    logical_ancilla_qubits: int
    total_logical_qubits: int
    pauli_terms: int
    one_norm: float
    query_or_step_count: int
    toffoli_gates: int
    arbitrary_rotations: int
    t_gates_total: int
    t_depth: int
    clifford_gates_est: int
    surface_code_distance: int
    physical_qubits_est: int
    estimated_runtime_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_fault_tolerant_resources(
    hamiltonian: PauliHamiltonian | dict[str, Any],
    evolution_time: float,
    *,
    method: str = "gqsp",
    suzuki_order: int = 2,
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Clifford+T and surface-code physical resource estimates at arbitrary scale."""
    ham = PauliHamiltonian.from_any(hamiltonian)
    n = ham.num_qubits
    L = max(1, len(ham.terms))
    lam = max(ham.one_norm, 1e-12)
    avg_weight = sum(t.locality for t in ham.terms) / L if ham.terms else 1.0

    eps_syn = 0.5 * error_budget
    eps_alg = 0.5 * error_budget

    if method in ("gqsp", "qubitization_qsp"):
        # Walk queries = 2 * d; each walk uses Alias PREP (O(L) Toffolis) + Unary SELECT (L - 1 Toffolis)
        d = estimate_jacobi_anger_degree(lam * abs(evolution_time), eps_alg, max_degree=100000)
        queries = 2 * d
        m_block = max(1, math.ceil(math.log2(max(2, L))))
        anc = m_block + (m_block - 1) + (1 if method == "gqsp" else max(1, math.ceil(math.log2(d + 2))))
        toffolis_per_walk = 3 * L
        toffolis = queries * toffolis_per_walk
        rotations = queries * 2 + L  # GQSP SU(2) rotations + alias keep-prob rotations
        rot_eps = eps_syn / max(1, rotations)
        t_per_rot = max(10, math.ceil(3.02 * math.log2(1.0 / rot_eps)))
        t_total = 4 * toffolis + rotations * t_per_rot
        t_depth = 2 * toffolis + rotations * t_per_rot
        cliffords = int(queries * L * (2.0 * avg_weight + 6.0))
    elif method == "qdrift":
        samples = estimate_qdrift_samples(ham, evolution_time, eps_alg, max_samples=10_000_000)
        queries = samples
        anc = 0
        toffolis = 0
        rotations = samples
        t_per_rot = max(10, math.ceil(3.02 * math.log2(max(2.0, samples / eps_syn))))
        t_total = rotations * t_per_rot
        t_depth = t_total
        cliffords = int(samples * 2.0 * avg_weight)
    else:
        order = 1 if method == "lie_trotter" else suzuki_order
        steps = estimate_trotter_steps(ham, evolution_time, order, eps_alg, max_steps=10_000_000)
        stages = 1 if order == 1 else (2 * (5 ** max(0, order // 2 - 1)))
        queries = steps * stages
        anc = 0
        toffolis = 0
        rotations = queries * L
        t_per_rot = max(10, math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn))))
        t_total = rotations * t_per_rot
        t_depth = max(1, t_total // max(1, n // max(1, int(round(avg_weight)))))
        cliffords = int(rotations * 2.0 * avg_weight)

    total_logical = n + anc
    # Surface code distance d_sc so total logical error across spacetime volume < 0.01
    # p_L(d) ~ 0.1 * (100 * p_phys)^{(d + 1)/2}
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 4 * (15 * phys_per_logical)  # 4 parallel 15-to-1 T factories
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(t_depth * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=L,
        one_norm=lam,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_eigenstate_thermal_resources(
    hamiltonian: PauliHamiltonian | dict[str, Any],
    *,
    state_type: str = "ground_state",
    beta: float = 1.0,
    spectral_gap: float = 0.5,
    initial_overlap: float = 0.25,
    method: str = "qsvt_chebyshev",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Preparing Eigenstates and Thermal States* at arbitrary qubit counts ($50$ to $10{,}000+$ qubits).
    """
    from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
        estimate_adiabatic_steps,
        estimate_gibbs_bessel_degree,
        estimate_oft_gibbs_steps,
        estimate_qpe_ancillas,
        estimate_qsvt_filter_degree,
    )

    ham = PauliHamiltonian.from_any(hamiltonian)
    n = ham.num_qubits
    L = max(1, len(ham.terms))
    lam = max(ham.one_norm, 1e-12)
    avg_weight = sum(t.locality for t in ham.terms) / L if ham.terms else 1.0
    is_thermal = state_type.lower() in ("thermal", "gibbs")
    gamma_ov = max(1e-3, min(1.0, float(initial_overlap)))

    eps_syn = 0.5 * error_budget
    eps_alg = 0.5 * error_budget
    m_block = max(1, math.ceil(math.log2(max(2, L))))

    if method in ("qsvt_chebyshev", "lcu_time_filter"):
        if is_thermal:
            d = estimate_gibbs_bessel_degree(0.5 * lam * abs(beta), eps_alg, max_degree=200_000)
            aa_rounds = max(1, int(math.ceil(math.exp(min(12.0, 0.25 * abs(beta) * min(lam, 10.0))))))
            anc = n + m_block + max(0, m_block - 1) + 1
        else:
            d = estimate_qsvt_filter_degree(lam, spectral_gap, eps_alg, max_degree=500_000)
            aa_rounds = max(1, int(math.ceil(1.0 / gamma_ov)))
            anc = m_block + max(0, m_block - 1) + 1
        queries = 2 * d * (2 * aa_rounds + 1)
        toffolis = queries * (3 * L)
        rotations = queries * 2 + L
        rot_eps = eps_syn / max(1, rotations)
        t_per_rot = max(10, math.ceil(3.02 * math.log2(1.0 / rot_eps)))
        t_total = 4 * toffolis + rotations * t_per_rot
        t_depth = 2 * toffolis + rotations * t_per_rot
        cliffords = int(queries * L * (2.0 * avg_weight + 6.0))
    elif method == "qpe_projection":
        m_pe = estimate_qpe_ancillas(2.0 * lam, spectral_gap, eps_alg, max_ancillas=24)
        aa_rounds = max(1, int(math.ceil(1.0 / gamma_ov)))
        t_max = (1 << m_pe) * math.pi / max(lam, 1e-6)
        d_walk = estimate_jacobi_anger_degree(lam * t_max, eps_alg, max_degree=500_000)
        queries = 2 * d_walk * aa_rounds
        anc = m_pe + m_block + max(0, m_block - 1)
        toffolis = queries * (3 * L)
        rotations = queries * 2 + m_pe * m_pe
        t_per_rot = max(10, math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn))))
        t_total = 4 * toffolis + rotations * t_per_rot
        t_depth = 2 * toffolis + rotations * t_per_rot
        cliffords = int(queries * L * (2.0 * avg_weight + 6.0))
    elif method in ("oft_gibbs_sampler", "thermal_gradient_descent"):
        steps = estimate_oft_gibbs_steps(ham, beta, eps_alg, max_steps=100_000)
        oft_queries_per_step = max(8, int(math.ceil(lam / max(spectral_gap, 0.1) * math.log(2.0 / eps_alg))))
        queries = steps * oft_queries_per_step
        anc = max(2, math.ceil(math.log2(max(4, 2 * n)))) + m_block
        toffolis = queries * (2 * L)
        rotations = steps * n * 4
        t_per_rot = max(10, math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn))))
        t_total = 4 * toffolis + rotations * t_per_rot
        t_depth = 2 * toffolis + rotations * t_per_rot
        cliffords = int(queries * L * (2.0 * avg_weight + 4.0))
    else:
        # Adiabatic / QITE / MPS / Variational zero-block-ancilla families
        _, steps = estimate_adiabatic_steps(ham, spectral_gap, eps_alg, max_steps=500_000)
        queries = steps * 2
        anc = n if is_thermal else 0
        toffolis = 0
        rotations = queries * L
        t_per_rot = max(10, math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn))))
        t_total = rotations * t_per_rot
        t_depth = max(1, t_total // max(1, n // max(1, int(round(avg_weight)))))
        cliffords = int(rotations * 2.0 * avg_weight)

    total_logical = n + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(t_depth * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=L,
        one_norm=lam,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_quantum_chaos_resources(
    hamiltonian: PauliHamiltonian | dict[str, Any],
    evolution_time: float = 1.0,
    *,
    correlation_type: str = "otoc",
    ensemble: str = "infinite_temperature",
    otoc_order: int = 1,
    method: str = "swingle_interferometric",
    suzuki_order: int = 2,
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Quantum Chaos and Dynamical Correlations* at arbitrary scale ($50$ to $10{,}000+$ qubits).
    """
    from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
        estimate_qpe_ancillas,
    )

    ham = PauliHamiltonian.from_any(hamiltonian)
    n = ham.num_qubits
    L = max(1, len(ham.terms))
    lam = max(ham.one_norm, 1e-12)
    avg_weight = sum(t.locality for t in ham.terms) / L if ham.terms else 1.0

    needs_bath = ensemble.lower() not in ("pure_state", "pure")
    bath_q = n if needs_bath else 0
    probe_q = 0 if method == "direct_echo" else 1

    # Number of forward/backward evolution legs per coherent shot
    if method == "swingle_interferometric" or method == "direct_echo":
        legs = 2
    elif method == "tfd_purified_otoc":
        legs = 4  # 2 on system A + 2 on bath B (depth 2 in parallel!)
    elif method == "ldos_qpe":
        m_pe = estimate_qpe_ancillas(2.5 * lam, 0.25 * max(lam, 1.0), error_budget, max_ancillas=20)
        probe_q = m_pe
        legs = 1 << m_pe
    else:
        legs = 2 if correlation_type == "loschmidt_echo" else (4 * max(1, int(otoc_order)))

    eps_syn = 0.5 * error_budget
    eps_alg = 0.5 * error_budget / max(1, legs)

    if method == "gqsp_interferometric":
        d = estimate_jacobi_anger_degree(lam * abs(evolution_time), eps_alg, max_degree=200_000)
        queries = legs * (2 * d)
        m_block = max(1, math.ceil(math.log2(max(2, L))))
        anc = probe_q + bath_q + 2 * (m_block + max(0, m_block - 1) + 1)
        toffolis = queries * (3 * L)
        rotations = queries * 2 + 2 * L
        rot_eps = eps_syn / max(1, rotations)
        t_per_rot = max(10, math.ceil(3.02 * math.log2(1.0 / rot_eps)))
        t_total = 4 * toffolis + rotations * t_per_rot
        t_depth = 2 * toffolis + rotations * t_per_rot
        cliffords = int(queries * L * (2.0 * avg_weight + 6.0) + 2 * n)
    else:
        controlled_overhead = 2 if method in ("dqc1_hadamard_trace", "ldos_qpe", "swap_twirled_otoc") else 1
        steps = estimate_trotter_steps(ham, evolution_time, suzuki_order, eps_alg, max_steps=10_000_000)
        stages = 1 if suzuki_order == 1 else (2 * (5 ** max(0, suzuki_order // 2 - 1)))
        queries = legs * steps * stages
        anc = probe_q + bath_q + (2 * n if method == "swap_twirled_otoc" else 0)
        toffolis = n if (method == "swap_twirled_otoc" and not needs_bath) else 0
        rotations = queries * L * controlled_overhead
        t_per_rot = max(10, math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn))))
        t_total = 4 * toffolis + rotations * t_per_rot
        parallel_factor = 2 if method == "tfd_purified_otoc" else 1
        t_depth = max(1, t_total // max(1, parallel_factor * max(1, n // max(1, int(round(avg_weight))))))
        cliffords = int(rotations * 2.0 * avg_weight + 2 * bath_q + 4)

    total_logical = n + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(t_depth * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=L,
        one_norm=lam,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_knot_invariant_resources(
    num_strands: int = 4,
    num_crossings: int | None = None,
    *,
    level_k: int = 5,
    closure: str = "plat",
    invariant_type: str = "jones",
    homfly_rank_n: int = 3,
    method: str = "ajl_control_free",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Knot Invariants* (`knot_invariants`) scaling to $50$–$10{,}000+$ strands and crossings
    without constructing dense $2^n$ matrices.
    """
    n = max(2, int(num_strands))
    c_cross = max(1, int(num_crossings if num_crossings is not None else 3 * n))
    k = max(3, int(level_k))
    d_loop = 2.0 * math.cos(math.pi / k)
    eps_syn = max(1e-15, 0.5 * float(error_budget))

    if invariant_type == "khovanov_homology" or method in ("khovanov_hodge_qpe", "khovanov_hodge_qsvt"):
        # Cube of resolutions {0,1}^c + Frobenius circle signs V^{\otimes n}
        n_data = c_cross + n
        m_height = max(2, int(math.ceil(math.log2(max(4, c_cross + n)))))
        d_qsvt = max(8, int(math.ceil(2.0 * math.sqrt(c_cross) * math.log(2.0 / max(error_budget, 1e-12)))))
        queries = (1 << 6) if method == "khovanov_hodge_qpe" else (2 * d_qsvt)
        anc = (6 if method == "khovanov_hodge_qpe" else 1) + n_data + m_height
        toffolis = queries * (4 * c_cross)
        rotations = queries * (2 * c_cross + 2)
        pauli_equiv = c_cross * n
        lam_equiv = float(2 * c_cross)
    elif invariant_type == "homfly_pt" or method == "wocjan_yard_homfly":
        rank_r = max(2, int(homfly_rank_n))
        b_step = max(1, int(math.ceil(math.log2(rank_r))))
        n_data = n * b_step
        m_tab = rank_r * max(1, int(math.ceil(math.log2(max(2, k)))))
        anc = 1 + (n_data if closure == "trace" else 0) + m_tab
        queries = c_cross
        toffolis = c_cross * (4 * rank_r * b_step)
        rotations = c_cross * (2 * rank_r) + n_data
        pauli_equiv = c_cross
        lam_equiv = float(d_loop)
    elif method == "fibonacci_anyon_braiding":
        # Compact fusion-tree basis: ceil(n * log2(d)) logical qubits!
        n_data = max(1, int(math.ceil(n * math.log2(max(1.2, d_loop)))))
        anc = 1 + (n_data if closure == "trace" else 0) + max(2, int(math.ceil(math.log2(k))))
        queries = c_cross
        toffolis = c_cross * max(2, 2 * int(math.ceil(math.log2(k))))
        rotations = c_cross * 4 + (n_data if closure == "trace" else 0)
        pauli_equiv = c_cross
        lam_equiv = float(d_loop)
    else:
        # Step-local AJL (`ajl_control_free`, `ajl_step_local`, `dqc1_shor_jordan`)
        n_data = max(1, n - 1)
        m_height = max(1, int(math.ceil(math.log2(max(2, k)))))
        bath_q = (n_data + 1) if method == "dqc1_shor_jordan" else (n_data if closure == "trace" else 0)
        anc = 1 + bath_q + m_height
        queries = c_cross
        ctrl_mult = 1 if method == "ajl_control_free" else 2
        toffolis = c_cross * ctrl_mult * (2 * m_height) + (n_data if closure == "trace" else 0)
        rotations = c_cross * ctrl_mult * 2 + (2 * n_data if closure == "trace" else 1)
        pauli_equiv = c_cross
        lam_equiv = float(d_loop)

    t_per_rot = max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    parallel_braid_layers = max(1, n // 3)
    t_depth = max(1, (2 * toffolis + rotations * t_per_rot) // parallel_braid_layers)
    cliffords = int(4 * toffolis + 3 * rotations + 2 * n_data)

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(t_depth * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )








def estimate_three_manifold_resources(
    genus: int = 2,
    num_twists_or_crossings: int | None = None,
    *,
    level_r: int = 5,
    presentation: str = "heegaard",
    invariant_type: str = "turaev_viro",
    modular_category: str = "su2_k",
    num_link_components: int = 4,
    method: str = "ajkr_heegaard_concise",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Three-Manifold Invariants* (`three_manifold_invariants`) scaling analytically to
    genus $g = 50$–$10{,}000+$ Heegaard splittings and surgery presentations without dense matrices!
    """
    g = max(1, int(genus))
    r = max(3, int(level_r))
    n_ops = max(1, int(num_twists_or_crossings if num_twists_or_crossings is not None else (3 * g)))
    cat = "fibonacci" if method == "fibonacci_heegaard_compact" else modular_category.lower().strip()
    is_fib = cat in ("fibonacci", "fib", "so3")
    d_tot = math.sqrt(0.5 * (5.0 + math.sqrt(5.0))) if is_fib else (math.sqrt(r / 2.0) / math.sin(math.pi / r))
    eps_syn = max(1e-15, 0.5 * float(error_budget))

    # Asymptotic Verlinde qubit count log2(dim H(Sigma_g)) without overflow!
    if is_fib:
        log2_verlinde = 1.0 if g == 1 else (g - 1) * math.log2(0.5 * (5.0 + math.sqrt(5.0)))
        b_edge = 1
    else:
        log2_verlinde = math.log2(max(2, r - 1)) if g == 1 else (1.0 + 2.0 * (g - 1) * math.log2(max(1.5, d_tot)))
        b_edge = max(1, int(math.ceil(math.log2(max(2, r - 1)))))

    if invariant_type == "cohomology_betti" or method in ("manifold_hodge_qsvt", "manifold_hodge_qpe"):
        n_data = max(2, int(math.ceil(math.log2(max(4, 3 * g + 2)))))
        d_qsvt = max(8, int(math.ceil(2.0 * math.sqrt(g) * math.log(2.0 / max(error_budget, 1e-12)))))
        queries = (1 << 6) if method == "manifold_hodge_qpe" else (2 * d_qsvt)
        anc = (6 if method == "manifold_hodge_qpe" else 1) + n_data + b_edge
        toffolis = queries * (4 * g)
        rotations = queries * (2 * g + 2)
    elif presentation == "surgery" or method == "gmr_surgery_spin_network":
        l_comp = max(1, int(num_link_components))
        n_strands = max(2, l_comp + g)
        n_data = (l_comp + n_strands) * b_edge
        anc = 1 + n_data + 2 * b_edge  # probe + purification bath + 6j recoupling scratch
        queries = n_ops
        toffolis = n_ops * (6 * b_edge * b_edge) + l_comp * b_edge
        rotations = n_ops * (2 * (r - 1)) + l_comp * 2
    elif presentation == "mapping_torus" or method == "dqc1_mapping_torus":
        n_data = max(1, int(math.ceil(log2_verlinde)))
        anc = 1 + n_data + 2 * b_edge  # DQC1 probe + maximally mixed Bell bath + local F-move workspace
        queries = n_ops
        toffolis = n_ops * (8 * b_edge * b_edge)
        rotations = n_ops * (4 * b_edge)
    else:
        # Heegaard splitting (`ajkr_heegaard_concise`, `fibonacci_heegaard_compact`, `heegaard_hadamard_wrt`, `heegaard_swap_turaev_viro`)
        n_data = max(1, int(math.ceil(log2_verlinde)))
        if method == "heegaard_swap_turaev_viro":
            anc = 1 + n_data + 2 * b_edge
            ctrl_mult = 1
            swap_toffolis = n_data
        else:
            anc = 1 + 2 * b_edge
            ctrl_mult = 1 if method in ("ajkr_heegaard_concise", "fibonacci_heegaard_compact") else 2
            swap_toffolis = 0
        queries = n_ops
        # Local F-move + diagonal twist along Lickorish handle acts on O(b_edge) spine qubits!
        toffolis = n_ops * ctrl_mult * (4 * b_edge * b_edge) + swap_toffolis
        rotations = n_ops * ctrl_mult * (2 * b_edge)

    t_per_rot = max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    parallel_handles = max(1, g // 2)
    t_depth = max(1, (2 * toffolis + rotations * t_per_rot) // parallel_handles)
    cliffords = int(4 * toffolis + 3 * rotations + 2 * n_data)

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(t_depth * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=n_ops,
        one_norm=float(d_tot),
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_partition_function_resources(
    hamiltonian_or_spec: Any = None,
    *,
    num_spins: int = 100,
    num_edges: int | None = None,
    treewidth: int | None = None,
    beta: float = 1.0,
    markov_gap: float = 0.05,
    model_type: str = "quantum_gibbs",
    potts_q: int = 3,
    prime_q: int = 65537,
    method: str = "qsvt_gibbs_trace",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Partition Functions* (`partition_functions`) scaling analytically to $50$–$10{,}000+$
    spins/qubits (or exponentially large primes $Q$ in Gauss-sum Potts) without dense matrices!
    """
    from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
        estimate_gibbs_bessel_degree,
    )

    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))

    # Extract scale parameters without instantiating 2^n matrices
    if hamiltonian_or_spec is not None and not (
        isinstance(hamiltonian_or_spec, dict) and ("num_spins" in hamiltonian_or_spec or "num_edges" in hamiltonian_or_spec)
    ):
        ham = PauliHamiltonian.from_any(hamiltonian_or_spec)
        n = ham.num_qubits
        L = max(1, len(ham.terms))
        lam = max(ham.one_norm, 1e-12)
        e_cnt = max(n, L)
    else:
        spec_d = hamiltonian_or_spec if isinstance(hamiltonian_or_spec, dict) else {}
        n = max(2, int(spec_d.get("num_spins", num_spins)))
        e_cnt = max(1, int(spec_d.get("num_edges", num_edges if num_edges is not None else 2 * n)))
        L = e_cnt + n
        lam = float(e_cnt + 0.5 * n)

    if model_type == "iccc_gauss_potts" or method == "gauss_sum_iccc_potts":
        q_p = max(3, int(prime_q))
        m_q = max(2, int(math.ceil(math.log2(q_p))))
        n_data = m_q
        anc = 1 + m_q  # probe + modular squaring scratch register
        queries = 1
        toffolis = 4 * m_q * m_q  # reversible modular squaring x^2 mod Q
        rotations = 2 * m_q
        L = m_q
        lam = math.sqrt(float(q_p))
        parallel_factor = 1
    elif method in ("iqp_complex_ising", "vdn_cluster_spin"):
        n_data = n
        anc = 1
        queries = 1
        toffolis = 0
        # vdn_cluster_spin runs edge evolutions uncontrolled (1 rotation/edge vs 2 in controlled IQP!)
        if method == "vdn_cluster_spin":
            rotations = e_cnt + n + 2 * n  # edge RZs + field RZs + CH decompositions
            cliffords_extra = 2 * e_cnt + 2 * n
        else:
            rotations = 2 * (e_cnt + n)
            cliffords_extra = 4 * e_cnt + 2 * n
        _ = cliffords_extra
        parallel_factor = max(1, n // 4)
    elif method == "tensor_network_contraction":
        tw = max(2, int(treewidth if treewidth is not None else min(n, max(2, int(math.ceil(math.sqrt(n)))))))
        b_spin = max(1, int(math.ceil(math.log2(max(2, potts_q))))) if model_type == "potts_tutte" else 1
        n_data = tw * b_spin
        anc = 1 + 2 * b_spin  # probe + step isometric dilation ancillas
        queries = n
        toffolis = n * (4 * b_spin * b_spin)
        rotations = e_cnt * (2 * b_spin) + n * 2
        parallel_factor = 1
    elif method == "tutte_potts_tl":
        b_spin = max(1, int(math.ceil(math.log2(max(2, potts_q)))))
        n_data = n * b_spin
        anc = 2  # probe + sub-unitary edge-weight dilation ancilla
        queries = e_cnt
        toffolis = e_cnt * (2 * b_spin)
        rotations = e_cnt * 2 + n * b_spin
        parallel_factor = max(1, n // 4)
    elif method == "qwgt_ising_code":
        n_data = n
        anc = 1
        queries = 1
        toffolis = n
        rotations = 2 * n
        parallel_factor = 1
    elif method in ("quantum_walk_mcmc", "qae_chebyshev_mcmc"):
        # Cornelissen-Hamoudi [471] / Montanaro [265] / WCAN [122]:
        # O(sqrt(n)) Chebyshev stages * O(1/sqrt(delta)) Szegedy walk steps * O(1/eps_stage) QAE queries!
        ell_stages = max(1, int(math.ceil(math.sqrt(2.0 * n * math.log(2.0)))))
        walk_steps = max(1, int(math.ceil(1.0 / math.sqrt(max(1e-6, markov_gap)))))
        qae_calls = max(8, int(math.ceil(1.0 / max(1e-4, min(0.1, math.sqrt(eps_alg))))))
        queries = ell_stages * walk_steps * qae_calls
        m_qae = max(4, int(math.ceil(math.log2(qae_calls))))
        n_data = n
        anc = 1 + m_qae + max(2, int(math.ceil(math.log2(max(4, n)))))  # probe + QAE phase + Szegedy coin
        toffolis = queries * (2 * max(2, int(math.ceil(math.log2(max(4, n))))))
        rotations = queries * 4
        parallel_factor = 1
    elif method == "dqc1_fourier_trace":
        tau = max(0.1, abs(beta) * min(lam, 50.0))
        k_modes = max(4, int(math.ceil(2.5 + 0.85 * tau + 0.5 * math.log10(1.0 / eps_alg))))
        t_max = 0.5 * math.pi * k_modes / max(lam, 1.0)
        steps = estimate_trotter_steps(
            PauliHamiltonian.from_pauli_strings({"Z": 1.0}) if L > 500 else PauliHamiltonian.from_sparse_terms(n, [("Z", [0], lam)]),
            t_max,
            2,
            eps_alg,
            max_steps=1_000_000,
        )
        m_lcu = max(2, int(math.ceil(math.log2(2 * k_modes + 1))))
        n_data = n
        anc = 1 + n + m_lcu  # DQC1 probe + maximally mixed Bell bath + LCU mode register
        queries = (2 * k_modes + 1) * max(1, steps)
        toffolis = (2 * k_modes + 1) * (2 * m_lcu)
        rotations = queries * L
        parallel_factor = max(1, n // 3)
    else:
        # `qsvt_gibbs_trace` / `poulin_wocjan_telescoping`
        ell = max(2, int(math.ceil(math.sqrt(2.0 * n)))) if method == "poulin_wocjan_telescoping" else 1
        eff_tau = (0.5 * abs(beta) * lam) / ell
        d = estimate_gibbs_bessel_degree(min(eff_tau, 5000.0), eps_alg, max_degree=250_000)
        if eff_tau > 5000.0:
            d = int(math.ceil(eff_tau + 3.0 * math.sqrt(eff_tau * math.log(2.0 / eps_alg))))
        queries = 2 * d * ell
        m_block = max(1, int(math.ceil(math.log2(max(2, L)))))
        n_data = n
        anc = 1 + n + m_block + max(0, m_block - 1) + 1  # probe + TFD bath + block + unary + GQSP
        toffolis = queries * (3 * L)
        rotations = queries * 2 + L
        parallel_factor = 1

    t_per_rot = max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 2 * n_data)

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(t_depth * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=L,
        one_norm=float(lam),
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_weight_enumerator_resources(
    code_length_n: Any = 100,
    code_dimension_k: int | None = None,
    *,
    quadratic_density: float = 0.25,
    field_q: int = 2,
    extension_k: int = 64,
    enumerator_type: str = "qwgt",
    method: str = "qwgt_control_free_clifford",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Weight Enumerators* (`weight_enumerators`) scaling analytically to $50$–$10{,}000+$
    code bits / physical qubits or $q^k$-length cyclic codes without dense $2^n$ matrices!
    """
    if not isinstance(code_length_n, (int, float)):
        from tqg.algorithms.approximation_simulation.weight_enumerators.spec import (
            resolve_weight_enumerator_specification,
        )

        res_spec = resolve_weight_enumerator_specification(
            code_length_n,
            enumerator_type=None if enumerator_type == "qwgt" else enumerator_type,
            field_q=field_q,
            extension_k=extension_k,
        )
        n = max(2, int(res_spec.get("num_qubits", res_spec.get("code_length_n", 100))))
        k_spec = int(res_spec.get("num_logical_qubits", res_spec.get("code_dimension_k", n // 2)))
        k = max(0, min(n, int(code_dimension_k if code_dimension_k is not None else k_spec)))
        if enumerator_type == "qwgt" and "enumerator_type" in res_spec:
            enumerator_type = str(res_spec["enumerator_type"])
        if "field_q" in res_spec:
            field_q = int(res_spec["field_q"])
        if "extension_k" in res_spec:
            extension_k = int(res_spec["extension_k"])
    else:
        n = max(2, int(code_length_n))
        k = max(0, min(n, int(code_dimension_k if code_dimension_k is not None else (n // 2))))
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))

    if enumerator_type == "cyclic_coset" or method == "geraci_van_bussel_cyclic_gauss":
        q_f = max(2, int(field_q))
        k_ext = max(2, int(extension_k))
        m_bits = max(2, int(math.ceil(k_ext * math.log2(q_f))))
        n_data = m_bits
        anc = 1 + 2 * m_bits  # probe + finite-field exponentiation & trace workspace
        queries = 1
        toffolis = 6 * m_bits * m_bits
        rotations = 2 * m_bits
        pauli_equiv = m_bits
        lam_equiv = float(2.0 ** (0.5 * m_bits))
        parallel_factor = 1
    elif method == "transversal_bell_shadow":
        # Pure-Clifford 2-copy transversal Bell measurement: 0 Toffolis, 0 arbitrary rotations!
        n_data = 2 * n
        anc = 2 * k
        queries = 2
        toffolis = 0
        rotations = 0
        pauli_equiv = n - k
        lam_equiv = float(n)
        parallel_factor = max(1, n // 2)
    elif method == "parallel_swap_shor_laflamme":
        # n CSWAPs (1 Toffoli each) + n SWAP ancillas
        n_data = 2 * n
        anc = n + 2 * k
        queries = 2
        toffolis = n
        rotations = 0
        pauli_equiv = n
        lam_equiv = float(n)
        parallel_factor = max(1, n // 2)
    elif method == "dqc1_knill_laflamme_trace":
        r_rank = max(1, n - k)
        n_data = r_rank
        anc = 1 + r_rank  # DQC1 probe + maximally mixed Bell purification bath
        queries = n
        toffolis = 0
        rotations = 2 * n  # 1 controlled Pauli rotation (2 RZs) per step m = 1..n
        pauli_equiv = n
        lam_equiv = float(n)
        parallel_factor = 1
    elif method == "knill_laflamme_pauli_network":
        n_data = n
        anc = 1
        queries = n
        toffolis = 0
        rotations = 2 * n
        pauli_equiv = n
        lam_equiv = float(n)
        parallel_factor = 1
    elif method == "macwilliams_dual_interferometer":
        k_dual = n - k
        n_data = n
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 2 * k_dual + 2 * n  # k_dual CHs + n CRYs
        pauli_equiv = k_dual
        lam_equiv = float(n)
        parallel_factor = max(1, n // 4)
    elif method == "qwgt_control_free_clifford":
        # Vacuum-anchored: CNOT fanout & quadratic CZs run UNCONTROLLED (0 Toffolis, only k CHs + n CRYs)!
        n_data = n
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 2 * k + 2 * n
        pauli_equiv = int(max(n, k * (n - k) * 0.5 + quadratic_density * n * (n - 1) * 0.5))
        lam_equiv = float(n)
        parallel_factor = max(1, n // 4)
    elif method == "qwgt_clifford_interferometer":
        # Controlled W_QWGT: controlling O(k(n-k) + rho n^2) 2-qubit CNOT/CZ gates requires Toffolis/CCZs!
        n_data = n
        anc = 1
        queries = 1
        ctrl_2q = int(max(n, 0.5 * k * max(1, n - k) + 0.5 * quadratic_density * n * (n - 1)))
        toffolis = ctrl_2q
        rotations = 2 * k + 2 * n
        pauli_equiv = ctrl_2q
        lam_equiv = float(n)
        parallel_factor = 1
    elif method == "fourier_weight_spectrum_qpe":
        m_wt = max(2, int(math.ceil(math.log2(n + 1))))
        n_data = n
        anc = m_wt
        queries = m_wt
        toffolis = 0
        rotations = 2 * n * m_wt + m_wt * (m_wt - 1)
        pauli_equiv = n * m_wt
        lam_equiv = float(n)
        parallel_factor = max(1, n // 4)
    elif method == "qae_weight_enumerator":
        qae_calls = max(8, int(math.ceil(math.pi / max(1e-4, min(0.1, eps_alg)))))
        m_qae = max(4, int(math.ceil(math.log2(qae_calls))))
        n_data = n
        anc = 1 + m_qae + 1 + max(1, n - 1)  # probe + QAE phase + good flag + multi-controlled Z ladder
        queries = qae_calls
        toffolis = qae_calls * (2 * n)
        rotations = qae_calls * (2 * n)
        pauli_equiv = n
        lam_equiv = float(n)
        parallel_factor = 1
    else:
        # `graph_cycle_ising_enumerator` compresses m_edges = n down to |V| ~ sqrt(2*n) or n/2 vertex spins!
        n_verts = max(2, min(n, int(math.ceil(0.5 * n))))
        n_data = n_verts
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 2 * n_verts + n
        pauli_equiv = n
        lam_equiv = float(n)
        parallel_factor = max(1, n_verts // 3)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + max(2 * n_data, k * max(1, n - k)))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 0 if t_total == 0 else 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(max(d_sc, t_depth * d_sc) * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )








def estimate_matrix_powers_resources(
    matrix_or_qubits: Any = 100,
    *,
    power: int = 50,
    max_sparsity: int | None = None,
    norm_bound: float | None = None,
    problem_type: str = "diagonal_element",
    method: str = "chebyshev_qsvt_walk",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Matrix Powers* (`matrix_powers`) scaling analytically to $n = 50$–$10{,}000+$ qubits
    ($N = 2^{10{,}000}$ sparse matrix dimension!) without allocating dense matrices!
    """
    from tqg.algorithms.approximation_simulation.matrix_powers.spec import (
        estimate_chebyshev_monomial_degree,
        resolve_matrix_powers_specification,
    )

    if isinstance(matrix_or_qubits, (int, float)):
        n = max(1, int(matrix_or_qubits))
        s = max(1, int(max_sparsity if max_sparsity is not None else n))
        b_norm = float(norm_bound if norm_bound is not None else float(s))
    else:
        spec = resolve_matrix_powers_specification(
            matrix_or_qubits,
            problem_type=problem_type,
            norm_bound=norm_bound,
        )
        n = max(1, int(spec["num_qubits"]))
        s = max(1, int(max_sparsity if max_sparsity is not None else spec["max_row_sparsity"]))
        b_norm = float(spec["spectral_norm_bound"])
        if problem_type == "diagonal_element" and "problem_type" in spec:
            problem_type = str(spec["problem_type"])

    m = max(1, int(power))
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))
    m_block = max(1, int(math.ceil(math.log2(max(2, s)))))
    d_cheb = estimate_chebyshev_monomial_degree(m, eps_alg)
    bath_anc = n if (problem_type == "normalized_trace" or method == "dqc1_schatten_trace") else 0

    if method == "janzing_wocjan_qpe":
        # Janzing & Wocjan [Zoo #60]: r = O(log(m / eps_alg)) QPE bits with 2^r sparse simulation queries!
        r_qpe = max(4, int(math.ceil(math.log2(max(8.0, 2.0 * math.pi * m / max(eps_alg, 1e-12))))))
        n_data = n
        anc = r_qpe + m_block + bath_anc + (0 if problem_type in ("diagonal_element", "normalized_trace") else 1)
        queries = (1 << min(r_qpe, 40)) * max(1, int(math.ceil(s)))
        toffolis = queries * (4 * n)
        rotations = queries * 2 + r_qpe * (r_qpe - 1)
        parallel_factor = 1
    elif method == "block_encoding_power_interferometer":
        # Direct m-fold sequential block-encoding: linear O(m) queries & m * m_block ancillas
        n_data = n
        anc = (0 if problem_type == "state_action" else 1) + m * m_block + bath_anc
        queries = m
        toffolis = m * (4 * s * max(1, m_block))
        rotations = m * (2 * s)
        parallel_factor = 1
    elif method == "qae_matrix_power":
        qae_calls = max(8, int(math.ceil(math.pi / max(1e-6, min(0.1, eps_alg)))))
        r_qae = max(4, int(math.ceil(math.log2(qae_calls))))
        n_data = n
        anc = 1 + r_qae + m_block + 2 + bath_anc
        queries = 2 * max(1, d_cheb) * qae_calls
        toffolis = queries * (3 * s + n)
        rotations = queries * 2
        parallel_factor = 1
    elif method == "jordan_wielandt_svd_power":
        n_data = n + 1  # +1 chiral dilation qubit
        anc = (0 if problem_type == "state_action" else 1) + m_block + max(0, m_block - 1) + 1
        queries = max(1, 2 * d_cheb)
        toffolis = queries * (4 * s + 2 * m_block)
        rotations = queries * 3 + 2 * s
        parallel_factor = 1
    elif method == "fourier_cauchy_lcu":
        k_pts = max(3, m + 2)
        m_lcu = max(1, int(math.ceil(math.log2(k_pts))))
        n_data = n
        anc = 1 + m_lcu + m_block + bath_anc
        queries = k_pts * max(2, int(math.ceil(math.sqrt(s))))
        toffolis = queries * (3 * s)
        rotations = queries * (2 * s)
        parallel_factor = 1
    else:
        # `chebyshev_qsvt_walk`, `szegedy_random_walk_power`, `exact_chebyshev_walk_lcu`, `cfree_prep_pauli_lcu`, `dqc1_schatten_trace`:
        # Quadratically accelerated O(sqrt(m log(1/eps))) walk queries on n + m_block + 1 qubits!
        n_data = n
        extra_lcu = max(1, int(math.ceil(math.log2(max(2, d_cheb // 2 + 1))))) if method == "exact_chebyshev_walk_lcu" else 1
        anc = (0 if problem_type == "state_action" else 1) + m_block + max(0, m_block - 1) + extra_lcu + bath_anc
        queries = max(1, 2 * d_cheb)
        # Sparse row-oracle / unary-iteration walk step uses O(s * n) or O(s * log s) Toffolis
        cfree_saving = 0.75 if method in ("cfree_prep_pauli_lcu", "dqc1_schatten_trace") else 1.0
        toffolis = max(1, int(round(cfree_saving * queries * (2 * s * max(1, m_block) + 2 * n))))
        rotations = max(2, int(round(cfree_saving * (queries * 3 + 2 * s))))
        parallel_factor = 1

    t_per_rot = max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 2 * n_data)

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(max(d_sc, t_depth * d_sc) * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=s,
        one_norm=b_norm,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_string_rewriting_resources(
    system_or_length: Any = 100,
    *,
    steps: int = 50,
    alphabet_size: int | None = None,
    num_rules: int | None = None,
    rule_locality_k: int = 2,
    problem_type: str = "path_difference",
    method: str = "chebyshev_qsvt_rewriting",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *String Rewriting* (`string_rewriting`), scaling analytically to $L = 50$–$10{,}000+$
    character strings ($|\\Sigma|^L$ states!) without dense matrices!
    """
    from tqg.algorithms.approximation_simulation.string_rewriting.spec import (
        estimate_chebyshev_rewriting_degree,
        resolve_string_rewriting_specification,
    )

    if isinstance(system_or_length, (int, float)):
        L = max(2, int(system_or_length))
        sigma = max(2, int(alphabet_size if alphabet_size is not None else 2))
        q_sym = max(1, int(math.ceil(math.log2(sigma))))
        n_sys = L * q_sym
        r_cnt = max(1, int(num_rules if num_rules is not None else 2))
        k_loc = max(1, int(rule_locality_k))
    else:
        res_spec = resolve_string_rewriting_specification(system_or_length, problem_type=problem_type)
        L = max(1, int(res_spec["string_length_l"]))
        sigma = max(2, int(alphabet_size if alphabet_size is not None else res_spec["alphabet_size"]))
        q_sym = max(1, int(res_spec["qubits_per_symbol"]))
        n_sys = max(2, int(res_spec["num_system_qubits"]))
        r_cnt = max(1, int(num_rules if num_rules is not None else len(res_spec.get("rules", [(0, 0)]))))
        k_loc = max(1, int(res_spec.get("max_rule_locality_k", rule_locality_k)))
        if problem_type == "path_difference" and "problem_type" in res_spec:
            problem_type = str(res_spec["problem_type"])

    m = max(1, int(steps))
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))

    # Local Pauli terms for L windows of k_loc * q_sym qubits:
    pauli_terms_est = max(4, L * r_cnt * min(64, 4 ** min(3, k_loc * q_sym)) // 2)
    alpha_norm = float(max(1.0, 2.0 * L * r_cnt))
    m_block = max(2, int(math.ceil(math.log2(pauli_terms_est))))
    d_cheb = estimate_chebyshev_rewriting_degree(m, eps_alg)
    bath_extra = n_sys if (problem_type == "closed_loop_trace" or method == "dqc1_closed_derivation_trace") else 0

    if method in ("chebyshev_qsvt_rewriting", "random_walk_mixing_rewriting"):
        n_data = n_sys
        # 1 probe + m_block PREP ancillas + (m_block - 1) unary work + 1 GQSP ancilla (+ bath if DQC1 trace)
        anc = 1 + 2 * m_block + bath_extra
        queries = max(1, d_cheb)
        toffolis = queries * (4 * max(1, pauli_terms_est - 1) + 2 * m_block)
        rotations = queries * (2 * pauli_terms_est + 3) + 2  # + zero-Toffoli endpoint CH!
        parallel_factor = 1
    elif method == "jordan_wielandt_semi_thue":
        q_clk = max(1, int(math.ceil(math.log2(m + 1))))
        n_data = n_sys + q_clk
        anc = 1 + 2 * (m_block + q_clk)
        queries = m
        toffolis = queries * (4 * pauli_terms_est + 2 * (m_block + q_clk))
        rotations = queries * (2 * pauli_terms_est + 3) + 2
        parallel_factor = 1
    elif method == "janzing_wocjan_qpe":
        r_qpe = max(5, int(math.ceil(math.log2(max(32.0, 2.0 * math.pi * m / max(eps_alg, 1e-4))))))
        n_data = n_sys
        anc = 1 + r_qpe + bath_extra
        queries = (1 << min(r_qpe, 22)) - 1
        trot_per_unit = max(2, int(math.ceil(alpha_norm / max(0.05, math.sqrt(eps_alg)))))
        toffolis = 0
        rotations = min(10**9, queries * trot_per_unit * pauli_terms_est) + r_qpe * (r_qpe - 1) // 2
        parallel_factor = max(1, L // max(2, k_loc))
    elif method == "local_rule_brickwork_trotter":
        n_data = n_sys
        m_stencil = max(1, int(math.ceil(math.log2(m + 1))))
        anc = 1 + m_stencil
        queries = m + 1
        trot_steps = max(2, int(math.ceil(alpha_norm / max(0.05, math.sqrt(eps_alg)))))
        toffolis = queries * trot_steps * m_stencil
        rotations = queries * trot_steps * pauli_terms_est + 2 * (1 << m_stencil)
        parallel_factor = max(1, L // max(2, k_loc))
    elif method == "sequential_rule_block_encoding":
        n_data = n_sys
        anc = 1 + m * m_block
        queries = m
        toffolis = m * (4 * max(1, pauli_terms_est - 1))
        rotations = m * (2 * (1 << min(m_block, 14))) + 2
        parallel_factor = 1
    elif method == "qae_rewriting_amplitude":
        qae_calls = max(8, int(math.ceil(math.pi / max(1e-4, min(0.1, eps_alg)))))
        r_qae = max(4, int(math.ceil(math.log2(qae_calls))))
        n_data = n_sys
        anc = r_qae + 1 + 2 * m_block
        queries = qae_calls * max(1, d_cheb)
        toffolis = queries * (4 * pauli_terms_est + 2 * n_sys)
        rotations = queries * (2 * pauli_terms_est + 4)
        parallel_factor = 1
    elif method == "cfg_pda_configuration_walk":
        n_data = n_sys
        anc = 1 + max(2, int(math.ceil(math.log2(max(4, L)))))
        queries = L
        toffolis = 2 * n_sys * max(1, int(math.ceil(math.log2(max(2, L)))))
        rotations = 2 * n_sys + 2
        parallel_factor = 1
    else:
        # `cfree_pauli_rewriting_lcu` or `dqc1_closed_derivation_trace`
        n_data = n_sys
        m_pow = min(20, m * m_block)
        anc = 1 + m_pow + bath_extra
        queries = m
        toffolis = 4 * (1 << min(m_pow, 14))
        rotations = 2 * (1 << min(m_pow, 14)) + 2
        parallel_factor = 1

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 3 * n_data)

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(max(d_sc, t_depth * d_sc) * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_terms_est,
        one_norm=alpha_norm,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_probabilistic_sampling_resources(
    instance_or_qubits: Any = 100,
    *,
    distribution_type: str | None = None,
    num_modes: int | None = None,
    num_bosons: int | None = None,
    circuit_depth: int | None = None,
    dimension_d: int | None = None,
    bits_per_dim: int | None = None,
    condition_number_kappa: float | None = None,
    method: str = "iqp_degree2_ising",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Probabilistic Sampling* (`probabilistic_sampling`), scaling analytically to
    $n = 50$–$10{,}000+$ qubits / optical modes / convex dimensions without dense statevectors!
    """
    from tqg.algorithms.approximation_simulation.probabilistic_sampling.spec import (
        resolve_probabilistic_sampling_specification,
    )

    if isinstance(instance_or_qubits, (int, float)):
        n_sys = max(2, int(instance_or_qubits))
        dt = str(distribution_type or "iqp_ising").lower()
        m_modes = int(num_modes or max(4, n_sys * 2))
        n_bos = int(num_bosons or max(2, int(math.isqrt(m_modes))))
        d_circ = int(circuit_depth or 20)
        d_dim = int(dimension_d or max(1, n_sys // 10))
        b_dim = int(bits_per_dim or max(2, n_sys // max(1, d_dim)))
        kappa = float(condition_number_kappa or 4.0)
        n_comm_gates = max(n_sys, int(n_sys * math.ceil(math.log2(max(2, n_sys)))))
    else:
        spec = resolve_probabilistic_sampling_specification(
            instance_or_qubits,
            distribution_type=distribution_type,
            num_modes=num_modes,
            num_bosons=num_bosons,
            circuit_depth=circuit_depth,
            dimension_d=dimension_d,
            bits_per_dim=bits_per_dim,
        )
        dt = str(spec["distribution_type"])
        n_sys = max(2, int(spec["num_qubits"]))
        m_modes = int(spec.get("num_modes", max(4, n_sys)))
        n_bos = int(spec.get("num_bosons", max(2, n_sys // 2)))
        d_circ = int(spec.get("circuit_depth", 12))
        d_dim = int(spec.get("dimension_d", max(1, n_sys // 4)))
        b_dim = int(spec.get("bits_per_dim", max(2, n_sys // max(1, d_dim))))
        kappa = float(spec.get("condition_number_kappa", condition_number_kappa or 4.0))
        if dt == "iqp_x_program" and "x_program_matrix" in spec:
            n_comm_gates = int(spec["x_program_matrix"].shape[0])
        else:
            n_comm_gates = int(spec.get("num_ising_edges", max(n_sys, n_sys * 2)))

    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))

    if method in ("boson_sampling_fock", "permanent_interferometer") or dt == "boson_sampling":
        # Moylett-Linden-Turner [2017] / Aaronson-Arkhipov [Zoo #473]: N * ceil(log2 m) qubits
        q_per = max(1, int(math.ceil(math.log2(max(2, m_modes)))))
        n_data = n_bos * q_per
        is_perm = method == "permanent_interferometer"
        anc = (1 + q_per) if is_perm else q_per
        bs_count = (m_modes * (m_modes - 1)) // 2
        queries = n_bos
        toffolis = n_bos * bs_count * max(1, q_per - 1) * (2 if is_perm else 1)
        rotations = n_bos * (2 * bs_count + m_modes)
        pauli_equiv = bs_count
        lam_equiv = float(n_bos)
        parallel_factor = max(1, n_bos)
    elif method in ("log_concave_grover_rudolph", "quantum_mala_walk", "log_concave_partition_qae") or dt == "log_concave":
        # Childs, Li, Liu, Wang & Zhang [Zoo #475, arXiv:2210.06539]
        n_data = d_dim * b_dim
        if method == "log_concave_partition_qae":
            q_calls = max(4, int(math.ceil(math.sqrt(kappa) * (d_dim**1.5) / max(1e-4, min(0.1, eps_alg)))))
            anc = 2 + max(4, int(math.ceil(math.log2(q_calls)))) + b_dim
            queries = q_calls
            toffolis = q_calls * (4 * n_data)
            rotations = q_calls * (2 * d_dim)
            parallel_factor = 1
        elif method == "quantum_mala_walk":
            q_calls = max(2, int(math.ceil(math.sqrt(kappa) * d_dim * math.log2(max(4.0, kappa * d_dim)))))
            anc = b_dim + 2
            queries = q_calls
            toffolis = q_calls * (3 * n_data)
            rotations = q_calls * (2 * d_dim + 2)
            parallel_factor = 1
        else:
            # Separable / conditional marginal Grover-Rudolph tree
            anc = max(0, b_dim - 1)
            queries = d_dim
            toffolis = d_dim * max(1, (1 << min(b_dim, 12)) - 2)
            rotations = d_dim * ((1 << min(b_dim, 12)) - 1)
            parallel_factor = max(1, d_dim)
        pauli_equiv = d_dim
        lam_equiv = float(kappa * d_dim)
    elif method in ("forrelation_fourier_sampling", "forrelation_driving_interferometer") or dt == "forrelation":
        n_data = n_sys
        anc = 1 if method == "forrelation_driving_interferometer" else 0
        queries = 2
        toffolis = n_sys if anc == 1 else 0
        rotations = 0
        pauli_equiv = max(1, n_sys // 2)
        lam_equiv = 1.0
        parallel_factor = max(1, n_sys // 2)
    elif method == "random_circuit_sampling" or dt == "random_circuit":
        # Boixo et al. [2018]: brickwork of H, RX(pi/2), RY(pi/2), T, CZ -> T gates come directly from ~1/3 of 1Q gates!
        n_data = n_sys
        anc = 0
        queries = d_circ
        toffolis = 0
        rotations = 0
        t_direct = max(1, (n_sys * max(1, d_circ - 1)) // 3)
        t_depth = max(1, d_circ // 3)
        cliffords = int(n_sys * d_circ + (n_sys // 2) * d_circ)
        total_logical = n_data
        suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
        target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
        d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
        d_sc = max(7, int(math.ceil(d_raw)))
        if d_sc % 2 == 0:
            d_sc += 1
        phys_per_logical = 2 * (d_sc**2)
        magic_factory_qubits = 4 * (15 * phys_per_logical)
        phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
        return FaultTolerantResourceReport(
            method=method,
            logical_data_qubits=n_data,
            logical_ancilla_qubits=0,
            total_logical_qubits=total_logical,
            pauli_terms=n_sys * d_circ,
            one_norm=float(n_sys),
            query_or_step_count=queries,
            toffoli_gates=0,
            arbitrary_rotations=0,
            t_gates_total=t_direct,
            t_depth=t_depth,
            clifford_gates_est=cliffords,
            surface_code_distance=d_sc,
            physical_qubits_est=phys_total,
            estimated_runtime_seconds=float(max(d_sc, t_depth * d_sc) * cycle_time_seconds),
        )
    else:
        # `iqp_x_program`, `iqp_degree2_ising`, `iqp_amplitude_interferometer` [Shepherd & Bremner, Zoo #474]:
        # Notice theta = pi/8 corresponds to RZ(-pi/4) = T^\dagger (1 single T gate per commuting term when non-controlled)!
        n_data = n_sys
        anc = 1 if method == "iqp_amplitude_interferometer" else 0
        queries = 1
        toffolis = 0
        rotations = (2 if anc == 1 else 1) * (n_comm_gates + n_sys)
        pauli_equiv = n_comm_gates
        lam_equiv = float(n_comm_gates)
        parallel_factor = max(1, n_sys // 3)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 3 * n_data)

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 0 if t_total == 0 else 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(max(d_sc, t_depth * d_sc) * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )








def estimate_zeta_function_resources(
    curve_or_field_p: Any = 65537,
    *,
    field_p: int | None = None,
    extension_r: int = 1,
    genus: int | None = None,
    degree_d: int | None = None,
    truncation_qubits: int = 20,
    num_vertices: int = 200,
    regular_degree_k: int = 4,
    zeta_type: str | None = None,
    method: str = "kedlaya_jacobian_hsp",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Zeta Functions* (`zeta_functions`), scaling analytically to genus $g = 50$–$1{,}000+$
    and cryptographic characteristics $p \\sim 2^{256}$–$2^{2048}$ without finite-field enumeration!
    """
    p_val = int(field_p) if field_p is not None else 65537
    r_val = max(1, int(extension_r))
    g_val = int(genus) if genus is not None else 50
    d_val = int(degree_d) if degree_d is not None else (2 * g_val + 1)
    m_riem = max(2, int(truncation_qubits))
    n_verts = max(4, int(num_vertices))
    k_reg = max(2, int(regular_degree_k))
    zt = str(zeta_type or "").strip().lower()

    if isinstance(curve_or_field_p, (int, float)) and field_p is None:
        p_val = max(2, int(curve_or_field_p))
    elif not isinstance(curve_or_field_p, (int, float)) and curve_or_field_p is not None:
        from tqg.algorithms.approximation_simulation.zeta_functions.spec import (
            resolve_zeta_function_specification,
        )

        spec = resolve_zeta_function_specification(
            curve_or_field_p,
            zeta_type=zeta_type,
            field_p=field_p,
            extension_r=r_val,
            genus=genus,
            degree_d=degree_d,
            truncation_qubits=truncation_qubits,
        )
        zt = str(spec["zeta_type"])
        p_val = int(spec.get("field_p", p_val))
        r_val = int(spec.get("extension_r", r_val))
        g_val = int(spec.get("genus", g_val))
        d_val = int(spec.get("degree_d", d_val))
        m_riem = int(spec.get("truncation_qubits", m_riem))
        n_verts = int(spec.get("num_vertices", n_verts))
        k_reg = int(spec.get("regular_degree_k", k_reg))

    if not zt:
        if method == "riemann_dirichlet_eta_lcu":
            zt = "riemann_dirichlet"
        elif method == "ihara_graph_zeta_walk":
            zt = "ihara_graph"
        elif method == "fermat_gauss_jacobi_sum":
            zt = "fermat_hypersurface"
        else:
            zt = "jacobian_class_group"

    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))

    # Bit-length safe log2(q^r) even for 2048-bit cryptographic primes!
    bits_p = max(2, int(p_val).bit_length())
    bits_qr = max(2, r_val * bits_p)
    g_eff = max(1, g_val)

    if zt == "riemann_dirichlet" or method == "riemann_dirichlet_eta_lcu":
        n_data = m_riem
        anc = 1 + max(1, m_riem - 1)  # Hadamard probe + Borwein/Primon arithmetic scratch
        queries = 1
        toffolis = 4 * (m_riem**2)
        rotations = 2 * m_riem + 4 * m_riem
        pauli_equiv = m_riem * m_riem
        lam_equiv = float(m_riem)
        parallel_factor = max(1, m_riem // 2)
    elif zt == "ihara_graph" or method == "ihara_graph_zeta_walk":
        dir_edges = max(4, n_verts * k_reg)
        m_edge = max(2, int(math.ceil(math.log2(dir_edges))))
        n_data = m_edge
        anc = 2 + m_edge
        queries = r_val
        toffolis = r_val * (6 * m_edge * k_reg)
        rotations = r_val * (2 * k_reg)
        pauli_equiv = dir_edges
        lam_equiv = float(k_reg - 1)
        parallel_factor = max(1, m_edge // 2)
    elif zt == "fermat_hypersurface" or method == "fermat_gauss_jacobi_sum":
        # van Dam [Zoo #87] & van Dam-Seroussi [Zoo #109]: poly(log q) Gauss-sum phases over GF(q^r)
        pair_bits = max(2, int(math.ceil(math.log2(max(2, (d_val - 1) * max(1, d_val - 2))))))
        n_data = bits_qr
        anc = 1 + pair_bits + 2 * bits_qr  # probe + character pair index + modular dlog / trace workspace
        queries = 3  # G(chi^a), G(chi^b), G(chi^{-(a+b)})
        toffolis = 3 * (6 * bits_qr * bits_qr)
        rotations = 3 * (bits_qr * (bits_qr + 1) // 2)
        pauli_equiv = 3 * bits_qr
        lam_equiv = float(max(1, g_eff))
        parallel_factor = max(1, bits_qr // 4)
    elif method == "kedlaya_jacobian_hsp":
        # Kedlaya (2006) [Zoo #64]: Abelian HSP over Jac(C)(F_{q^r}) via Riemann-Roch / Cantor divisor addition
        jac_bits = g_eff * bits_qr
        hsp_phase_bits = 2 * jac_bits + 4  # > 2 log2(|Jac|) for continued-fraction lattice recovery
        n_data = hsp_phase_bits
        anc = 4 * jac_bits  # divisor representation + Riemann-Roch polynomial GCD/reduction workspace
        queries = hsp_phase_bits
        # Divisor addition in genus g over GF(q^r) costs O(g^2 * bits_qr^2) Toffolis per controlled doubling
        toffolis = hsp_phase_bits * (4 * (g_eff**2) * (bits_qr**2))
        rotations = hsp_phase_bits * min(hsp_phase_bits, int(math.ceil(2.0 * math.log2(max(4.0, hsp_phase_bits / eps_syn)))))
        pauli_equiv = g_eff * bits_qr
        lam_equiv = float(2 * g_eff)
        parallel_factor = max(1, bits_qr // 2)
    elif method in ("point_counting_qae", "additive_character_point_count"):
        qae_calls = 1 if method == "additive_character_point_count" else max(8, int(math.ceil(math.pi / max(1e-4, min(0.1, eps_alg)))))
        m_qae = 1 if qae_calls == 1 else max(4, int(math.ceil(math.log2(qae_calls))))
        n_data = 2 * bits_qr
        anc = m_qae + d_val * bits_qr
        queries = qae_calls
        toffolis = qae_calls * (3 * d_val * bits_qr * bits_qr)
        rotations = 2 * m_qae + bits_qr
        pauli_equiv = d_val * bits_qr
        lam_equiv = float(d_val)
        parallel_factor = max(1, bits_qr // 2)
    else:
        # Cohomological Frobenius methods (`frobenius_unitary_interferometer`, `dqc1_frobenius_trace`, `frobenius_eigenphase_qpe`, `zeta_resolvent_lcu`)
        coh_bits = max(2, int(math.ceil(math.log2(2 * g_eff))))
        is_qpe = method == "frobenius_eigenphase_qpe"
        m_pe = max(6, int(math.ceil(math.log2(max(4.0, 2.0 * g_eff / eps_alg))))) if is_qpe else 1
        n_data = coh_bits
        anc = m_pe + (coh_bits if method == "dqc1_frobenius_trace" else 1)
        queries = r_val * (1 << (m_pe - 1) if is_qpe else 1)
        toffolis = 2 * g_eff * coh_bits
        rotations = 2 * g_eff * (m_pe if is_qpe else 1)
        pauli_equiv = 2 * g_eff
        lam_equiv = float(2 * g_eff)
        parallel_factor = max(1, coh_bits)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 3 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 0 if t_total == 0 else 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(max(d_sc, t_depth * d_sc) * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_group_representation_resources(
    instance_or_degree: Any = 120,
    *,
    problem_type: str | None = None,
    partition: Any = None,
    lie_rank_d: int | None = None,
    orthogonal_dim: int | None = None,
    method: str = "young_yamanouchi_direct",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Matrix Elements and Multiplicity Coefficients of Group Representations*
    (`matrix_elements_and_multiplicity_coefficients_of_group_representations`), scaling
    analytically to $S_{200+}$, $SU(d)$ polynomial-weight Schur transforms, and $SO(200+)$
    spinor irreps using exact hook-length and Weyl dimension formulas without dense matrices!
    """
    from tqg.algorithms.algebraic_number_theoretic.group_representations.spec import (
        hook_length_dimension,
        resolve_group_representation_specification,
        weyl_unitary_irrep_dimension,
    )

    if isinstance(instance_or_degree, (str, dict)):
        spec = resolve_group_representation_specification(
            instance_or_degree,
            problem_type=problem_type,
            partition=partition,
            lie_rank_d=lie_rank_d,
            orthogonal_dim=orthogonal_dim,
        )
    else:
        n_in = max(2, int(instance_or_degree))
        pt_in = problem_type or "symmetric_irrep_element"
        if pt_in == "orthogonal_spinor_element":
            even_2m = orthogonal_dim if orthogonal_dim is not None else (n_in if n_in % 2 == 0 else n_in + 1)
            spec = resolve_group_representation_specification(
                None, problem_type=pt_in, orthogonal_dim=even_2m
            )
        elif pt_in == "unitary_lie_irrep_element":
            d_eff = lie_rank_d or 4
            part_eff = partition if partition is not None else (n_in // 2, n_in - (n_in // 2))
            spec = resolve_group_representation_specification(
                None, problem_type=pt_in, partition=part_eff, lie_rank_d=d_eff
            )
        else:
            part_eff = partition if partition is not None else (n_in - max(1, n_in // 3), max(1, n_in // 3))
            spec = resolve_group_representation_specification(
                None, problem_type=pt_in, partition=part_eff, second_partition=part_eff, third_partition=part_eff
            )

    pt = str(spec["problem_type"])
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))

    if pt == "orthogonal_spinor_element" or method == "spinor_majorana_pauli_network":
        dim_2m = int(spec.get("orthogonal_dim", orthogonal_dim or 100))
        m_q = max(1, dim_2m // 2)
        planes = dim_2m * (dim_2m - 1) // 2
        n_data = m_q
        anc = 1  # Hadamard overlap probe; zero Toffolis via nearest-neighbor Majorana Givens rotations!
        queries = 1
        toffolis = 0
        rotations = 2 * planes
        pauli_equiv = planes
        lam_equiv = float(dim_2m)
        parallel_factor = max(1, m_q // 2)
    elif pt == "exterior_fermionic_element" or method == "fermionic_givens_exterior":
        d_val = int(spec.get("lie_rank_d", lie_rank_d or 64))
        planes_u = d_val * (d_val - 1) // 2
        n_data = d_val
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 4 * planes_u + d_val
        pauli_equiv = planes_u
        lam_equiv = float(d_val)
        parallel_factor = max(1, d_val // 2)
    elif pt == "unitary_lie_irrep_element" or method in ("schur_weyl_transform", "gelfand_tsetlin_lie_direct"):
        d_val = int(spec.get("lie_rank_d", lie_rank_d or 4))
        lam_p = spec.get("partition", (30, 20))
        k_wt = int(sum(lam_p))
        dim_weyl = max(2, weyl_unitary_irrep_dimension(lam_p, d_val))
        gt_bits = max(2, int(math.ceil(math.log2(dim_weyl))))
        if method == "schur_weyl_transform":
            # Bacon-Chuang-Harrow Schur transform: O(k * d^2 * polylog(k, d, 1/eps)) gates on k*ceil(log2 d) + irrep wires
            qudit_bits = max(1, int(math.ceil(math.log2(max(2, d_val)))))
            n_data = k_wt * qudit_bits
            anc = 1 + gt_bits + max(4, int(math.ceil(k_wt * math.log2(max(2, k_wt)))))
            queries = k_wt
            cg_steps = k_wt * (d_val * d_val)
            toffolis = 8 * cg_steps * qudit_bits
            rotations = 4 * cg_steps
            pauli_equiv = cg_steps
            lam_equiv = float(k_wt * d_val)
            parallel_factor = max(1, d_val)
        else:
            # Jordan's direct Gelfand-Tsetlin Lie synthesis on ceil(log2 dim_weyl) qubits
            n_data = gt_bits
            anc = 1 + d_val * int(math.ceil(math.log2(max(2, k_wt))))
            queries = d_val * (d_val - 1) // 2
            toffolis = 6 * queries * gt_bits
            rotations = 4 * queries * max(1, int(math.ceil(math.log2(max(2, k_wt)))))
            pauli_equiv = queries * d_val
            lam_equiv = float(k_wt)
            parallel_factor = max(1, d_val // 2)
    elif pt in ("symmetric_irrep_element", "alternating_irrep_element") or method in (
        "young_yamanouchi_direct",
        "beals_symmetric_qft",
        "alternating_clifford_split",
    ):
        lam_p = spec.get("partition", (60, 40))
        n_deg = max(2, int(sum(lam_p)))
        d_sn = max(2, hook_length_dimension(lam_p))
        syt_bits = max(1, int(math.ceil(math.log2(d_sn))))
        cox_steps = n_deg * (n_deg - 1) // 2
        if method == "beals_symmetric_qft":
            # Beals QFT_{S_n} over regular representation: ceil(log2(n!)) qubits, O(n^4) gates
            reg_bits = max(2, int(math.ceil(math.lgamma(n_deg + 1) / math.log(2.0))))
            n_data = reg_bits
            anc = 1 + 2 * n_deg
            queries = 2
            toffolis = 4 * (n_deg**3)
            rotations = 2 * (n_deg**3)
            pauli_equiv = n_deg * n_deg
            lam_equiv = float(n_deg)
            parallel_factor = max(1, n_deg // 2)
        else:
            # Jordan's direct Young-Yamanouchi synthesis: O(n^2) axial-distance arithmetic + 2x2 Givens steps!
            yamanouchi_bits = n_deg * max(1, int(math.ceil(math.log2(max(2, len(lam_p))))))
            n_data = max(syt_bits, yamanouchi_bits)
            anc = 1 + 2 * max(4, int(math.ceil(math.log2(max(4, n_deg)))))
            queries = cox_steps
            toffolis = 6 * cox_steps * max(2, int(math.ceil(math.log2(max(4, n_deg)))))
            rotations = 2 * cox_steps
            pauli_equiv = cox_steps
            lam_equiv = float(n_deg)
            parallel_factor = 1
    else:
        # Multiplicity coefficients (Kronecker, Littlewood-Richardson, Kostka, Plethysm, Character Row Sum)
        lam_p = spec.get("partition", (80, 20))
        n_deg = max(2, int(sum(lam_p)))
        reg_bits = max(4, int(math.ceil(n_deg * math.log2(max(2, n_deg)))))
        is_qae = method == "multiplicity_qae"
        m_qae = max(6, int(math.ceil(math.log2(max(4.0, math.pi / eps_alg))))) if is_qae else 0
        qae_mult = (1 << m_qae) if is_qae else 1
        n_data = max(1, n_deg)
        anc = 2 * reg_bits + m_qae + 2
        queries = qae_mult * n_deg
        toffolis = qae_mult * (4 * (n_deg**3))
        rotations = qae_mult * (2 * (n_deg**2)) + 2 * m_qae
        pauli_equiv = n_deg * n_deg
        lam_equiv = float(n_deg)
        parallel_factor = max(1, n_deg // 2)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 3 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_per_logical = 2 * (d_sc**2)
    magic_factory_qubits = 0 if t_total == 0 else 4 * (15 * phys_per_logical)
    phys_total = int(total_logical * phys_per_logical * 1.25) + magic_factory_qubits
    est_runtime = float(max(d_sc, t_depth * d_sc) * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_lattice_filtering_resources(
    instance_or_dim: Any = 128,
    *,
    dimension_n: int | None = None,
    num_samples_m: int | None = None,
    modulus_q: int | None = None,
    bound_b: int | None = None,
    problem_type: str | None = None,
    method: str = "gram_schmidt_slwe_filter",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Lattice Problems by Filtering* (`lattice_problems_by_filtering`), scaling analytically
    to $n = 100$–$10{,}000+$ lattice dimensions and large moduli $q$ without dense $q^m$ matrices!
    """
    from tqg.algorithms.optimization_numerics_ml.lattice_filtering.spec import (
        resolve_lattice_filtering_specification,
    )

    if isinstance(instance_or_dim, (int, float)):
        n = max(1, int(dimension_n if dimension_n is not None else instance_or_dim))
        q = max(2, int(modulus_q if modulus_q is not None else 257))
        b_bound = max(1, int(bound_b if bound_b is not None else max(1, (q - 3) // 2)))
        pt = str(problem_type or "slwe_linear_filtering")
        m_default = max(n, 4 * n) if pt in ("sis_infty_duality", "clwe_uncomputation") else 1
        m = max(1, int(num_samples_m if num_samples_m is not None else m_default))
    else:
        spec = resolve_lattice_filtering_specification(
            instance_or_dim,
            problem_type=problem_type,
            dimension_n=dimension_n,
            num_samples_m=num_samples_m,
            modulus_q=modulus_q,
            bound_b=bound_b,
        )
        n = max(1, int(spec["dimension_n"]))
        m = max(1, int(spec["num_samples_m"]))
        q = max(2, int(spec["modulus_q"]))
        b_bound = max(1, int(spec["bound_b"]))
        pt = str(spec["problem_type"])

    b_bits = max(1, int(math.ceil(math.log2(q))))
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))

    if method == "dyadic_qubit_clifford_filter":
        n_data = 1
        anc = n * b_bits
        queries = 1
        toffolis = 0
        rotations = 2 * n * b_bits
        pauli_equiv = n * b_bits
        lam_equiv = float(n * b_bits)
        parallel_factor = max(1, n // 2)
    elif method == "regev_dual_phase_interferometer":
        n_data = 1
        anc = n * b_bits + b_bits
        queries = 1
        toffolis = 2 * n * b_bits * b_bits
        rotations = n * b_bits * b_bits
        pauli_equiv = n * b_bits
        lam_equiv = float(n * b_bits)
        parallel_factor = max(1, n // 2)
    elif method == "aharonov_tashma_coset_swap":
        n_data = 1
        anc = n * b_bits + b_bits
        queries = 1
        toffolis = 4 * n * b_bits
        rotations = 2 * n * b_bits
        pauli_equiv = n * b_bits
        lam_equiv = float(n * b_bits)
        parallel_factor = 1
    elif method == "coherent_secret_uncompute":
        c_gap = max(1, q - (2 * b_bound + 1))
        n_vars = max(n, min(10_000, n ** min(3, c_gap)))
        n_data = m * b_bits
        anc = (n + n_vars) * b_bits
        queries = 2 * m
        toffolis = int(2 * m * q * b_bits + 4 * (n_vars**2) * b_bits)
        rotations = int(2 * m * q)
        pauli_equiv = (m + n) * b_bits
        lam_equiv = float(m * q)
        parallel_factor = max(1, m // 4)
    elif method == "primal_dual_qft_sis":
        n_data = m * b_bits
        anc = n * b_bits
        queries = m
        toffolis = int(m * n * b_bits * b_bits)
        rotations = int(m * (b_bits * b_bits + q))
        pauli_equiv = m * b_bits
        lam_equiv = float(m * b_bits)
        parallel_factor = max(1, m // 2)
    elif method == "edcp_qft_filter":
        n_data = b_bits
        anc = n * b_bits + b_bits
        queries = 1
        toffolis = int(2 * n * b_bits * b_bits + q * b_bits)
        rotations = int((n + 1) * b_bits * b_bits + 2 * q)
        pauli_equiv = (n + 1) * b_bits
        lam_equiv = float(q + n * b_bits)
        parallel_factor = 1
    elif method == "householder_single_shot_filter":
        n_data = b_bits
        anc = max(1, b_bits - 1)
        queries = 1
        toffolis = 2 * max(1, q)
        rotations = 2 * max(2, q)
        pauli_equiv = b_bits
        lam_equiv = float(q)
        parallel_factor = 1
    elif method == "fourier_diagonal_filter":
        n_data = b_bits
        anc = b_bits
        queries = 1
        toffolis = int(2 * b_bits * b_bits + q * b_bits)
        rotations = int(2 * b_bits * b_bits + 2 * q)
        pauli_equiv = b_bits
        lam_equiv = float(q)
        parallel_factor = 1
    elif method == "filtered_outcome_qae":
        qae_calls = max(8, int(math.ceil(math.pi / max(1e-4, min(0.1, eps_alg)))))
        m_qae = max(4, int(math.ceil(math.log2(qae_calls))))
        n_data = m_qae
        anc = b_bits + max(1, b_bits)
        queries = qae_calls
        toffolis = int(qae_calls * 2 * q * b_bits)
        rotations = int(qae_calls * 2 * q + m_qae * m_qae)
        pauli_equiv = b_bits + m_qae
        lam_equiv = float(q)
        parallel_factor = 1
    else:
        est_samples = max(1, n * q)
        n_data = b_bits
        anc = b_bits
        queries = est_samples
        toffolis = int(q * q * b_bits)
        rotations = int(q * q)
        pauli_equiv = b_bits
        lam_equiv = float(q)
        parallel_factor = 1

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_electrical_resistance_resources(
    network_or_vertices: Any = 1024,
    *,
    num_vertices: int | None = None,
    max_degree: int | None = None,
    resistance_ratio_c: float | None = None,
    normalized_spectral_gap: float | None = None,
    problem_type: str | None = None,
    method: str = "wang_quantum_walk_kernel",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Electrical Resistance* (`electrical_resistance`), scaling analytically to
    $N = 10{,}000$–$10^{15}+$ vertices without constructing dense $N \\times N$ Laplacians!
    """
    from tqg.algorithms.oracular.electrical_resistance.spec import (
        resolve_electrical_resistance_specification,
    )

    if isinstance(network_or_vertices, (int, float)):
        n_v = max(2, int(num_vertices if num_vertices is not None else network_or_vertices))
        d_max = max(1, int(max_degree if max_degree is not None else max(3, int(round(math.log2(n_v))))))
        c_rat = max(1.0, float(resistance_ratio_c if resistance_ratio_c is not None else 1.0))
        lam_gap = max(1e-8, float(normalized_spectral_gap if normalized_spectral_gap is not None else 1.0 / max(2.0, math.log2(n_v))))
        q_cayley: int | None = int(round(math.log2(n_v))) if (n_v & (n_v - 1)) == 0 else None
    else:
        spec = resolve_electrical_resistance_specification(
            network_or_vertices,
            problem_type=problem_type,
            num_vertices=num_vertices,
        )
        n_v = max(2, int(spec["num_vertices"]))
        d_max = max(1, int(max_degree if max_degree is not None else spec["max_degree"]))
        c_rat = max(1.0, float(resistance_ratio_c if resistance_ratio_c is not None else spec["resistance_ratio_c"]))
        lam_gap = max(
            1e-8,
            float(
                normalized_spectral_gap
                if normalized_spectral_gap is not None
                else spec.get("normalized_spectral_gap", 1.0 / max(2.0, math.log2(n_v)))
            ),
        )
        q_cayley = spec.get("cayley_dimension_q")

    q_v = max(1, int(math.ceil(math.log2(n_v))))
    q_d = max(1, int(math.ceil(math.log2(d_max + 2))))
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))

    if method == "cayley_hypercube_fourier_circuit":
        q_c = int(q_cayley) if q_cayley is not None else q_v
        n_data = 1
        anc = q_c + max(1, int(math.ceil(math.log2(max(2, q_c + 1)))))
        queries = 1
        # Weight-adder + log(q_c)-bit lookup table for 1/Lambda_k requires only O(q_c) Toffolis & O(q_c) rotations!
        toffolis = 4 * q_c
        rotations = 2 * q_c
        pauli_equiv = q_c
        lam_equiv = float(2 * q_c * c_rat)
        parallel_factor = max(1, q_c // 2)
    elif method == "series_parallel_star_mesh_reducer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 2
        pauli_equiv = 2
        lam_equiv = float(c_rat)
        parallel_factor = 1
    elif method == "ito_jeffery_span_program":
        # Ito & Jeffery [Zoo #280] Theorem 4.3: O~(n * sqrt(R / lambda_2) / eps) queries in O(log n) space!
        ij_queries = max(4, min(10_000_000, int(math.ceil(n_v / (math.sqrt(lam_gap * d_max) * max(1e-4, eps_alg))))))
        m_qpe = max(4, int(math.ceil(math.log2(ij_queries))))
        n_data = m_qpe
        anc = 2 * q_v + 2
        queries = ij_queries
        toffolis = int(ij_queries * 4 * q_v)
        rotations = int(ij_queries * 2 * q_v + m_qpe * m_qpe)
        pauli_equiv = 2 * q_v + m_qpe
        lam_equiv = float(n_v)
        parallel_factor = 1
    elif method == "hhl_laplacian_pseudoinverse":
        # Wang [Zoo #210] Theorem 1 (HHL [Zoo #104]): O~(c * d^3 / (lambda^3 * eps^2))
        qlsa_steps = max(8, min(10_000_000, int(math.ceil(c_rat * (d_max ** 3) / ((lam_gap ** 3) * max(1e-4, eps_alg) ** 2)))))
        m_clk = max(5, int(math.ceil(math.log2(max(8.0, 2.0 * c_rat * d_max / (lam_gap * max(1e-4, eps_alg))))))
        )
        n_data = 1
        anc = m_clk + q_v + q_d
        queries = qlsa_steps
        toffolis = int(qlsa_steps * 4 * (q_v + q_d))
        rotations = int(qlsa_steps * 2 * q_d + 2 * m_clk * m_clk)
        pauli_equiv = d_max * q_v
        lam_equiv = float(2.0 * c_rat * d_max)
        parallel_factor = 1
    elif method in ("qsvt_laplacian_resolvent", "electrical_flow_state_tomography", "heat_kernel_integrated_propagator"):
        # Modern QSVT / CKS [Zoo #263, #433]: degree d_poly = O(kappa * log(1/eps))
        kappa = max(2.0, 2.0 * c_rat * d_max / lam_gap)
        d_poly = max(4, int(math.ceil(kappa * math.log(2.0 / eps_alg))))
        n_data = 1 if method != "electrical_flow_state_tomography" else (1 + q_v + q_d)
        anc = (q_v + q_d + 2) if method != "electrical_flow_state_tomography" else 2
        queries = d_poly
        toffolis = int(d_poly * 4 * (q_v + q_d))
        rotations = int(d_poly * (2 + q_d))
        pauli_equiv = d_max * q_v
        lam_equiv = float(2.0 * c_rat * d_max)
        parallel_factor = 1
    elif method == "dqc1_foster_kirchhoff_trace":
        kappa = max(2.0, 2.0 * c_rat * d_max / lam_gap)
        d_poly = max(4, int(math.ceil(kappa * math.log(2.0 / eps_alg))))
        q_e = q_v + q_d
        n_data = 1
        anc = 2 * q_e + 2
        queries = d_poly
        toffolis = int(d_poly * 4 * q_e)
        rotations = int(d_poly * 2)
        pauli_equiv = 2 * q_e
        lam_equiv = float(n_v - 1)
        parallel_factor = max(1, q_e // 2)
    else:
        # Default: Wang [Zoo #210] Quantum Walk ENA-ER: O~(d * sqrt(c) / (lambda^{3/2} * eps))
        walk_steps = max(4, min(10_000_000, int(math.ceil(d_max * math.sqrt(c_rat) / ((lam_gap ** 1.5) * max(1e-4, eps_alg))))))
        m_qpe = max(4, int(math.ceil(math.log2(walk_steps))))
        n_data = m_qpe
        anc = 2 * q_v + q_d + 1
        queries = walk_steps
        toffolis = int(walk_steps * 4 * (q_v + q_d))
        rotations = int(walk_steps * 2 * q_d + m_qpe * m_qpe)
        pauli_equiv = q_v + q_d
        lam_equiv = float(2.0 * c_rat * d_max)
        parallel_factor = 1

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_linear_systems_resources(
    instance_or_dimension: Any = 65536,
    *,
    dimension_n: int | None = None,
    max_sparsity: int | None = None,
    condition_number: float | None = None,
    frobenius_over_spectral: float | None = None,
    problem_type: str | None = None,
    method: str = "costa_optimal_discrete_adiabatic",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Linear Systems* (`linear_systems`) across HHL `[104]`, Ambainis VTAA `[138]`,
    CKS Chebyshev LCU `[263]`, GSLW QSVT `[433]`, Costa et al. Optimal Discrete Adiabatic `[494]`,
    Clader SPAI `[249]`, Wossnig Dense QSVE `[402]`, Circulant/Walsh `[297]`, and Ta-Shma BQL `[220]`,
    scaling analytically to $N = 10^6$–$10^{18}+$ dimensions without dense matrices!
    """
    from tqg.algorithms.optimization_numerics_ml.linear_systems.spec import (
        resolve_linear_systems_specification,
    )

    if isinstance(instance_or_dimension, (int, float)):
        n_dim = max(2, int(dimension_n if dimension_n is not None else instance_or_dimension))
        s_spar = max(1, int(max_sparsity if max_sparsity is not None else max(3, int(round(math.log2(n_dim))))))
        kappa = max(1.05, float(condition_number if condition_number is not None else max(4.0, math.log2(n_dim))))
        frob_r = max(1.0, float(frobenius_over_spectral if frobenius_over_spectral is not None else math.sqrt(min(float(n_dim), 1e12)) / 2.0))
    else:
        spec = resolve_linear_systems_specification(
            instance_or_dimension,
            problem_type=problem_type,
        )
        n_dim = max(2, int(dimension_n if dimension_n is not None else spec["max_dim"]))
        s_spar = max(1, int(max_sparsity if max_sparsity is not None else spec["max_sparsity"]))
        kappa = max(1.05, float(condition_number if condition_number is not None else spec["condition_number"]))
        frob_r = max(1.0, float(frobenius_over_spectral if frobenius_over_spectral is not None else spec["frobenius_over_spectral"]))

    q_n = max(1, int(math.ceil(math.log2(n_dim))))
    q_s = max(1, int(math.ceil(math.log2(s_spar + 2))))
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    eps_alg = max(1e-15, 0.5 * float(error_budget))

    if method == "semiclassical_spectral_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 1
        pauli_equiv = 2
        lam_equiv = float(kappa)
        parallel_factor = 1
    elif method == "circulant_walsh_qft_diagonal_solver":
        n_data = q_n
        anc = max(2, int(math.ceil(math.log2(max(2, q_n + 2)))))
        queries = 1
        toffolis = 4 * q_n
        rotations = 2 * q_n + q_n * (q_n - 1) // 2
        pauli_equiv = q_n + 1
        lam_equiv = float(s_spar)
        parallel_factor = max(1, q_n // 2)
    elif method == "hhl_phase_estimation_inversion":
        m_clk = max(4, int(math.ceil(math.log2(max(8.0, kappa / max(1e-4, eps_alg))))))
        hhl_steps = max(8, min(50_000_000, int(math.ceil((s_spar ** 2) * (kappa ** 2) / max(1e-4, eps_alg)))))
        n_data = q_n
        anc = 1 + m_clk + q_s + 2
        queries = hhl_steps
        toffolis = int(hhl_steps * 4 * (q_n + q_s))
        rotations = int(hhl_steps * 2 + 2 * m_clk * m_clk)
        pauli_equiv = s_spar * q_n
        lam_equiv = float(s_spar * kappa)
        parallel_factor = 1
    elif method == "vtaa_variable_time_amplification":
        log_k = max(1.0, math.log2(max(2.0, kappa)))
        m_shells = max(2, int(math.ceil(log_k)))
        vtaa_steps = max(8, min(50_000_000, int(math.ceil(s_spar * kappa * (log_k ** 3) * math.log(2.0 / eps_alg)))))
        n_data = q_n
        anc = 2 * m_shells + q_s + 4
        queries = vtaa_steps
        toffolis = int(vtaa_steps * 4 * (q_n + q_s))
        rotations = int(vtaa_steps * (2 + m_shells))
        pauli_equiv = s_spar * q_n
        lam_equiv = float(s_spar * kappa)
        parallel_factor = 1
    elif method == "wossnig_dense_frobenius_qsve":
        qsve_steps = max(8, min(50_000_000, int(math.ceil(kappa * frob_r / max(1e-4, eps_alg)))))
        m_pe = max(4, int(math.ceil(math.log2(max(8.0, kappa * frob_r / max(1e-4, eps_alg))))))
        n_data = q_n
        anc = q_n + m_pe + 2
        queries = qsve_steps
        toffolis = int(qsve_steps * 6 * q_n)
        rotations = int(qsve_steps * 2 * q_n + m_pe * m_pe)
        pauli_equiv = 2 * q_n
        lam_equiv = float(frob_r)
        parallel_factor = 1
    elif method == "clader_preconditioned_spai":
        kappa_spai = max(1.5, math.sqrt(kappa))
        d_spai = max(4, int(math.ceil(s_spar * kappa_spai * math.log(max(2.0, kappa_spai / eps_alg)))))
        n_data = q_n
        anc = q_s + 4
        queries = d_spai
        toffolis = int(d_spai * 6 * (q_n + q_s))
        rotations = int(d_spai * 3)
        pauli_equiv = 2 * s_spar * q_n
        lam_equiv = float(s_spar)
        parallel_factor = 1
    elif method == "dqc1_logspace_resolvent_trace":
        d_poly = max(4, int(math.ceil(s_spar * kappa * math.log(max(2.0, kappa / eps_alg)))))
        n_data = 1
        anc = 2 * q_n + q_s + 2
        queries = d_poly
        toffolis = int(d_poly * 4 * (q_n + q_s))
        rotations = int(d_poly * 2)
        pauli_equiv = 2 * q_n
        lam_equiv = float(s_spar)
        parallel_factor = max(1, q_n // 2)
    elif method in ("cks_chebyshev_lcu_inversion", "qsvt_moore_penrose_pseudoinverse", "hadamard_bilinear_interferometer"):
        d_poly = max(4, int(math.ceil(s_spar * kappa * math.log(max(2.0, kappa / eps_alg)))))
        n_data = 1 if method == "hadamard_bilinear_interferometer" else q_n
        anc_lcu = int(math.ceil(math.log2(max(2, d_poly)))) if method == "cks_chebyshev_lcu_inversion" else 2
        anc = (q_n + q_s + 3) if method == "hadamard_bilinear_interferometer" else (q_s + anc_lcu + 2)
        queries = d_poly
        toffolis = int(d_poly * 4 * (q_n + q_s))
        rotations = int(d_poly * 2)
        pauli_equiv = s_spar * q_n
        lam_equiv = float(s_spar)
        parallel_factor = 1
    else:
        opt_queries = max(6, int(math.ceil(s_spar * kappa * math.log(max(2.0, 2.0 / eps_alg)))))
        n_data = q_n
        anc = q_s + 4
        queries = opt_queries
        toffolis = int(opt_queries * 4 * (q_n + q_s))
        rotations = int(opt_queries * 2)
        pauli_equiv = s_spar * q_n
        lam_equiv = float(s_spar)
        parallel_factor = 1

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )



def estimate_linear_differential_equations_resources(
    instance_or_dim: Any = 65536,
    *,
    dimension_n: int | None = None,
    max_sparsity: int | None = None,
    evolution_time: float | None = None,
    spectral_norm_a: float | None = None,
    eigenvector_condition_kappa_v: float | None = None,
    solution_growth_ratio_g: float | None = None,
    problem_type: str | None = None,
    method: str = "bcow_taylor_series_qlsa",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Solving Linear Differential Equations* (`solving_linear_differential_equations` /
    `linear_differential_equations`) across Berry `[156]`, BCOW truncated Taylor `[410]`,
    Low–Su QEP / LCHS `[459]`, Babbush coupled oscillators `[440]`, Costa wave equation `[369]`,
    Childs–Liu spectral `[416, 442]`, Clader / Montanaro–Pallister FEM `[249, 296]`,
    Scherer et al. QRE `[414]`, and compressed free-fermion/bosonic/shadow ODEs `[512, 513, 514]`,
    scaling analytically to $N = 2^{60}+$ unknowns without dense matrices!
    """
    from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.spec import (
        resolve_linear_differential_specification,
    )

    if isinstance(instance_or_dim, (int, float)):
        n_dim = max(2, int(dimension_n if dimension_n is not None else instance_or_dim))
        q_n = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
        s_spar = max(1, int(max_sparsity if max_sparsity is not None else 5))
        t_ev = max(1e-6, float(evolution_time if evolution_time is not None else 1.0))
        norm_a = max(0.1, float(spectral_norm_a if spectral_norm_a is not None else 4.0))
        kappa_v = max(1.0, float(eigenvector_condition_kappa_v if eigenvector_condition_kappa_v is not None else 2.0))
        g_rat = max(1.0, float(solution_growth_ratio_g if solution_growth_ratio_g is not None else 1.5))
    else:
        spec = resolve_linear_differential_specification(
            instance_or_dim,
            problem_type=problem_type,
            evolution_time=evolution_time,
        )
        n_dim = max(2, int(dimension_n if dimension_n is not None else spec["dimension_n"]))
        q_n = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
        s_spar = max(1, int(max_sparsity if max_sparsity is not None else spec.get("max_sparsity", 4)))
        t_ev = max(1e-6, float(evolution_time if evolution_time is not None else spec.get("evolution_time", 1.0)))
        norm_a = max(0.1, float(spectral_norm_a if spectral_norm_a is not None else spec.get("spectral_norm_a", 4.0)))
        kappa_v = max(
            1.0,
            float(
                eigenvector_condition_kappa_v
                if eigenvector_condition_kappa_v is not None
                else spec.get("eigenvector_condition_kappa_v", 1.5)
            ),
        )
        g_rat = max(
            1.0,
            float(
                solution_growth_ratio_g
                if solution_growth_ratio_g is not None
                else spec.get("solution_growth_ratio_g", 1.2)
            ),
        )

    eps_alg = max(1e-14, 0.5 * float(error_budget))
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    q_s = max(1, int(math.ceil(math.log2(max(2, s_spar)))))
    at_prod = max(1.0, norm_a * t_ev)
    log_inv_eps = max(1.0, math.log2(2.0 / eps_alg))

    if method == "semiclassical_ode_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 3
        pauli_equiv = 2
        lam_equiv = float(norm_a)
        parallel_factor = 1
    elif method == "berry_multistep_history_qlsa":
        # Berry [156] + HHL [104]: polynomial 1/eps scaling & O(T^2 ||A||^2) history matrix conditioning
        m_steps = max(4, min(10_000_000, int(math.ceil((at_prod ** 1.5) / (eps_alg ** 0.5)))))
        q_clk = max(2, int(math.ceil(math.log2(max(4, 2 * m_steps + 1)))))
        berry_queries = max(16, min(100_000_000, int(math.ceil(kappa_v * (s_spar ** 2) * (at_prod ** 2) * g_rat / max(1e-4, eps_alg)))))
        n_data = q_n
        anc = q_clk + q_s + 5
        queries = berry_queries
        toffolis = int(berry_queries * 4 * (q_n + q_clk + q_s))
        rotations = int(berry_queries * 2 + q_clk * q_clk)
        pauli_equiv = s_spar * q_n
        lam_equiv = float(s_spar * at_prod)
        parallel_factor = 1
    elif method == "bcow_taylor_series_qlsa":
        # Berry, Childs, Ostrander & Wang [410]: polylog(1/eps) Taylor sub-step history QLSA
        m_seg = max(1, int(math.ceil(at_prod)))
        k_tay = max(2, int(math.ceil(math.log(max(4.0, at_prod / eps_alg)) / max(1.0, math.log(max(2.72, math.log(max(4.0, at_prod / eps_alg))))))))
        q_hist = max(2, int(math.ceil(math.log2(max(4, 2 * m_seg * (k_tay + 1))))))
        bcow_queries = max(8, min(50_000_000, int(math.ceil(kappa_v * s_spar * at_prod * g_rat * k_tay * log_inv_eps))))
        n_data = q_n
        anc = q_hist + q_s + 3
        queries = bcow_queries
        toffolis = int(bcow_queries * 4 * (q_n + q_s + max(1, q_hist // 2)))
        rotations = int(bcow_queries * 2)
        pauli_equiv = s_spar * q_n
        lam_equiv = float(s_spar * norm_a)
        parallel_factor = 1
    elif method == "low_su_eigenvalue_processing":
        # Low & Su [459] QEP / LCHS: history-clock-free stretched-exponential quadrature!
        qep_nodes = max(16, int(math.ceil(4.0 * (log_inv_eps ** 1.35))))
        q_lcu = max(2, int(math.ceil(math.log2(max(4, qep_nodes)))))
        qep_queries = max(6, int(math.ceil(s_spar * at_prod * g_rat * (log_inv_eps ** 1.25))))
        n_data = q_n
        anc = q_lcu + q_s + 3
        queries = qep_queries
        toffolis = int(qep_queries * 4 * (q_n + q_s) + 2 * qep_nodes)
        rotations = int(qep_queries * 2 + qep_nodes)
        pauli_equiv = s_spar * q_n
        lam_equiv = float(norm_a)
        parallel_factor = 1
    elif method in ("babbush_coupled_oscillators", "costa_wave_equation_hamiltonian"):
        # Babbush et al. [440] / Costa et al. [369] + [245]: pure unitary sparse Hamiltonian simulation!
        sim_queries = max(4, int(math.ceil(s_spar * at_prod + 2.5 * log_inv_eps)))
        n_data = q_n
        anc = q_s + 3
        queries = sim_queries
        toffolis = int(sim_queries * 4 * (q_n + q_s))
        rotations = int(sim_queries * 2)
        pauli_equiv = s_spar * q_n
        lam_equiv = float(s_spar * norm_a)
        parallel_factor = max(1, q_n // 4)
    elif method == "childs_liu_spectral_chebyshev":
        # Childs & Liu [416] / CLO [442]: spectral QFT/Chebyshev collocation
        spec_queries = max(4, int(math.ceil(at_prod * log_inv_eps)))
        n_data = q_n
        anc = max(3, int(math.ceil(math.log2(max(4, q_n + 2)))) + 2)
        queries = spec_queries
        toffolis = int(spec_queries * 2 * q_n)
        rotations = int(spec_queries * q_n + q_n * min(32, q_n))
        pauli_equiv = q_n + 2
        lam_equiv = float(norm_a)
        parallel_factor = max(1, q_n // 2)
    elif method == "time_marching_block_encoding":
        m_tm = max(2, int(math.ceil(at_prod)))
        tm_queries = int(m_tm * max(4, int(math.ceil(s_spar * log_inv_eps))))
        n_data = q_n
        anc = q_s + 3
        queries = tm_queries
        toffolis = int(tm_queries * 4 * (q_n + q_s))
        rotations = int(tm_queries * 2)
        pauli_equiv = s_spar * q_n
        lam_equiv = float(norm_a)
        parallel_factor = 1
    elif method == "fem_preconditioned_elliptic_qlsa":
        # Clader et al. [249] / Montanaro & Pallister [296] / Scherer et al. [414] preconditioned FEM QSVT
        kappa_fem = max(2.0, math.sqrt(max(4.0, norm_a)))
        fem_queries = max(6, int(math.ceil(s_spar * kappa_fem * math.log(max(2.0, kappa_fem / eps_alg)))))
        n_data = q_n
        anc = q_s + 4
        queries = fem_queries
        toffolis = int(fem_queries * 6 * (q_n + q_s))
        rotations = int(fem_queries * 3)
        pauli_equiv = 2 * s_spar * q_n
        lam_equiv = float(s_spar * kappa_fem)
        parallel_factor = 1
    elif method == "compressed_gaussian_shadow_ode":
        # Stroeks [513], Barthe [514], Somma [512]: O(log M) compressed mode simulation
        comp_queries = max(4, int(math.ceil(s_spar * at_prod + 2.0 * log_inv_eps)))
        n_data = q_n
        anc = q_s + 2
        queries = comp_queries
        toffolis = int(comp_queries * 3 * (q_n + q_s))
        rotations = int(comp_queries * 2)
        pauli_equiv = q_n * s_spar
        lam_equiv = float(norm_a)
        parallel_factor = max(1, q_n // 2)
    elif method == "dqc1_propagator_trace":
        tr_queries = max(6, int(math.ceil(s_spar * at_prod * log_inv_eps)))
        n_data = 1
        anc = 2 * q_n + q_s + 2
        queries = tr_queries
        toffolis = int(tr_queries * 4 * (q_n + q_s))
        rotations = int(tr_queries * 2)
        pauli_equiv = 2 * q_n
        lam_equiv = float(norm_a)
        parallel_factor = max(1, q_n // 2)
    else:
        opt_q = max(6, int(math.ceil(s_spar * at_prod * log_inv_eps)))
        n_data = q_n
        anc = q_s + 4
        queries = opt_q
        toffolis = int(opt_q * 4 * (q_n + q_s))
        rotations = int(opt_q * 2)
        pauli_equiv = s_spar * q_n
        lam_equiv = float(norm_a)
        parallel_factor = 1

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )



def estimate_nonlinear_differential_equations_resources(
    instance_or_dim: Any = 65536,
    *,
    dimension_n: int | None = None,
    max_sparsity: int | None = None,
    evolution_time: float | None = None,
    reynolds_ratio_r: float | None = None,
    carleman_order: int | None = None,
    problem_type: str | None = None,
    method: str = "krovi_carleman_taylor_qlsa",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Solving Nonlinear Differential Equations* (`solving_nonlinear_differential_equations` /
    `nonlinear_differential_equations`) across Liu et al. Carleman Euler `[426]`, Krovi log-norm
    Carleman Taylor `[441]`, Liu et al. reaction-diffusion LCHS `[434]`, Lloyd et al. BBGKY NLSE `[427]`,
    Leyton & Osborne `[411]`, Engel et al. Vlasov `[417]`, SDE MLMC QAE `[443, 447, 448, 450]`,
    Xu et al. turbulent PDF QAE `[444, 445]`, and Gonzalez-Conde Black–Scholes ITE `[449]`,
    scaling analytically to $N = 2^{60}+$ unknowns without dense matrices!
    """
    from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.spec import (
        resolve_nonlinear_differential_specification,
    )

    if isinstance(instance_or_dim, (int, float)):
        n_dim = max(2, int(dimension_n if dimension_n is not None else instance_or_dim))
        q_n = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
        s_spar = max(1, int(max_sparsity if max_sparsity is not None else 5))
        t_ev = max(1e-6, float(evolution_time if evolution_time is not None else 1.0))
        norm_f1 = 4.0
        r_eff = max(0.01, float(reynolds_ratio_r if reynolds_ratio_r is not None else 0.35))
    else:
        spec = (
            instance_or_dim
            if isinstance(instance_or_dim, dict) and "qubit_count_q" in instance_or_dim
            else resolve_nonlinear_differential_specification(
                instance_or_dim,
                problem_type=problem_type,
                evolution_time=evolution_time,
            )
        )
        n_dim = max(2, int(dimension_n if dimension_n is not None else spec["dimension_n"]))
        q_n = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
        s_spar = max(1, int(max_sparsity if max_sparsity is not None else spec.get("max_sparsity", 4)))
        t_ev = max(1e-6, float(evolution_time if evolution_time is not None else spec.get("evolution_time", 1.0)))
        norm_f1 = max(0.2, float(spec.get("spectral_norm_f1", 4.0)))
        r_raw = float(spec.get("krovi_log_norm_ratio_r", spec.get("reynolds_ratio_r", 0.35)))
        r_eff = max(0.01, float(reynolds_ratio_r if reynolds_ratio_r is not None else (r_raw if math.isfinite(r_raw) and r_raw > 0 else 0.35)))

    eps_alg = max(1e-14, 0.5 * float(error_budget))
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    q_s = max(1, int(math.ceil(math.log2(max(2, s_spar)))))
    ft_prod = max(1.0, norm_f1 * t_ev)
    log_inv_eps = max(1.0, math.log2(2.0 / eps_alg))

    if carleman_order is not None:
        n_c = max(1, int(carleman_order))
    elif r_eff < 0.99:
        n_c = max(2, int(math.ceil(math.log(max(2.0, 1.0 / eps_alg)) / max(0.05, math.log(1.0 / r_eff)))))
    else:
        n_c = max(6, int(math.ceil(log_inv_eps)))

    q_carl_anc = max(2, (n_c - 1) * q_n + int(math.ceil(math.log2(max(2, n_c + 1)))))

    if method == "semiclassical_nonlinear_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 3
        pauli_equiv = 2
        lam_equiv = float(norm_f1)
        parallel_factor = 1
    elif method == "carleman_euler_history_qlsa":
        # Liu et al. [426] Carleman + Euler QLSA: O(T^2 * n_C * s^2 / eps)
        m_eul = max(8, min(10_000_000, int(math.ceil((ft_prod ** 2) / max(1e-5, eps_alg)))))
        q_clk = max(3, int(math.ceil(math.log2(max(8, 2 * m_eul + 1)))))
        carl_q = max(24, min(200_000_000, int(math.ceil((ft_prod ** 2) * n_c * (s_spar ** 2) / max(1e-5, eps_alg)))))
        n_data = q_n
        anc = q_carl_anc + q_clk + q_s + 4
        queries = carl_q
        toffolis = int(carl_q * 4 * (n_c * q_n + q_clk + q_s))
        rotations = int(carl_q * 2 + q_clk * q_clk)
        pauli_equiv = n_c * s_spar * q_n
        lam_equiv = float(n_c * s_spar * norm_f1)
        parallel_factor = 1
    elif method == "krovi_carleman_taylor_qlsa":
        # Krovi [441] log-norm Carleman + BCOW Taylor QLSA: polylog(1/eps)!
        k_tay = max(2, int(math.ceil(math.log(max(4.0, ft_prod / eps_alg)) / max(1.0, math.log(max(2.72, log_inv_eps))))))
        q_hist = max(3, int(math.ceil(math.log2(max(8, 2 * int(math.ceil(ft_prod)) * (k_tay + 1))))))
        krovi_q = max(12, min(80_000_000, int(math.ceil(ft_prod * n_c * s_spar * k_tay * log_inv_eps))))
        n_data = q_n
        anc = q_carl_anc + q_hist + q_s + 3
        queries = krovi_q
        toffolis = int(krovi_q * 4 * (n_c * q_n + q_s + max(1, q_hist // 2)))
        rotations = int(krovi_q * 2)
        pauli_equiv = n_c * s_spar * q_n
        lam_equiv = float(n_c * s_spar * norm_f1)
        parallel_factor = max(1, n_c // 2)
    elif method == "reaction_diffusion_carleman_lchs":
        # Liu et al. [434] reaction-diffusion Carleman LCHS without history clocks
        q_lcu = max(3, int(math.ceil(math.log2(max(8, int(4.0 * (log_inv_eps ** 1.3)))))))
        rd_q = max(10, int(math.ceil(ft_prod * n_c * s_spar * (log_inv_eps ** 1.25))))
        n_data = q_n
        anc = q_carl_anc + q_lcu + q_s + 3
        queries = rd_q
        toffolis = int(rd_q * 4 * (n_c * q_n + q_s))
        rotations = int(rd_q * 2 + (1 << q_lcu))
        pauli_equiv = n_c * s_spar * q_n
        lam_equiv = float(n_c * norm_f1)
        parallel_factor = max(1, n_c // 2)
    elif method == "lloyd_nonlinear_schrodinger_mean_field":
        # Lloyd et al. [427]: m_copies ~ min(cap, ceil(T / eps)) symmetric bosonic registers
        m_mf = max(4, min(2048, int(math.ceil(max(2.0, t_ev / max(1e-3, math.sqrt(eps_alg)))))))
        mf_q = max(12, int(math.ceil((ft_prod ** 2) * s_spar / max(1e-4, eps_alg))))
        n_data = q_n
        anc = (m_mf - 1) * q_n + q_s + 2
        queries = mf_q
        toffolis = int(mf_q * 4 * (q_n + q_s))
        rotations = int(mf_q * 2)
        pauli_equiv = m_mf * s_spar * q_n
        lam_equiv = float(m_mf * norm_f1)
        parallel_factor = max(1, m_mf // 2)
    elif method == "leyton_osborne_euler_tree":
        # Leyton & Osborne [411]: 2^m copy tree scaling exponentially in T
        m_tree = max(3, min(14, int(math.ceil(ft_prod))))
        copies = 1 << m_tree
        n_data = q_n
        anc = min(50_000, (copies - 1) * q_n + m_tree)
        queries = copies * m_tree
        toffolis = int(queries * 6 * q_n)
        rotations = int(queries * 2)
        pauli_equiv = s_spar * q_n * m_tree
        lam_equiv = float(copies * norm_f1)
        parallel_factor = max(1, copies // 4)
    elif method == "engel_vlasov_hermite_hamiltonian":
        # Engel, Smith & Parker [417]: pure unitary sparse Hermite Hamiltonian simulation!
        vl_q = max(6, int(math.ceil(2.0 * ft_prod + 2.5 * log_inv_eps)))
        n_data = q_n
        anc = q_s + 3
        queries = vl_q
        toffolis = int(vl_q * 4 * (q_n + q_s))
        rotations = int(vl_q * 2)
        pauli_equiv = 2 * q_n
        lam_equiv = float(2.0 * norm_f1)
        parallel_factor = max(1, q_n // 4)
    elif method in ("sde_multilevel_monte_carlo_qae", "turbulent_mixing_pdf_qae"):
        # An et al. [443] / Rebentrost [448] / Xu et al. [444, 445]: O(1/eps) QAE rounds!
        qae_rounds = max(8, min(100_000_000, int(math.ceil((1.0 / max(1e-6, eps_alg)) * math.log2(max(4.0, 1.0 / eps_alg))))))
        q_pe = max(4, int(math.ceil(math.log2(max(16, qae_rounds)))))
        n_data = 1
        anc = q_n + q_pe + 4
        queries = qae_rounds
        toffolis = int(qae_rounds * 6 * q_n)
        rotations = int(qae_rounds * (q_n + 2))
        pauli_equiv = 4 * q_n
        lam_equiv = float(norm_f1)
        parallel_factor = 1
    elif method == "gonzalez_conde_black_scholes_ite":
        # Gonzalez-Conde et al. [449] Garman transform + QSVT/LCHS imaginary-time propagation
        bs_q = max(8, int(math.ceil(ft_prod * (log_inv_eps ** 1.2))))
        n_data = q_n
        anc = q_s + 4
        queries = bs_q
        toffolis = int(bs_q * 4 * (q_n + q_s))
        rotations = int(bs_q * 3 + q_n * q_n)
        pauli_equiv = 3 * q_n
        lam_equiv = float(norm_f1)
        parallel_factor = max(1, q_n // 2)
    else:
        tr_q = max(8, int(math.ceil(n_c * s_spar * ft_prod * log_inv_eps)))
        n_data = 1
        anc = 2 * q_n + q_carl_anc + 2
        queries = tr_q
        toffolis = int(tr_q * 4 * (n_c * q_n + q_s))
        rotations = int(tr_q * 2)
        pauli_equiv = 2 * n_c * q_n
        lam_equiv = float(n_c * norm_f1)
        parallel_factor = max(1, q_n // 2)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )


def estimate_discrete_log_resources(
    instance_or_bits: Any = 256,
    *,
    bit_length_n: int | None = None,
    short_exponent_bits: int | None = None,
    ekera_runs_tradeoff_s: int = 1,
    problem_type: str | None = None,
    method: str = "shor_bivariate_qft",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Discrete-log* (`discrete_log`) across Shor `[82]`, Proos–Zalka `[109]`,
    Roetteler–Naehrig–Svore–Lauter `[432]` ($9n + 2\\lceil\\log_2 n\\rceil + 10$ qubits,
    $448 n^3 \\log_2 n + 4090 n^3$ Toffolis), Ekerå `[385]` short-exponent DLP, and
    Childs–Ivanyos / Banin–Tsaban `[203, 204]` semigroup DLP, scaling smoothly to
    2048/4096-bit cryptographic moduli and NIST P-256/P-384/P-521 curves!
    """
    from tqg.algorithms.algebraic_number_theoretic.discrete_log.spec import (
        resolve_discrete_log_specification,
    )

    if isinstance(instance_or_bits, (int, float)):
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else instance_or_bits))
        r_bits = n_bits
        m_short = max(2, int(short_exponent_bits if short_exponent_bits is not None else max(2, n_bits // 4)))
        fam = "elliptic_curve" if problem_type == "elliptic_curve_dlp" else "modular_multiplicative"
    else:
        spec = resolve_discrete_log_specification(
            instance_or_bits,
            problem_type=problem_type,
            short_exponent_bits=short_exponent_bits,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        r_bits = max(1, int(spec.get("group_order_bits", n_bits)))
        m_short = max(
            2,
            int(
                short_exponent_bits
                if short_exponent_bits is not None
                else spec.get("short_exponent_bits", max(2, r_bits // 2))
            ),
        )
        fam = str(spec["group_family"])

    s_trade = max(1, int(ekera_runs_tradeoff_s))
    eps_syn = max(1e-15, 0.5 * float(error_budget))

    if method == "griffiths_niu_semiclassical_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 3
        pauli_equiv = 2
        lam_equiv = 1.0
        parallel_factor = 1
    elif method == "pohlig_hellman_dyadic_lifting":
        n_data = r_bits
        anc = 0
        queries = r_bits
        toffolis = 0
        rotations = int(r_bits * (r_bits + 1) // 2)
        pauli_equiv = r_bits
        lam_equiv = float(r_bits)
        parallel_factor = max(1, r_bits // 2)
    elif method == "elliptic_curve_proos_zalka" or (method == "auto" and fam == "elliptic_curve"):
        # Exact Roetteler, Naehrig, Svore & Lauter [Zoo #432] ASIACRYPT 2017 upper bound:
        # Qubits: 9n + 2*ceil(log2(n)) + 10 (with semiclassical phase recycling; or 2n data + arithmetic ancillas)
        total_rnsl = int(9 * n_bits + 2 * max(1, math.ceil(math.log2(max(2, n_bits)))) + 10)
        n_data = min(2 * n_bits, max(2, total_rnsl // 4))
        anc = max(1, total_rnsl - n_data)
        queries = 2 * n_bits
        toffolis = int(round(448.0 * (n_bits ** 3) * max(1.0, math.log2(max(2, n_bits))) + 4090.0 * (n_bits ** 3)))
        rotations = int(2 * n_bits * min(n_bits, 32))
        pauli_equiv = total_rnsl
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "ekera_short_dlp_asymmetric":
        # Ekera [Zoo #385] short-exponent DLP: (m + l) + l = m + 2*ceil(m/s) exponent qubits!
        l_ell = max(2, int(math.ceil(m_short / float(s_trade))))
        exp_q = m_short + 2 * l_ell
        n_data = exp_q
        anc = 2 * n_bits + 2
        queries = exp_q
        toffolis = int(round(1.5 * exp_q * (n_bits ** 2)))
        rotations = int((m_short + l_ell) * min(32, m_short + l_ell) + l_ell * min(32, l_ell))
        pauli_equiv = exp_q + n_bits
        lam_equiv = float(m_short)
        parallel_factor = max(1, n_bits // 4)
    elif method in ("semigroup_childs_ivanyos_hsp", "banin_tsaban_semigroup_reduction"):
        # Childs & Ivanyos [Zoo #203] / Banin & Tsaban [Zoo #204] semigroup DLP:
        exp_q = r_bits if method == "banin_tsaban_semigroup_reduction" else 2 * r_bits
        n_data = exp_q
        anc = 2 * n_bits + 2
        queries = exp_q + max(1, int(math.ceil(math.log2(max(2, n_bits)))))
        toffolis = int(2 * queries * (n_bits ** 2))
        rotations = int(exp_q * min(32, exp_q))
        pauli_equiv = exp_q + n_bits
        lam_equiv = float(r_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "kitaev_phase_kickback_qpe":
        n_data = r_bits
        anc = 2 * n_bits + 2
        queries = r_bits
        toffolis = int(2 * r_bits * (n_bits ** 2))
        rotations = int(r_bits * min(32, r_bits))
        pauli_equiv = r_bits + n_bits
        lam_equiv = float(r_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "boneh_lipton_hidden_linear_hsp":
        n_data = 2 * r_bits
        anc = r_bits + 2
        queries = 2
        toffolis = int(4 * (r_bits ** 2))
        rotations = int(2 * r_bits * min(32, r_bits))
        pauli_equiv = 3 * r_bits
        lam_equiv = float(r_bits)
        parallel_factor = max(1, r_bits // 2)
    else:
        # Shor [Zoo #82] bivariate modular DLP: 2*r_bits exponent qubits + ~2*n_bits modular arithmetic workspace
        n_data = 2 * r_bits
        anc = 2 * n_bits + 2
        queries = 2 * r_bits
        toffolis = int(4 * r_bits * (n_bits ** 2))
        rotations = int(2 * r_bits * min(32, r_bits))
        pauli_equiv = 2 * r_bits + n_bits
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )







def estimate_factoring_resources(
    instance_or_bits: Any = 2048,
    *,
    integer_n: int | None = None,
    bit_length_n: int | None = None,
    short_exponent_bits: int | None = None,
    ekera_runs_tradeoff_s: int = 1,
    problem_type: str | None = None,
    method: str = "ekera_hastad_short_dlp_factoring",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Factoring* (`factoring`) across Shor `[82, 125]` / Beauregard ($2n + 3$ qubits),
    Ekerå–Håstad `[384]` & Gidney–Ekerå `[431]` windowed RSA factoring ($3n + \\lceil 0.002 n \\lg n \\rceil + 16$
    logical qubits, $\\approx 2.81 \\times 10^9$ Toffolis and $\\sim 20\\text{M}$ physical qubits at
    RSA-2048), Grosshans et al. `[271]` single-query safe-semiprime factoring, Regev
    (`arXiv:2308.06572`) $\\mathcal{O}(n^{3/2})$-gate multidimensional Gaussian factoring,
    Bernstein et al. `[366]` GEECM, and Bernstein–Biasse–Mosca `[386]` $\\mathcal{O}(n^{2/3})$
    sublinear-qubit factoring, scaling smoothly to 1024/2048/4096/8192-bit moduli!
    """
    from tqg.algorithms.algebraic_number_theoretic.factoring.spec import (
        resolve_factoring_specification,
    )

    if integer_n is not None:
        spec = resolve_factoring_specification(
            None,
            problem_type=problem_type,
            integer_n=integer_n,
            short_exponent_bits=short_exponent_bits,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        m_short = max(2, int(short_exponent_bits if short_exponent_bits is not None else spec["short_exponent_bits"]))
    elif isinstance(instance_or_bits, (int, float)) and not isinstance(instance_or_bits, bool):
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else instance_or_bits))
        m_short = max(2, int(short_exponent_bits if short_exponent_bits is not None else max(2, n_bits // 2)))
    else:
        spec = resolve_factoring_specification(
            instance_or_bits,
            problem_type=problem_type,
            short_exponent_bits=short_exponent_bits,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        m_short = max(
            2,
            int(
                short_exponent_bits
                if short_exponent_bits is not None
                else spec.get("short_exponent_bits", max(2, n_bits // 2))
            ),
        )

    s_trade = max(1, int(ekera_runs_tradeoff_s))
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    lg_n = max(1.0, math.log2(max(2, n_bits)))

    if method == "griffiths_niu_semiclassical_residue_witness":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 3
        pauli_equiv = 2
        lam_equiv = 1.0
        parallel_factor = 1
    elif method == "compiled_modular_involution_qpe":
        n_data = max(3, min(n_bits, 64))
        anc = n_bits
        queries = 1
        toffolis = 0
        rotations = int(n_data * (n_data - 1) // 2)
        pauli_equiv = n_data + n_bits
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_data // 2)
    elif method == "parker_plenio_dqc1_order_trace":
        n_data = 1
        anc = 2 * n_bits
        queries = 1
        toffolis = int(2 * (n_bits ** 2))
        rotations = 1
        pauli_equiv = 1 + n_bits
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method in ("ekera_hastad_short_dlp_factoring", "auto") and (
        method == "ekera_hastad_short_dlp_factoring" or problem_type == "rsa_semiprime"
    ):
        # Gidney & Ekera [Zoo #431] + Ekera & Hastad [Zoo #384] windowed RSA semiprime factoring:
        # ~3n + ceil(0.002 * n * lg(n)) + 16 logical qubits; ~3.6 * n^3 / lg(n) Toffoli gates!
        l_ell = max(2, int(math.ceil(m_short / float(s_trade))))
        exp_steps = m_short + 2 * l_ell
        total_ge = int(3 * n_bits + math.ceil(0.002 * n_bits * lg_n) + 16)
        n_data = min(exp_steps, max(2, total_ge // 3))
        anc = max(1, total_ge - n_data)
        queries = exp_steps
        toffolis = max(4, int(round(3.6 * (n_bits ** 3) / (lg_n * max(1.0, 0.5 * (s_trade + 1))))))
        rotations = 0  # Semiclassical phase feedback + coset addition uses pure Toffoli/Clifford!
        pauli_equiv = total_ge
        lam_equiv = float(n_bits)
        parallel_factor = max(1, int(round(n_bits / max(1.0, 4.0 * lg_n))))
    elif method == "grosshans_safe_semiprime_single_query" or (method == "auto" and problem_type == "safe_semiprime"):
        # Grosshans, Lawson, Morain & Smith [Zoo #271]: ~0.5 n exponent steps!
        exp_steps = max(3, (n_bits // 2) + 3)
        n_data = exp_steps
        anc = 2 * n_bits + 2
        queries = exp_steps
        toffolis = max(4, int(round(1.25 * (n_bits ** 3) / lg_n)))
        rotations = int(exp_steps * min(32, exp_steps))
        pauli_equiv = exp_steps + n_bits
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "regev_multidimensional_gaussian_lattice" or (method == "auto" and problem_type == "multidimensional_lattice"):
        # Regev (arXiv:2308.06572): d = ceil(sqrt(n)), O(n^{3/2}) Toffoli gates per run!
        d_dim = max(2, int(math.ceil(math.sqrt(n_bits))))
        q_per_coord = max(3, int(math.ceil(0.5 * math.sqrt(n_bits) + lg_n)))
        n_data = d_dim * q_per_coord
        anc = 2 * n_bits + d_dim
        queries = d_dim * q_per_coord
        toffolis = max(4, int(round(12.0 * (n_bits ** 1.5) * lg_n)))
        rotations = int(d_dim * q_per_coord * min(24, q_per_coord))
        pauli_equiv = n_data + n_bits
        lam_equiv = float(math.sqrt(n_bits))
        parallel_factor = max(1, d_dim)
    elif method == "grover_elliptic_curve_ecm" or (method == "auto" and problem_type == "small_factor_ecm"):
        # Bernstein, Heninger, Lou & Valenta [Zoo #366] GEECM: ~10 * b_p qubits for b_p-bit factor
        b_p = max(4, min(n_bits // 2, int(round(2.0 * math.sqrt(n_bits)))))
        n_data = max(3, b_p)
        anc = 9 * b_p + 10
        queries = max(1, int(min(10**9, round(2.0 ** min(28.0, 0.5 * math.sqrt(b_p * max(1.0, math.log(b_p))))))))
        toffolis = max(4, int(queries * (b_p ** 2)))
        rotations = n_data
        pauli_equiv = n_data + anc
        lam_equiv = float(b_p)
        parallel_factor = max(1, b_p // 2)
    elif method == "bernstein_biasse_mosca_low_resource":
        # Bernstein, Biasse & Mosca [Zoo #386] sublinear O(n^{2/3}) logical qubits!
        sub_q = max(4, int(round(2.5 * (n_bits ** (2.0 / 3.0)))))
        n_data = max(2, sub_q // 2)
        anc = max(2, sub_q - n_data)
        queries = max(2, int(round(n_bits ** 1.5)))
        toffolis = max(4, int(queries * (sub_q ** 2)))
        rotations = n_data
        pauli_equiv = sub_q
        lam_equiv = float(sub_q)
        parallel_factor = max(1, sub_q // 4)
    elif method == "kitaev_eigenstate_order_qpe":
        # Beauregard / Kitaev semiclassical order QPE: 2n + 3 logical qubits
        n_data = 1
        anc = 2 * n_bits + 2
        queries = 2 * n_bits
        toffolis = int(4 * (n_bits ** 3))
        rotations = int(2 * n_bits * min(32, 2 * n_bits))
        pauli_equiv = 2 * n_bits + 3
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    else:
        # Shor [Zoo #82, #125] coherent 2n-bit exponent QFT + modular multiplication register:
        n_data = 2 * n_bits
        anc = 2 * n_bits + 2
        queries = 2 * n_bits
        toffolis = int(4 * (n_bits ** 3))
        rotations = int(2 * n_bits * min(32, 2 * n_bits))
        pauli_equiv = 4 * n_bits + 2
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )






def estimate_pells_equation_resources(
    instance_or_bits: Any = 2048,
    *,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    problem_type: str | None = None,
    method: str = "hallgren_irrational_hsp_qft",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Pell's Equation* (`pell_s_equation` / `pells_equation`) across Hallgren `[49]`
    irrational-period Abelian HSP ($5n + p + 14$ logical qubits, $\\widetilde{\\mathcal{O}}(n^4)$
    Gauss–Shanks NUCOMP reversible giant-step Toffolis), Schmidt `[131]` (`arXiv:0912.4807`)
    many-to-one compressed-register regulator HSP ($3n + p + 6$ logical qubits), Kitaev
    clean-ancilla infrastructure QPE, Biasse–Song / Hallgren `[49, 329]` bivariate Principal
    Ideal HSP, zero-Toffoli Richaud–Degert dyadic circuits, $\\mathsf{DQC1}$ hyperbolic Pell
    traces, and semiclassical interferometers, scaling smoothly to 1024/2048/4096/8192+ bit
    discriminants!
    """
    from tqg.algorithms.algebraic_number_theoretic.pells_equation.spec import (
        resolve_pells_equation_specification,
    )

    if discriminant_d is not None:
        spec = resolve_pells_equation_specification(
            None,
            problem_type=problem_type,
            discriminant_d=discriminant_d,
            bit_length_n=bit_length_n,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
    elif isinstance(instance_or_bits, (int, float)) and not isinstance(instance_or_bits, bool):
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else instance_or_bits))
    else:
        spec = resolve_pells_equation_specification(
            instance_or_bits,
            problem_type=problem_type,
            bit_length_n=bit_length_n,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))

    eps_syn = max(1e-15, 0.5 * float(error_budget))
    prec_bits = max(4, int(math.ceil(math.log2(1.0 / max(1e-15, float(error_budget))))))
    lg_n = max(1.0, math.log2(max(2, n_bits)))

    if method == "semiclassical_infrastructure_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 3
        pauli_equiv = 2
        lam_equiv = 1.0
        parallel_factor = 1
    elif method == "compiled_rd_type_regulator_circuit":
        n_data = max(4, min(n_bits + prec_bits, 128))
        anc = 0
        queries = 1
        toffolis = 0
        rotations = int(n_data + n_data * (n_data - 1) // 2)
        pauli_equiv = n_data
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_data // 2)
    elif method == "dqc1_pell_trace_witness":
        n_data = 1
        anc = 2 * n_bits
        queries = 1
        toffolis = int(4 * (n_bits ** 2))
        rotations = max(2, n_bits)
        pauli_equiv = 1 + n_bits
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "schmidt_compressed_regulator_hsp":
        # Schmidt [Zoo #131] (arXiv:0912.4807): omits fine micro-offset bins & auxiliary window wires!
        q_qft = int(n_bits + prec_bits + 2)
        n_data = q_qft
        anc = int(2 * n_bits + 4)
        queries = q_qft
        toffolis = max(8, int(round(1.9 * q_qft * (n_bits ** 2) * lg_n)))
        rotations = int(q_qft * min(32, q_qft))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "kitaev_infrastructure_eigenstate_qpe":
        q_pe = int(n_bits + prec_bits + 2)
        n_data = q_pe
        anc = int(2 * n_bits + 6)
        queries = q_pe
        toffolis = max(8, int(round(2.4 * q_pe * (n_bits ** 2) * lg_n)))
        rotations = int(q_pe * min(32, q_pe))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "principal_ideal_bivariate_hsp" or (method == "auto" and problem_type == "principal_ideal_distance"):
        # Hallgren [Zoo #49] / Biasse-Song [Zoo #329] bivariate PIP + Buchmann-Williams DLP:
        q_biv = int(2 * n_bits + prec_bits + 6)
        n_data = q_biv
        anc = int(3 * n_bits + 10)
        queries = q_biv
        toffolis = max(12, int(round(4.2 * q_biv * (n_bits ** 2) * lg_n)))
        rotations = int(q_biv * min(32, q_biv))
        pauli_equiv = n_data + anc
        lam_equiv = float(2 * n_bits)
        parallel_factor = max(1, n_bits // 3)
    elif method == "negative_pell_parity_qpe" or (method == "auto" and problem_type == "negative_pell"):
        q_qft = int(2 * n_bits + prec_bits + 5)
        n_data = 1 + q_qft
        anc = int(3 * n_bits + 8)
        queries = 1 + q_qft
        toffolis = max(8, int(round(3.1 * q_qft * (n_bits ** 2) * lg_n)))
        rotations = int(q_qft * min(32, q_qft))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "archimedean_unit_lattice_gaussian":
        q_qft = int(2 * n_bits + prec_bits + 4)
        n_data = q_qft
        anc = int(3 * n_bits + 10)
        queries = q_qft
        toffolis = max(8, int(round(3.4 * q_qft * (n_bits ** 2) * lg_n)))
        rotations = int(2 * q_qft * min(32, q_qft))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    else:
        # Hallgren [Zoo #49] canonical irrational-period Abelian HSP (and pell_factoring_ambiguous_midpoint):
        q_qft = int(2 * n_bits + prec_bits + 6)
        n_data = q_qft
        anc = int(3 * n_bits + 8)
        queries = q_qft
        toffolis = max(8, int(round(3.0 * q_qft * (n_bits ** 2) * lg_n)))
        rotations = int(q_qft * min(32, q_qft))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )






def estimate_principal_ideal_resources(
    instance_or_bits: Any = 2048,
    *,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    problem_type: str | None = None,
    method: str = "hallgren_bivariate_pip_hsp",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Principal Ideal* (`principal_ideal`) across Hallgren `[49]` bivariate irrational-period
    PIP HSP ($6n + p + 16$ logical qubits), Schmidt `[131]` (`arXiv:0912.4807`) low-qubit
    reduced-form PIP ($4n + p + 8$ logical qubits), Kitaev clean-ancilla shift-eigenstate QPE,
    Biasse & Song `[329]` (`SODA '16`) arbitrary-degree number-field $S$-unit lattice PIP
    (scaling polynomially in field degree $m = [K : \\mathbb{Q}]$), Cramer–Ducas–Peikert–Regev
    cyclotomic short-generator PIP, imaginary-quadratic class HSP, zero-Toffoli dyadic circuits,
    $\\mathsf{DQC1}$ traces, and semiclassical interferometers!
    """
    from tqg.algorithms.algebraic_number_theoretic.principal_ideal.spec import (
        resolve_principal_ideal_specification,
    )

    if any(x is not None for x in (discriminant_d, field_degree, cyclotomic_conductor_m)):
        spec = resolve_principal_ideal_specification(
            instance_or_bits if isinstance(instance_or_bits, str) else None,
            problem_type=problem_type,
            discriminant_d=discriminant_d,
            bit_length_n=bit_length_n,
            field_degree=field_degree,
            cyclotomic_conductor_m=cyclotomic_conductor_m,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        deg_m = max(2, int(field_degree if field_degree is not None else spec["field_degree"]))
        unit_rank = max(0, int(spec["unit_rank"]))
    elif isinstance(instance_or_bits, (int, float)) and not isinstance(instance_or_bits, bool):
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else instance_or_bits))
        deg_m = max(2, int(field_degree if field_degree is not None else 2))
        unit_rank = max(1, deg_m - 1)
    else:
        spec = resolve_principal_ideal_specification(
            instance_or_bits,
            problem_type=problem_type,
            bit_length_n=bit_length_n,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        deg_m = max(2, int(spec["field_degree"]))
        unit_rank = max(0, int(spec["unit_rank"]))

    eps_syn = max(1e-15, 0.5 * float(error_budget))
    prec_bits = max(4, int(math.ceil(math.log2(1.0 / max(1e-15, float(error_budget))))))
    lg_n = max(1.0, math.log2(max(2, n_bits)))

    if method == "semiclassical_pip_phase_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 3
        pauli_equiv = 2
        lam_equiv = 1.0
        parallel_factor = 1
    elif method == "compiled_dyadic_generator_circuit":
        q_dy = max(4, min(n_bits + prec_bits, 128))
        n_data = 1 + q_dy
        anc = 0
        queries = 1
        toffolis = 0
        rotations = int(q_dy + q_dy * (q_dy - 1) // 2)
        pauli_equiv = n_data
        lam_equiv = float(n_bits)
        parallel_factor = max(1, q_dy // 2)
    elif method == "dqc1_ideal_norm_trace_witness":
        n_data = 1
        anc = 2 * n_bits
        queries = 1
        toffolis = int(4 * (n_bits ** 2))
        rotations = max(4, n_bits)
        pauli_equiv = 1 + n_bits
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "schmidt_reduced_form_pip":
        q_biv = int(2 * n_bits + prec_bits + 4)
        n_data = q_biv
        anc = int(2 * n_bits + 4)
        queries = q_biv
        toffolis = max(10, int(round(2.5 * q_biv * (n_bits ** 2) * lg_n)))
        rotations = int(q_biv * min(32, q_biv))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "kitaev_shift_eigenstate_pip_qpe":
        q_pe = int(n_bits + prec_bits + 3)
        n_data = 1 + q_pe
        anc = int(2 * n_bits + 6)
        queries = q_pe
        toffolis = max(8, int(round(2.6 * q_pe * (n_bits ** 2) * lg_n)))
        rotations = int(q_pe * min(32, q_pe))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method in ("biasse_song_s_unit_pip", "cyclotomic_short_generator_pip") or (
        method == "auto" and problem_type in ("arbitrary_degree_pip", "cyclotomic_short_pip")
    ):
        s_card = max(2, int(min(1024, round(0.5 * (deg_m + lg_n) ** 2))))
        hsp_dim = max(2, unit_rank + min(48, s_card))
        n_data = int(hsp_dim * (n_bits + prec_bits))
        anc = int(2 * deg_m * n_bits + 8)
        queries = int(hsp_dim * (n_bits + prec_bits))
        toffolis = max(16, int(round(1.8 * (deg_m ** 2) * queries * (n_bits ** 2) * lg_n)))
        rotations = int(hsp_dim * (n_bits + prec_bits) * min(32, n_bits + prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(deg_m * n_bits)
        parallel_factor = max(1, (deg_m * n_bits) // 4)
    elif method == "imaginary_quadratic_class_hsp" or (method == "auto" and problem_type == "imaginary_quadratic_pip"):
        q_cl = int(n_bits + 6)
        n_data = 2 * q_cl
        anc = int(2 * n_bits + 6)
        queries = 2 * q_cl
        toffolis = max(8, int(round(2.2 * queries * (n_bits ** 2) * lg_n)))
        rotations = int(2 * q_cl * min(32, q_cl))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    else:
        q_biv = int(3 * n_bits + prec_bits + 6)
        n_data = q_biv
        anc = int(3 * n_bits + 10)
        queries = q_biv
        toffolis = max(12, int(round(4.2 * q_biv * (n_bits ** 2) * lg_n)))
        rotations = int(q_biv * min(32, q_biv))
        pauli_equiv = n_data + anc
        lam_equiv = float(2 * n_bits)
        parallel_factor = max(1, n_bits // 3)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )





def estimate_unit_group_resources(
    instance_or_bits: Any = 2048,
    *,
    quadratic_radicand_d: int | None = None,
    defining_polynomial: Sequence[int] | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    problem_type: str | None = None,
    method: str = "hallgren_regulator_lattice_hsp",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Unit Group* (`unit_group`) across Hallgren `[50]` (`STOC '05`) constant-degree
    irrational period-lattice HSP, Schmidt & Vollmer `[116]` (`STOC '05`) / Schmidt `[131]`
    low-qubit coarse Voronoï HSP, Eisenträger–Hallgren–Kitaev–Song `[213]` (`STOC '14`)
    arbitrary-degree continuous-$\\mathbb{R}^r$ Strided-Gaussian HSP ($\\mathrm{poly}(d, \\log|\\Delta_K|)$),
    Biasse & Song `[329]` (`SODA '16`) $S$-unit valuation-kernel HSP, cyclotomic circular-unit
    Galois QFTs, Kitaev clean-ancilla character QPE, torsion $\\mu(K)$ QPE, zero-Toffoli dyadic
    circuits, $\\mathsf{DQC1}$ regulator traces, and semiclassical interferometers!
    """
    from tqg.algorithms.algebraic_number_theoretic.unit_group.spec import (
        resolve_unit_group_specification,
    )

    if any(x is not None for x in (quadratic_radicand_d, defining_polynomial, field_degree, cyclotomic_conductor_m)):
        spec = resolve_unit_group_specification(
            instance_or_bits if isinstance(instance_or_bits, str) else None,
            problem_type=problem_type,
            defining_polynomial=defining_polynomial,
            quadratic_radicand_d=quadratic_radicand_d,
            bit_length_n=bit_length_n,
            field_degree=field_degree,
            cyclotomic_conductor_m=cyclotomic_conductor_m,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        deg_d = max(2, int(field_degree if field_degree is not None else spec["field_degree"]))
        unit_rank = max(0, int(spec["unit_rank"]))
    elif isinstance(instance_or_bits, (int, float)) and not isinstance(instance_or_bits, bool):
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else instance_or_bits))
        deg_d = max(2, int(field_degree if field_degree is not None else 2))
        unit_rank = max(1, deg_d - 1)
    else:
        spec = resolve_unit_group_specification(
            instance_or_bits,
            problem_type=problem_type,
            bit_length_n=bit_length_n,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        deg_d = max(2, int(spec["field_degree"]))
        unit_rank = max(0, int(spec["unit_rank"]))

    r_eff = max(1, unit_rank)
    eps_syn = max(1e-15, 0.5 * float(error_budget))
    prec_bits = max(4, int(math.ceil(math.log2(1.0 / max(1e-15, float(error_budget))))))
    lg_n = max(1.0, math.log2(max(2, n_bits)))
    lg_d = max(1.0, math.log2(max(2, deg_d)))

    if method == "semiclassical_regulator_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 3
        pauli_equiv = 2
        lam_equiv = 1.0
        parallel_factor = 1
    elif method == "compiled_dyadic_unit_lattice_circuit":
        q_dy = max(4, min(n_bits + prec_bits, 128))
        n_data = 1 + q_dy
        anc = 0
        queries = 1
        toffolis = 0
        rotations = int(q_dy + q_dy * (q_dy - 1) // 2)
        pauli_equiv = n_data
        lam_equiv = float(n_bits)
        parallel_factor = max(1, q_dy // 2)
    elif method == "dqc1_regulator_trace_witness":
        n_data = 1
        anc = 2 * n_bits
        queries = 1
        toffolis = int(3 * (n_bits ** 2))
        rotations = max(4, n_bits)
        pauli_equiv = 1 + n_bits
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "torsion_roots_of_unity_qpe" or (method == "auto" and unit_rank == 0):
        q_pe = max(6, int(math.ceil(2.0 * lg_d)) + prec_bits)
        n_data = q_pe
        anc = int(deg_d * max(4, int(lg_n)) + 4)
        queries = q_pe
        toffolis = max(6, int(round(1.6 * q_pe * (deg_d ** 2) * lg_n)))
        rotations = int(q_pe * min(32, q_pe))
        pauli_equiv = n_data + anc
        lam_equiv = float(deg_d)
        parallel_factor = max(1, deg_d // 2)
    elif method == "kitaev_archimedean_character_qpe":
        q_pe = int(r_eff * (n_bits + prec_bits) + 2)
        n_data = 1 + q_pe
        anc = int(2 * deg_d * n_bits + 6)
        queries = q_pe
        toffolis = max(8, int(round(2.4 * q_pe * (n_bits ** 2) * lg_n)))
        rotations = int(q_pe * min(32, q_pe))
        pauli_equiv = n_data + anc
        lam_equiv = float(r_eff * n_bits)
        parallel_factor = max(1, (r_eff * n_bits) // 4)
    elif method == "schmidt_vollmer_voronoi_hsp":
        # Schmidt & Vollmer [116] / Schmidt [131]: saves >= 2 * r * n_bits workspace qubits vs Hallgren [50]!
        q_hsp = int(r_eff * (2 * n_bits + prec_bits + 3))
        n_data = q_hsp
        anc = int(deg_d * n_bits + 6)
        queries = q_hsp
        toffolis = max(10, int(round(2.5 * (deg_d ** 2) * q_hsp * (n_bits ** 2) * lg_n)))
        rotations = int(q_hsp * min(32, 2 * n_bits + prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(r_eff * n_bits)
        parallel_factor = max(1, (deg_d * n_bits) // 4)
    elif method in ("ehks_continuous_gaussian_hsp", "cyclotomic_circular_unit_qft") or (
        method == "auto" and (deg_d >= 4 or problem_type in ("arbitrary_degree_unit_group", "cyclotomic_unit_group"))
    ):
        # Eisentrager-Hallgren-Kitaev-Song [213] (STOC '14): poly(d, n_bits) Strided-Gaussian continuous-R^r HSP!
        q_coord = int(2 * n_bits + int(math.ceil(4.0 * lg_d)) + prec_bits + 4)
        n_data = int(r_eff * q_coord)
        anc = int(2 * deg_d * n_bits + 8 * deg_d)
        queries = n_data
        toffolis = max(16, int(round(1.9 * (deg_d ** 2) * queries * (n_bits ** 2) * lg_n)))
        rotations = int(n_data * min(32, q_coord) + r_eff * 12 * q_coord)
        pauli_equiv = n_data + anc
        lam_equiv = float(deg_d * n_bits)
        parallel_factor = max(1, (deg_d * n_bits) // 4)
    elif method == "biasse_song_s_unit_kernel_hsp":
        s_card = max(2, int(min(1024, round(0.5 * (deg_d + lg_n) ** 2))))
        hsp_dim = max(2, r_eff + min(48, s_card))
        n_data = int(hsp_dim * (n_bits + prec_bits))
        anc = int(2 * deg_d * n_bits + 8)
        queries = n_data
        toffolis = max(16, int(round(1.8 * (deg_d ** 2) * queries * (n_bits ** 2) * lg_n)))
        rotations = int(n_data * min(32, n_bits + prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(deg_d * n_bits)
        parallel_factor = max(1, (deg_d * n_bits) // 4)
    else:
        # Hallgren [50] (STOC '05) constant-degree irrational period-lattice HSP: (3r * n_bits) data + (3r * n_bits) ideal/micro-offset ancillas!
        q_hsp = int(r_eff * (3 * n_bits + prec_bits + 4))
        n_data = q_hsp
        anc = int((2 * r_eff + deg_d) * n_bits + 10)
        queries = q_hsp
        toffolis = max(12, int(round(4.1 * (deg_d ** 2) * q_hsp * (n_bits ** 2) * lg_n)))
        rotations = int(q_hsp * min(32, 3 * n_bits + prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(2 * r_eff * n_bits)
        parallel_factor = max(1, (r_eff * n_bits) // 3)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )





def estimate_class_group_resources(
    instance_or_bits: Any = 2048,
    *,
    field_discriminant: int | None = None,
    defining_polynomial: Sequence[int] | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    problem_type: str | None = None,
    method: str = "hallgren_class_group_hsp",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Class Group* (`class_group`) across Hallgren's `[50]` (`STOC '05`) constant-degree
    Abelian HSP, Biasse & Song's `[329]` (`SODA '16`) arbitrary-degree $\\mathrm{poly}(d, \\log|\\Delta_K|)$
    $S$-unit valuation-matrix HSP, Schmidt & Vollmer's `[116]` low-qubit coarse Voronoï HSP,
    Gauss binary quadratic form composition order-finding QPE, non-cyclic product-group HSP,
    clean-ancilla character QPE, zero-Toffoli dyadic circuits, $\\mathsf{DQC1}$ trace witnesses,
    and differentiable semiclassical interferometers.
    """
    from tqg.algorithms.algebraic_number_theoretic.class_group.spec import (
        resolve_class_group_specification,
    )

    if any(x is not None for x in (field_discriminant, defining_polynomial, field_degree, cyclotomic_conductor_m)):
        spec = resolve_class_group_specification(
            instance_or_bits if isinstance(instance_or_bits, str) else "iq_disc_neg23_h3",
            problem_type=problem_type,
            defining_polynomial=defining_polynomial,
            field_discriminant=field_discriminant,
            bit_length_n=bit_length_n,
            field_degree=field_degree,
            cyclotomic_conductor_m=cyclotomic_conductor_m,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        deg_d = max(2, int(field_degree if field_degree is not None else spec["field_degree"]))
        unit_rank = max(0, int(spec["unit_rank"]))
    elif isinstance(instance_or_bits, dict):
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else instance_or_bits.get("bit_length_n", 32)))
        deg_d = max(2, int(field_degree if field_degree is not None else instance_or_bits.get("field_degree", 2)))
        unit_rank = max(0, int(instance_or_bits.get("unit_rank", 0)))
    elif isinstance(instance_or_bits, (int, float)) and not isinstance(instance_or_bits, bool):
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else abs(int(instance_or_bits))))
        deg_d = max(2, int(field_degree if field_degree is not None else 2))
        unit_rank = max(0, deg_d // 2 - 1)
    else:
        spec = resolve_class_group_specification(
            instance_or_bits,
            problem_type=problem_type,
            bit_length_n=bit_length_n,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        deg_d = max(2, int(spec["field_degree"]))
        unit_rank = max(0, int(spec["unit_rank"]))

    eps_syn = max(1e-15, 0.5 * float(error_budget))
    prec_bits = max(4, int(math.ceil(math.log2(1.0 / max(1e-15, float(error_budget))))))
    lg_n = max(1.0, math.log2(max(2, n_bits)))
    lg_d = max(1.0, math.log2(max(2, deg_d)))
    s_fb = max(2, int(min(128, round(0.4 * (deg_d + lg_n) ** 2))))

    if method == "semiclassical_class_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 1
        pauli_equiv = 2
        lam_equiv = 1.0
        parallel_factor = 1
    elif method == "compiled_dyadic_class_group_circuit":
        q_dy = max(4, min(n_bits + prec_bits, 128))
        n_data = q_dy
        anc = 0
        queries = 1
        toffolis = 0
        rotations = int(q_dy + q_dy * (q_dy - 1) // 2)
        pauli_equiv = n_data
        lam_equiv = float(n_bits)
        parallel_factor = max(1, q_dy // 2)
    elif method == "dqc1_class_group_trace_witness":
        n_data = 1
        anc = 2 * n_bits
        queries = 1
        toffolis = int(2 * (n_bits ** 2))
        rotations = max(4, n_bits)
        pauli_equiv = 1 + n_bits
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "kitaev_class_character_qpe":
        q_pe = int(n_bits + prec_bits)
        n_data = q_pe
        anc = int(deg_d * n_bits + 4)
        queries = q_pe
        toffolis = max(8, int(round(2.0 * q_pe * (n_bits ** 2) * lg_n)))
        rotations = int(q_pe * min(32, q_pe))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 4)
    elif method == "gauss_form_order_qpe":
        q_pe = int(2 * n_bits + prec_bits)
        n_data = q_pe
        anc = int(3 * n_bits + 8)
        queries = q_pe
        toffolis = max(12, int(round(3.5 * q_pe * (n_bits ** 2) * lg_n)))
        rotations = int(q_pe * min(32, q_pe))
        pauli_equiv = n_data + anc
        lam_equiv = float(2 * n_bits)
        parallel_factor = max(1, n_bits // 3)
    elif method == "noncyclic_abelian_class_group_hsp":
        q_hsp = int(2 * (n_bits + prec_bits))
        n_data = q_hsp
        anc = int(3 * n_bits + 10)
        queries = q_hsp
        toffolis = max(14, int(round(3.8 * q_hsp * (n_bits ** 2) * lg_n)))
        rotations = int(q_hsp * min(32, n_bits + prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(2 * n_bits)
        parallel_factor = max(1, n_bits // 3)
    elif method == "schmidt_vollmer_class_group_hsp":
        q_hsp = int((max(1, unit_rank) + 1) * (2 * n_bits + prec_bits))
        n_data = q_hsp
        anc = int(deg_d * n_bits + 8)
        queries = q_hsp
        toffolis = max(12, int(round(2.6 * (deg_d ** 2) * q_hsp * (n_bits ** 2) * lg_n)))
        rotations = int(q_hsp * min(32, 2 * n_bits + prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(deg_d * n_bits)
        parallel_factor = max(1, (deg_d * n_bits) // 4)
    elif method == "biasse_song_s_unit_class_group_hsp" or (
        method == "auto" and (deg_d >= 4 or problem_type in ("arbitrary_degree_class_group", "cyclotomic_class_group"))
    ):
        # Biasse & Song [329] (SODA '16): poly(d, log|Delta_K|) arbitrary-degree S-unit relation-lattice HSP
        hsp_dim = max(2, unit_rank + min(32, s_fb))
        n_data = int(hsp_dim * (n_bits + int(math.ceil(2.0 * lg_d)) + prec_bits))
        anc = int(2 * deg_d * n_bits + 8 * deg_d)
        queries = n_data
        toffolis = max(18, int(round(2.1 * (deg_d ** 2) * queries * (n_bits ** 2) * lg_n)))
        rotations = int(n_data * min(32, n_bits + prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(deg_d * n_bits)
        parallel_factor = max(1, (deg_d * n_bits) // 4)
    else:
        # Hallgren [50] (STOC '05): poly(log|Delta_K|) constant-degree class group Abelian HSP
        q_hsp = int(max(1, unit_rank + 1) * (2 * n_bits + prec_bits + 4))
        n_data = q_hsp
        anc = int((deg_d + 2) * n_bits + 10)
        queries = q_hsp
        toffolis = max(12, int(round(3.8 * (deg_d ** 2) * q_hsp * (n_bits ** 2) * lg_n)))
        rotations = int(q_hsp * min(32, 2 * n_bits + prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(2 * n_bits)
        parallel_factor = max(1, n_bits // 3)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )





def estimate_gauss_sums_resources(
    instance_or_bits: Any = 2048,
    *,
    field_p: int | None = None,
    extension_r: int | None = None,
    ring_modulus_n: int | None = None,
    bit_length_n: int | None = None,
    factorial_divisor_d: int | None = None,
    problem_type: str | None = None,
    method: str = "vandam_seroussi_qpe",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Gauss Sums* (`gauss_sums`) across van Dam & Seroussi's `[90]` finite-field, binary
    extension $\\mathbb{F}_{2^r}$, and finite-ring unit $(\\mathbb{Z}/N\\mathbb{Z})^\\times$ QPE/interferometers,
    $\\mathrm{DLP} \\le_P \\mathrm{GaussSum}$ phase-ratio circuits, Geraci & Lidar's `[47]` $\\mathrm{ICCC}_\\varepsilon$
    Potts/McEliece Gauss circuits, Tal's `[620]` cyclotomic Jacobi-sum modular factorial circuits,
    clean-ancilla character QPE, zero-Toffoli dyadic circuits, $\\mathsf{DQC1}$ trace witnesses,
    and differentiable semiclassical interferometers.
    """
    from tqg.algorithms.algebraic_number_theoretic.gauss_sums.spec import (
        resolve_gauss_sums_specification,
    )

    if any(x is not None for x in (field_p, extension_r, ring_modulus_n, factorial_divisor_d)):
        spec = resolve_gauss_sums_specification(
            instance_or_bits if isinstance(instance_or_bits, str) else "f5_quartic_primitive",
            problem_type=problem_type,
            field_p=field_p,
            extension_r=extension_r,
            ring_modulus_n=ring_modulus_n,
            bit_length_n=bit_length_n,
            factorial_divisor_d=factorial_divisor_d,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        r_deg = max(1, int(extension_r if extension_r is not None else (spec.get("extension_r") or 1)))
        fam = str(spec["domain_family"])
        is_gf2 = fam == "extension_field" and spec.get("field_p") == 2
        div_bits = (
            max(2, int(math.ceil(math.log2(max(2, int(factorial_divisor_d))))))
            if factorial_divisor_d is not None
            else int(spec.get("factorial_divisor_bits", max(2, n_bits // 5)))
        )
    elif isinstance(instance_or_bits, dict):
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else instance_or_bits.get("bit_length_n", 32)))
        r_deg = max(1, int(extension_r if extension_r is not None else (instance_or_bits.get("extension_r") or 1)))
        fam = str(instance_or_bits.get("domain_family", "prime_field"))
        is_gf2 = fam == "extension_field" and instance_or_bits.get("field_p") == 2
        div_bits = int(instance_or_bits.get("factorial_divisor_bits", max(2, n_bits // 5)))
    elif isinstance(instance_or_bits, (int, float)) and not isinstance(instance_or_bits, bool):
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else abs(int(instance_or_bits))))
        r_deg = max(1, int(extension_r if extension_r is not None else 1))
        fam = "prime_field"
        is_gf2 = False
        div_bits = max(2, n_bits // 5)
    else:
        spec = resolve_gauss_sums_specification(
            instance_or_bits,
            problem_type=problem_type,
            bit_length_n=bit_length_n,
        )
        n_bits = max(2, int(bit_length_n if bit_length_n is not None else spec["bit_length_n"]))
        r_deg = max(1, int(spec.get("extension_r") or 1))
        fam = str(spec["domain_family"])
        is_gf2 = fam == "extension_field" and spec.get("field_p") == 2
        div_bits = int(spec.get("factorial_divisor_bits", max(2, n_bits // 5)))

    eps_syn = max(1e-15, 0.5 * float(error_budget))
    prec_bits = max(4, int(math.ceil(math.log2(1.0 / max(1e-15, float(error_budget))))))
    lg_n = max(1.0, math.log2(max(2, n_bits)))

    if method == "semiclassical_gauss_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 1
        pauli_equiv = 2
        lam_equiv = 1.0
        parallel_factor = 1
    elif method == "compiled_dyadic_gauss_circuit":
        q_dy = max(4, min(n_bits + prec_bits, 128))
        n_data = q_dy
        anc = 0
        queries = 1
        toffolis = 0
        rotations = int(q_dy + q_dy * (q_dy - 1) // 2)
        pauli_equiv = n_data
        lam_equiv = float(n_bits)
        parallel_factor = max(1, q_dy // 2)
    elif method == "dqc1_gauss_trace_witness":
        n_data = 1
        anc = 2 * n_bits
        queries = 1
        toffolis = 0
        rotations = max(2, 2 * n_bits)
        pauli_equiv = 1 + n_bits
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 2)
    elif method == "binary_extension_trace_fourier" or (method == "auto" and is_gf2):
        n_data = prec_bits
        anc = int(2 * n_bits + 4)
        queries = max(1, 1 << min(12, prec_bits))
        toffolis = max(6, int(round(1.6 * queries * (n_bits ** 2) * lg_n)))
        rotations = int(n_bits + prec_bits * min(32, prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 3)
    elif method == "vandam_seroussi_hadamard_test":
        n_data = 1
        anc = int(2 * n_bits + 4)
        queries = 1
        toffolis = max(8, int(round(2.8 * (n_bits ** 2) * lg_n)))
        rotations = int(n_bits * min(32, n_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 3)
    elif method == "kitaev_clean_ancilla_gauss_qpe":
        n_data = prec_bits
        anc = int(2 * n_bits + 4)
        queries = max(2, 1 << min(12, prec_bits))
        toffolis = max(12, int(round(3.0 * queries * (n_bits ** 2) * lg_n)))
        rotations = int(queries * min(32, n_bits) + prec_bits * min(32, prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 3)
    elif method == "dlp_via_gauss_phase_shift":
        q_pe = int(n_bits + prec_bits)
        n_data = q_pe
        anc = int(2 * n_bits + 6)
        queries = 2 * q_pe
        toffolis = max(16, int(round(5.2 * q_pe * (n_bits ** 2) * lg_n)))
        rotations = int(2 * q_pe * min(32, n_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(2 * n_bits)
        parallel_factor = max(1, n_bits // 3)
    elif method == "potts_iccc_gauss_interferometer":
        n_data = prec_bits
        anc = int(2 * n_bits + 6)
        queries = max(2, r_deg * (1 << min(10, prec_bits)))
        toffolis = max(10, int(round(2.4 * queries * (n_bits ** 2) * lg_n)))
        rotations = int(queries * min(32, n_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 3)
    elif method == "tal_jacobi_factorial_qpe" or (method == "auto" and problem_type == "modular_factorial_jacobi_sum"):
        d_eff = min(4096, 1 << min(12, div_bits))
        n_data = int(prec_bits + div_bits)
        anc = int(3 * n_bits + 8)
        queries = max(3, 3 * d_eff)
        toffolis = max(18, int(round(3.4 * queries * (n_bits ** 2) * lg_n)))
        rotations = int(queries * min(32, n_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(3 * n_bits)
        parallel_factor = max(1, n_bits // 2)
    elif method == "finite_ring_unit_character_qpe" or (method == "auto" and fam == "finite_ring"):
        n_data = prec_bits
        anc = int(3 * n_bits + 6)
        queries = max(2, 1 << min(12, prec_bits))
        toffolis = max(14, int(round(3.6 * queries * (n_bits ** 2) * lg_n)))
        rotations = int(queries * min(32, n_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(2 * n_bits)
        parallel_factor = max(1, n_bits // 3)
    else:
        n_data = prec_bits
        anc = int(2 * n_bits + 4)
        queries = max(2, 1 << min(12, prec_bits))
        toffolis = max(12, int(round(2.8 * queries * (n_bits ** 2) * lg_n)))
        rotations = int(queries * min(32, n_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_bits)
        parallel_factor = max(1, n_bits // 3)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )




def estimate_structured_lattices_resources(
    instance_or_degree: Any = 512,
    *,
    cyclotomic_conductor_m: int | None = None,
    degree_n: int | None = None,
    module_rank_k: int | None = None,
    ideal_norm_bits: int | None = None,
    problem_type: str | None = None,
    method: str = "cdpr_cyclotomic_short_generator_hsp",
    error_budget: float = 1e-6,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Algebraically Structured Lattice Problems* (`structured_lattices`) across CDPR16 `[596]`
    + Biasse–Song `[329]` cyclotomic log-unit HSP, CDW21 `[597]` + DPW19 `[599]` Stickelberger
    class-relation HSP, PHS19 `[598]` & Bernard–Roux-Langlois `[600]` Twisted-PHS QPE, rank-$k$
    $\\mathcal{O}_K$-module Steinitz filtration QPE, clean-ancilla log-unit QPE, zero-Toffoli
    dyadic circuits, $\\mathsf{DQC1}$ Gram-phase trace witnesses, and differentiable interferometers.
    """
    from tqg.algorithms.algebraic_number_theoretic.structured_lattices.spec import (
        resolve_structured_lattices_specification,
    )

    if any(x is not None for x in (cyclotomic_conductor_m, degree_n, module_rank_k)):
        spec = resolve_structured_lattices_specification(
            instance_or_degree if isinstance(instance_or_degree, str) else "cyc_m1024_fhe_512d",
            problem_type=problem_type,
            cyclotomic_conductor_m=cyclotomic_conductor_m,
            degree_n=degree_n,
            module_rank_k=module_rank_k,
        )
        n_deg = max(2, int(degree_n if degree_n is not None else spec["degree_n"]))
        k_mod = max(1, int(module_rank_k if module_rank_k is not None else spec["module_rank_k"]))
        r_unit = max(1, int(spec["unit_rank_r"]) if int(spec["unit_rank_r"]) > 0 else n_deg // 2)
        norm_b = max(4, int(ideal_norm_bits if ideal_norm_bits is not None else spec["ideal_norm_bits"]))
    elif isinstance(instance_or_degree, dict):
        n_deg = max(2, int(degree_n if degree_n is not None else instance_or_degree.get("degree_n", 128)))
        k_mod = max(1, int(module_rank_k if module_rank_k is not None else instance_or_degree.get("module_rank_k", 1)))
        r_unit = max(1, int(instance_or_degree.get("unit_rank_r", max(1, n_deg // 2 - 1))))
        norm_b = max(4, int(ideal_norm_bits if ideal_norm_bits is not None else instance_or_degree.get("ideal_norm_bits", 2 * n_deg)))
    elif isinstance(instance_or_degree, (int, float)) and not isinstance(instance_or_degree, bool):
        n_deg = max(2, abs(int(instance_or_degree)))
        k_mod = max(1, int(module_rank_k if module_rank_k is not None else 1))
        r_unit = max(1, n_deg // 2)
        norm_b = max(8, int(ideal_norm_bits if ideal_norm_bits is not None else 2 * n_deg))
    else:
        spec = resolve_structured_lattices_specification(
            instance_or_degree,
            problem_type=problem_type,
        )
        n_deg = max(2, int(spec["degree_n"]))
        k_mod = max(1, int(spec["module_rank_k"]))
        r_unit = max(1, int(spec["unit_rank_r"]) if int(spec["unit_rank_r"]) > 0 else max(1, n_deg // 2))
        norm_b = max(4, int(ideal_norm_bits if ideal_norm_bits is not None else spec["ideal_norm_bits"]))

    eps_syn = max(1e-15, 0.5 * float(error_budget))
    prec_bits = max(6, int(math.ceil(math.log2(1.0 / max(1e-15, float(error_budget))))))
    dim_tot = n_deg * k_mod
    lg_n = max(1.0, math.log2(max(2, dim_tot)))

    if method == "semiclassical_log_unit_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 1
        pauli_equiv = 2
        lam_equiv = 1.0
        parallel_factor = 1
    elif method == "compiled_dyadic_log_unit_circuit":
        q_dy = max(4, min(prec_bits + int(math.ceil(lg_n)), 128))
        n_data = q_dy
        anc = 0
        queries = 1
        toffolis = 0
        rotations = int(q_dy + q_dy * (q_dy - 1) // 2)
        pauli_equiv = n_data
        lam_equiv = float(dim_tot)
        parallel_factor = max(1, q_dy // 2)
    elif method == "dqc1_ideal_theta_trace_witness":
        q_w = max(2, int(math.ceil(lg_n)))
        n_data = 1
        anc = 2 * q_w
        queries = 1
        toffolis = 0
        rotations = 2 * q_w
        pauli_equiv = 1 + q_w
        lam_equiv = float(dim_tot)
        parallel_factor = max(1, q_w)
    elif method == "module_to_ideal_filtration_qpe" or k_mod > 1:
        n_data = int(k_mod * prec_bits)
        anc = int(2 * dim_tot + norm_b + 8)
        queries = max(2, k_mod * (1 << min(10, prec_bits)))
        toffolis = max(24, int(round(3.8 * queries * (dim_tot**2) * lg_n)))
        rotations = int(queries * min(64, dim_tot))
        pauli_equiv = n_data + anc
        lam_equiv = float(dim_tot)
        parallel_factor = max(1, dim_tot // 3)
    elif method in ("phs_preprocessed_ideal_svp_qpe", "twisted_phs_product_formula_qpe"):
        tw_saving = 0.82 if method == "twisted_phs_product_formula_qpe" else 1.0
        n_data = int(r_unit * prec_bits // max(1, min(r_unit, 4)) + prec_bits)
        anc = int(2 * n_deg + norm_b + 6)
        queries = max(2, 1 << min(10, prec_bits))
        toffolis = max(18, int(round(tw_saving * 2.9 * queries * (n_deg**2) * lg_n)))
        rotations = int(queries * min(48, n_deg))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_deg)
        parallel_factor = max(1, n_deg // 3)
    elif method == "cdw_stickelberger_ideal_svp_hsp":
        s_rel = max(2, int(math.ceil(1.5 * n_deg * lg_n)))
        n_data = int(min(s_rel, 4 * n_deg) * max(4, prec_bits // 2))
        anc = int(3 * n_deg + norm_b + 8)
        queries = max(4, s_rel)
        toffolis = max(28, int(round(4.2 * s_rel * (n_deg**2) * lg_n)))
        rotations = int(n_data * min(32, prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(2 * n_deg)
        parallel_factor = max(1, n_deg // 2)
    else:
        # cdpr_cyclotomic_short_generator_hsp / biasse_song_s_unit_lattice_hsp / kitaev_clean_ancilla_log_unit_qpe
        n_data = int(max(1, r_unit) * max(4, prec_bits // 2) + prec_bits)
        anc = int(2 * n_deg + norm_b + 6)
        queries = max(2, r_unit + int(math.ceil(n_deg * lg_n)))
        toffolis = max(20, int(round(3.2 * queries * (n_deg**2) * lg_n)))
        rotations = int(n_data * min(32, prec_bits))
        pauli_equiv = n_data + anc
        lam_equiv = float(n_deg)
        parallel_factor = max(1, n_deg // 2)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )


def estimate_spectral_sums_resources(
    instance_or_dim: Any = "hypercube_spd_q40",
    *,
    problem_type: str | None = None,
    dimension_n: int | None = None,
    row_sparsity: int | None = None,
    condition_number: float | None = None,
    schatten_p: float | None = None,
    method: str = "luongo_shao_qsvt_chebyshev_trace",
    error_budget: float = 1e-4,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Estimating Determinants and Other Spectral Sums* (`estimating_determinants_and_other_spectral_sums` /
    `spectral_sums`), scaling analytically to $N = 2^{60} > 10^{18}$ dimensions across
    Giovannetti–Lloyd–Maccone `[528]` QPE spectral sampling, Luongo–Shao `[527]` QSVT + QAE
    block-encoded trace estimation, Mercator LCU, Schwinger–Frullani heat kernels,
    Jordan–Wielandt singular-value dilations, Kirchhoff minors, Walsh–Hadamard / $\\mathrm{QFT}_N$
    diagonalizers, and $\\mathsf{DQC1}$ purified traces.
    """
    from tqg.algorithms.optimization_numerics_ml.spectral_sums.spec import (
        resolve_spectral_sums_specification,
    )

    if isinstance(instance_or_dim, dict) and "dimension_n" in instance_or_dim and "matrix_family" in instance_or_dim:
        spec = instance_or_dim
    elif isinstance(instance_or_dim, (int, float)) and not isinstance(instance_or_dim, bool):
        spec = resolve_spectral_sums_specification(
            int(instance_or_dim),
            problem_type=problem_type,
            dimension_n=int(dimension_n if dimension_n is not None else instance_or_dim),
            row_sparsity=row_sparsity,
            schatten_p=schatten_p,
        )
    else:
        spec = resolve_spectral_sums_specification(
            instance_or_dim,
            problem_type=problem_type,
            dimension_n=dimension_n,
            row_sparsity=row_sparsity,
            schatten_p=schatten_p,
        )

    n_dim = max(2, int(dimension_n if dimension_n is not None else max(spec["dimension_m"], spec["dimension_n"])))
    s_row = max(1, int(row_sparsity if row_sparsity is not None else spec["row_sparsity"]))
    pt = str(problem_type or spec["problem_type"])
    p_val = float(schatten_p if schatten_p is not None else spec.get("schatten_p", 2.0))
    eps = max(1e-12, float(error_budget))
    eps_syn = max(1e-15, 0.5 * eps)

    q_sys = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
    l_min = float(spec.get("lambda_min", 1.0))
    l_max = float(spec.get("lambda_max", max(2.0, float(s_row))))
    kappa = max(
        1.0,
        float(condition_number) if condition_number is not None else (l_max / max(1e-12, abs(l_min))),
    )
    if spec.get("matrix") is not None and condition_number is None and n_dim <= 64:
        svs = np.linalg.svd(spec["matrix"], compute_uv=False)
        nz = svs[svs > 1e-12 * max(1.0, float(svs[0]))]
        if len(nz) > 0:
            kappa = max(1.0, float(svs[0]) / float(nz[-1]))
            l_max = float(svs[0])

    prec_bits = max(4, int(math.ceil(math.log2(1.0 / eps))))
    qae_mult = max(2, int(math.ceil(1.0 / max(1e-6, eps))))

    if method == "semiclassical_spectral_sum_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 1
        pauli_equiv = 2
        lam_equiv = max(1.0, l_max)
        parallel_factor = 1
    elif method == "walsh_circulant_fourier_logdet":
        is_circ = spec.get("matrix_family") == "circulant_spd"
        n_data = 1
        anc = 2 * q_sys
        queries = 1
        toffolis = 0
        rotations = int(q_sys * (q_sys + 1) // 2 if is_circ else 2 * q_sys)
        pauli_equiv = max(2, q_sys + 1)
        lam_equiv = max(1.0, l_max)
        parallel_factor = max(1, q_sys // 2)
    elif method == "glm_quantum_spectral_sampling_qpe":
        # Giovannetti-Lloyd-Maccone [528]: m = ceil(log2(4 * kappa / eps)), N_mc = O(1 / eps^2)
        m_pe = max(4, int(math.ceil(math.log2(max(8.0, 4.0 * kappa / eps)))))
        n_data = 1
        anc = int(m_pe + 2 * q_sys + max(2, int(math.ceil(math.log2(max(2, s_row))))))
        mc_shots = max(4, int(math.ceil(4.0 / (eps * eps))))
        queries = int(mc_shots * ((1 << min(24, m_pe)) - 1))
        toffolis_per_u = max(4, int(round(4.0 * s_row * q_sys)))
        toffolis = int(min(10**14, queries * toffolis_per_u))
        rotations = int(min(10**13, mc_shots * (m_pe * m_pe + 2 * m_pe * q_sys)))
        pauli_equiv = s_row * q_sys
        lam_equiv = float(s_row * l_max)
        parallel_factor = max(1, q_sys // 2)
    elif method == "mercator_taylor_logdet_lcu":
        k_ord = max(4, int(math.ceil(kappa * math.log(2.0 / eps))))
        q_lcu = max(2, int(math.ceil(math.log2(max(2, k_ord + 1)))))
        n_data = 1
        anc = int(q_lcu + 2 * q_sys + max(2, int(math.ceil(math.log2(max(2, s_row))))))
        queries = int(k_ord * min(qae_mult, 10**7))
        toffolis = int(queries * max(4, 3 * s_row * q_sys))
        rotations = int(queries * (q_lcu + 2))
        pauli_equiv = s_row * q_sys
        lam_equiv = float(s_row * l_max)
        parallel_factor = max(1, q_sys // 2)
    elif method == "schwinger_frullani_heat_kernel_lchs":
        n_quad = max(8, int(math.ceil(2.0 * math.log(2.0 / eps) * math.sqrt(kappa))))
        q_lcu = max(2, int(math.ceil(math.log2(max(2, n_quad)))))
        n_data = 1
        anc = int(q_lcu + 2 * q_sys + 4)
        queries = int(n_quad * min(qae_mult, 10**7))
        toffolis = int(queries * max(4, 3 * s_row * q_sys))
        rotations = int(queries * (q_lcu + q_sys))
        pauli_equiv = s_row * q_sys
        lam_equiv = float(s_row * l_max)
        parallel_factor = max(1, q_sys // 2)
    elif method == "dqc1_purified_spectral_trace":
        deg_d = max(4, int(math.ceil(kappa * math.log(2.0 / eps))))
        n_data = 1
        anc = int(2 * q_sys + max(2, int(math.ceil(math.log2(max(2, s_row))))))
        mc_shots = max(4, int(math.ceil(1.0 / (eps * eps))))
        queries = int(deg_d * min(mc_shots, 10**8))
        toffolis = int(queries * max(4, 3 * s_row * q_sys))
        rotations = int(queries * 2)
        pauli_equiv = s_row * q_sys
        lam_equiv = float(s_row * l_max)
        parallel_factor = max(1, q_sys // 2)
    elif method == "jordan_wielandt_schatten_singular_qsvt":
        deg_jw = max(6, int(math.ceil((kappa + math.sqrt(max(1.0, p_val))) * math.log(2.0 / eps))))
        n_data = 1
        anc = int(1 + 2 * (q_sys + 1) + max(2, int(math.ceil(math.log2(max(2, s_row))))))
        queries = int(deg_jw * min(qae_mult, 10**7))
        toffolis = int(queries * max(6, 4 * s_row * (q_sys + 1)))
        rotations = int(queries * 3)
        pauli_equiv = 2 * s_row * (q_sys + 1)
        lam_equiv = float(s_row * l_max)
        parallel_factor = max(1, q_sys // 2)
    elif method == "kirchhoff_laplacian_minor_logdet":
        deg_k = (
            3
            if pt == "triangle_count_trace"
            else max(6, int(math.ceil(kappa * math.log(max(4.0, n_dim / eps)))))
        )
        n_data = 1
        anc = int(1 + 2 * q_sys + max(2, int(math.ceil(math.log2(max(2, s_row))))))
        queries = int(deg_k * min(qae_mult, 10**7))
        toffolis = int(queries * max(4, 4 * s_row * q_sys))
        rotations = int(queries * 2)
        pauli_equiv = s_row * q_sys
        lam_equiv = float(s_row * l_max)
        parallel_factor = max(1, q_sys // 2)
    elif method == "von_neumann_entropy_chebyshev_qsvt":
        deg_vn = max(8, int(math.ceil(kappa * (math.log(max(4.0, kappa / eps)) ** 2))))
        n_data = 1
        anc = int(1 + 2 * q_sys + max(2, int(math.ceil(math.log2(max(2, s_row))))))
        queries = int(deg_vn * min(qae_mult, 10**7))
        toffolis = int(queries * max(4, 4 * s_row * q_sys))
        rotations = int(queries * 2)
        pauli_equiv = s_row * q_sys
        lam_equiv = float(s_row * l_max)
        parallel_factor = max(1, q_sys // 2)
    elif method == "coherent_qae_spectral_sum":
        m_qae = prec_bits
        deg_inner = max(4, int(math.ceil(kappa * math.log(max(4.0, kappa / eps)))))
        n_data = 1
        anc = int(m_qae + 1 + 2 * q_sys + max(2, int(math.ceil(math.log2(max(2, s_row))))))
        queries = int(deg_inner * ((1 << min(24, m_qae)) - 1))
        toffolis = int(queries * max(4, 4 * s_row * q_sys))
        rotations = int(queries * 2 + m_qae * m_qae)
        pauli_equiv = s_row * q_sys
        lam_equiv = float(s_row * l_max)
        parallel_factor = max(1, q_sys // 2)
    else:
        # Default: Luongo & Shao [527] QSVT Chebyshev Block-Encoding + Purified QAE (Theorems 3.3-3.7)
        kappa_pow = (kappa ** 2) if pt == "trace_inverse" else kappa
        deg_ls = max(6, int(math.ceil(kappa_pow * math.log(max(4.0, math.log(max(4.0, kappa)) / eps)))))
        n_data = 1
        anc = int(1 + 2 * q_sys + max(2, int(math.ceil(math.log2(max(2, s_row))))))
        queries = int(deg_ls * min(qae_mult, 10**7))
        toffolis = int(queries * max(4, 4 * s_row * q_sys))
        rotations = int(queries * 2)
        pauli_equiv = s_row * q_sys
        lam_equiv = float(s_row * l_max)
        parallel_factor = max(1, q_sys // 2)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + 4 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_equiv,
        one_norm=lam_equiv,
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )




def estimate_decoded_quantum_interferometry_resources(
    instance_or_m: Any = "opi_reed_solomon_f65537_m65536",
    *,
    problem_type: str | None = None,
    num_constraints_m: int | None = None,
    num_variables_n: int | None = None,
    field_p: int | None = None,
    subset_size_r: int | None = None,
    decoding_radius_ell: int | None = None,
    method: str = "dqi_reed_solomon_opi",
    error_budget: float = 1e-4,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    r"""Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Optimization by Decoded Quantum Interferometry* (`optimization_by_decoded_quantum_interferometry` /
    `decoded_quantum_interferometry`), scaling analytically to $m = 10^6+$ constraints and
    cryptographic finite fields $\mathbb{F}_p$ across Reed–Solomon Berlekamp–Welch decoding
    `[453]`, Chailloux–Tillich Koetter–Vardy soft decoding `[534]`, sparse LDPC Belief
    Propagation `[453]`, Gu–Jordan Hermitian AG codes `[547]`, Parekh MaxCut cycle decoding
    `[545]`, and Schmidhuber et al. Hamiltonian DQI `[546]`.
    """
    from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.spec import (
        resolve_decoded_quantum_interferometry_specification,
    )

    if isinstance(instance_or_m, dict) and "num_constraints_m" in instance_or_m and "field_p" in instance_or_m:
        spec = instance_or_m
    elif isinstance(instance_or_m, (int, float)) and not isinstance(instance_or_m, bool):
        spec = resolve_decoded_quantum_interferometry_specification(
            int(instance_or_m),
            problem_type=problem_type,
            num_constraints_m=int(num_constraints_m if num_constraints_m is not None else instance_or_m),
            num_variables_n=num_variables_n,
            field_p=field_p,
            subset_size_r=subset_size_r,
            decoding_radius_ell=decoding_radius_ell,
        )
    else:
        spec = resolve_decoded_quantum_interferometry_specification(
            instance_or_m,
            problem_type=problem_type,
            num_constraints_m=num_constraints_m,
            num_variables_n=num_variables_n,
            field_p=field_p,
            subset_size_r=subset_size_r,
            decoding_radius_ell=decoding_radius_ell,
        )

    m = max(2, int(num_constraints_m if num_constraints_m is not None else spec["num_constraints_m"]))
    n = max(1, int(num_variables_n if num_variables_n is not None else spec["num_variables_n"]))
    p = max(2, int(field_p if field_p is not None else spec["field_p"]))
    pt = str(problem_type or spec["problem_type"])
    ell = max(1, int(decoding_radius_ell if decoding_radius_ell is not None else max(1, spec["decoding_radius_ell"])))
    sparsity = max(1, int(spec.get("clause_sparsity", min(n, 3 if pt == "ldpc_sparse_xorsat" else n))))
    eps = max(1e-12, float(error_budget))
    eps_syn = max(1e-15, 0.5 * eps)

    ag_q2 = int(spec.get("ag_field_size", p))
    bits_sym = max(1, int(math.ceil(math.log2(max(2, ag_q2 if pt == "hermitian_ag_hopi" else p)))))

    if method == "semiclassical_dqi_jacobi_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 1
        parallel_factor = 1
    elif method == "coherent_qae_dqi_satisfaction":
        qae_bits = max(4, int(math.ceil(math.log2(1.0 / eps))))
        qae_calls = (1 << min(20, qae_bits)) - 1
        n_data = 1
        anc = qae_bits + (n + m) * bits_sym + max(4, 2 * ell * bits_sym)
        queries = qae_calls
        base_toff = 4 * m * ell * (bits_sym ** 2)
        toffolis = int(queries * base_toff)
        rotations = int(queries * (m + n * bits_sym) + qae_bits * qae_bits)
        parallel_factor = max(1, n // 2)
    elif method == "chailloux_tillich_soft_decoder_dqi":
        mult_kv = 4
        ell_soft = max(ell, int(math.floor(m * (1.0 - math.sqrt(max(0.0, 1.0 - float(n) / float(m)))))))
        n_data = n * bits_sym
        anc = m * bits_sym + max(8, 3 * mult_kv * ell_soft * bits_sym)
        queries = 1
        dicke_toff = 2 * m * max(1, int(math.ceil(math.log2(ell_soft + 1)))) * bits_sym
        kv_toff = 8 * m * ell_soft * mult_kv * (bits_sym ** 2)
        toffolis = int(dicke_toff + kv_toff)
        rotations = int(ell_soft + m * min(8, p - 1) + n * (bits_sym ** 2))
        parallel_factor = max(1, m // 8)
    elif method == "dqi_ldpc_belief_propagation":
        bp_iters = max(6, int(math.ceil(2.0 * math.log2(max(4, m)))))
        llr_bits = 6
        n_data = n
        anc = m + bp_iters * sparsity * llr_bits + max(4, int(math.ceil(math.log2(ell + 2))))
        queries = bp_iters
        dicke_toff = 2 * m * max(1, int(math.ceil(math.log2(ell + 1))))
        bp_toff = 4 * bp_iters * m * sparsity * llr_bits
        toffolis = int(dicke_toff + bp_toff)
        rotations = int(ell + m)
        parallel_factor = max(1, m // max(2, 2 * sparsity))
    elif method == "gu_jordan_algebraic_geometry_dqi":
        genus_g = int(spec.get("ag_curve_genus", max(1, m // 32)))
        n_data = n * bits_sym
        anc = m * bits_sym + max(6, 2 * (ell + genus_g) * bits_sym)
        queries = 1
        dicke_toff = 2 * m * max(1, int(math.ceil(math.log2(ell + 1)))) * bits_sym
        bms_toff = 6 * m * (ell + genus_g) * (bits_sym ** 2)
        toffolis = int(dicke_toff + bms_toff)
        qft_rots = 0 if (ag_q2 & (ag_q2 - 1)) == 0 else n * (bits_sym ** 2)
        rotations = int(ell + m * min(8, ag_q2 - 1) + qft_rots)
        parallel_factor = max(1, m // 8)
    elif method == "hamiltonian_dqi_pauli_gibbs":
        n_data = n
        anc = n + m + 2 * n + max(4, 2 * ell)
        queries = 1
        toffolis = int(4 * m * sparsity + 4 * m * ell)
        rotations = int(ell + m)
        parallel_factor = max(1, n // 2)
    else:
        n_data = n * bits_sym
        anc = m * bits_sym + max(4, 2 * ell * bits_sym)
        queries = 1
        dicke_toff = 2 * m * max(1, int(math.ceil(math.log2(ell + 1)))) * bits_sym
        dec_toff = 6 * m * (ell + 1) * (bits_sym ** 2) if p > 2 else 2 * m * max(1, ell)
        toffolis = int(dicke_toff + dec_toff)
        qft_rots = 0 if p == 2 else n * (bits_sym ** 2)
        rotations = int(ell + m * (1 if p == 2 else min(8, p - 1)) + qft_rots)
        parallel_factor = max(1, m // 8)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, rotations / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + m * sparsity * bits_sym + 2 * (n_data + anc))

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    target_per_step = 0.01 / max(1, total_logical * max(1, t_depth))
    d_raw = 2.0 * math.log(0.1 / max(target_per_step, 1e-300)) / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=m,
        one_norm=float(m),
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )


def estimate_quantum_approximate_optimization_resources(
    instance_or_n: Any = "labs_sidelobe_n64",
    *,
    problem_type: str | None = None,
    num_variables_n: int | None = None,
    num_clauses_m: int | None = None,
    depth_p: int | None = None,
    ksat_arity_k: int | None = None,
    grover_iterations: int | None = None,
    method: str = "auto",
    error_budget: float = 1e-4,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    r"""Compute analytical Fault-Tolerant Logical & Surface-Code Physical resource estimates
    for *Quantum Approximate Optimization* (`quantum_approximate_optimization` / `qaoa`),
    scaling analytically to $n = 10{,}000+$ variables across Farhi–Goldstone–Gutmann `[242, 243]`
    MaxCut & `Max-E3LIN2`, Shaydulin et al. `[451]` `LABS` quartic sidelobe & Grover-QAOA,
    Boulebnane & Montanaro `[476]` random $k$-SAT Grover-QAOA, Farhi–Gutmann–Ranard–Villalonga
    `[531]` high-girth $3$-regular graphs, and Boulebnane et al. `[532]` spin-boson
    Sherrington–Kirkpatrick parallel matching networks.
    """
    from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.spec import (
        resolve_quantum_approximate_optimization_specification,
    )

    if isinstance(instance_or_n, dict) and "num_variables_n" in instance_or_n and "problem_type" in instance_or_n:
        spec = instance_or_n
    else:
        spec = resolve_quantum_approximate_optimization_specification(
            instance_or_n,
            problem_type=problem_type,
            num_variables_n=num_variables_n,
            depth_p=depth_p,
        )

    n = max(2, int(num_variables_n if num_variables_n is not None else spec["num_variables_n"]))
    m = max(1, int(num_clauses_m if num_clauses_m is not None else spec["num_clauses_m"]))
    p = max(1, int(depth_p if depth_p is not None else spec["default_depth_p"]))
    pt = str(problem_type or spec["problem_type"])
    k_ar = max(2, int(ksat_arity_k if ksat_arity_k is not None else spec.get("ksat_arity_k", 3)))
    d_max = max(1, int(spec.get("max_degree", 3)))
    eps = max(1e-12, float(error_budget))
    eps_syn = max(1e-15, 0.5 * eps)

    eff_method = method
    if eff_method == "auto":
        if pt == "labs_merit_factor":
            eff_method = "labs_quartic_sidelobe_qaoa"
        elif pt == "boolean_ksat":
            eff_method = "boulebnane_ksat_clause_qaoa"
        elif pt == "max_e3lin2":
            eff_method = "max_e3lin2_bounded_degree_qaoa"
        elif pt == "high_girth_3regular_maxcut":
            eff_method = "high_girth_tree_fixed_angle_qaoa"
        elif pt == "sherrington_kirkpatrick":
            eff_method = "sk_spin_boson_swap_network_qaoa"
        elif pt == "hamming_constrained_bisection":
            eff_method = "xy_hamming_constrained_qaoa"
        else:
            eff_method = "farhi_standard_qaoa"

    if eff_method == "semiclassical_qaoa_expectation_interferometer":
        n_data = 1
        anc = 1
        queries = 1
        toffolis = 0
        rotations = 1
        cliffords_layer = 4
        parallel_factor = 1
    else:
        n_data = n
        if eff_method == "labs_quartic_sidelobe_qaoa" or pt == "labs_merit_factor":
            n2 = int(spec.get("labs_2body_terms", sum(n - 2 * k for k in range(1, (n - 1) // 2 + 1))))
            n4 = int(spec.get("labs_4body_terms", max(0, m - n2)))
            anc = 0
            toff_per_layer = 0
            rot_per_layer = n2 + n4 + n
            cliff_per_layer = 2 * n2 + 6 * n4
            parallel_factor = max(1, n // 4)
        elif eff_method == "boulebnane_ksat_clause_qaoa" or pt == "boolean_ksat":
            if k_ar >= 5:
                anc = max(2, k_ar - 2)
                toff_per_layer = 2 * m * (k_ar - 2)
                rot_per_layer = m + n
                cliff_per_layer = 2 * m * k_ar
            else:
                anc = 0
                toff_per_layer = 0
                rot_per_layer = m * ((1 << k_ar) - 1) + n
                cliff_per_layer = 2 * m * ((1 << k_ar) - 1 - k_ar)
            parallel_factor = max(1, n // max(2, k_ar))
        elif eff_method == "max_e3lin2_bounded_degree_qaoa" or pt == "max_e3lin2":
            anc = 0
            toff_per_layer = 0
            rot_per_layer = m + n
            cliff_per_layer = 4 * m
            parallel_factor = max(1, n // 3)
        elif eff_method == "xy_hamming_constrained_qaoa":
            anc = 0
            toff_per_layer = 0
            rot_per_layer = m + 2 * n
            cliff_per_layer = 2 * m + 12 * n
            parallel_factor = max(1, n // 2)
        elif eff_method == "warm_start_sdp_qaoa":
            anc = 0
            toff_per_layer = 0
            rot_per_layer = m + 3 * n
            cliff_per_layer = 2 * m
            parallel_factor = max(1, m // max(1, d_max + 1))
        elif eff_method == "sk_spin_boson_swap_network_qaoa" or pt == "sherrington_kirkpatrick":
            anc = 0
            toff_per_layer = 0
            rot_per_layer = m + n
            cliff_per_layer = 2 * m
            parallel_factor = max(1, n // 2)
        else:
            anc = 0
            toff_per_layer = 0
            rot_per_layer = m + (2 * n if pt == "maximum_independent_set" else n)
            cliff_per_layer = 2 * m
            parallel_factor = max(1, m // max(1, d_max + 1))

        if eff_method == "grover_minimum_finding_qaoa":
            if grover_iterations is not None:
                k_grover = max(1, int(grover_iterations))
            elif pt == "labs_merit_factor":
                k_grover = max(1, int(round(1.21 ** min(40, n))))
            elif pt == "boolean_ksat":
                k_grover = max(1, int(round(2.0 ** (0.2890 * min(60, n)))))
            else:
                k_grover = max(1, int(round(math.sqrt(float(1 << min(24, n))))))
            acc_bits = max(4, int(math.ceil(math.log2(max(4, m + 2)))))
            anc = max(anc, acc_bits + 2)
            oracle_toff = 4 * m * acc_bits
            queries = 2 * k_grover + 1
            toffolis = int(queries * p * toff_per_layer + k_grover * (oracle_toff + n))
            rotations = int(queries * p * rot_per_layer + (n if eff_method == "warm_start_sdp_qaoa" else 0))
            cliffords_layer = int(queries * (n + p * cliff_per_layer) + k_grover * 4 * oracle_toff)
        else:
            queries = p
            toffolis = int(p * toff_per_layer)
            init_rots = n * max(1, n // 2) if eff_method == "xy_hamming_constrained_qaoa" else (n if eff_method == "warm_start_sdp_qaoa" else 0)
            rotations = int(init_rots + p * rot_per_layer)
            cliffords_layer = int(n + p * cliff_per_layer)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, float(rotations) / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + cliffords_layer)

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    # Compute log(0.1 / target_per_step) = log(10.0 * total_logical * t_depth) safely without float underflow
    log_vol = math.log(10.0) + math.log(float(max(1, total_logical))) + math.log(float(max(1, t_depth)))
    d_raw = 2.0 * log_vol / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=eff_method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=m,
        one_norm=float(m),
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )


def estimate_adiabatic_algorithms_resources(
    instance: Any = "farhi_gapped_ising_chain_3",
    *,
    problem_type: str | None = None,
    num_qubits_n: int | None = None,
    ising_z_terms: Sequence[Any] | None = None,
    catalyst_xx_couplings: Sequence[Any] | None = None,
    marked_bitstring: str | None = None,
    linear_matrix: Any = None,
    rhs_vector: Any = None,
    directed_web_edges: Sequence[Sequence[int]] | None = None,
    pagerank_damping_alpha: float | None = None,
    qhd_dimension_d: int | None = None,
    qhd_bits_per_dim: int | None = None,
    evolution_time: float | None = None,
    adiabatic_steps: int | None = None,
    method: str = "elgart_hagedorn_smooth_boundary_aqa",
    error_budget: float = 1e-4,
    physical_error_rate: float = 1e-3,
    cycle_time_seconds: float = 1e-6,
) -> FaultTolerantResourceReport:
    """Analytical logical & surface-code fault-tolerant resource estimator for *Adiabatic Algorithms*
    (`adiabatic_algorithms`) across stoquastic/boundary-cancelled Ising AQC (`[96, 185, 247]`),
    Roland & Cerf local adiabatic search (`[98]`), Leng–Wu Quantum Hamiltonian Descent (`QHD`)
    (`[529, 530]`), Costa–An–Lin discrete-adiabatic linear solvers (`[494, 517]`), Garnerone–Zanardi–
    Lidar PageRank (`[176]`), Somma–Boixo spectral gap amplification (`[184]`), non-stoquastic $+XX$
    catalysts (`[182]`), and Aharonov et al. Feynman-clock $\\mathsf{BQP}$ history states (`[97]`).
    """
    from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.spec import (
        estimate_adiabatic_algorithms_complexity_profile,
        resolve_adiabatic_algorithms_specification,
    )

    resolved = resolve_adiabatic_algorithms_specification(
        instance,
        problem_type=problem_type,
        num_qubits_n=num_qubits_n,
        ising_z_terms=ising_z_terms,
        catalyst_xx_couplings=catalyst_xx_couplings,
        marked_bitstring=marked_bitstring,
        linear_matrix=linear_matrix,
        rhs_vector=rhs_vector,
        directed_web_edges=directed_web_edges,
        pagerank_damping_alpha=pagerank_damping_alpha,
        qhd_dimension_d=qhd_dimension_d,
        qhd_bits_per_dim=qhd_bits_per_dim,
        evolution_time=evolution_time,
        adiabatic_steps=adiabatic_steps,
    )
    n = max(1, int(resolved["num_qubits_n"]))
    pt = str(resolved["problem_type"])
    eps_syn = max(1e-12, float(error_budget))
    comp = estimate_adiabatic_algorithms_complexity_profile(resolved, error_budget=eps_syn)

    eff_method = method
    if eff_method == "auto":
        if pt == "local_adiabatic_unstructured_search":
            eff_method = "roland_cerf_local_adiabatic_search"
        elif pt == "non_stoquastic_catalyzed_optimization":
            eff_method = "non_stoquastic_catalyst_aqa"
        elif pt == "quantum_hamiltonian_descent":
            eff_method = "quantum_hamiltonian_descent_qhd"
        elif pt == "adiabatic_linear_system":
            eff_method = "costa_optimal_discrete_adiabatic_qlsa"
        elif pt == "adiabatic_pagerank":
            eff_method = "garnerone_pagerank_adiabatic"
        elif pt == "spectral_gap_amplified_frustration_free":
            eff_method = "somma_boixo_gap_amplified_aqa"
        elif pt == "feynman_clock_bqp_history":
            eff_method = "aharonov_kitaev_feynman_clock_aqa"
        else:
            eff_method = "elgart_hagedorn_smooth_boundary_aqa"

    if eff_method == "semiclassical_adiabatic_gap_interferometer":
        n_data = 1
        anc = 1
        pauli_terms = 2
        queries = 1
        toffolis = 0
        rotations = 1
        cliffords_layer = 4
        parallel_factor = 1
    elif eff_method == "quantum_hamiltonian_descent_qhd":
        dim_d = max(1, int(resolved.get("qhd_dimension_d", 1)))
        bits_b = max(3, int(resolved.get("qhd_bits_per_dim", max(3, n // dim_d))))
        n_data = dim_d * bits_b
        anc = max(4, 2 * bits_b)
        pauli_terms = dim_d * (bits_b ** 2)
        m_steps = int(
            adiabatic_steps
            if adiabatic_steps is not None
            else max(28, int(round(comp["qhd_or_discrete_walk_query_bound"])))
        )
        queries = m_steps
        qft_rots_per_step = dim_d * bits_b * max(1, bits_b - 1)
        toff_per_step = 4 * dim_d * (bits_b ** 2)
        rot_per_step = qft_rots_per_step + dim_d * bits_b
        toffolis = int(m_steps * toff_per_step)
        rotations = int(m_steps * rot_per_step)
        cliffords_layer = int(n_data + m_steps * 4 * qft_rots_per_step)
        parallel_factor = max(1, dim_d)
    elif eff_method == "roland_cerf_local_adiabatic_search":
        n_data = n
        anc = max(1, n - 2)
        pauli_terms = 2 * n
        m_steps = int(
            adiabatic_steps
            if adiabatic_steps is not None
            else max(32, int(round(min(1e15, comp["elgart_hagedorn_smooth_quadratic_bound"]))))
        )
        queries = m_steps
        toff_per_step = 2 * max(1, n - 1)
        rot_per_step = n + 2
        toffolis = int(m_steps * toff_per_step)
        rotations = int(m_steps * rot_per_step)
        cliffords_layer = int(n_data + m_steps * 4 * n)
        parallel_factor = max(1, n // 2)
    elif eff_method in ("costa_optimal_discrete_adiabatic_qlsa", "garnerone_pagerank_adiabatic"):
        n_data = n
        kappa = float(resolved.get("condition_number_kappa", max(2.0, 1.0 / max(1e-12, comp["minimum_spectral_gap"]))))
        anc = max(4, int(math.ceil(math.log2(max(4, n + 4)))) + 3)
        pauli_terms = 4 * max(2, n)
        m_steps = int(
            adiabatic_steps
            if adiabatic_steps is not None
            else max(32, int(math.ceil(12.0 * kappa * math.log2(max(2.0, 1.0 / eps_syn)))))
        )
        queries = m_steps
        toff_per_step = 4 * max(2, n)
        rot_per_step = 2 * max(2, n)
        toffolis = int(m_steps * toff_per_step)
        rotations = int(m_steps * rot_per_step)
        cliffords_layer = int(n_data + m_steps * 12 * max(2, n))
        parallel_factor = 2
    elif eff_method == "somma_boixo_gap_amplified_aqa":
        n_data = n
        anc = max(2, int(math.ceil(math.log2(max(4, n + 2)))) + 1)
        pauli_terms = 3 * max(2, n)
        g_amp = max(1e-12, float(comp["somma_boixo_amplified_spectral_gap"]))
        m_steps = int(
            adiabatic_steps
            if adiabatic_steps is not None
            else max(26, int(math.ceil(4.0 / g_amp)))
        )
        queries = m_steps
        toff_per_step = 2 * max(2, n)
        rot_per_step = 2 * max(2, n)
        toffolis = int(m_steps * toff_per_step)
        rotations = int(m_steps * rot_per_step)
        cliffords_layer = int(n_data + m_steps * 8 * max(2, n))
        parallel_factor = max(1, n // 2)
    elif eff_method == "aharonov_kitaev_feynman_clock_aqa":
        n_data = n
        clock_q = max(1, int(math.ceil(math.log2(max(2, n + 2)))))
        anc = clock_q
        pauli_terms = 3 * (n + clock_q)
        m_steps = int(
            adiabatic_steps
            if adiabatic_steps is not None
            else int(resolved.get("default_adiabatic_steps", 32))
        )
        queries = m_steps
        toff_per_step = 2 * clock_q
        rot_per_step = 2 * (n + clock_q)
        toffolis = int(m_steps * toff_per_step)
        rotations = int(m_steps * rot_per_step)
        cliffords_layer = int(n_data + m_steps * 6 * (n + clock_q))
        parallel_factor = max(1, n // 2)
    else:
        n_data = n
        anc = 0
        m_terms = max(n, len(resolved.get("ising_z_terms") or ()) or (2 * n))
        cat_terms = len(resolved.get("catalyst_xx_couplings") or ()) or (
            max(1, n - 1) if eff_method == "non_stoquastic_catalyst_aqa" else 0
        )
        pauli_terms = m_terms + n + cat_terms
        m_steps = int(
            adiabatic_steps
            if adiabatic_steps is not None
            else int(resolved.get("default_adiabatic_steps", max(28, 4 * n)))
        )
        queries = m_steps
        toffolis = 0
        rotations = int(m_steps * (m_terms + 2 * n + cat_terms))
        cliffords_layer = int(n_data + m_steps * 2 * (m_terms + cat_terms))
        parallel_factor = max(1, n // 2)

    t_per_rot = 0 if rotations == 0 else max(10, int(math.ceil(3.02 * math.log2(max(2.0, float(rotations) / eps_syn)))))
    t_total = 4 * toffolis + rotations * t_per_rot
    t_depth = 1 if t_total == 0 else max(1, (2 * toffolis + rotations * t_per_rot) // max(1, parallel_factor))
    cliffords = int(4 * toffolis + 3 * rotations + cliffords_layer)

    total_logical = n_data + anc
    suppression = max(1.01, 1.0 / max(1e-9, 100.0 * physical_error_rate))
    log_vol = math.log(10.0) + math.log(float(max(1, total_logical))) + math.log(float(max(1, t_depth)))
    d_raw = 2.0 * log_vol / math.log(suppression) - 1.0
    d_sc = max(7, int(math.ceil(d_raw)))
    if d_sc % 2 == 0:
        d_sc += 1

    phys_data = total_logical * (2 * d_sc * d_sc)
    factory_qubits = 4 * (15 * 2 * d_sc * d_sc)
    phys_total = phys_data + (0 if t_total == 0 else factory_qubits)
    est_runtime = float(max(1, t_depth) * d_sc * cycle_time_seconds)

    return FaultTolerantResourceReport(
        method=eff_method,
        logical_data_qubits=n_data,
        logical_ancilla_qubits=anc,
        total_logical_qubits=total_logical,
        pauli_terms=pauli_terms,
        one_norm=float(pauli_terms),
        query_or_step_count=queries,
        toffoli_gates=toffolis,
        arbitrary_rotations=rotations,
        t_gates_total=t_total,
        t_depth=t_depth,
        clifford_gates_est=cliffords,
        surface_code_distance=d_sc,
        physical_qubits_est=phys_total,
        estimated_runtime_seconds=est_runtime,
    )


def ir_to_qir(ir: QuantumIRCircuit, entry_name: str = "tqg_main") -> str:
    """Export a concrete ``QuantumIRCircuit`` to LLVM QIR (Base Profile ``.ll``)."""
    if ir.is_parameterized:
        raise ValueError("Bind symbolic parameters before exporting to LLVM QIR Base Profile.")

    lines: list[str] = [
        "; ModuleID = 'tqg_qir_module'",
        "source_filename = \"tqg_subroutine\"",
        "%Qubit = type opaque",
        "%Result = type opaque",
        "",
    ]
    declared: set[str] = set()
    body: list[str] = [f"define void @{entry_name}() #0 {{", "entry:"]

    def _qptr(q: int) -> str:
        return f"inttoptr (i64 {q} to %Qubit*)"

    def _rptr(c: int) -> str:
        return f"inttoptr (i64 {c} to %Result*)"

    def _emit_1q(qis_name: str, q: int) -> None:
        declared.add(f"declare void @__quantum__qis__{qis_name}__body(%Qubit*)")
        body.append(f"  call void @__quantum__qis__{qis_name}__body(%Qubit* {_qptr(q)})")

    def _emit_1q_rot(qis_name: str, angle: float, q: int) -> None:
        declared.add(f"declare void @__quantum__qis__{qis_name}__body(double, %Qubit*)")
        body.append(f"  call void @__quantum__qis__{qis_name}__body(double {float(angle):.16e}, %Qubit* {_qptr(q)})")

    def _emit_2q(qis_name: str, q0: int, q1: int) -> None:
        declared.add(f"declare void @__quantum__qis__{qis_name}__body(%Qubit*, %Qubit*)")
        body.append(f"  call void @__quantum__qis__{qis_name}__body(%Qubit* {_qptr(q0)}, %Qubit* {_qptr(q1)})")

    for inst in ir.instructions:
        n = inst.name
        q = inst.qubits
        p = [float(v) for v in inst.params]
        if n in ("h", "x", "y", "z", "s", "t"):
            _emit_1q(n, q[0])
        elif n == "sdg":
            declared.add("declare void @__quantum__qis__s__adj(%Qubit*)")
            body.append(f"  call void @__quantum__qis__s__adj(%Qubit* {_qptr(q[0])})")
        elif n == "tdg":
            declared.add("declare void @__quantum__qis__t__adj(%Qubit*)")
            body.append(f"  call void @__quantum__qis__t__adj(%Qubit* {_qptr(q[0])})")
        elif n == "sx":
            _emit_1q_rot("rx", 0.5 * math.pi, q[0])
        elif n in ("rx", "ry", "rz"):
            _emit_1q_rot(n, p[0], q[0])
        elif n == "p":
            _emit_1q_rot("rz", p[0], q[0])
        elif n == "u":
            _emit_1q_rot("rz", p[2], q[0])
            _emit_1q_rot("ry", p[0], q[0])
            _emit_1q_rot("rz", p[1], q[0])
        elif n == "cx":
            _emit_2q("cnot", q[0], q[1])
        elif n == "cz":
            _emit_2q("cz", q[0], q[1])
        elif n == "ch":
            _emit_1q_rot("ry", 0.25 * math.pi, q[1])
            _emit_2q("cnot", q[0], q[1])
            _emit_1q_rot("ry", -0.25 * math.pi, q[1])
        elif n == "crz":
            _emit_1q_rot("rz", 0.5 * float(p[0]), q[1])
            _emit_2q("cnot", q[0], q[1])
            _emit_1q_rot("rz", -0.5 * float(p[0]), q[1])
            _emit_2q("cnot", q[0], q[1])
        elif n == "cry":
            _emit_1q_rot("ry", 0.5 * float(p[0]), q[1])
            _emit_2q("cnot", q[0], q[1])
            _emit_1q_rot("ry", -0.5 * float(p[0]), q[1])
            _emit_2q("cnot", q[0], q[1])
        elif n == "cp":
            _emit_1q_rot("rz", 0.5 * float(p[0]), q[0])
            _emit_1q_rot("rz", 0.5 * float(p[0]), q[1])
            _emit_2q("cnot", q[0], q[1])
            _emit_1q_rot("rz", -0.5 * float(p[0]), q[1])
            _emit_2q("cnot", q[0], q[1])
        elif n == "swap":
            _emit_2q("swap", q[0], q[1])
        elif n == "ccx":
            declared.add("declare void @__quantum__qis__ccx__body(%Qubit*, %Qubit*, %Qubit*)")
            body.append(
                f"  call void @__quantum__qis__ccx__body(%Qubit* {_qptr(q[0])}, %Qubit* {_qptr(q[1])}, %Qubit* {_qptr(q[2])})"
            )
        elif n == "reset":
            _emit_1q("reset", q[0])
        elif n == "measure":
            c_idx = inst.clbits[0] if inst.clbits else q[0]
            declared.add("declare void @__quantum__qis__mz__body(%Qubit*, %Result*) #1")
            body.append(f"  call void @__quantum__qis__mz__body(%Qubit* {_qptr(q[0])}, %Result* {_rptr(c_idx)})")
        else:
            # Decompose controlled rotations / cswap via Qiskit -> elementary {u, cx}
            from qiskit import QuantumCircuit, transpile
            from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir

            sub_ir = QuantumIRCircuit(num_qubits=ir.num_qubits, instructions=[inst])
            tqc = transpile(ir_to_qiskit(sub_ir), basis_gates=["rz", "ry", "cx"], optimization_level=0)
            low_ir = qiskit_to_ir(tqc)
            for li in low_ir.instructions:
                if li.name in ("rz", "ry"):
                    _emit_1q_rot(li.name, float(li.params[0]), li.qubits[0])
                elif li.name == "cx":
                    _emit_2q("cnot", li.qubits[0], li.qubits[1])

    body.append("  ret void")
    body.append("}")
    body.append("")
    lines.extend(sorted(declared))
    lines.append("")
    lines.extend(body)
    lines.append(
        f'attributes #0 = {{ "entry_point" "output_labeling_schema" '
        f'"qir_profiles"="base_profile" "required_num_qubits"="{ir.num_qubits}" '
        f'"required_num_results"="{max(ir.num_clbits, 0)}" }}'
    )
    lines.append('attributes #1 = { "irreversible" }')
    return "\n".join(lines) + "\n"
