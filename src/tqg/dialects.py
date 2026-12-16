"""Multi-Level Compiler Dialect Stack, Pass Manager & Dynamic Control-Flow Runtime (Frontier 1).

Implements progressive lowering across four quantum IR dialect levels:
1. ``DialectLevel.ALGORITHMIC``: High-level semantic ops (``HamEvolutionDialectOp``).
2. ``DialectLevel.CONTROL_FLOW``: Mid-circuit measurements, classical feed-forward ``ConditionalOp``,
   and ``RepeatUntilSuccessOp`` (RUS) loops with automatic ancilla reset-on-failure.
3. ``DialectLevel.LOGICAL_GATE``: Canonical ``QuantumIRCircuit`` gate-level AST with composable
   peephole/commutation optimization passes (``PassManager``).
4. ``DialectLevel.HARDWARE_LOWERED``: Modality- or QEC-lowered physical execution schedules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Sequence
import numpy as np

from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import _PAULI_MATRICES


class DialectLevel(str, Enum):
    ALGORITHMIC = "algorithmic"
    CONTROL_FLOW = "control_flow"
    LOGICAL_GATE = "logical_gate"
    HARDWARE_LOWERED = "hardware_lowered"
    PULSE_SCHEDULE = "pulse_schedule"


# ---------------------------------------------------------------------------
# Control-Flow & Dynamic Circuit Dialect AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateOp:
    """Elementary unitary gate inside a dynamic control-flow program."""

    instruction: QuantumInstruction


@dataclass(frozen=True)
class MidCircuitMeasureOp:
    """Projective Z-basis mid-circuit measurement writing outcome ``0`` or ``1`` to ``cbit``."""

    qubit: int
    cbit: int
    reset_after: bool = False


@dataclass(frozen=True)
class ResetOp:
    """Deterministic mid-circuit qubit reset to $|0\\rangle$."""

    qubit: int


@dataclass(frozen=True)
class ConditionalOp:
    """Classical feed-forward branch conditioned on classical bit ``cbit == expected_value``."""

    cbit: int
    expected_value: int
    then_ops: tuple[DynamicOp, ...]
    else_ops: tuple[DynamicOp, ...] = ()


@dataclass(frozen=True)
class RepeatUntilSuccessOp:
    """Repeat ``trial_ops``, measure ``ancilla_qubit`` into ``cbit``, and stop when outcome equals
    ``success_value`` (applying ``recovery_ops`` and resetting ``ancilla_qubit`` on failure).
    """

    body_ops: tuple[DynamicOp, ...]
    ancilla_qubit: int
    cbit: int
    success_value: int = 0
    recovery_ops: tuple[DynamicOp, ...] = ()
    max_attempts: int = 32


@dataclass(frozen=True)
class HamEvolutionDialectOp:
    """High-level algorithmic dialect node lowered into gate-level operations during compilation."""

    hamiltonian: Any
    evolution_time: float
    qubits: tuple[int, ...]
    method: str = "commuting_trotter"
    suzuki_order: int = 2
    error_budget: float = 1e-4


@dataclass(frozen=True)
class EigenThermalDialectOp:
    """High-level algorithmic dialect node for Preparing Eigenstates and Thermal States."""

    hamiltonian: Any
    qubits: tuple[int, ...]
    state_type: str = "ground_state"
    beta: float = 1.0
    method: str = "qite"
    error_budget: float = 1e-3


@dataclass(frozen=True)
class QuantumChaosDialectOp:
    """High-level algorithmic dialect node for Quantum Chaos and Dynamical Correlations."""

    hamiltonian: Any
    qubits: tuple[int, ...]
    evolution_time: float = 1.0
    correlation_type: str = "otoc"
    ensemble: str = "pure_state"
    operator_w: Any = None
    operator_v: Any = None
    perturbation: Any = None
    method: str = "swingle_interferometric"
    error_budget: float = 1e-3


@dataclass(frozen=True)
class KnotInvariantDialectOp:
    """High-level algorithmic dialect node for Knot Invariants (`knot_invariants`)."""

    qubits: tuple[int, ...]
    knot: str | None = "trefoil"
    braid_word: list[int] | str | None = None
    num_strands: int | None = None
    closure: str = "plat"
    invariant_type: str = "jones"
    root_of_unity_k: int = 5
    method: str = "ajl_control_free"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class ThreeManifoldDialectOp:
    """High-level algorithmic dialect node for Three-Manifold Invariants (`three_manifold_invariants`)."""

    qubits: tuple[int, ...]
    manifold: str | None = "lens_3_1"
    presentation: str | None = "heegaard"
    invariant_type: str = "turaev_viro"
    modular_category: str = "su2_k"
    root_of_unity_r: int = 5
    method: str = "ajkr_heegaard_concise"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class PartitionFunctionDialectOp:
    """High-level algorithmic dialect node for Partition Functions (`partition_functions`)."""

    qubits: tuple[int, ...]
    model: Any = "square_2x2"
    model_type: str | None = "classical_ising"
    hamiltonian: Any = None
    beta: float | complex = 0.8j
    potts_q: float = 3.0
    method: str = "vdn_cluster_spin"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class WeightEnumeratorDialectOp:
    """High-level algorithmic dialect node for Weight Enumerators (`weight_enumerators`)."""

    qubits: tuple[int, ...]
    code: Any = "knill_laflamme_bqp_4"
    enumerator_type: str | None = None
    x_var: float | complex = 4.0
    y_var: float | complex = 3.0
    method: str = "auto"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class MatrixPowersDialectOp:
    """High-level algorithmic dialect node for Matrix Powers (`matrix_powers`)."""

    qubits: tuple[int, ...]
    matrix: Any = "janzing_wocjan_ternary_4"
    power: int = 3
    problem_type: str | None = "diagonal_element"
    row_index: int | str = 0
    col_index: int | str | None = None
    method: str = "auto"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class StringRewritingDialectOp:
    """High-level algorithmic dialect node for String Rewriting (`string_rewriting`)."""

    qubits: tuple[int, ...]
    system: Any = "janzing_wocjan_bqp_4"
    steps: int | None = 3
    problem_type: str | None = "path_difference"
    source_string: str | None = None
    target_string: str | None = None
    compare_string: str | None = None
    method: str = "auto"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class ProbabilisticSamplingDialectOp:
    """High-level algorithmic dialect node for Probabilistic Sampling (`probabilistic_sampling`)."""

    qubits: tuple[int, ...]
    instance: Any = "shepherd_bremner_qr_5"
    distribution_type: str | None = None
    theta: float | None = None
    method: str = "auto"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class ZetaFunctionDialectOp:
    """High-level algorithmic dialect node for Zeta Functions (`zeta_functions`)."""

    qubits: tuple[int, ...]
    curve: Any = "elliptic_f5_weierstrass"
    zeta_type: str | None = None
    extension_r: int = 1
    s_param: float | complex | None = None
    zeta_variable_t: float | complex | None = None
    method: str = "auto"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class GroupRepresentationDialectOp:
    """High-level algorithmic dialect node for Group Representations (`group_representations`)."""

    qubits: tuple[int, ...]
    instance: Any = "s3_standard_2_1"
    problem_type: str | None = None
    partition: tuple[int, ...] | None = None
    second_partition: tuple[int, ...] | None = None
    third_partition: tuple[int, ...] | None = None
    permutation: tuple[int, ...] | None = None
    row_index: int | None = None
    col_index: int | None = None
    method: str = "auto"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class LatticeFilteringDialectOp:
    """High-level algorithmic dialect node for Lattice Problems by Filtering (`lattice_filtering`)."""

    qubits: tuple[int, ...]
    instance: Any = "clz_slwe_uniform_q5_b1"
    problem_type: str | None = None
    modulus_q: int | None = None
    bound_b: int | None = None
    filter_shift_y: int | None = None
    method: str = "auto"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class ElectricalResistanceDialectOp:
    """High-level algorithmic dialect node for Electrical Resistance (`electrical_resistance`)."""

    qubits: tuple[int, ...]
    network: Any = "series_parallel_diamond_4"
    problem_type: str | None = None
    source_vertex: int | None = None
    target_vertex: int | None = None
    method: str = "auto"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class DiscreteLogDialectOp:
    """High-level algorithmic dialect node for Discrete-log (`discrete_log`)."""

    qubits: tuple[int, ...]
    instance: Any = "character_witness_mod7"
    problem_type: str | None = None
    modulus_n: int | None = None
    base_a: int | None = None
    target_b: int | None = None
    trial_exponent: int | None = None
    method: str = "griffiths_niu_semiclassical_interferometer"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class FactoringDialectOp:
    """High-level algorithmic dialect node for Factoring (`factoring`)."""

    qubits: tuple[int, ...]
    instance: Any = "residue_witness_mod21"
    problem_type: str | None = None
    integer_n: int | None = None
    base_a: int | None = None
    trial_exponent: int | None = None
    method: str = "griffiths_niu_semiclassical_residue_witness"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class PellsEquationDialectOp:
    """High-level algorithmic dialect node for Pell's Equation (`pell_s_equation` / `pells_equation`)."""

    qubits: tuple[int, ...]
    instance: Any = "phase_witness_d2"
    problem_type: str | None = None
    discriminant_d: int | None = None
    trial_wavevector: float | None = None
    method: str = "semiclassical_infrastructure_interferometer"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class PrincipalIdealDialectOp:
    """High-level algorithmic dialect node for Principal Ideal (`principal_ideal`)."""

    qubits: tuple[int, ...]
    instance: Any = "pip_phase_witness_d17"
    problem_type: str | None = None
    discriminant_d: int | None = None
    ideal_p: int | None = None
    ideal_q: int | None = None
    trial_wavevector: float | None = None
    method: str = "semiclassical_pip_phase_interferometer"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class UnitGroupDialectOp:
    """High-level algorithmic dialect node for Unit Group (`unit_group`)."""

    qubits: tuple[int, ...]
    instance: Any = "regulator_witness_d17"
    problem_type: str | None = None
    quadratic_radicand_d: int | None = None
    defining_polynomial: list[int] | None = None
    cyclotomic_conductor_m: int | None = None
    trial_wavevector: float | None = None
    method: str = "semiclassical_regulator_interferometer"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class ClassGroupDialectOp:
    """High-level algorithmic dialect node for Class Group (`class_group`)."""

    qubits: tuple[int, ...]
    instance: Any = "iq_disc_neg23_h3"
    problem_type: str | None = None
    field_discriminant: int | None = None
    defining_polynomial: list[int] | None = None
    cyclotomic_conductor_m: int | None = None
    evaluation_angle: float | None = None
    method: str = "semiclassical_class_interferometer"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class GaussSumsDialectOp:
    """High-level algorithmic dialect node for Gauss Sums (`gauss_sums`)."""

    qubits: tuple[int, ...]
    instance: Any = "f5_quartic_primitive"
    problem_type: str | None = None
    field_p: int | None = None
    extension_r: int | None = None
    ring_modulus_n: int | None = None
    multiplicative_index_k: int | None = None
    additive_shift_a: int | None = None
    evaluation_angle: float | None = None
    quadrature: str = "real"
    method: str = "semiclassical_gauss_interferometer"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class StructuredLatticesDialectOp:
    """High-level algorithmic dialect node for Algebraically Structured Lattice Problems (`structured_lattices`)."""

    qubits: tuple[int, ...]
    instance: Any = "cyc_m8_short_generator"
    problem_type: str | None = None
    cyclotomic_conductor_m: int | None = None
    defining_polynomial: list[int] | None = None
    module_rank_k: int | None = None
    twist_parameter: float = 1.0
    evaluation_angle: float | None = None
    quadrature: str = "real"
    method: str = "semiclassical_log_unit_interferometer"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class LinearSystemsDialectOp:
    """High-level algorithmic dialect node for Linear Systems (`linear_systems`)."""

    qubits: tuple[int, ...]
    instance: Any = "hhl_dyadic_spd_4"
    problem_type: str | None = None
    matrix_function: str | None = None
    evaluation_angle: float | None = None
    quadrature: str = "real"
    method: str = "semiclassical_spectral_interferometer"
    error_budget: float = 1e-5


@dataclass(frozen=True)
class LinearDifferentialEquationsDialectOp:
    """High-level algorithmic dialect node for Solving Linear Differential Equations (`linear_differential_equations`)."""

    qubits: tuple[int, ...]
    instance: Any = "inhomogeneous_damped_spiral_4"
    problem_type: str | None = None
    evolution_time: float | None = None
    evaluation_angle: float | None = None
    quadrature: str = "real"
    method: str = "semiclassical_ode_interferometer"
    error_budget: float = 1e-5


@dataclass(frozen=True)
class NonlinearDifferentialEquationsDialectOp:
    """High-level algorithmic dialect node for Solving Nonlinear Differential Equations (`nonlinear_differential_equations`)."""

    qubits: tuple[int, ...]
    instance: Any = "carleman_dissipative_quadratic_2"
    problem_type: str | None = None
    evolution_time: float | None = None
    evaluation_angle: float | None = None
    quadrature: str = "real"
    method: str = "semiclassical_nonlinear_interferometer"
    error_budget: float = 1e-5


@dataclass(frozen=True)
class SpectralSumsDialectOp:
    """High-level algorithmic dialect node for Estimating Determinants and Other Spectral Sums (`spectral_sums`)."""

    qubits: tuple[int, ...]
    instance: Any = "glm_dyadic_spd_4"
    problem_type: str | None = None
    schatten_p: float | None = None
    inverse_temperature_beta: float | None = None
    evaluation_angle: float | None = None
    quadrature: str = "real"
    method: str = "semiclassical_spectral_sum_interferometer"
    error_budget: float = 1e-5


@dataclass(frozen=True)
class DecodedQuantumInterferometryDialectOp:
    """High-level algorithmic dialect node for Optimization by Decoded Quantum Interferometry (`decoded_quantum_interferometry`)."""

    qubits: tuple[int, ...]
    instance: Any = "max_xorsat_parity_4x3"
    problem_type: str | None = None
    decoding_radius_ell: int | None = None
    weight_angle: float | None = None
    quadrature: str = "real"
    method: str = "semiclassical_dqi_jacobi_interferometer"
    error_budget: float = 1e-5


@dataclass(frozen=True)
class QuantumApproximateOptimizationDialectOp:
    """High-level algorithmic dialect node for Quantum Approximate Optimization (`quantum_approximate_optimization`)."""

    qubits: tuple[int, ...]
    instance: Any = "ring_of_disagreements_c4"
    problem_type: str | None = None
    depth_p: int | None = None
    gammas: tuple[float, ...] | None = None
    betas: tuple[float, ...] | None = None
    quadrature: str = "real"
    method: str = "farhi_standard_qaoa"
    error_budget: float = 1e-4


@dataclass(frozen=True)
class AdiabaticAlgorithmsDialectOp:
    """High-level algorithmic dialect node for Adiabatic Algorithms (`adiabatic_algorithms`)."""

    qubits: tuple[int, ...]
    instance: Any = "farhi_gapped_ising_chain_3"
    problem_type: str | None = None
    evolution_time: float | None = None
    adiabatic_steps: int | None = None
    quadrature: str = "real"
    method: str = "elgart_hagedorn_smooth_boundary_aqa"
    error_budget: float = 1e-4


DynamicOp = (
    GateOp
    | MidCircuitMeasureOp
    | ResetOp
    | ConditionalOp
    | RepeatUntilSuccessOp
    | HamEvolutionDialectOp
    | EigenThermalDialectOp
    | QuantumChaosDialectOp
    | KnotInvariantDialectOp
    | ThreeManifoldDialectOp
    | PartitionFunctionDialectOp
    | WeightEnumeratorDialectOp
    | MatrixPowersDialectOp
    | StringRewritingDialectOp
    | ProbabilisticSamplingDialectOp
    | ZetaFunctionDialectOp
    | GroupRepresentationDialectOp
    | LatticeFilteringDialectOp
    | ElectricalResistanceDialectOp
    | DiscreteLogDialectOp
    | FactoringDialectOp
    | PellsEquationDialectOp
    | PrincipalIdealDialectOp
    | UnitGroupDialectOp
    | ClassGroupDialectOp
    | GaussSumsDialectOp
    | StructuredLatticesDialectOp
    | LinearSystemsDialectOp
    | LinearDifferentialEquationsDialectOp
    | NonlinearDifferentialEquationsDialectOp
    | SpectralSumsDialectOp
    | DecodedQuantumInterferometryDialectOp
    | QuantumApproximateOptimizationDialectOp
    | AdiabaticAlgorithmsDialectOp
)


@dataclass
class MultiLevelDialectProgram:
    """Container representing a quantum program at a declared ``DialectLevel``."""

    num_qubits: int
    num_clbits: int = 0
    level: DialectLevel = DialectLevel.ALGORITHMIC
    ops: list[DynamicOp] = field(default_factory=list)
    global_phase: float = 0.0
    name: str = "dialect_program"

    def lower_to_control_flow(self) -> MultiLevelDialectProgram:
        """Lower ``ALGORITHMIC`` dialect nodes (e.g. ``HamEvolutionDialectOp``) into ``CONTROL_FLOW`` ops."""
        import tqg

        lowered_ops: list[DynamicOp] = []
        gp = self.global_phase

        for op in self.ops:
            if isinstance(op, HamEvolutionDialectOp):
                sub = tqg.build_hamiltonian_subroutine(
                    op.hamiltonian,
                    time=op.evolution_time,
                    method=op.method,
                    suzuki_order=op.suzuki_order,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, EigenThermalDialectOp):
                if op.state_type in ("thermal", "gibbs"):
                    sub = tqg.build_thermal_state_subroutine(
                        op.hamiltonian,
                        beta=op.beta,
                        method=op.method,
                        error_budget=op.error_budget,
                    )
                else:
                    sub = tqg.build_eigenstate_subroutine(
                        op.hamiltonian,
                        state_type=op.state_type,
                        method=op.method,
                        error_budget=op.error_budget,
                    )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, QuantumChaosDialectOp):
                sub = tqg.build_quantum_chaos_subroutine(
                    op.hamiltonian,
                    time=op.evolution_time,
                    correlation_type=op.correlation_type,
                    ensemble=op.ensemble,
                    operator_w=op.operator_w,
                    operator_v=op.operator_v,
                    perturbation=op.perturbation,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, KnotInvariantDialectOp):
                sub = tqg.build_knot_invariant_subroutine(
                    knot=op.knot,
                    braid_word=op.braid_word,
                    num_strands=op.num_strands,
                    closure=op.closure,
                    invariant_type=op.invariant_type,
                    root_of_unity_k=op.root_of_unity_k,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, ThreeManifoldDialectOp):
                sub = tqg.build_three_manifold_subroutine(
                    manifold=op.manifold,
                    presentation=op.presentation,
                    invariant_type=op.invariant_type,
                    modular_category=op.modular_category,
                    root_of_unity_r=op.root_of_unity_r,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, PartitionFunctionDialectOp):
                sub = tqg.build_partition_function_subroutine(
                    op.model,
                    model_type=op.model_type,
                    hamiltonian=op.hamiltonian,
                    beta=op.beta,
                    potts_q=op.potts_q,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, WeightEnumeratorDialectOp):
                sub = tqg.build_weight_enumerator_subroutine(
                    op.code,
                    enumerator_type=op.enumerator_type,
                    x_var=op.x_var,
                    y_var=op.y_var,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, MatrixPowersDialectOp):
                sub = tqg.build_matrix_powers_subroutine(
                    op.matrix,
                    power=op.power,
                    problem_type=op.problem_type,
                    row_index=op.row_index,
                    col_index=op.col_index,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, StringRewritingDialectOp):
                sub = tqg.build_string_rewriting_subroutine(
                    op.system,
                    steps=op.steps,
                    problem_type=op.problem_type,
                    source_string=op.source_string,
                    target_string=op.target_string,
                    compare_string=op.compare_string,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, ProbabilisticSamplingDialectOp):
                sub = tqg.build_probabilistic_sampling_subroutine(
                    op.instance,
                    distribution_type=op.distribution_type,
                    theta=op.theta,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, ZetaFunctionDialectOp):
                sub = tqg.build_zeta_function_subroutine(
                    op.curve,
                    zeta_type=op.zeta_type,
                    extension_r=op.extension_r,
                    s_param=op.s_param,
                    zeta_variable_t=op.zeta_variable_t,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, GroupRepresentationDialectOp):
                sub = tqg.build_group_representation_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    partition=op.partition,
                    second_partition=op.second_partition,
                    third_partition=op.third_partition,
                    permutation=op.permutation,
                    row_index=op.row_index,
                    col_index=op.col_index,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, LatticeFilteringDialectOp):
                sub = tqg.build_lattice_filtering_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    modulus_q=op.modulus_q,
                    bound_b=op.bound_b,
                    filter_shift_y=op.filter_shift_y,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, ElectricalResistanceDialectOp):
                sub = tqg.build_electrical_resistance_subroutine(
                    op.network,
                    problem_type=op.problem_type,
                    source_vertex=op.source_vertex,
                    target_vertex=op.target_vertex,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, DiscreteLogDialectOp):
                sub = tqg.build_discrete_log_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    modulus_n=op.modulus_n,
                    base_a=op.base_a,
                    target_b=op.target_b,
                    trial_exponent=op.trial_exponent,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, FactoringDialectOp):
                sub = tqg.build_factoring_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    integer_n=op.integer_n,
                    base_a=op.base_a,
                    trial_exponent=op.trial_exponent,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, PellsEquationDialectOp):
                sub = tqg.build_pells_equation_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    discriminant_d=op.discriminant_d,
                    trial_wavevector=op.trial_wavevector,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, PrincipalIdealDialectOp):
                sub = tqg.build_principal_ideal_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    discriminant_d=op.discriminant_d,
                    ideal_p=op.ideal_p,
                    ideal_q=op.ideal_q,
                    trial_wavevector=op.trial_wavevector,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, UnitGroupDialectOp):
                sub = tqg.build_unit_group_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    quadratic_radicand_d=op.quadratic_radicand_d,
                    defining_polynomial=op.defining_polynomial,
                    cyclotomic_conductor_m=op.cyclotomic_conductor_m,
                    trial_wavevector=op.trial_wavevector,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, ClassGroupDialectOp):
                sub = tqg.build_class_group_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    field_discriminant=op.field_discriminant,
                    defining_polynomial=op.defining_polynomial,
                    cyclotomic_conductor_m=op.cyclotomic_conductor_m,
                    evaluation_angle=op.evaluation_angle,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, GaussSumsDialectOp):
                sub = tqg.build_gauss_sums_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    field_p=op.field_p,
                    extension_r=op.extension_r,
                    ring_modulus_n=op.ring_modulus_n,
                    multiplicative_index_k=op.multiplicative_index_k,
                    additive_shift_a=op.additive_shift_a,
                    evaluation_angle=op.evaluation_angle,
                    quadrature=op.quadrature,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, StructuredLatticesDialectOp):
                sub = tqg.build_structured_lattices_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    cyclotomic_conductor_m=op.cyclotomic_conductor_m,
                    defining_polynomial=op.defining_polynomial,
                    module_rank_k=op.module_rank_k,
                    twist_parameter=op.twist_parameter,
                    evaluation_angle=op.evaluation_angle,
                    quadrature=op.quadrature,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, LinearSystemsDialectOp):
                sub = tqg.build_linear_systems_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    matrix_function=op.matrix_function,
                    evaluation_angle=op.evaluation_angle,
                    quadrature=op.quadrature,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, LinearDifferentialEquationsDialectOp):
                sub = tqg.build_linear_differential_equations_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    evolution_time=op.evolution_time,
                    evaluation_angle=op.evaluation_angle,
                    quadrature=op.quadrature,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, NonlinearDifferentialEquationsDialectOp):
                sub = tqg.build_nonlinear_differential_equations_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    evolution_time=op.evolution_time,
                    evaluation_angle=op.evaluation_angle,
                    quadrature=op.quadrature,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, SpectralSumsDialectOp):
                sub = tqg.build_spectral_sums_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    schatten_p=op.schatten_p,
                    inverse_temperature_beta=op.inverse_temperature_beta,
                    evaluation_angle=op.evaluation_angle,
                    quadrature=op.quadrature,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, DecodedQuantumInterferometryDialectOp):
                sub = tqg.build_decoded_quantum_interferometry_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    decoding_radius_ell=op.decoding_radius_ell,
                    weight_angle=op.weight_angle,
                    quadrature=op.quadrature,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, QuantumApproximateOptimizationDialectOp):
                sub = tqg.build_quantum_approximate_optimization_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    depth_p=op.depth_p,
                    gammas=op.gammas,
                    betas=op.betas,
                    quadrature=op.quadrature,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            elif isinstance(op, AdiabaticAlgorithmsDialectOp):
                sub = tqg.build_adiabatic_algorithms_subroutine(
                    op.instance,
                    problem_type=op.problem_type,
                    evolution_time=op.evolution_time,
                    adiabatic_steps=op.adiabatic_steps,
                    quadrature=op.quadrature,
                    method=op.method,
                    error_budget=op.error_budget,
                )
                gp += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    mapped = tuple(op.qubits[q] for q in inst.qubits)
                    lowered_ops.append(GateOp(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits)))
            else:
                lowered_ops.append(op)

        return MultiLevelDialectProgram(
            num_qubits=self.num_qubits,
            num_clbits=self.num_clbits,
            level=DialectLevel.CONTROL_FLOW,
            ops=lowered_ops,
            global_phase=gp,
            name=self.name,
        )

    def lower_to_logical_ir(self) -> QuantumIRCircuit:
        """Lower a purely static ``MultiLevelDialectProgram`` into a flat ``QuantumIRCircuit``."""
        cf = self.lower_to_control_flow() if self.level == DialectLevel.ALGORITHMIC else self
        insts: list[QuantumInstruction] = []
        for op in cf.ops:
            if isinstance(op, GateOp):
                insts.append(op.instruction)
            elif isinstance(op, ResetOp):
                insts.append(QuantumInstruction("reset", (op.qubit,)))
            elif isinstance(op, MidCircuitMeasureOp):
                insts.append(QuantumInstruction("measure", (op.qubit,), (), (op.cbit,)))
                if op.reset_after:
                    insts.append(QuantumInstruction("reset", (op.qubit,)))
            else:
                raise ValueError(
                    f"Dynamic control-flow node {type(op).__name__} requires DynamicCircuitExecutor rather than static IR."
                )
        return QuantumIRCircuit(
            num_qubits=cf.num_qubits,
            instructions=insts,
            global_phase=cf.global_phase,
            num_clbits=cf.num_clbits,
            name=cf.name,
        )

    def lower_to_pulse_schedule(self, hardware_calibration: Any = None) -> Any:
        """Lower a static `MultiLevelDialectProgram` all the way to `DialectLevel.PULSE_SCHEDULE`."""
        from tqg.pulse_control import compile_ir_to_pulse_schedule

        logical_ir = self.lower_to_logical_ir()
        return compile_ir_to_pulse_schedule(logical_ir, hardware_calibration=hardware_calibration)


# ---------------------------------------------------------------------------
# Gate-Level Compiler Pass Manager
# ---------------------------------------------------------------------------


class IRCompilerPass(ABC):
    """Abstract transformation pass on ``QuantumIRCircuit``."""

    @abstractmethod
    def run(self, ir: QuantumIRCircuit) -> QuantumIRCircuit:
        """Transform ``ir`` and return an equivalent optimized ``QuantumIRCircuit``."""


class SelfInverseCancellationPass(IRCompilerPass):
    """Cancel adjacent self-inverse gates ($H H, X X, Y Y, Z Z, \\text{CX}\\,\\text{CX}, \\text{CZ}\\,\\text{CZ}, \\text{SWAP}\\,\\text{SWAP}$)
    and adjoint pairs ($S S^\\dagger, T T^\\dagger$).
    """

    _SELF_INV = {"h", "x", "y", "z", "cx", "cz", "swap", "ccx", "cswap"}
    _ADJ_PAIRS = {("s", "sdg"), ("sdg", "s"), ("t", "tdg"), ("tdg", "t")}

    def run(self, ir: QuantumIRCircuit) -> QuantumIRCircuit:
        stack: list[QuantumInstruction] = []
        for inst in ir.instructions:
            if stack:
                prev = stack[-1]
                if prev.qubits == inst.qubits and prev.clbits == inst.clbits:
                    if inst.name == prev.name and inst.name in self._SELF_INV:
                        stack.pop()
                        continue
                    if (prev.name, inst.name) in self._ADJ_PAIRS:
                        stack.pop()
                        continue
            stack.append(inst)
        return QuantumIRCircuit(
            num_qubits=ir.num_qubits,
            instructions=stack,
            global_phase=ir.global_phase,
            num_clbits=ir.num_clbits,
            data_qubits=ir.data_qubits,
            ancilla_contract=ir.ancilla_contract,
            name=ir.name,
            metadata=dict(ir.metadata),
        )


class SingleQubitRotationMergePass(IRCompilerPass):
    """Fuse consecutive same-axis single-qubit rotations ($R_z(\\alpha) R_z(\\beta) \\to R_z(\\alpha+\\beta)$,
    $R_x, R_y, P$) and drop negligible zero-angle rotations.
    """

    def run(self, ir: QuantumIRCircuit) -> QuantumIRCircuit:
        stack: list[QuantumInstruction] = []
        for inst in ir.instructions:
            if inst.name in ("rx", "ry", "rz", "p") and isinstance(inst.params[0], (int, float)):
                if abs(float(inst.params[0])) < 1e-14:
                    continue
                if (
                    stack
                    and stack[-1].name == inst.name
                    and stack[-1].qubits == inst.qubits
                    and isinstance(stack[-1].params[0], (int, float))
                ):
                    merged_ang = float(stack[-1].params[0]) + float(inst.params[0])
                    stack.pop()
                    if abs(merged_ang) >= 1e-14:
                        stack.append(QuantumInstruction(inst.name, inst.qubits, (merged_ang,), inst.clbits))
                    continue
            stack.append(inst)
        return QuantumIRCircuit(
            num_qubits=ir.num_qubits,
            instructions=stack,
            global_phase=ir.global_phase,
            num_clbits=ir.num_clbits,
            data_qubits=ir.data_qubits,
            ancilla_contract=ir.ancilla_contract,
            name=ir.name,
            metadata=dict(ir.metadata),
        )


class PassManager:
    """Iterative fixed-point compiler pass pipeline over ``QuantumIRCircuit``."""

    def __init__(self, passes: Sequence[IRCompilerPass] | None = None, max_iterations: int = 5) -> None:
        self.passes = list(passes) if passes is not None else [
            SelfInverseCancellationPass(),
            SingleQubitRotationMergePass(),
        ]
        self.max_iterations = max_iterations

    def run(self, ir: QuantumIRCircuit, *, force_python: bool = False) -> QuantumIRCircuit:
        if (
            len(self.passes) == 2
            and type(self.passes[0]) is SelfInverseCancellationPass
            and type(self.passes[1]) is SingleQubitRotationMergePass
        ):
            from tqg.native_accel import peephole_optimize_fast

            fast_ir = peephole_optimize_fast(ir, max_iterations=self.max_iterations, force_python=force_python)
            if fast_ir is not None:
                return fast_ir

        curr = ir
        for _ in range(self.max_iterations):
            prev_len = len(curr.instructions)
            for p in self.passes:
                curr = p.run(curr)
            if len(curr.instructions) == prev_len:
                break
        return curr


# ---------------------------------------------------------------------------
# Dynamic Control-Flow Statevector Trajectory Simulator
# ---------------------------------------------------------------------------


class DynamicCircuitExecutor:
    """Executes ``MultiLevelDialectProgram`` instances containing mid-circuit measurements,
    classical feed-forward branches, and ``RepeatUntilSuccessOp`` loops!
    """

    @staticmethod
    def _apply_1q_state(psi: np.ndarray, n: int, wire: int, mat: np.ndarray) -> np.ndarray:
        tensor = psi.reshape([2] * n)
        updated = np.tensordot(mat, tensor, axes=([1], [wire]))
        return np.moveaxis(updated, 0, wire).reshape(1 << n)

    @staticmethod
    def _apply_2q_state(psi: np.ndarray, n: int, w0: int, w1: int, mat4: np.ndarray) -> np.ndarray:
        tensor = psi.reshape([2] * n)
        g = mat4.reshape(2, 2, 2, 2)
        updated = np.tensordot(g, tensor, axes=([2, 3], [w0, w1]))
        # Move axes 0, 1 back to w0, w1
        perm = list(range(2, n))
        # Build inverse destination order cleanly via transpose
        current_axes = [w0, w1] + [ax for ax in range(n) if ax not in (w0, w1)]
        inv = np.argsort(current_axes)
        _ = perm
        return np.transpose(updated, inv).reshape(1 << n)

    @classmethod
    def _project_and_collapse(
        cls,
        psi: np.ndarray,
        n: int,
        wire: int,
        rng: np.random.Generator,
        reset_after: bool = False,
    ) -> tuple[np.ndarray, int]:
        tensor = psi.reshape([2] * n)
        slc0 = [slice(None)] * n
        slc0[wire] = 0
        p0 = float(np.sum(np.abs(tensor[tuple(slc0)]) ** 2))
        outcome = 0 if rng.random() < p0 else 1

        collapsed = np.zeros_like(tensor)
        slc = [slice(None)] * n
        slc[wire] = outcome
        norm = math.sqrt(max(p0 if outcome == 0 else (1.0 - p0), 1e-30))
        collapsed[tuple(slc)] = tensor[tuple(slc)] / norm
        out_psi = collapsed.reshape(1 << n)
        if reset_after and outcome == 1:
            out_psi = cls._apply_1q_state(out_psi, n, wire, _PAULI_MATRICES["X"])
        return out_psi, outcome

    def run_trajectory(
        self,
        program: MultiLevelDialectProgram,
        *,
        initial_state: np.ndarray | str | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        from tqg.simulators import _gate_matrix_1q, _gate_matrix_2q

        prog = program.lower_to_control_flow() if program.level == DialectLevel.ALGORITHMIC else program
        n = prog.num_qubits
        rng = np.random.default_rng(seed)

        if initial_state is None:
            psi = np.zeros(1 << n, dtype=complex)
            psi[0] = 1.0
        elif isinstance(initial_state, str):
            psi = np.zeros(1 << n, dtype=complex)
            psi[int(initial_state, 2)] = 1.0
        else:
            psi = np.asarray(initial_state, dtype=complex).copy()
            psi /= np.linalg.norm(psi)

        clbits = [0] * max(1, prog.num_clbits)
        rus_attempts: list[int] = []

        def _exec_ops(ops: Sequence[DynamicOp]) -> None:
            nonlocal psi
            for op in ops:
                if isinstance(op, GateOp):
                    inst = op.instruction
                    ps = [float(p) for p in inst.params]
                    if len(inst.qubits) == 1:
                        psi = self._apply_1q_state(psi, n, inst.qubits[0], _gate_matrix_1q(inst.name, ps))
                    elif len(inst.qubits) == 2:
                        psi = self._apply_2q_state(psi, n, inst.qubits[0], inst.qubits[1], _gate_matrix_2q(inst.name, ps))
                    else:
                        raise ValueError(f"Decompose >=3Q gate '{inst.name}' before dynamic execution.")
                elif isinstance(op, ResetOp):
                    psi, _ = self._project_and_collapse(psi, n, op.qubit, rng, reset_after=True)
                elif isinstance(op, MidCircuitMeasureOp):
                    psi, bit = self._project_and_collapse(psi, n, op.qubit, rng, reset_after=op.reset_after)
                    clbits[op.cbit] = bit
                elif isinstance(op, ConditionalOp):
                    branch = op.then_ops if clbits[op.cbit] == op.expected_value else op.else_ops
                    if branch:
                        _exec_ops(branch)
                elif isinstance(op, RepeatUntilSuccessOp):
                    attempts = 0
                    for attempt in range(1, op.max_attempts + 1):
                        attempts = attempt
                        _exec_ops(op.body_ops)
                        psi, bit = self._project_and_collapse(psi, n, op.ancilla_qubit, rng, reset_after=True)
                        clbits[op.cbit] = bit
                        if bit == op.success_value:
                            break
                        if op.recovery_ops:
                            _exec_ops(op.recovery_ops)
                    rus_attempts.append(attempts)

        _exec_ops(prog.ops)
        psi = psi * np.exp(1.0j * prog.global_phase)
        return {
            "statevector": psi,
            "clbits": clbits[: prog.num_clbits],
            "rus_attempts": rus_attempts,
        }
