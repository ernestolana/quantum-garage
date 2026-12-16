"""Native PennyLane synthesis engine for Preparing Eigenstates and Thermal States."""

from __future__ import annotations

from typing import Any
import sympy as sp

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.common import (
    adiabatic_schedule_value,
    build_ge_molnar_cirac_tfd_parent_hamiltonians,
    compute_exact_eigen_thermal_reference,
    compute_qite_steps,
    optimize_variational_eigen_thermal,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
    EigenThermalHyperparams,
    EigenThermalParams,
    estimate_adiabatic_steps,
)
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.pennylane_impl import (
    _emit_pauli_exp_pml,
    _emit_suzuki_pml,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian, PauliTerm
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, pennylane_to_ir

ALGO_SLUG = "preparing_eigenstates_and_thermal_states"


def _emit_canonical_gates_pml(
    ops: list[PennyLaneOpSpec],
    gates: list[tuple[str, tuple[int, ...], tuple[float, ...]]],
) -> None:
    for name, wires, ps in gates:
        if name == "h":
            ops.append(PennyLaneOpSpec("Hadamard", wires))
        elif name == "x":
            ops.append(PennyLaneOpSpec("PauliX", wires))
        elif name == "ry":
            ops.append(PennyLaneOpSpec("RY", wires, (float(ps[0]),)))
        elif name == "rz":
            ops.append(PennyLaneOpSpec("RZ", wires, (float(ps[0]),)))
        elif name == "cx":
            ops.append(PennyLaneOpSpec("CNOT", wires))
        else:
            raise ValueError(f"Unsupported canonical gate '{name}' in PennyLane engine.")


def compile_pennylane_eigenstates_and_thermal(config: TQGConfig) -> CompiledSubroutine:
    """Compile Preparing Eigenstates and Thermal States natively via PennyLane ``PennyLaneOpSpec``."""
    params = EigenThermalParams.from_dict(config.parameters)
    hp = EigenThermalHyperparams.from_dict(config.hyperparameters)
    endianness = config.language.endianness

    ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
    n = ham.num_qubits
    method = ("variational_free_energy" if hp.symbolic_parameters else "qite") if hp.method == "auto" else hp.method
    if method not in ("qite", "adiabatic", "variational_free_energy"):
        raise ValueError(
            f"Native PennyLane engine supports 'qite', 'adiabatic', and 'variational_free_energy' (got '{method}')."
        )

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    ancilla_contract = AncillaContract()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "state_type": params.state_type,
    }

    if method == "qite":
        tot_q, init_gates, step_rots, qite_diag = compute_qite_steps(ham, params, hp)
        _emit_canonical_gates_pml(ops, init_gates)
        for rots in step_rots:
            for p_tup, theta in rots:
                gp = _emit_pauli_exp_pml(ops, PauliTerm(tot_q, p_tup, 1.0), theta)
                global_phase = global_phase + gp
        if params.is_thermal and params.thermal_representation == "mixed":
            ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        diagnostics.update(qite_diag)

    elif method == "adiabatic":
        if params.is_thermal:
            h0, h1 = build_ge_molnar_cirac_tfd_parent_hamiltonians(ham, float(params.beta))
            tot_q = 2 * n
            for q in range(n):
                ops.append(PennyLaneOpSpec("Hadamard", (q,)))
                ops.append(PennyLaneOpSpec("CNOT", (q, q + n)))
            if params.thermal_representation == "mixed":
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            tot_q = n
            h0 = PauliHamiltonian.from_sparse_terms(n, [("X", [q], -1.0) for q in range(n)], label="Mixer_X")
            for q in range(tot_q):
                ops.append(PennyLaneOpSpec("Hadamard", (q,)))
            h1 = ham

        est_t, est_steps = estimate_adiabatic_steps(h1, params.spectral_gap or 0.5, hp.error_budget, schedule=hp.adiabatic_schedule)
        t_adiab = float(hp.adiabatic_time) if hp.adiabatic_time is not None else est_t
        steps = int(hp.adiabatic_steps) if hp.adiabatic_steps is not None else est_steps
        dt = t_adiab / max(1, steps)

        for s_idx in range(steps):
            u_mid = (s_idx + 0.5) / steps
            s_val = adiabatic_schedule_value(u_mid, hp.adiabatic_schedule)
            h_inst = ((1.0 - s_val) * h0 + s_val * h1).simplify()
            id_c = sum(float(t.coeff.real) for t in h_inst.terms if not t.paulis)
            global_phase = global_phase - id_c * dt
            non_id = [t for t in h_inst.terms if t.paulis]
            if non_id:
                groups = [g.terms for g in PauliHamiltonian(tot_q, non_id).commuting_groups()]
                _emit_suzuki_pml(ops, groups, dt, hp.suzuki_order)
        diagnostics.update({"adiabatic_time": t_adiab, "adiabatic_steps": steps})

    else:  # variational_free_energy
        num_layers, phis_opt, thetas_opt, init_gates, var_info = optimize_variational_eigen_thermal(ham, params, hp)
        if params.is_thermal:
            tot_q = 2 * n
            ph0: Any = sp.Symbol("phi_0", real=True) if hp.symbolic_parameters else float(phis_opt[0])  # type: ignore[index]
            ops.append(PennyLaneOpSpec("RY", (0,), (ph0,)))
            for q in range(1, n):
                ph_a: Any = sp.Symbol(f"phi_{2*q - 1}", real=True) if hp.symbolic_parameters else float(phis_opt[2 * q - 1])  # type: ignore[index]
                ph_c: Any = sp.Symbol(f"phi_{2*q}", real=True) if hp.symbolic_parameters else float(phis_opt[2 * q])  # type: ignore[index]
                ops.append(PennyLaneOpSpec("RY", (q,), (ph_a,)))
                ops.append(PennyLaneOpSpec("CRY", (q - 1, q), (ph_c,)))
            for q in range(n):
                ops.append(PennyLaneOpSpec("CNOT", (q, q + n)))
            if params.thermal_representation == "mixed":
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            tot_q = n
            _emit_canonical_gates_pml(ops, init_gates)

        idx = 0
        for q in range(n):
            th_y: Any = sp.Symbol(f"theta_{idx}", real=True) if hp.symbolic_parameters else float(thetas_opt[idx])
            th_z: Any = sp.Symbol(f"theta_{idx+1}", real=True) if hp.symbolic_parameters else float(thetas_opt[idx + 1])
            ops.append(PennyLaneOpSpec("RY", (q,), (th_y,)))
            ops.append(PennyLaneOpSpec("RZ", (q,), (th_z,)))
            idx += 2
        for _ in range(num_layers):
            for q in range(n - 1):
                ops.append(PennyLaneOpSpec("CNOT", (q, q + 1)))
            for q in range(n):
                th_y = sp.Symbol(f"theta_{idx}", real=True) if hp.symbolic_parameters else float(thetas_opt[idx])
                th_z = sp.Symbol(f"theta_{idx+1}", real=True) if hp.symbolic_parameters else float(thetas_opt[idx + 1])
                ops.append(PennyLaneOpSpec("RY", (q,), (th_y,)))
                ops.append(PennyLaneOpSpec("RZ", (q,), (th_z,)))
                idx += 2
        diagnostics.update(var_info)

    if hp.compute_exact_reference and not hp.symbolic_parameters and n <= 10 and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_eigen_thermal_reference(ham, params, endianness=endianness))

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=ancilla_contract,
    )
    ir.metadata.update({"method": method, "engine": "pennylane_native", "state_preparation": True})
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="pennylane",
        ir=ir,
        native_artifact=ops,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
