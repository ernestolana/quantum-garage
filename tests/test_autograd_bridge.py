"""Comprehensive Verification Suite for Pillar 2:
Differentiable End-to-End Autograd Bridge (`tqg.autograd`).
"""

from __future__ import annotations

import math
import numpy as np
import pytest
import sympy as sp

import tqg
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.variational import (
    build_hamiltonian_variational_ansatz,
)
from tqg.autograd import (
    HAS_JAX,
    HAS_TORCH,
    ParameterizedGaussianCVProgram,
    ParameterizedQuditCircuit,
    adjoint_value_and_grad,
    build_custom_vjp_pair,
    compute_fubini_study_metric,
    optimize_variational_subroutine,
    parameter_shift_value_and_grad,
    spsa_value_and_grad,
    to_jax_callable,
    to_torch_function,
    value_and_grad,
)
from tqg.config import MitigationConfig, NoiseConfig, PlatformConfig
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import h2_molecular_hamiltonian, transverse_field_ising
from tqg.core.subroutine import CompiledSubroutine
from tqg.paradigms import qudit_clock_z, qudit_csum_gate, qudit_fourier_gate


def _central_fd_grad(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    g = np.zeros_like(x, dtype=np.float64)
    for i in range(x.shape[0]):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        g[i] = (fn(xp) - fn(xm)) / (2.0 * eps)
    return g


def test_adjoint_and_parameter_shift_all_gates_and_nonlinear_sympy_chain_rule() -> None:
    th0, th1, th2 = sp.symbols("th0 th1 th2", real=True)
    # Exercise shared & non-linear SymPy expressions across ALL parameterized canonical gates
    ir = QuantumIRCircuit(
        3,
        [
            QuantumInstruction("u", (0,), (th0 + 0.3 * th1, sp.sin(th1), 0.5 * th2)),
            QuantumInstruction("rx", (1,), (1.7 * th0,)),
            QuantumInstruction("ry", (2,), (th1 * sp.cos(th2),)),
            QuantumInstruction("rz", (0,), (th2**2,)),
            QuantumInstruction("p", (1,), (0.8 * th1,)),
            QuantumInstruction("cp", (0, 1), (th0 - th2,)),
            QuantumInstruction("crx", (1, 2), (0.9 * th0,)),
            QuantumInstruction("cry", (0, 2), (1.1 * th1,)),
            QuantumInstruction("crz", (2, 1), (0.6 * th2,)),
        ],
        global_phase=0.5 * th0,
        name="all_param_gates",
    )
    obs = transverse_field_ising(3, j_coupling=0.9, h_field=0.65)
    theta = np.array([0.42, -0.37, 0.61], dtype=np.float64)

    val_adj, grad_adj = adjoint_value_and_grad(ir, obs, theta)
    val_ps_qiskit, grad_ps_qiskit = parameter_shift_value_and_grad(ir, obs, theta, target_language="qiskit")
    val_ps_cirq, grad_ps_cirq = parameter_shift_value_and_grad(ir, obs, theta, target_language="cirq")

    fd_grad = _central_fd_grad(lambda x: adjoint_value_and_grad(ir, obs, x)[0], theta)

    assert abs(val_adj - val_ps_qiskit) < 1e-12
    assert abs(val_adj - val_ps_cirq) < 1e-12
    assert np.allclose(grad_adj, grad_ps_qiskit, atol=1e-12)
    assert np.allclose(grad_adj, grad_ps_cirq, atol=1e-12)
    assert np.allclose(grad_adj, fd_grad, atol=1e-8)

    # Verify cross-SDK PennyLane & Qrisp parameter-shift execution as well
    avail = set(tqg.LanguageRegistry.available_languages())
    for sdk in ("pennylane", "qrisp"):
        if sdk in avail:
            v_sdk, g_sdk = parameter_shift_value_and_grad(ir, obs, theta, target_language=sdk)
            assert abs(v_sdk - val_adj) < 1e-11
            assert np.allclose(g_sdk, grad_adj, atol=1e-11)


def test_fubini_study_metric_tensor_and_global_phase_invariance() -> None:
    a, b = sp.symbols("a b", real=True)
    ir1 = QuantumIRCircuit(
        2,
        [
            QuantumInstruction("ry", (0,), (a,)),
            QuantumInstruction("rx", (1,), (b,)),
            QuantumInstruction("cx", (0, 1)),
            QuantumInstruction("rz", (1,), (0.5 * a + b,)),
        ],
        global_phase=0.0,
    )
    ir2 = QuantumIRCircuit(2, list(ir1.instructions), global_phase=2.3 * a - 1.7 * b)
    theta = np.array([0.65, -0.45], dtype=np.float64)

    g1 = compute_fubini_study_metric(ir1, theta)
    g2 = compute_fubini_study_metric(ir2, theta)
    assert np.allclose(g1, g2, atol=1e-13)
    assert np.allclose(g1, g1.T, atol=1e-14)
    evals = np.linalg.eigvalsh(g1)
    assert np.all(evals >= -1e-13)

    # Compare against exact fidelity Hessian: F(theta + d) = 1 - d^T g d + O(||d||^3)
    psi0 = ir1.bind_parameters({"a": theta[0], "b": theta[1]})
    u0 = tqg.bridges.cross_language.ir_to_unitary(psi0, "big")[:, 0]
    eps = 1e-4
    g_fd = np.zeros((2, 2), dtype=np.float64)
    for i in range(2):
        for j in range(2):
            ei = np.zeros(2)
            ej = np.zeros(2)
            ei[i] = eps
            ej[j] = eps

            def _fid(dvec: np.ndarray) -> float:
                b_ir = ir1.bind_parameters({"a": float(theta[0] + dvec[0]), "b": float(theta[1] + dvec[1])})
                ud = tqg.bridges.cross_language.ir_to_unitary(b_ir, "big")[:, 0]
                return float(abs(np.vdot(u0, ud)) ** 2)

            d2f = (_fid(ei + ej) - _fid(ei - ej) - _fid(-ei + ej) + _fid(-ei - ej)) / (4.0 * eps * eps)
            g_fd[i, j] = -0.5 * d2f

    assert np.allclose(g1, g_fd, atol=1e-6)


def test_noisy_zne_parameter_shift_and_spsa_gradients() -> None:
    ham = transverse_field_ising(2, j_coupling=1.0, h_field=0.7)
    hva = build_hamiltonian_variational_ansatz(ham, layers=1)
    theta = np.array([0.35, -0.25], dtype=np.float64)

    noisy_plat = PlatformConfig(
        provider="local_simulator",
        mode="density_matrix",
        noise=NoiseConfig(enabled=True, one_qubit_depolarizing=1e-3, two_qubit_depolarizing=5e-3),
        mitigation=MitigationConfig(zne_enabled=True, scale_factors=[1, 3]),
    )
    val_zne, grad_zne = value_and_grad(hva, ham, theta, method="parameter_shift", platform=noisy_plat)
    val_exact, grad_exact = value_and_grad(hva, ham, theta, method="adjoint")
    assert abs(val_zne - val_exact) < 2e-2
    assert np.allclose(grad_zne, grad_exact, atol=3e-2)

    # SPSA unbiased Rademacher estimator converges at O(1/sqrt(N)) with only 2 evals per sample
    val_spsa, grad_spsa = spsa_value_and_grad(
        hva, ham, theta, perturbation=1e-3, spsa_samples=400, seed=11
    )
    assert abs(val_spsa - val_exact) < 1e-12
    assert abs(grad_spsa[1] - grad_exact[1]) < 1e-4
    assert np.allclose(grad_spsa, grad_exact, atol=8e-2)


def test_differentiable_gaussian_cv_and_qudit_paradigms() -> None:
    # 1. Symplectic 2M x 2M Gaussian CV analytic gradient vs finite differences
    pcv = ParameterizedGaussianCVProgram(num_modes=2, num_parameters=5)
    pcv.squeeze(0, r_param=0, phi_param=1)
    pcv.displace(1, re_param=2, im_const=0.2)
    pcv.beamsplitter(0, 1, theta_param=3, phi_param=4)
    pcv.phase_shift(0, theta_const=0.33)

    cv_theta = np.array([0.45, -0.3, 0.6, 0.52, -0.21], dtype=np.float64)
    weights = [1.3, -0.7]
    lin_w = np.array([0.2, -0.1, 0.05, 0.3], dtype=np.float64)

    cv_val, cv_grad = pcv.value_and_grad(cv_theta, photon_number_weights=weights, linear_quadrature_weights=lin_w)
    cv_fd = _central_fd_grad(
        lambda x: pcv.value_and_grad(x, photon_number_weights=weights, linear_quadrature_weights=lin_w)[0],
        cv_theta,
    )
    assert np.allclose(cv_grad, cv_fd, atol=1e-8)
    assert np.isfinite(cv_val)

    # 2. Heterogeneous QuditCircuit (dims = (3, 3)) analytic reverse-mode adjoint gradient vs FD
    pqc = ParameterizedQuditCircuit(dims=(3, 3), num_parameters=4)
    pqc.append_fixed(qudit_fourier_gate(3), [0])
    pqc.append_givens_rotation(0, 0, 2, theta_param=0, phi_param=1)
    pqc.append_fixed(qudit_csum_gate(3), [0, 1])
    pqc.append_givens_rotation(1, 1, 2, theta_param=2)
    h_qutrit = 0.5 * (qudit_clock_z(3) + qudit_clock_z(3).conj().T)
    pqc.append_hamiltonian_evolution(h_qutrit, time_param=3, wires=[1])

    obs_9x9 = np.kron(h_qutrit, np.eye(3, dtype=np.complex128)) + np.kron(np.eye(3, dtype=np.complex128), h_qutrit)
    q_theta = np.array([0.65, -0.4, 0.85, 0.31], dtype=np.float64)
    q_val, q_grad = value_and_grad(pqc, obs_9x9, q_theta, initial_state=[0, 1])
    q_fd = _central_fd_grad(
        lambda x: pqc.value_and_grad(x, obs_9x9, initial_levels=[0, 1])[0],
        q_theta,
    )
    assert np.allclose(q_grad, q_fd, atol=1e-8)
    assert np.isfinite(q_val)


def test_variational_qng_and_adam_ground_state_convergence_and_vjp_wrappers() -> None:
    ham_h2 = h2_molecular_hamiltonian("2qubit")
    exact_e0 = float(np.min(np.linalg.eigvalsh(ham_h2.to_matrix("big"))))

    p0, p1, p2, p3 = sp.symbols("p0 p1 p2 p3", real=True)
    ansatz = CompiledSubroutine(
        name="h2_ry_cx",
        algorithm_slug="quantum_approximate_optimization",
        source_language="qiskit",
        ir=QuantumIRCircuit(
            2,
            [
                QuantumInstruction("ry", (0,), (p0,)),
                QuantumInstruction("ry", (1,), (p1,)),
                QuantumInstruction("cx", (0, 1)),
                QuantumInstruction("ry", (0,), (p2,)),
                QuantumInstruction("ry", (1,), (p3,)),
            ],
        ),
    )
    init_p = np.array([0.3, -0.2, 0.1, 0.4], dtype=np.float64)

    res_qng = optimize_variational_subroutine(
        ansatz, ham_h2, init_p, optimizer="qng", lr=0.35, max_iters=35
    )
    res_adam = optimize_variational_subroutine(
        ansatz, ham_h2, init_p, optimizer="adam", lr=0.15, max_iters=65
    )

    assert abs(res_qng.optimal_value - exact_e0) < 1e-4
    assert abs(res_adam.optimal_value - exact_e0) < 1e-3
    assert not res_qng.bound_subroutine.ir.is_parameterized

    # Custom VJP & optional Torch/JAX bridge contracts
    fwd_fn, bwd_fn = build_custom_vjp_pair(ansatz, ham_h2)
    v_out, g_saved = fwd_fn(init_p)
    vjp_vec = bwd_fn(g_saved, 2.5)
    assert np.allclose(vjp_vec, 2.5 * adjoint_value_and_grad(ansatz, ham_h2, init_p)[1], atol=1e-13)
    assert np.isfinite(v_out)

    if HAS_TORCH:
        import torch  # type: ignore[import-not-found]

        tfn = to_torch_function(ansatz, ham_h2)
        t_x = torch.tensor(init_p, dtype=torch.float64, requires_grad=True)
        loss = 3.0 * tfn(t_x)
        loss.backward()
        assert np.allclose(t_x.grad.numpy(), 3.0 * g_saved, atol=1e-12)
    else:
        with pytest.raises(ImportError, match="PyTorch"):
            to_torch_function(ansatz, ham_h2)

    if HAS_JAX:
        import jax  # type: ignore[import-not-found]
        import jax.numpy as jnp  # type: ignore[import-not-found]

        jfn = to_jax_callable(ansatz, ham_h2)
        jg = np.asarray(jax.grad(jfn)(jnp.asarray(init_p)))
        assert np.allclose(jg, g_saved, atol=1e-12)
    else:
        with pytest.raises(ImportError, match="JAX"):
            to_jax_callable(ansatz, ham_h2)
