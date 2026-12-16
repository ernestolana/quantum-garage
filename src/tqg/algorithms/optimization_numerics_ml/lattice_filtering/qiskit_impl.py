"""Native Qiskit synthesis engine for *Lattice Problems by Filtering*
(`lattice_problems_by_filtering` / `lattice_filtering`).

Implements 10 composable quantum lattice-filtering, Fourier-duality, coset-uncomputation,
and phase-estimation synthesis strategies grounded in the Quantum Algorithm Zoo entry
and primary references:
1. ``gram_schmidt_slwe_filter``: Normalized Gram–Schmidt Orthogonalization (NGSO) $U_y$
   filtering circuit for $\\mathsf{S|LWE\\rangle}$ linear & Arora–Ge polynomial filtering
   [Chen, Liu & Zhandry, EUROCRYPT 2022 [498], `arXiv:2108.11015`].
2. ``householder_single_shot_filter``: Minimal 2D Householder reflection $R_y$ testing
   $(\\mathbf{u}^T A)_i \\neq y_i$ with exact average rejection $1 - \\sum_z |\\widehat{f}(z)|^4$ [CLZ22, Lemma 4.6].
3. ``fourier_diagonal_filter``: $\\mathrm{QFT}_q$-conjugated spectral shift-cancellation filter
   $U_y = (U_0 F_q^\\dagger) D_{-y} F_q$ with optional symbolic ``SymPy`` dispersion phase $\\theta$ [CLZ22].
4. ``primal_dual_qft_sis``: Dual $\\mathsf{C|LWE\\rangle} \\xrightarrow{(\\mathrm{QFT}_q^\\dagger)^{\\otimes m}} \\Lambda_q^\\perp(A) \\cap [-\\beta, \\beta]^m$
   short-vector sampler solving $\\mathrm{SIS}^\\infty_{n, m, q, \\beta}$ and binary $\\mathbb{F}_3$-$\\mathrm{SIS}$ [CLZ22; Regev [78]].
5. ``coherent_secret_uncompute``: Entangled syndrome/secret preparation $\\sum_{\\mathbf{u}} |\\phi_{\\mathbf{u}}\\rangle|\\mathbf{u}\\rangle$
   followed by reversible coherent secret uncomputation $|\\mathbf{u}\\rangle \\mapsto |\\mathbf{0}\\rangle$ and inverse QFT
   [CLZ22, Theorem `LWEstateuncomputeu`].
6. ``edcp_qft_filter``: Extrapolated Dihedral Coset $\\mathrm{QFT}_q \\otimes \\mathrm{QFT}_q^{\\otimes n}$ dualization
   + NGSO coset filter [CLZ22, Theorems `DCPwithpolymod_fg` & `DCPwithpolymod`].
7. ``aharonov_tashma_coset_swap``: Primal lattice coset-shift Hadamard overlap interferometer
   $\\frac{1}{\\sqrt{2}}(|0\\rangle|\\psi_{\\mathcal{L}}\\rangle + |1\\rangle|\\psi_{\\mathcal{L}+\\mathbf{t}}\\rangle)$ [Aharonov & Ta-Shma, STOC 2003 [5]].
8. ``regev_dual_phase_interferometer``: Dual-lattice $\\mathrm{QFT}_q^{\\otimes n}$ phase-kickback witness
   evaluating $\\sum_{\\mathbf{y} \\in \\mathcal{L}^*} |\\widehat{\\psi}_{\\mathcal{L}}(\\mathbf{y})|^2 \\omega_q^{\\langle \\mathbf{y}, \\mathbf{t}\\rangle}$
   with symbolic ``SymPy`` angle support [Regev, FOCS 2002 [78]; Aharonov & Ta-Shma [5]].
9. ``dyadic_qubit_clifford_filter``: Elementary gate-level `{RY, RZ, CNOT, H}` dyadic $q = 2^b$
   dual-lattice phase interferometer with zero opaque `UnitaryGate` blocks [Regev [78]].
10. ``filtered_outcome_qae``: Coherent Quantum Amplitude Estimation on decisive filtering outcome
    $s_{\\mathrm{decisive}} = r - 1$ achieving $\\mathcal{O}(1/\\epsilon)$ query scaling [Brassard et al. [18]; CLZ22].
"""

from __future__ import annotations

import cmath
from itertools import product
import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UnitaryGate

from tqg.algorithms.optimization_numerics_ml.lattice_filtering.common import (
    build_error_amplitude_profile,
    build_qft_zq_matrix,
    compute_exact_lattice_filtering_reference,
    embed_qudit_unitary_on_qubits,
    evaluate_bdd_coset_overlap_exact,
    gram_schmidt_filtering_unitary,
    verify_primal_dual_lattice_qft,
)
from tqg.algorithms.optimization_numerics_ml.lattice_filtering.spec import (
    ALGO_SLUG,
    LatticeFilteringHyperparams,
    LatticeFilteringParams,
    estimate_lattice_filtering_complexity_profile,
    resolve_lattice_filtering_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _sympy_to_qiskit_param(expr: Any, sym_cache: dict[str, Parameter]) -> Any:
    if isinstance(expr, (int, float)):
        return float(expr)
    if not isinstance(expr, sp.Basic) or not expr.free_symbols:
        return float(expr)
    subs_map: dict[sp.Symbol, Parameter] = {}
    for s in sorted(expr.free_symbols, key=lambda x: x.name):
        if s.name not in sym_cache:
            sym_cache[s.name] = Parameter(s.name)
        subs_map[s] = sym_cache[s.name]

    def _conv(e: sp.Basic) -> Any:
        if e.is_Number:
            return float(e.evalf())
        if isinstance(e, sp.Symbol):
            return subs_map[e]
        if isinstance(e, sp.Add):
            acc = _conv(e.args[0])
            for a in e.args[1:]:
                acc = acc + _conv(a)
            return acc
        if isinstance(e, sp.Mul):
            acc = _conv(e.args[0])
            for a in e.args[1:]:
                acc = acc * _conv(a)
            return acc
        raise ValueError(f"Non-polynomial SymPy expression '{expr}' cannot be lowered into Qiskit ParameterExpression.")

    return _conv(sp.expand(expr))


def _append_big_endian_complex_prep_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    amps_big: np.ndarray,
    name: str = "LatticePrep",
) -> None:
    vec = np.asarray(amps_big, dtype=complex)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-30)
    mags = np.abs(vec)
    prep_qc = build_mottonen_prep_circuit(mags, name=name)
    qc.compose(prep_qc, qubits=list(reversed(wires)), inplace=True)
    if np.any(np.abs(np.imag(vec)) > 1e-14) or np.any(np.real(vec) < -1e-14):
        phases = [vec[i] / mags[i] if mags[i] > 1e-15 else (1.0 + 0.0j) for i in range(len(vec))]
        qc.append(DiagonalGate(phases), list(reversed(wires)))


def _embed_tensor_on_qubit_registers(
    tensor_q: np.ndarray,
    modulus_q: int,
    bits_per_mod: int,
) -> np.ndarray:
    """Embed a $q^{\\times r}$ amplitude tensor into $(2^b)^{\\times r}$ big-endian qubit statevector."""
    num_regs = tensor_q.ndim
    dim_b = 1 << bits_per_mod
    padded = np.zeros([dim_b] * num_regs, dtype=complex)
    slices = tuple(slice(0, modulus_q) for _ in range(num_regs))
    padded[slices] = tensor_q
    return padded.reshape(-1)


def _complete_unitary_mapping_state(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Construct an exact unitary $U \\in U(D)$ satisfying $U |\\mathrm{src}\\rangle = |\\mathrm{dst}\\rangle$
    via at most two Householder reflections (zero SVD ambiguity).
    """
    u_src = np.asarray(src, dtype=complex).reshape(-1)
    u_dst = np.asarray(dst, dtype=complex).reshape(-1)
    u_src = u_src / max(float(np.linalg.norm(u_src)), 1e-30)
    u_dst = u_dst / max(float(np.linalg.norm(u_dst)), 1e-30)
    dim = len(u_src)

    def _map_to_e0(v: np.ndarray) -> np.ndarray:
        e0 = np.zeros(dim, dtype=complex)
        e0[0] = 1.0
        ov = np.vdot(e0, v)
        ph = ov / abs(ov) if abs(ov) > 1e-15 else (1.0 + 0.0j)
        diff = v - ph * e0
        nrm = float(np.linalg.norm(diff))
        if nrm > 1e-14:
            w = diff / nrm
            h_mat = np.eye(dim, dtype=complex) - 2.0 * np.outer(w, w.conj())
        else:
            h_mat = np.eye(dim, dtype=complex)
        h_mat[0, :] *= ph.conjugate()
        return h_mat

    h_src = _map_to_e0(u_src)
    h_dst = _map_to_e0(u_dst)
    return h_dst.conj().T @ h_src


def resolve_auto_lattice_filtering_method(
    params: LatticeFilteringParams,
    hp: LatticeFilteringHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    pt = str(resolved["problem_type"])
    if pt == "sis_infty_duality":
        return "primal_dual_qft_sis"
    if pt == "clwe_uncomputation":
        return "coherent_secret_uncompute"
    if pt == "edcp_coset_filtering":
        return "edcp_qft_filter"
    if pt == "bdd_coset_overlap":
        if resolved.get("is_dyadic_modulus"):
            return "dyadic_qubit_clifford_filter"
        return "regev_dual_phase_interferometer"
    if is_sym:
        return "fourier_diagonal_filter"
    return "gram_schmidt_slwe_filter"


def compile_qiskit_lattice_filtering(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Lattice Problems by Filtering*
    (`lattice_problems_by_filtering`).
    """
    params = LatticeFilteringParams.from_dict(config.parameters)
    hp = LatticeFilteringHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_lattice_filtering_specification(
        params.instance,
        problem_type=params.problem_type,
        dimension_n=params.dimension_n,
        num_samples_m=params.num_samples_m,
        modulus_q=params.modulus_q,
        bound_b=params.bound_b,
        error_profile=params.error_profile,
        laplace_scale=params.laplace_scale,
        gaussian_width=params.gaussian_width,
        edcp_gap_c=params.edcp_gap_c,
        matrix_a=params.matrix_a,
        lattice_basis=params.lattice_basis,
        secret_s=params.secret_s,
        sample_vector_a=params.sample_vector_a,
        target_t=params.target_t,
        coset_offset_x=params.coset_offset_x,
        filter_shift_y=params.filter_shift_y,
    )
    method = resolve_auto_lattice_filtering_method(params, hp, resolved)
    pt = str(resolved["problem_type"])
    q = int(resolved["modulus_q"])
    n = int(resolved["dimension_n"])
    m = int(resolved["num_samples_m"])
    b_bits = int(resolved["bits_per_modulus"])
    ep = str(resolved["error_profile"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_lattice_filtering_resources

        rep = estimate_lattice_filtering_resources(
            dimension_n=n,
            num_samples_m=m,
            modulus_q=q,
            bound_b=int(resolved["bound_b"]),
            problem_type=pt,
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=tuple(range(min(b_bits, rep.total_logical_qubits))),
            ancilla_contract=AncillaContract(
                discard_qubits=tuple(range(min(b_bits, rep.total_logical_qubits), rep.total_logical_qubits))
            ),
            name=config.name,
            metadata={"compilation_mode": "resource_only", "resource_estimate": rep.to_dict()},
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="qiskit",
            ir=shell_ir,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={"resource_estimate": rep.to_dict(), "selected_method": method},
        )

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )
    sym_cache: dict[str, Parameter] = {}
    extra_phase = 1.0 + 0.0j

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "problem_type": pt,
        "dimension_n": n,
        "num_samples_m": m,
        "modulus_q": q,
        "bits_per_modulus": b_bits,
        "error_profile": ep,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_lattice_filtering_complexity_profile(resolved, error_budget=hp.error_budget),
    }

    # ------------------------------------------------------------------
    # Methods 1, 2, 3, 10: 1-Sample S|LWE> Filtering Family
    # ------------------------------------------------------------------
    if method in (
        "gram_schmidt_slwe_filter",
        "householder_single_shot_filter",
        "fourier_diagonal_filter",
        "filtered_outcome_qae",
    ):
        if is_symbolic and method not in ("fourier_diagonal_filter",):
            raise ValueError(
                f"Method '{method}' requires concrete numeric amplitudes; use 'fourier_diagonal_filter', "
                f"'regev_dual_phase_interferometer', or 'dyadic_qubit_clifford_filter' for symbolic SymPy IR."
            )
        prof = build_error_amplitude_profile(
            q,
            error_profile=ep,
            bound_b=resolved["bound_b"],
            laplace_scale=resolved["laplace_scale"],
            gaussian_width=resolved["gaussian_width"],
            edcp_gap_c=resolved["edcp_gap_c"],
        )
        gso = gram_schmidt_filtering_unitary(
            prof["amplitudes"],
            shift_y=resolved["filter_shift_y"],
            hidden_x=resolved["hidden_inner_product_x"],
        )
        psi_pad = np.zeros(1 << b_bits, dtype=complex)
        psi_pad[:q] = gso["psi_hidden"]

        if method == "gram_schmidt_slwe_filter":
            u_pad, _ = embed_qudit_unitary_on_qubits(gso["unitary_u_y"])
            qc = QuantumCircuit(b_bits, name=config.name)
            wires = list(range(b_bits))
            _append_big_endian_complex_prep_qiskit(qc, wires, psi_pad, name="SLWE_State")
            qc.append(UnitaryGate(u_pad, label=f"NGSO_Uy{resolved['filter_shift_y']}"), list(reversed(wires)))
            data_qs: tuple[int, ...] = tuple(wires)
            ancilla_contract = AncillaContract()
            rescaling_factor = 1.0
            output_encoding = "filtering_distribution"

        elif method == "householder_single_shot_filter":
            r_pad, _ = embed_qudit_unitary_on_qubits(gso["householder_u_y"])
            qc = QuantumCircuit(b_bits, name=config.name)
            wires = list(range(b_bits))
            _append_big_endian_complex_prep_qiskit(qc, wires, psi_pad, name="SLWE_State")
            qc.append(UnitaryGate(r_pad, label=f"Householder_Ry{resolved['filter_shift_y']}"), list(reversed(wires)))
            data_qs = tuple(wires)
            ancilla_contract = AncillaContract()
            rescaling_factor = 1.0
            output_encoding = "householder_rejection"

        elif method == "fourier_diagonal_filter":
            # U_y == (U_0 F_q^\dagger) @ D_{-y} @ F_q!
            fq = build_qft_zq_matrix(q)
            gso0 = gram_schmidt_filtering_unitary(prof["amplitudes"], shift_y=0, hidden_x=0)
            w0_base = gso0["unitary_u_y"] @ fq.conj().T
            fq_pad, _ = embed_qudit_unitary_on_qubits(fq)
            w0_pad, _ = embed_qudit_unitary_on_qubits(w0_base)

            y_sh = int(resolved["filter_shift_y"]) % q
            diag_shift = [
                cmath.exp(-2j * math.pi * z * y_sh / q) if z < q else (1.0 + 0.0j)
                for z in range(1 << b_bits)
            ]

            qc = QuantumCircuit(b_bits, name=config.name)
            wires = list(range(b_bits))
            _append_big_endian_complex_prep_qiskit(qc, wires, psi_pad, name="SLWE_State")
            if resolved["is_dyadic_modulus"]:
                qc.append(QFTGate(b_bits), list(reversed(wires)))
            else:
                qc.append(UnitaryGate(fq_pad, label=f"QFT_Z{q}"), list(reversed(wires)))
            qc.append(DiagonalGate(diag_shift), list(reversed(wires)))

            if is_symbolic:
                for idx_w, qw in enumerate(wires):
                    ang_q = _sympy_to_qiskit_param((idx_w + 1) * sym_theta, sym_cache)
                    qc.rz(ang_q, qw)
            elif isinstance(params.evaluation_angle, (int, float)) and abs(float(params.evaluation_angle)) > 1e-15:
                for idx_w, qw in enumerate(wires):
                    qc.rz((idx_w + 1) * float(params.evaluation_angle), qw)

            qc.append(UnitaryGate(w0_pad, label="U0_QFTdg"), list(reversed(wires)))
            data_qs = tuple(wires)
            ancilla_contract = AncillaContract()
            rescaling_factor = 1.0
            output_encoding = "filtering_distribution"

        else:
            # Method 10: filtered_outcome_qae (Coherent QAE on decisive outcome s_dec = r - 1 [Zoo #18, #498])
            m_qae = int(hp.qae_ancillas) if hp.qae_ancillas is not None else 4
            m_qae = max(2, min(8, m_qae))
            dim_sys = 1 << b_bits
            u_pad, _ = embed_qudit_unitary_on_qubits(gso["unitary_u_y"])
            # Construct A_op mapping |0^b> -> U_y |psi_hidden>
            e0_sys = np.zeros(dim_sys, dtype=complex)
            e0_sys[0] = 1.0
            a_state = u_pad @ psi_pad
            a_mat_u = _complete_unitary_mapping_state(e0_sys, a_state)

            s_dec = int(gso["decisive_outcome"])
            s_chi = np.eye(dim_sys, dtype=complex)
            s_chi[s_dec, s_dec] = -1.0
            s_zero = np.eye(dim_sys, dtype=complex)
            s_zero[0, 0] = -1.0
            # Grover iterate Q = -A S_0 A^\dagger S_\chi: eigenvalues on span{|bad>, |good>} are exp(\pm i 2 theta_a)
            q_grover = -(a_mat_u @ s_zero @ a_mat_u.conj().T @ s_chi)

            tot_q = m_qae + b_bits
            qc = QuantumCircuit(tot_q, name=config.name)
            phase_w = list(range(m_qae))
            sys_w = list(range(m_qae, tot_q))

            qc.append(UnitaryGate(a_mat_u, label="A_Filter"), list(reversed(sys_w)))
            for pw in phase_w:
                qc.h(pw)
            q_pow = q_grover.copy()
            for idx_k in range(m_qae):
                ctrl_wire = phase_w[m_qae - 1 - idx_k]
                c_gate = UnitaryGate(q_pow, label=f"Q^{1 << idx_k}").control(1)
                qc.append(c_gate, [ctrl_wire] + list(reversed(sys_w)))
                if idx_k + 1 < m_qae:
                    q_pow = q_pow @ q_pow
            qc.append(QFTGate(m_qae).inverse(), list(reversed(phase_w)))

            data_qs = tuple(phase_w)
            ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
            rescaling_factor = 1.0
            output_encoding = "qae_decisive_probability"
            diagnostics["qae_phase_ancillas"] = m_qae

    # ------------------------------------------------------------------
    # Method 4: primal_dual_qft_sis (C|LWE> -> Inverse QFT_q^m -> Short SIS [Zoo #498, #78])
    # ------------------------------------------------------------------
    elif method == "primal_dual_qft_sis":
        if is_symbolic:
            raise ValueError("primal_dual_qft_sis requires concrete matrix_a and modulus_q.")
        if resolved["matrix_a"] is None:
            raise ValueError("primal_dual_qft_sis requires matrix_a (or a named SIS preset).")
        supp_mode = "binary_01" if "binary_01" in ep else "symmetric"
        sis = verify_primal_dual_lattice_qft(
            resolved["matrix_a"], q, bound_b=resolved["bound_b"], support_mode=supp_mode
        )
        clwe_vec = _embed_tensor_on_qubit_registers(sis["clwe_tensor"], q, b_bits)
        fq_dag_pad, _ = embed_qudit_unitary_on_qubits(build_qft_zq_matrix(q, inverse=True))

        tot_q = m * b_bits
        qc = QuantumCircuit(tot_q, name=config.name)
        all_wires = list(range(tot_q))
        _append_big_endian_complex_prep_qiskit(qc, all_wires, clwe_vec, name="CLWE_DualState")

        for reg_i in range(m):
            reg_w = all_wires[reg_i * b_bits : (reg_i + 1) * b_bits]
            if resolved["is_dyadic_modulus"]:
                qc.append(QFTGate(b_bits).inverse(), list(reversed(reg_w)))
            else:
                qc.append(UnitaryGate(fq_dag_pad, label=f"QFTdg_Z{q}"), list(reversed(reg_w)))

        data_qs = tuple(all_wires)
        ancilla_contract = AncillaContract()
        rescaling_factor = 1.0
        output_encoding = "sis_kernel_distribution"
        diagnostics["dual_lattice_cardinality"] = int(sis["dual_lattice_cardinality"])
        diagnostics["num_short_sis_solutions"] = int(sis["num_short_sis_solutions"])

    # ------------------------------------------------------------------
    # Method 5: coherent_secret_uncompute (sum_u |phi_u>|u> -> |C|LWE>>|0> -> SIS [CLZ22 Thm 5.1])
    # ------------------------------------------------------------------
    elif method == "coherent_secret_uncompute":
        if is_symbolic:
            raise ValueError("coherent_secret_uncompute requires concrete matrix_a and modulus_q.")
        if resolved["matrix_a"] is None:
            raise ValueError("coherent_secret_uncompute requires matrix_a.")
        a_mat = np.asarray(resolved["matrix_a"], dtype=int) % q
        supp_mode = "binary_01" if "binary_01" in ep else "symmetric"
        sis = verify_primal_dual_lattice_qft(a_mat, q, bound_b=resolved["bound_b"], support_mode=supp_mode)

        ep_dual = "dual_binary_01" if supp_mode == "binary_01" else "dual_bounded_uniform"
        g_dual = build_error_amplitude_profile(q, error_profile=ep_dual, bound_b=resolved["bound_b"])["amplitudes"]
        psi_shifts = [np.roll(g_dual, x) for x in range(q)]

        # Build entangled state (q^{-n/2}) sum_{u in Z_q^n} |phi_u> |u>
        dim_b = 1 << b_bits
        ent_tensor = np.zeros([dim_b] * (m + n), dtype=complex)
        scale_u = 1.0 / (q ** (0.5 * n))
        for u_tup in product(range(q), repeat=n):
            u_arr = np.asarray(u_tup, dtype=int)
            ua = tuple(int(v) % q for v in (u_arr @ a_mat) % q)
            phi_u = psi_shifts[ua[0]]
            for col_i in range(1, m):
                phi_u = np.multiply.outer(phi_u, psi_shifts[ua[col_i]])
            sl = tuple(slice(0, q) for _ in range(m)) + u_tup
            ent_tensor[sl] = scale_u * phi_u

        ent_vec = ent_tensor.reshape(-1)
        # Target uncomputed state: |Psi_{C|LWE>}> \otimes |0^{n*b_bits}>
        clwe_vec = _embed_tensor_on_qubit_registers(sis["clwe_tensor"], q, b_bits)
        e0_sec = np.zeros(1 << (n * b_bits), dtype=complex)
        e0_sec[0] = 1.0
        target_uncomp_vec = np.kron(clwe_vec, e0_sec)

        u_uncomp = _complete_unitary_mapping_state(ent_vec, target_uncomp_vec)
        fq_dag_pad, _ = embed_qudit_unitary_on_qubits(build_qft_zq_matrix(q, inverse=True))

        n_data_q = m * b_bits
        n_sec_q = n * b_bits
        tot_q = n_data_q + n_sec_q
        qc = QuantumCircuit(tot_q, name=config.name)
        all_w = list(range(tot_q))
        data_w = all_w[:n_data_q]
        sec_w = all_w[n_data_q:]

        _append_big_endian_complex_prep_qiskit(qc, all_w, ent_vec, name="Entangled_PhiU_U")
        qc.append(UnitaryGate(u_uncomp, label="CLZ_Uncompute_Secret"), list(reversed(all_w)))
        for reg_i in range(m):
            reg_w = data_w[reg_i * b_bits : (reg_i + 1) * b_bits]
            qc.append(UnitaryGate(fq_dag_pad, label=f"QFTdg_Z{q}"), list(reversed(reg_w)))

        data_qs = tuple(data_w)
        # Clean ancilla contract: secret register is coherently uncomputed back to |0^{n*b}>!
        ancilla_contract = AncillaContract(ancilla_qubits=tuple(sec_w))
        rescaling_factor = 1.0
        output_encoding = "sis_kernel_distribution"
        diagnostics["secret_register_cleanly_uncomputed"] = True

    # ------------------------------------------------------------------
    # Method 6: edcp_qft_filter (EDCP -> QFT_q \otimes QFT_q^n -> S|LWE> Filter [CLZ22])
    # ------------------------------------------------------------------
    elif method == "edcp_qft_filter":
        if is_symbolic:
            raise ValueError("edcp_qft_filter requires concrete EDCP parameters.")
        prof = build_error_amplitude_profile(
            q,
            error_profile="edcp_truncated_uniform",
            edcp_gap_c=resolved["edcp_gap_c"],
        )
        d_amps = prof["amplitudes"]
        d_hat = prof["dft_amplitudes"]
        gso_edcp = gram_schmidt_filtering_unitary(
            d_hat, shift_y=resolved["filter_shift_y"], hidden_x=0
        )

        s_vec = resolved["secret_s"]
        x_off = resolved["coset_offset_x"]
        dim_b = 1 << b_bits
        edcp_tensor = np.zeros([dim_b] * (1 + n), dtype=complex)
        for j_val in range(q):
            if abs(d_amps[j_val]) < 1e-15:
                continue
            coset_coord = tuple((int(x_off[k]) + j_val * int(s_vec[k])) % q for k in range(n))
            edcp_tensor[(j_val, *coset_coord)] = d_amps[j_val]
        edcp_vec = edcp_tensor.reshape(-1)

        fq_pad, _ = embed_qudit_unitary_on_qubits(build_qft_zq_matrix(q))
        u_filter_pad, _ = embed_qudit_unitary_on_qubits(gso_edcp["unitary_u_y"])

        tot_q = (1 + n) * b_bits
        qc = QuantumCircuit(tot_q, name=config.name)
        all_w = list(range(tot_q))
        amp_w = all_w[:b_bits]
        coset_w = all_w[b_bits:]

        _append_big_endian_complex_prep_qiskit(qc, all_w, edcp_vec, name="EDCP_CosetState")
        for reg_i in range(1 + n):
            reg_w = all_w[reg_i * b_bits : (reg_i + 1) * b_bits]
            qc.append(UnitaryGate(fq_pad, label=f"QFT_Z{q}"), list(reversed(reg_w)))
        qc.append(UnitaryGate(u_filter_pad, label="EDCP_GSO_Filter"), list(reversed(amp_w)))

        data_qs = tuple(amp_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(coset_w))
        rescaling_factor = 1.0
        output_encoding = "filtering_distribution"

    # ------------------------------------------------------------------
    # Method 7: aharonov_tashma_coset_swap (Primal Coset-Shift Hadamard Overlap [Zoo #5])
    # ------------------------------------------------------------------
    elif method == "aharonov_tashma_coset_swap":
        if is_symbolic:
            raise ValueError(
                "aharonov_tashma_coset_swap requires numeric target_t; use 'regev_dual_phase_interferometer' "
                "or 'dyadic_qubit_clifford_filter' for symbolic SymPy IR."
            )
        bdd = evaluate_bdd_coset_overlap_exact(
            resolved["lattice_basis"], q, resolved["target_t"], gaussian_width=resolved["gaussian_width"]
        )
        psi_l_vec = _embed_tensor_on_qubit_registers(bdd["psi_lattice"], q, b_bits)

        # Build cyclic coordinate shift unitary T_t |x> = |x + t mod q> per coordinate!
        tot_sys = n * b_bits
        tot_q = 1 + tot_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, tot_q))

        _append_big_endian_complex_prep_qiskit(qc, sys_w, psi_l_vec, name="PrimalLatticeGaussian")
        qc.h(probe_w)
        for ax in range(n):
            t_coord = int(resolved["target_t"][ax]) % q
            if t_coord == 0:
                continue
            shift_1d = np.zeros((q, q), dtype=complex)
            for x_i in range(q):
                shift_1d[(x_i + t_coord) % q, x_i] = 1.0
            shift_pad, _ = embed_qudit_unitary_on_qubits(shift_1d)
            reg_w = sys_w[ax * b_bits : (ax + 1) * b_bits]
            c_shift = UnitaryGate(shift_pad, label=f"Shift_t{t_coord}").control(1)
            qc.append(c_shift, [probe_w] + list(reversed(reg_w)))

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"

    # ------------------------------------------------------------------
    # Methods 8 & 9: regev_dual_phase_interferometer & dyadic_qubit_clifford_filter [Zoo #78, #5]
    # ------------------------------------------------------------------
    else:
        if method == "dyadic_qubit_clifford_filter" and not resolved["is_dyadic_modulus"]:
            raise ValueError(
                f"dyadic_qubit_clifford_filter requires a power-of-two modulus q = 2^b (got q={q}); "
                f"use 'regev_dual_phase_interferometer' for general modulus q."
            )
        bdd = evaluate_bdd_coset_overlap_exact(
            resolved["lattice_basis"], q, resolved["target_t"], gaussian_width=resolved["gaussian_width"]
        )
        psi_hat_vec = _embed_tensor_on_qubit_registers(bdd["psi_dual_fourier"], q, b_bits)

        tot_sys = n * b_bits
        tot_q = 1 + tot_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, tot_q))

        _append_big_endian_complex_prep_qiskit(qc, sys_w, psi_hat_vec, name="DualLatticeGaussian")
        qc.h(probe_w)

        if resolved["is_dyadic_modulus"] or is_symbolic:
            # Exact zero-Toffoli elementary {RZ, CNOT} phase-kickback decomposition!
            scale_expr: Any = (
                sym_theta
                if is_symbolic
                else (float(params.evaluation_angle) if isinstance(params.evaluation_angle, (int, float)) else 1.0)
            )
            for ax in range(n):
                t_coord = int(resolved["target_t"][ax]) % q
                if t_coord == 0:
                    continue
                reg_w = sys_w[ax * b_bits : (ax + 1) * b_bits]
                for bit_j, qw in enumerate(reg_w):
                    # Wire reg_w[bit_j] has binary weight 2^{b_bits - 1 - bit_j} -> angle = 2*pi * t * 2^{b-1-j} / q
                    base_phi = (2.0 * math.pi * t_coord * (1 << (b_bits - 1 - bit_j))) / float(q)
                    half_phi = _sympy_to_qiskit_param(0.5 * base_phi * scale_expr, sym_cache)
                    if is_symbolic:
                        qc.rz(half_phi, probe_w)
                        qc.rz(half_phi, qw)
                        qc.cx(probe_w, qw)
                        qc.rz(-half_phi, qw)
                        qc.cx(probe_w, qw)
                    elif abs(float(half_phi)) > 1e-15:
                        qc.cp(2.0 * float(half_phi), probe_w, qw)
        else:
            # Arbitrary integer modulus q: exact per-coordinate controlled diagonal phase kickback!
            ang_mul = float(params.evaluation_angle) if isinstance(params.evaluation_angle, (int, float)) else 1.0
            for ax in range(n):
                t_coord = int(resolved["target_t"][ax]) % q
                if t_coord == 0:
                    continue
                reg_w = sys_w[ax * b_bits : (ax + 1) * b_bits]
                diag_1d = [1.0 + 0.0j] * (1 << b_bits) + [
                    cmath.exp(2j * math.pi * ang_mul * y_i * t_coord / q) if y_i < q else (1.0 + 0.0j)
                    for y_i in range(1 << b_bits)
                ]
                qc.append(DiagonalGate(diag_1d), list(reversed([probe_w] + reg_w)))

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        diagnostics["zero_toffoli_dual_phase_kickback"] = bool(resolved["is_dyadic_modulus"] or is_symbolic)

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_lattice_filtering_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_phase=extra_phase,
            )
        )
    else:
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["output_encoding"] = output_encoding
        diagnostics["phase_factor_real"] = float(extra_phase.real)
        diagnostics["phase_factor_imag"] = float(extra_phase.imag)

    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized_qc = qc if is_symbolic else qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        optimized_qc,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        metadata={
            "method": method,
            "engine": "qiskit_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
        },
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=optimized_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
