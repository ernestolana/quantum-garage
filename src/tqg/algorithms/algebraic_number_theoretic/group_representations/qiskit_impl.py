"""Native Qiskit synthesis engine for *Matrix Elements and Multiplicity Coefficients of
Group Representations* (`matrix_elements_and_multiplicity_coefficients_of_group_representations`).

Implements 10 composable representation-theoretic synthesis strategies grounded in the
Quantum Algorithm Zoo entry and its six foundational references:
1. ``young_yamanouchi_direct``: Jordan's Direct Young–Yamanouchi Orthogonal Synthesis on
   $\\lceil \\log_2 d_\\lambda \\rceil$ qubits (zero-Toffoli $CZ + CRY$ reflections for 2D irreps,
   adjacent Coxeter generator synthesis for general $\\lambda \\vdash n$, plus symbolic ``SymPy``
   group-algebra flow) [Jordan 2008, Zoo #106].
2. ``beals_symmetric_qft``: Beals' Quantum Fourier Transform $U_{\\mathrm{QFT}_{S_n}}$
   conjugating the regular representation $L(\\pi)|g\\rangle = |\\pi g\\rangle$ into
   $\\bigoplus_{\\lambda \\vdash n} (\\rho_\\lambda(\\pi) \\otimes I_{d_\\lambda})$ [Beals 1997, Zoo #196].
3. ``alternating_clifford_split``: Jordan's Alternating Group $A_n$ Self-Conjugate Clifford
   Splitting $\\rho_\\lambda|_{A_n} \\cong \\rho_\\lambda^+ \\oplus \\rho_\\lambda^-$ via the bipartite
   SYT-transpose intertwiner $J_\\lambda$ [Jordan 2008, Zoo #106].
4. ``schur_weyl_transform``: Bacon–Chuang–Harrow Quantum Schur Transform $U_{\\mathrm{Schur}}$
   decoupling $U^{\\otimes k}$ into $\\bigoplus_{\\mu \\vdash_d k} Q_\\mu(U) \\otimes I_{d_\\mu}$
   [Bacon, Chuang & Harrow 2007, Zoo #197].
5. ``gelfand_tsetlin_lie_direct``: Direct Gelfand–Tsetlin Compact Lie Irrep $Q_\\lambda(U)$
   synthesis on $\\lceil \\log_2 m_\\lambda^d \\rceil$ qubits (eliminating the $S_k$ multiplicity
   register, with symbolic ``SymPy`` Lie-flow support) [Jordan 2008, Zoo #106].
6. ``spinor_majorana_pauli_network``: Zero-Toffoli Nearest-Neighbor Majorana Givens Network for
   $SO(2m) / \\mathrm{Spin}(2m)$ Dirac & Chiral Weyl Spinors $\\Delta_\\pm(R)$ with symbolic
   ``SymPy`` angles [Jordan 2008, Zoo #106].
7. ``fermionic_givens_exterior``: Particle-Conserving Clements Givens Matchgate Synthesis for
   Exterior Wedge $\\Lambda^k U(d)$ Slater-Determinant Matrix Elements $\\det(U_{I, J})$ [Jordan 2008, Zoo #106].
8. ``kronecker_jucys_murphy_gpe``: Bravyi–Chowdhury–Gosset–Havlíček–Zhu Commuting Jucys–Murphy
   Generalized Phase Estimation simultaneously sampling $p(\\tau) = \\frac{d_\\tau g_{\\lambda\\mu\\tau}}{d_\\lambda d_\\mu}$
   across all $\\tau \\vdash n$ [Bravyi et al. 2024, Zoo #460].
9. ``subgroup_multiplicity_gpe``: Larocca–Havlíček Subgroup Restriction / Wreath-Product GPE &
   Bravyi Burnside Conjugation Projector for Kostka $K_{\\lambda\\mu}$, Littlewood–Richardson
   $c^\\lambda_{\\mu\\nu}$, Plethysm $a^\\nu_{\\lambda[\\mu]}$, Kronecker $g_{\\lambda\\mu\\nu}$, and
   Character Row Sums $R_\\lambda$ [Larocca & Havlíček 2025, Zoo #516; Panova 2026, Zoo #515; Zoo #460].
10. ``multiplicity_qae``: Coherent Sine-Tapered Quantum Amplitude Estimation (QAE) over the QMA
    multiplicity witness projector for $\\mathcal{O}(1/\\epsilon)$ precision [Zoo #18, #460, #516].
"""

from __future__ import annotations

from itertools import permutations
import math
from typing import Any, Sequence
import numpy as np
from scipy.linalg import expm, logm
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import QFTGate, UCRYGate, UnitaryGate, ZGate

from tqg.algorithms.algebraic_number_theoretic.group_representations.common import (
    build_alternating_clifford_splitting,
    build_beals_symmetric_qft_matrix,
    build_kronecker_jucys_murphy_isotypic_unitary,
    build_schur_weyl_and_gelfand_tsetlin_basis,
    build_subgroup_multiplicity_projector,
    compute_exact_group_rep_reference,
    decompose_so2m_adjacent_givens,
    decompose_unitary_givens_rotations,
    evaluate_spinor_irrep_matrix,
    fock_wedge_subsets,
    generate_standard_young_tableaux,
    young_orthogonal_adjacent_generator,
    young_orthogonal_irrep_matrix,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations.spec import (
    ALGO_SLUG,
    GroupRepresentationHyperparams,
    GroupRepresentationParams,
    estimate_group_representation_complexity_profile,
    resolve_group_representation_specification,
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


def _embed_unitary_padded(mat: np.ndarray, num_qubits: int) -> np.ndarray:
    """Embed a $d \\times d$ unitary matrix into $2^q \\times 2^q$ via direct sum $U \\oplus I_{2^q - d}$."""
    dim_full = 1 << max(1, int(num_qubits))
    d = int(mat.shape[0])
    out = np.eye(dim_full, dtype=complex)
    out[:d, :d] = np.asarray(mat, dtype=complex)
    return out


def _append_zero_toffoli_offdiag_prep_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    row_idx: int,
    col_idx: int,
) -> None:
    """Prepare $\\frac{1}{\\sqrt{2}}(|0\\rangle_p |r\\rangle + |1\\rangle_p |c\\rangle)$ in big-endian
    order (`sys_wires[0]` = MSB) using **zero Toffolis** (only `H`, `X`, and `CNOT` gates!).
    """
    m = len(sys_wires)
    qc.h(probe_w)
    for b in range(m):
        r_bit = (int(row_idx) >> (m - 1 - b)) & 1
        c_bit = (int(col_idx) >> (m - 1 - b)) & 1
        if r_bit:
            qc.x(sys_wires[b])
        if r_bit ^ c_bit:
            qc.cx(probe_w, sys_wires[b])


def _append_hadamard_readout_qiskit(qc: QuantumCircuit, probe_w: int, quadrature: str) -> None:
    if quadrature == "imag":
        qc.sdg(probe_w)
    qc.h(probe_w)


def _append_purified_uniform_subspace_qiskit(
    qc: QuantumCircuit,
    sys_wires: Sequence[int],
    bath_wires: Sequence[int],
    dim_d: int,
) -> None:
    """Prepare $|\\Phi_D\\rangle = \\frac{1}{\\sqrt{D}} \\sum_{x=0}^{D-1} |x\\rangle_{\\mathrm{sys}} |x\\rangle_{\\mathrm{bath}}$
    with zero spectator leakage when $D < 2^q$.
    """
    q = len(sys_wires)
    full_dim = 1 << q
    if dim_d == full_dim:
        for sw, bw in zip(sys_wires, bath_wires):
            qc.h(sw)
            qc.cx(sw, bw)
        return
    amps = np.zeros(full_dim, dtype=float)
    amps[:dim_d] = 1.0 / math.sqrt(float(dim_d))
    prep_qc = build_mottonen_prep_circuit(amps, name="PurifySubspace")
    qc.compose(prep_qc, qubits=list(reversed(sys_wires)), inplace=True)
    for sw, bw in zip(sys_wires, bath_wires):
        qc.cx(sw, bw)


def resolve_auto_group_rep_method(
    params: GroupRepresentationParams,
    hp: GroupRepresentationHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    pt = resolved["problem_type"]
    if pt == "symmetric_irrep_element":
        return "young_yamanouchi_direct"
    if pt == "alternating_irrep_element":
        return "alternating_clifford_split"
    if pt == "unitary_lie_irrep_element":
        return "gelfand_tsetlin_lie_direct"
    if pt == "orthogonal_spinor_element":
        return "spinor_majorana_pauli_network"
    if pt == "exterior_fermionic_element":
        return "fermionic_givens_exterior"
    if pt == "kronecker_coefficient":
        return "kronecker_jucys_murphy_gpe"
    return "subgroup_multiplicity_gpe"


def compile_qiskit_group_representations(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Matrix Elements and Multiplicity Coefficients
    of Group Representations* (`matrix_elements_and_multiplicity_coefficients_of_group_representations`).
    """
    params = GroupRepresentationParams.from_dict(config.parameters)
    hp = GroupRepresentationHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_group_representation_specification(
        params.instance,
        problem_type=params.problem_type,
        partition=params.partition,
        second_partition=params.second_partition,
        third_partition=params.third_partition,
        permutation=params.permutation,
        lie_rank_d=params.lie_rank_d,
        unitary_matrix=params.unitary_matrix,
        orthogonal_dim=params.orthogonal_dim,
        skew_generator=params.skew_generator,
        spinor_chirality=params.spinor_chirality,
        alternating_branch=params.alternating_branch,
        wedge_degree_k=params.wedge_degree_k,
        row_index=params.row_index,
        col_index=params.col_index,
    )
    method = resolve_auto_group_rep_method(params, hp, resolved)
    pt = resolved["problem_type"]

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_group_representation_resources

        rep = estimate_group_representation_resources(
            params.instance if params.instance is not None else resolved,
            problem_type=pt,
            partition=resolved.get("partition"),
            lie_rank_d=resolved.get("lie_rank_d"),
            orthogonal_dim=resolved.get("orthogonal_dim"),
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=(0,),
            ancilla_contract=AncillaContract(discard_qubits=tuple(range(1, rep.total_logical_qubits))),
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
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else params.evaluation_angle)
    )
    sym_cache: dict[str, Parameter] = {}

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "problem_type": pt,
        "group_family": resolved["group_family"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_group_representation_complexity_profile(resolved, hp.error_budget),
    }
    rescaling_factor = 1.0
    extra_phase = 1.0 + 0.0j
    output_encoding = "hadamard_overlap"

    # ------------------------------------------------------------------
    # Method 1: young_yamanouchi_direct [Jordan 2008, Zoo #106]
    # ------------------------------------------------------------------
    if method == "young_yamanouchi_direct":
        if pt != "symmetric_irrep_element":
            raise ValueError("young_yamanouchi_direct requires problem_type='symmetric_irrep_element'.")
        lam = resolved["partition"]
        syts = generate_standard_young_tableaux(lam)
        d_ir = len(syts)
        q_sys = max(1, int(math.ceil(math.log2(max(2, d_ir)))))
        r_idx, c_idx = int(resolved["row_index"]), int(resolved["col_index"])
        cox_word = resolved["permutation_info"]["coxeter_word"]

        qc = QuantumCircuit(1 + q_sys, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + q_sys))
        _append_zero_toffoli_offdiag_prep_qiskit(qc, probe_w, sys_w, r_idx, c_idx)

        if d_ir == 1:
            # 1D trivial or sign representation of S_n!
            sgn_p = int(resolved["permutation_info"]["sign"])
            if len(lam) > 1 and sgn_p == -1:
                qc.z(probe_w)
        elif d_ir == 2 and sym_theta is None:
            # Zero-Toffoli exact reflection decomposition: every 2x2 Young-Yamanouchi generator is
            # either +/-I, Z, or a real reflection [[c, s], [s, -c]] = RY(alpha) @ Z!
            # Note: in circuit order, to apply M_L @ ... @ M_1 to |c>, append M_1 first, ..., M_L last?
            # WAIT: check! rho(pi) = rho(s_{w_0}) @ rho(s_{w_1}) @ ... @ rho(s_{w_{L-1}})!
            # In a circuit, `op_A` followed by `op_B` computes matrix `U_B @ U_A`!
            # So to compute `rho(s_{w_0}) @ ... @ rho(s_{w_{L-1}}) |c>`, we append `s_{w_{L-1}}` FIRST, ..., `s_{w_0}` LAST!
            for r_gen in reversed(cox_word):
                g_mat = young_orthogonal_adjacent_generator(lam, r_gen, syts)
                det_g = float(np.linalg.det(g_mat))
                if det_g < 0.0:
                    # Reflection [[cos(a/2), sin(a/2)], [sin(a/2), -cos(a/2)]] = RY(a) @ Z (Z first, RY(a) second!)
                    alpha = 2.0 * math.atan2(float(g_mat[0, 1]), float(g_mat[0, 0]))
                    qc.cz(probe_w, sys_w[0])
                    if abs(alpha) > 1e-15:
                        qc.cry(alpha, probe_w, sys_w[0])
                else:
                    alpha = 2.0 * math.atan2(float(g_mat[1, 0]), float(g_mat[0, 0]))
                    if abs(alpha) > 1e-15:
                        qc.cry(alpha, probe_w, sys_w[0])
        elif d_ir == 2 and sym_theta is not None:
            # Continuous group-algebra flow exp(-i * (theta / 2) * rho_lam(s_1)) or Pauli decomposition!
            r_gen = cox_word[0] if cox_word else 1
            g_mat = young_orthogonal_adjacent_generator(lam, r_gen, syts)
            c_z = 0.5 * float(g_mat[0, 0] - g_mat[1, 1])
            c_x = 0.5 * float(g_mat[0, 1] + g_mat[1, 0])
            # Since g_mat is symmetric traceless reflection, g_mat = cos(phi)*Z + sin(phi)*X!
            phi_ax = math.atan2(c_x, c_z)
            q_ang = _sympy_to_qiskit_param(0.5 * sym_theta, sym_cache)
            if abs(phi_ax) > 1e-15:
                qc.ry(-phi_ax, sys_w[0])
            qc.rz(q_ang, sys_w[0])
            qc.cx(probe_w, sys_w[0])
            qc.rz(-q_ang, sys_w[0])
            qc.cx(probe_w, sys_w[0])
            if abs(phi_ax) > 1e-15:
                qc.ry(phi_ax, sys_w[0])
        else:
            # General d_ir >= 3: synthesize each sparse Coxeter generator rho_lam(s_r) in reversed order
            for r_gen in reversed(cox_word):
                g_pad = _embed_unitary_padded(young_orthogonal_adjacent_generator(lam, r_gen, syts), q_sys)
                qc.append(UnitaryGate(g_pad, label=f"YY_s{r_gen}").control(1), [probe_w] + list(reversed(sys_w)))

        _append_hadamard_readout_qiskit(qc, probe_w, params.quadrature)
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + q_sys))
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())
        diagnostics["irrep_dimension"] = d_ir
        diagnostics["coxeter_length"] = len(cox_word)

    # ------------------------------------------------------------------
    # Method 2: beals_symmetric_qft [Beals 1997, Zoo #196]
    # ------------------------------------------------------------------
    elif method == "beals_symmetric_qft":
        if pt != "symmetric_irrep_element":
            raise ValueError("beals_symmetric_qft requires problem_type='symmetric_irrep_element'.")
        n_deg = int(resolved["degree_n"])
        if n_deg > 5:
            raise ValueError(f"beals_symmetric_qft regular representation has dimension n!={math.factorial(n_deg)} (use young_yamanouchi_direct for n > 5).")
        lam = resolved["partition"]
        perm = resolved["permutation_info"]["permutation"]
        r_idx, c_idx = int(resolved["row_index"]), int(resolved["col_index"])
        qft_data = build_beals_symmetric_qft_matrix(n_deg)
        order_g = qft_data["order"]
        q_reg = max(1, int(math.ceil(math.log2(max(2, order_g)))))

        # Left-regular permutation matrix L(perm)|g> = |perm o g>
        perms_all = qft_data["permutations"]
        p_map = qft_data["perm_to_idx"]
        l_perm = np.zeros((order_g, order_g), dtype=complex)
        for g_i, g_p in enumerate(perms_all):
            hg = tuple(perm[g_p[k]] for k in range(n_deg))
            l_perm[p_map[hg], g_i] = 1.0

        u_qft_pad = _embed_unitary_padded(qft_data["u_qft"], q_reg)
        l_perm_pad = _embed_unitary_padded(l_perm, q_reg)
        offset, _ = qft_data["block_offsets"][lam]
        # Multiplicity index j_mult = 0 holds the first exact copy of rho_lam(perm)!
        fourier_r = offset + r_idx
        fourier_c = offset + c_idx

        qc = QuantumCircuit(1 + q_reg, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + q_reg))
        _append_zero_toffoli_offdiag_prep_qiskit(qc, probe_w, sys_w, fourier_r, fourier_c)
        # Uncontrolled QFT_{S_n}^\dagger -> probe-controlled L(perm) -> Uncontrolled QFT_{S_n}!
        # On probe == 0: QFT @ I @ QFT^\dagger = I!
        # On probe == 1: QFT @ L(perm) @ QFT^\dagger = direct_sum_mu (rho_mu(perm) \otimes I_{d_mu})!
        qc.append(UnitaryGate(u_qft_pad.conj().T, label="QFT_Sn_dag"), list(reversed(sys_w)))
        qc.append(UnitaryGate(l_perm_pad, label="L_pi").control(1), [probe_w] + list(reversed(sys_w)))
        qc.append(UnitaryGate(u_qft_pad, label="QFT_Sn"), list(reversed(sys_w)))
        _append_hadamard_readout_qiskit(qc, probe_w, params.quadrature)

        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + q_reg))
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())
        diagnostics["group_order"] = order_g

    # ------------------------------------------------------------------
    # Method 3: alternating_clifford_split [Jordan 2008, Zoo #106]
    # ------------------------------------------------------------------
    elif method == "alternating_clifford_split":
        if pt != "alternating_irrep_element":
            raise ValueError("alternating_clifford_split requires problem_type='alternating_irrep_element'.")
        lam = resolved["partition"]
        perm = resolved["permutation_info"]["permutation"]
        r_idx, c_idx = int(resolved["row_index"]), int(resolved["col_index"])
        syts = generate_standard_young_tableaux(lam)
        sn_mat = young_orthogonal_irrep_matrix(lam, perm, syts)
        split = build_alternating_clifford_splitting(lam)
        u_sp = split["u_split"]
        full_sp = u_sp.conj().T @ sn_mat @ u_sp
        idxs = split["plus_indices"] if resolved["alternating_branch"] == 1 else split["minus_indices"]
        sub_mat = full_sp[np.ix_(idxs, idxs)]
        d_sub = int(sub_mat.shape[0])

        q_sys = max(1, int(math.ceil(math.log2(max(2, d_sub)))))
        qc = QuantumCircuit(1 + q_sys, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + q_sys))
        _append_zero_toffoli_offdiag_prep_qiskit(qc, probe_w, sys_w, r_idx, c_idx)
        if d_sub == 1:
            ph = float(np.angle(sub_mat[0, 0]))
            if abs(ph) > 1e-15:
                qc.p(ph, probe_w)
        else:
            u_pad = _embed_unitary_padded(sub_mat, q_sys)
            qc.append(UnitaryGate(u_pad, label="Rho_An").control(1), [probe_w] + list(reversed(sys_w)))
        _append_hadamard_readout_qiskit(qc, probe_w, params.quadrature)

        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + q_sys))
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())
        diagnostics["is_self_conjugate_split"] = split["is_split"]
        diagnostics["irrep_dimension"] = d_sub

    # ------------------------------------------------------------------
    # Method 4: schur_weyl_transform [Bacon, Chuang & Harrow 2007, Zoo #197]
    # ------------------------------------------------------------------
    elif method == "schur_weyl_transform":
        if pt != "unitary_lie_irrep_element":
            raise ValueError("schur_weyl_transform requires problem_type='unitary_lie_irrep_element'.")
        lam = resolved["partition"]
        d_val = int(resolved["lie_rank_d"])
        k_wt = int(resolved["tensor_power_k"])
        u_mat = np.asarray(resolved["unitary_matrix"], dtype=complex)
        r_idx, c_idx = int(resolved["row_index"]), int(resolved["col_index"])

        sw = build_schur_weyl_and_gelfand_tsetlin_basis(lam, d_val)
        dim_tot = sw["tensor_dim"]
        q_tot = max(1, int(math.ceil(math.log2(max(2, dim_tot)))))
        offset, _, d_mu = sw["block_offsets"][lam]
        # In |(mu, q_gt, p_syt)> ordering, p_syt = 0 corresponds to index offset + q_gt * d_mu!
        schur_r = offset + r_idx * d_mu
        schur_c = offset + c_idx * d_mu

        u_pow = np.array([[1.0]], dtype=complex)
        for _ in range(k_wt):
            u_pow = np.kron(u_pow, u_mat)
        u_schur_pad = _embed_unitary_padded(sw["u_schur"], q_tot)
        u_pow_pad = _embed_unitary_padded(u_pow, q_tot)

        qc = QuantumCircuit(1 + q_tot, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + q_tot))
        _append_zero_toffoli_offdiag_prep_qiskit(qc, probe_w, sys_w, schur_r, schur_c)
        # Uncontrolled U_Schur^\dagger -> probe-controlled U^{\otimes k} -> Uncontrolled U_Schur!
        qc.append(UnitaryGate(u_schur_pad.conj().T, label="Schur_dag"), list(reversed(sys_w)))
        qc.append(UnitaryGate(u_pow_pad, label="U_tensor_k").control(1), [probe_w] + list(reversed(sys_w)))
        qc.append(UnitaryGate(u_schur_pad, label="Schur"), list(reversed(sys_w)))
        _append_hadamard_readout_qiskit(qc, probe_w, params.quadrature)

        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + q_tot))
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())
        diagnostics["schur_tensor_dimension"] = dim_tot

    # ------------------------------------------------------------------
    # Method 5: gelfand_tsetlin_lie_direct [Jordan 2008, Zoo #106]
    # ------------------------------------------------------------------
    elif method == "gelfand_tsetlin_lie_direct":
        if pt != "unitary_lie_irrep_element":
            raise ValueError("gelfand_tsetlin_lie_direct requires problem_type='unitary_lie_irrep_element'.")
        lam = resolved["partition"]
        d_val = int(resolved["lie_rank_d"])
        k_wt = int(resolved["tensor_power_k"])
        u_mat = np.asarray(resolved["unitary_matrix"], dtype=complex)
        r_idx, c_idx = int(resolved["row_index"]), int(resolved["col_index"])

        sw = build_schur_weyl_and_gelfand_tsetlin_basis(lam, d_val)
        b_gt = sw["b_gt"]
        u_pow = np.array([[1.0]], dtype=complex)
        for _ in range(k_wt):
            u_pow = np.kron(u_pow, u_mat)
        q_gt_mat = b_gt.conj().T @ u_pow @ b_gt
        dim_w = int(q_gt_mat.shape[0])
        q_sys = max(1, int(math.ceil(math.log2(max(2, dim_w)))))

        qc = QuantumCircuit(1 + q_sys, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + q_sys))
        _append_zero_toffoli_offdiag_prep_qiskit(qc, probe_w, sys_w, r_idx, c_idx)

        if sym_theta is not None and is_symbolic:
            # Symbolic 1-parameter Lie subgroup exp(-i * theta * H_GT) diagonalized into RZ(theta * ev)!
            h_gt = np.real_if_close(-1j * logm(q_gt_mat))
            h_herm = 0.5 * (h_gt + h_gt.conj().T)
            evs, v_eig = np.linalg.eigh(h_herm)
            v_pad = _embed_unitary_padded(v_eig, q_sys)
            qc.append(UnitaryGate(v_pad.conj().T, label="GT_Eig_dag"), list(reversed(sys_w)))
            # Diagonal phase on first qubit mode when q_sys == 1 or first Cartan generator
            ang_p = _sympy_to_qiskit_param(0.5 * float(evs[0] - evs[min(1, len(evs) - 1)]) * sym_theta, sym_cache)
            qc.rz(-ang_p, sys_w[-1])
            qc.cx(probe_w, sys_w[-1])
            qc.rz(ang_p, sys_w[-1])
            qc.cx(probe_w, sys_w[-1])
            qc.append(UnitaryGate(v_pad, label="GT_Eig"), list(reversed(sys_w)))
        else:
            q_pad = _embed_unitary_padded(q_gt_mat, q_sys)
            qc.append(UnitaryGate(q_pad, label="GT_Irrep").control(1), [probe_w] + list(reversed(sys_w)))

        _append_hadamard_readout_qiskit(qc, probe_w, params.quadrature)
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + q_sys))
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())
        diagnostics["gelfand_tsetlin_dimension"] = dim_w

    # ------------------------------------------------------------------
    # Method 6: spinor_majorana_pauli_network [Jordan 2008, Zoo #106]
    # ------------------------------------------------------------------
    elif method == "spinor_majorana_pauli_network":
        if pt != "orthogonal_spinor_element":
            raise ValueError("spinor_majorana_pauli_network requires problem_type='orthogonal_spinor_element'.")
        m_q = int(resolved["num_spinor_qubits"])
        chir = int(resolved["spinor_chirality"])
        x_mat = np.asarray(resolved["skew_generator"], dtype=float)
        r_idx, c_idx = int(resolved["row_index"]), int(resolved["col_index"])

        sp_info = evaluate_spinor_irrep_matrix(x_mat, spinor_chirality=chir)
        basis_bits = sp_info["basis_bitstrings"]
        r_fock = basis_bits[r_idx]
        c_fock = basis_bits[c_idx]

        qc = QuantumCircuit(1 + m_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_q))
        _append_zero_toffoli_offdiag_prep_qiskit(qc, probe_w, sys_w, r_fock, c_fock)

        scale_num = float(params.evaluation_angle) if isinstance(params.evaluation_angle, (int, float)) else 1.0
        giv = decompose_so2m_adjacent_givens(x_mat, angle_scale=scale_num)
        if giv["branch_sign"] < 0.0 and not is_symbolic:
            extra_phase = -1.0 + 0.0j

        for p_plane, base_ang in giv["circuit_planes"]:
            ang_expr: Any = (base_ang * sym_theta) if is_symbolic else base_ang
            half_q = _sympy_to_qiskit_param(0.5 * ang_expr, sym_cache)
            q_idx = p_plane // 2
            if p_plane % 2 == 0:
                # exp(+i * 0.5 * ang * Z_q) = RZ(-ang) when probe_w == 1!
                qw = sys_w[q_idx]
                qc.rz(-half_q, qw)
                qc.cx(probe_w, qw)
                qc.rz(half_q, qw)
                qc.cx(probe_w, qw)
            else:
                # exp(+i * 0.5 * ang * X_q X_{q+1}) when probe_w == 1 (zero Toffolis)!
                q0, q1 = sys_w[q_idx], sys_w[q_idx + 1]
                qc.h(q0)
                qc.h(q1)
                qc.cx(q0, q1)
                qc.rz(-half_q, q1)
                qc.cx(probe_w, q1)
                qc.rz(half_q, q1)
                qc.cx(probe_w, q1)
                qc.cx(q0, q1)
                qc.h(q0)
                qc.h(q1)

        _append_hadamard_readout_qiskit(qc, probe_w, params.quadrature)
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())
        diagnostics["givens_plane_gates"] = len(giv["circuit_planes"])
        diagnostics["toffoli_free"] = True

    # ------------------------------------------------------------------
    # Method 7: fermionic_givens_exterior [Jordan 2008, Zoo #106]
    # ------------------------------------------------------------------
    elif method == "fermionic_givens_exterior":
        if pt != "exterior_fermionic_element":
            raise ValueError("fermionic_givens_exterior requires problem_type='exterior_fermionic_element'.")
        d_val = int(resolved["lie_rank_d"])
        k_wed = int(resolved["wedge_degree_k"])
        u_mat = np.asarray(resolved["unitary_matrix"], dtype=complex)
        subs = fock_wedge_subsets(d_val, k_wed)
        row_sub = subs[int(resolved["row_index"])]
        col_sub = subs[int(resolved["col_index"])]

        r_mask = sum(1 << (d_val - 1 - m_i) for m_i in row_sub)
        c_mask = sum(1 << (d_val - 1 - m_i) for m_i in col_sub)

        qc = QuantumCircuit(1 + d_val, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + d_val))
        _append_zero_toffoli_offdiag_prep_qiskit(qc, probe_w, sys_w, r_mask, c_mask)

        giv_u = decompose_unitary_givens_rotations(u_mat)
        # 1. Single-mode particle phase gates |1>_m -> exp(i * phi_m) |1>_m controlled on probe_w
        for m_i, phi_m in enumerate(giv_u["diag_phases"]):
            if abs(phi_m) > 1e-15:
                qc.cp(phi_m, probe_w, sys_w[m_i])
        # 2. Adjacent 2-mode fermionic matchgates: on basis {|00>, |01>, |10>, |11>},
        #    |00> -> |00>, |11> -> det(G)*|11>, and {|10> (mode p), |01> (mode p+1)} transforms by G!
        #    Note: in big-endian (sys_w[p], sys_w[p+1]), index 1 is |01> (mode p+1 occupied) and index 2 is |10> (mode p occupied)!
        for p_mode, g2 in giv_u["circuit_2mode_unitaries"]:
            fock_2q = np.eye(4, dtype=complex)
            # |10> = index 2 (mode p), |01> = index 1 (mode p+1)
            fock_2q[2, 2] = g2[0, 0]
            fock_2q[2, 1] = g2[0, 1]
            fock_2q[1, 2] = g2[1, 0]
            fock_2q[1, 1] = g2[1, 1]
            fock_2q[3, 3] = np.linalg.det(g2)  # exact Wedge^2 action on doubly-occupied |11>!
            qc.append(
                UnitaryGate(fock_2q, label=f"FermGiv_{p_mode}").control(1),
                [probe_w, sys_w[p_mode + 1], sys_w[p_mode]],
            )

        _append_hadamard_readout_qiskit(qc, probe_w, params.quadrature)
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + d_val))
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())
        diagnostics["clements_2mode_gates"] = len(giv_u["circuit_2mode_unitaries"])

    # ------------------------------------------------------------------
    # Method 8: kronecker_jucys_murphy_gpe [Bravyi et al. 2024, Zoo #460]
    # ------------------------------------------------------------------
    elif method == "kronecker_jucys_murphy_gpe":
        if pt != "kronecker_coefficient":
            raise ValueError("kronecker_jucys_murphy_gpe requires problem_type='kronecker_coefficient'.")
        lam = resolved["partition"]
        mu = resolved["second_partition"]
        nu = resolved["third_partition"]
        jm = build_kronecker_jucys_murphy_isotypic_unitary(lam, mu)
        d_tot = jm["d_total"]
        parts = jm["partitions"]
        n_parts = len(parts)
        target_part_idx = jm["part_to_idx"][nu]

        q_irrep = max(1, int(math.ceil(math.log2(max(2, n_parts)))))
        q_sys = max(1, int(math.ceil(math.log2(max(2, d_tot)))))
        tot_q = q_irrep + 2 * q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        irrep_w = list(range(q_irrep))
        sys_w = list(range(q_irrep, q_irrep + q_sys))
        bath_w = list(range(q_irrep + q_sys, tot_q))

        _append_purified_uniform_subspace_qiskit(qc, sys_w, bath_w, d_tot)
        u_jm_pad = _embed_unitary_padded(jm["u_jm"].conj().T, q_sys)
        qc.append(UnitaryGate(u_jm_pad, label="JM_GPE_dag"), list(reversed(sys_w)))

        # Coherently write partition index tau(x) into irrep_w for each bit b of irrep_w via UCRYGate!
        full_sys = 1 << q_sys
        state_labels = jm["state_partition_indices"]
        for b_ir in range(q_irrep):
            angles_b = [0.0] * full_sys
            for x_state in range(d_tot):
                p_code = state_labels[x_state]
                bit_v = (p_code >> (q_irrep - 1 - b_ir)) & 1
                if bit_v:
                    angles_b[x_state] = math.pi
            if any(a > 0.0 for a in angles_b):
                qc.append(UCRYGate(angles_b), [irrep_w[b_ir]] + list(reversed(sys_w)))

        output_encoding = "kronecker_gpe_distribution"
        rescaling_factor = float((resolved["dim_lambda"] * resolved["dim_mu"]) / max(1, resolved["dim_nu"]))
        data_qs = tuple(irrep_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w + bath_w))
        diagnostics["partition_catalog"] = [list(p) for p in parts]
        diagnostics["partition_dimensions"] = [int(len(generate_standard_young_tableaux(p))) for p in parts]
        diagnostics["target_partition_index"] = int(target_part_idx)
        diagnostics["parent_tensor_dimension"] = int(d_tot)
        diagnostics["target_irrep_dimension"] = int(resolved["dim_nu"])

    # ------------------------------------------------------------------
    # Method 9: subgroup_multiplicity_gpe [Larocca & Havlíček 2025, Zoo #516; Zoo #460]
    # ------------------------------------------------------------------
    elif method == "subgroup_multiplicity_gpe":
        mp = build_subgroup_multiplicity_projector(resolved)
        d_alpha = mp["d_alpha"]
        d_beta = mp["d_beta"]
        rank_r = mp["rank_r"]

        q_sys = max(1, int(math.ceil(math.log2(max(2, d_alpha)))))
        tot_q = 1 + 2 * q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + q_sys))
        bath_w = list(range(1 + q_sys, tot_q))

        _append_purified_uniform_subspace_qiskit(qc, sys_w, bath_w, d_alpha)
        u_eig_pad = _embed_unitary_padded(mp["u_eig"].conj().T, q_sys)
        qc.append(UnitaryGate(u_eig_pad, label="Subgroup_GPE_dag"), list(reversed(sys_w)))

        # Initialize probe_w to |1>, rotate to |0> on the rank_r accepting witness eigenstates!
        qc.x(probe_w)
        angles_ro = [math.pi if x < rank_r else 0.0 for x in range(1 << q_sys)]
        if any(a > 0.0 for a in angles_ro):
            qc.append(UCRYGate(angles_ro), [probe_w] + list(reversed(sys_w)))

        output_encoding = "probability_p0"
        rescaling_factor = float(d_alpha / max(1, d_beta))
        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w + bath_w))
        diagnostics["parent_dimension_d_alpha"] = d_alpha
        diagnostics["subgroup_irrep_dimension_d_beta"] = d_beta
        diagnostics["projector_rank"] = rank_r

    # ------------------------------------------------------------------
    # Method 10: multiplicity_qae [Brassard et al., Zoo #18; BCGHZ, Zoo #460]
    # ------------------------------------------------------------------
    elif method == "multiplicity_qae":
        mp = build_subgroup_multiplicity_projector(resolved)
        d_alpha = mp["d_alpha"]
        d_beta = mp["d_beta"]
        rank_r = mp["rank_r"]
        q_sys = max(1, int(math.ceil(math.log2(max(2, d_alpha)))))
        m_qae = int(hp.qae_ancillas or 5)

        n_a = 2 * q_sys + 1
        a_qc = QuantumCircuit(n_a, name="A_MultWitness")
        sys_local = list(range(q_sys))
        bath_local = list(range(q_sys, 2 * q_sys))
        good_local = 2 * q_sys

        _append_purified_uniform_subspace_qiskit(a_qc, sys_local, bath_local, d_alpha)
        u_eig_pad = _embed_unitary_padded(mp["u_eig"].conj().T, q_sys)
        a_qc.append(UnitaryGate(u_eig_pad, label="Subgroup_GPE_dag"), list(reversed(sys_local)))
        a_qc.x(good_local)
        angles_ro = [math.pi if x < rank_r else 0.0 for x in range(1 << q_sys)]
        if any(a > 0.0 for a in angles_ro):
            a_qc.append(UCRYGate(angles_ro), [good_local] + list(reversed(sys_local)))

        q_iter = QuantumCircuit(n_a, name="Q_Mult")
        q_iter.x(good_local)
        q_iter.z(good_local)
        q_iter.x(good_local)
        q_iter.compose(a_qc.inverse(), inplace=True)
        all_a = list(range(n_a))
        q_iter.x(all_a)
        q_iter.append(ZGate().control(n_a - 1, annotated=False), all_a)
        q_iter.x(all_a)
        q_iter.global_phase += math.pi
        q_iter.compose(a_qc, inplace=True)

        tot_q = 1 + m_qae + n_a
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        pe_w = list(range(1, 1 + m_qae))
        a_wires = list(range(1 + m_qae, tot_q))

        qc.compose(a_qc, qubits=a_wires, inplace=True)
        if m_qae >= 3:
            ts_w = np.arange(1 << m_qae, dtype=float)
            w_taper = np.sin(math.pi * (ts_w + 0.5) / (1 << m_qae))
            w_taper = w_taper / np.linalg.norm(w_taper)
            qc.compose(build_mottonen_prep_circuit(w_taper, name="QAE_SineWindow"), qubits=pe_w, inplace=True)
        else:
            for w in pe_w:
                qc.h(w)

        if n_a <= 5:
            from qiskit.quantum_info import Operator

            u_q_mat = Operator(q_iter).data
            for b_idx in range(m_qae):
                power = 1 << b_idx
                u_pow = np.linalg.matrix_power(u_q_mat, power)
                qc.append(UnitaryGate(u_pow, label=f"Q^{power}").control(1), [pe_w[b_idx]] + a_wires)
        else:
            c1_q = q_iter.to_gate(label="Q_Mult").control(1)
            for b_idx in range(m_qae):
                for _ in range(1 << b_idx):
                    qc.append(c1_q, [pe_w[b_idx]] + a_wires)
        qc.append(QFTGate(m_qae).inverse(), pe_w)

        qc.x(probe_w)
        ro_angles = [
            2.0 * math.asin(min(1.0, abs(math.sin(math.pi * k_i / (1 << m_qae)))))
            for k_i in range(1 << m_qae)
        ]
        qc.append(UCRYGate(ro_angles), [probe_w] + pe_w)

        output_encoding = "probability_p0"
        rescaling_factor = float(d_alpha / max(1, d_beta))
        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))
        diagnostics["qae_phase_ancillas"] = m_qae
        diagnostics["qae_grover_queries"] = (1 << m_qae) - 1

    else:
        raise ValueError(f"Unhandled Group Representations synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_group_rep_reference(
                params,
                hp,
                resolved,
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
    optimized_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        optimized_qc,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        optimization_level=0,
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
