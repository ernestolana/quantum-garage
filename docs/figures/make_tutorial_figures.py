"""Generate the illustrations for Section 5 (Quantum Magnet example) of docs/TUTORIAL.tex.

All numerical figures are computed with TQG itself (plus SciPy for exact references).
Run:  python docs/figures/make_tutorial_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from scipy.linalg import expm

import tqg

OUT = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)
C_UP, C_DN, C_J, C_H = "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"
SPIN_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

N, J, H_FIELD, T_FINAL = 4, 1.0, 0.7, 0.8
HAM = tqg.transverse_field_ising(N, j_coupling=J, h_field=H_FIELD)
H_MAT = HAM.to_matrix(endianness="big")
PSI0 = np.zeros(2**N, dtype=complex)
PSI0[0] = 1.0


def z_ops() -> list[np.ndarray]:
    z = np.diag([1.0, -1.0])
    ops = []
    for q in range(N):
        mats = [np.eye(2)] * N
        mats[q] = z
        m = mats[0]
        for k in mats[1:]:
            m = np.kron(m, k)
        ops.append(m)
    return ops


ZOPS = z_ops()


def expvals(psi: np.ndarray) -> np.ndarray:
    return np.array([np.real(np.vdot(psi, Z @ psi)) for Z in ZOPS])


def zz01(psi: np.ndarray) -> float:
    return float(np.real(np.vdot(psi, ZOPS[0] @ ZOPS[1] @ psi)))


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    import os

    prev = os.environ.get("TQG_FIG_PREVIEW_DIR")
    if prev:
        fig.savefig(Path(prev) / f"{name}.png", dpi=110)
    plt.close(fig)
    print("wrote", name)


def phase_aligned_error(u_a: np.ndarray, u_b: np.ndarray) -> float:
    ph = np.vdot(u_b.ravel(), u_a.ravel())
    ph /= abs(ph)
    return float(np.linalg.norm(u_a - ph * u_b, 2))


def count_2q(sub) -> int:
    return sum(1 for i in sub.ir.instructions if len(i.qubits) == 2)


# --------------------------------------------------------------------------
# Shared computations
# --------------------------------------------------------------------------
U_EXACT_T = expm(-1j * T_FINAL * H_MAT)
PSI_T = U_EXACT_T @ PSI0
Z_T = expvals(PSI_T)
SUB_MAIN = tqg.build_hamiltonian_subroutine(
    HAM, time=T_FINAL, method="suzuki_trotter", suzuki_order=2, error_budget=1e-4
)
U_TQG_T = SUB_MAIN.to_unitary("big")
PSI_TQG_T = U_TQG_T @ PSI0


# --------------------------------------------------------------------------
# Figure 1: the physical scenario (before / after)
# --------------------------------------------------------------------------
def draw_chain(ax, zvals, title, show_field=True):
    xs = np.arange(N) * 2.0
    for i in range(N - 1):
        xx = np.linspace(xs[i] + 0.5, xs[i + 1] - 0.5, 60)
        yy = 0.08 * np.sin((xx - xx[0]) / (xx[-1] - xx[0]) * 6 * np.pi)
        ax.plot(xx, yy, color=C_J, lw=1.6)
        ax.text((xs[i] + xs[i + 1]) / 2, 0.2, r"$J$", color=C_J, ha="center", fontsize=11)
    for i, (x, zv) in enumerate(zip(xs, zvals)):
        ax.add_patch(Circle((x, 0), 0.5, fc="#f2f2f2", ec="k", lw=1.0, zorder=3))
        length = 0.85 * zv
        col = C_UP if zv >= 0 else C_DN
        if abs(length) > 0.02:
            ax.add_patch(
                FancyArrowPatch((x, -length / 2), (x, length / 2), arrowstyle="-|>",
                                mutation_scale=14, lw=2.4, color=col, zorder=4)
            )
        ax.text(x, -0.6, f"spin {i}", ha="center", va="top", fontsize=9)
        ax.text(x, -1.02, f"{zv:+.2f}", ha="center", va="top", fontsize=9, color=col)
        if show_field:
            ax.add_patch(
                FancyArrowPatch((x - 0.55, 0.85), (x + 0.15, 0.85), arrowstyle="-|>",
                                mutation_scale=10, lw=1.3, color=C_H)
            )
    if show_field:
        ax.text(xs[-1] + 0.35, 0.85, r"$h$", color=C_H, va="center", fontsize=11)
    ax.text(-0.95, -1.02, r"$\langle Z\rangle$:", ha="right", va="top", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-1.6, xs[-1] + 0.9)
    ax.set_ylim(-1.5, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.25))
draw_chain(axes[0], [1.0] * N, r"Start ($t=0$): all spins up, $|0000\rangle$")
draw_chain(axes[1], Z_T, r"After $t=0.8$: the field has tilted the spins")
save(fig, "fig01_scenario")

# --------------------------------------------------------------------------
# Figure 2: the Hamiltonian as a list of Pauli terms
# --------------------------------------------------------------------------
fig, (ax, axc) = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw={"width_ratios": [3, 1.4]})
terms = HAM.terms
for r, t in enumerate(terms):
    for q in range(N):
        p = t.pauli_dict.get(q, "I")
        fc = {"Z": "#9ecae1", "X": "#fdd0a2", "I": "white"}[p]
        ax.add_patch(Rectangle((q, -r - 1), 1, 1, fc=fc, ec="gray", lw=0.6))
        ax.text(q + 0.5, -r - 0.5, p, ha="center", va="center",
                fontsize=11, color="k" if p != "I" else "#bbbbbb", weight="bold" if p != "I" else None)
    lab = "bond" if len(t.pauli_dict) == 2 else "field"
    ax.text(-0.15, -r - 0.5, f"term {r + 1} ({lab})", ha="right", va="center", fontsize=8.5)
ax.set_xlim(-2.2, N)
ax.set_ylim(-len(terms), 0.9)
for q in range(N):
    ax.text(q + 0.5, 0.35, f"q{q}", ha="center", fontsize=9)
ax.axis("off")
ax.set_title("Which qubits each term touches", fontsize=10)
coeffs = [float(np.real(t.coeff)) for t in terms]
axc.barh(np.arange(len(terms)), coeffs, color=[C_J if len(t.pauli_dict) == 2 else C_H for t in terms])
axc.set_yticks([])
axc.set_ylim(len(terms) - 0.5, -0.5)
axc.axvline(0, color="k", lw=0.6)
axc.set_xlabel("coefficient")
axc.set_title("Strength", fontsize=10)
for i, c in enumerate(coeffs):
    axc.text(c - 0.05, i, f"{c:+.1f}", va="center", ha="right", fontsize=8)
axc.set_xlim(-1.5, 0.2)
for s in ("top", "right", "left"):
    axc.spines[s].set_visible(False)
save(fig, "fig02_hamiltonian_terms")

# --------------------------------------------------------------------------
# Figure 3: Trotterization idea + one Trotter step circuit
# --------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.35]})
ts = np.linspace(0, T_FINAL, 300)
exact_z0 = [expvals(expm(-1j * t * H_MAT) @ PSI0)[0] for t in ts]
ax1.plot(ts, exact_z0, color="k", lw=1.8, label="exact evolution")
for r, col in ((2, "#e6550d"), (5, "#3182bd")):
    sub = tqg.build_hamiltonian_subroutine(HAM, time=T_FINAL / r, method="lie_trotter", trotter_steps=1)
    u = sub.to_unitary("big")
    psi = PSI0.copy()
    tt, zz = [0.0], [1.0]
    for k in range(r):
        psi = u @ psi
        tt.append((k + 1) * T_FINAL / r)
        zz.append(expvals(psi)[0])
    ax1.plot(tt, zz, "o--", color=col, ms=4, lw=1.1, label=f"{r} Trotter steps")
ax1.set_xlabel("time $t$")
ax1.set_ylabel(r"$\langle Z_0\rangle$")
ax1.set_title("Chop time into small steps")
ax1.legend(frameon=False)

ax2.set_title(r"One Trotter step $\Delta t$ as a circuit")
wire_y = [3, 2, 1, 0]
x0, x1 = 0, 8.6
for q, y in enumerate(wire_y):
    ax2.plot([x0, x1], [y, y], color="k", lw=0.8)
    ax2.text(x0 - 0.2, y, f"q{q}", ha="right", va="center", fontsize=9)


def zz_gate(ax, x, qa, qb):
    ya, yb = wire_y[qa], wire_y[qb]
    ax.plot([x, x], [ya, yb], color=C_J, lw=1.4)
    for y in (ya, yb):
        ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.28), 1.1, 0.56, boxstyle="round,pad=0.02",
                                    fc="#c7e9c0", ec=C_J, lw=1.0, zorder=3))
        ax.text(x, y, "ZZ", ha="center", va="center", fontsize=8, zorder=4)


zz_gate(ax2, 1.2, 0, 1)
zz_gate(ax2, 1.2, 2, 3)
zz_gate(ax2, 3.0, 1, 2)
for q, y in enumerate(wire_y):
    ax2.add_patch(FancyBboxPatch((5.0 - 0.55, y - 0.28), 1.1, 0.56, boxstyle="round,pad=0.02",
                                 fc="#fdd0a2", ec=C_H, lw=1.0, zorder=3))
    ax2.text(5.0, y, r"$R_X$", ha="center", va="center", fontsize=8, zorder=4)
ax2.text(2.1, -0.8, r"bonds: $e^{+iJ\Delta t\,Z_iZ_{i+1}}$", ha="center", color=C_J, fontsize=8.5)
ax2.text(5.0, -0.8, r"field: $e^{+ih\Delta t\,X_i}$", ha="center", color=C_H, fontsize=8.5)
ax2.annotate("", xy=(8.4, 1.5), xytext=(6.2, 1.5), arrowprops=dict(arrowstyle="->", lw=1.2))
ax2.text(7.3, 1.75, "repeat\n$r$ times", ha="center", fontsize=8.5)
ax2.set_xlim(-0.8, 8.8)
ax2.set_ylim(-1.2, 3.6)
ax2.axis("off")
save(fig, "fig03_trotter_idea")

# --------------------------------------------------------------------------
# Figure 4: accuracy vs cost (the error_budget knob)
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.8, 3.0))
for method, order, mk, col, lab in (
    ("lie_trotter", 1, "s", "#e6550d", "Lie-Trotter (1st order)"),
    ("suzuki_trotter", 2, "o", "#3182bd", "Suzuki-Trotter (2nd order)"),
    ("suzuki_trotter", 4, "^", "#31a354", "Suzuki-Trotter (4th order)"),
):
    gates, errs = [], []
    for r in (1, 2, 4, 8, 16, 32):
        sub = tqg.build_hamiltonian_subroutine(HAM, time=T_FINAL, method=method, suzuki_order=order, trotter_steps=r)
        gates.append(count_2q(sub))
        errs.append(phase_aligned_error(sub.to_unitary("big"), U_EXACT_T))
    ax.loglog(gates, errs, marker=mk, color=col, label=lab, lw=1.2, ms=5)
main_err = phase_aligned_error(U_TQG_T, U_EXACT_T)
ax.loglog([count_2q(SUB_MAIN)], [main_err], marker="*", ms=14, color="gold", mec="k", ls="none",
          label="tutorial choice (budget $10^{-4}$)")
ax.annotate("TQG's automatic step count\n(safe, conservative bound)", xy=(count_2q(SUB_MAIN), main_err),
            xytext=(700, 0.25), fontsize=7.5, ha="center",
            arrowprops=dict(arrowstyle="->", lw=0.8))
ax.axhline(1e-4, color="gray", ls=":", lw=1)
ax.text(3, 1.4e-4, "error budget $10^{-4}$", color="gray", fontsize=8)
ax.set_xlabel("two-qubit gates in the circuit (cost)")
ax.set_ylabel(r"error $\|U_{\rm TQG}-U_{\rm exact}\|$")
ax.set_title("More gates buy more accuracy")
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
ax.grid(alpha=0.25, which="both")
save(fig, "fig04_accuracy_vs_cost")

# --------------------------------------------------------------------------
# Figure 5: validation against the exact unitary
# --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
im0 = axes[0].imshow(np.abs(U_EXACT_T), cmap="viridis", vmin=0, vmax=1)
axes[0].set_title(r"exact $|e^{-iHt}|$")
axes[1].imshow(np.abs(U_TQG_T), cmap="viridis", vmin=0, vmax=1)
axes[1].set_title(r"TQG circuit $|U|$")
ph = np.vdot(U_EXACT_T.ravel(), U_TQG_T.ravel())
ph /= abs(ph)
diff = np.abs(U_TQG_T - ph * U_EXACT_T)
im2 = axes[2].imshow(np.log10(diff + 1e-16), cmap="magma", vmin=-10, vmax=-4)
axes[2].set_title(r"difference ($\log_{10}$)")
for a in axes:
    a.set_xticks([0, 15])
    a.set_yticks([0, 15])
    a.set_xticklabels(["0000", "1111"], fontsize=7)
    a.set_yticklabels(["0000", "1111"], fontsize=7)
fig.colorbar(im0, ax=axes[1], fraction=0.046, pad=0.03, label="magnitude")
fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03, label=r"$\log_{10}$ error")
save(fig, "fig05_validation")

# --------------------------------------------------------------------------
# Figure 6: one IR, many languages
# --------------------------------------------------------------------------
small = tqg.build_hamiltonian_subroutine(HAM, time=T_FINAL, method="lie_trotter", trotter_steps=1)
qasm_lines = [l for l in small.to_language("openqasm3").splitlines() if l.strip()][:6]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
ax.axis("off")
ax.set_xlim(0, 10.6)
ax.set_ylim(-0.2, 5.2)


def box(x, y, w, h, text, fc, fs=9, mono=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="k", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            family="monospace" if mono else None)


box(0.1, 2.0, 2.0, 1.0, "Quantum magnet\n$H$, $t=0.8$", "#f0f0f0")
box(2.9, 2.0, 2.0, 1.0, "TQG subroutine\n(neutral IR)", "#fee391")
ax.annotate("", xy=(2.85, 2.5), xytext=(2.15, 2.5), arrowprops=dict(arrowstyle="-|>", lw=1.2))
targets = [("Qiskit circuit", 4.2), ("Cirq circuit", 3.15), ("OpenQASM 3 text", 2.1), ("QIR (LLVM)", 1.05), ("simulators / QPU", 0.0)]
for lab, y in targets:
    box(5.7, y + 0.1, 1.9, 0.7, lab, "#deebf7", fs=8.5)
    ax.annotate("", xy=(5.65, y + 0.45), xytext=(4.95, 2.5), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="gray"))
snippet = "\n".join((l[:26] + "...") if len(l) > 26 else l for l in qasm_lines)
ax.add_patch(FancyBboxPatch((7.9, 1.0), 2.6, 2.9, boxstyle="round,pad=0.05", fc="#fbfbfb", ec="gray", lw=0.6))
ax.text(7.97, 3.8, snippet, ha="left", va="top", fontsize=6.3, family="monospace")
ax.text(9.2, 0.45, "real OpenQASM 3 export\n(first lines)", ha="center", fontsize=7.5, color="gray")
ax.annotate("", xy=(7.85, 2.45), xytext=(7.65, 2.45), arrowprops=dict(arrowstyle="-", lw=0.8, color="gray"))
save(fig, "fig06_export")

# --------------------------------------------------------------------------
# Figures 7 & 8: dynamics over time (curves + space-time heatmap)
# --------------------------------------------------------------------------
t_grid = np.linspace(0, 3.0, 151)
z_exact = np.array([expvals(expm(-1j * t * H_MAT) @ PSI0) for t in t_grid])
zz_exact = np.array([zz01(expm(-1j * t * H_MAT) @ PSI0) for t in t_grid])
t_pts = np.linspace(0.2, 3.0, 15)
z_tqg, zz_tqg = [], []
for t in t_pts:
    sub = tqg.build_hamiltonian_subroutine(HAM, time=float(t), method="suzuki_trotter", suzuki_order=2,
                                           trotter_steps=max(2, int(np.ceil(6 * t))))
    psi = sub.to_unitary("big") @ PSI0
    z_tqg.append(expvals(psi))
    zz_tqg.append(zz01(psi))
z_tqg = np.array(z_tqg)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
for q in (0, 1):
    a1.plot(t_grid, z_exact[:, q], color=SPIN_COLORS[q], lw=1.5, label=rf"exact $\langle Z_{q}\rangle$")
    a1.plot(t_pts, z_tqg[:, q], "o", color=SPIN_COLORS[q], ms=4, mfc="white", label=f"TQG circuit, spin {q}")
a2.plot(t_grid, zz_exact, color="k", lw=1.5, label=r"exact $\langle Z_0Z_1\rangle$")
a2.plot(t_pts, zz_tqg, "o", color="k", ms=4, mfc="white", label="TQG circuit")
for a in (a1, a2):
    a.axvline(T_FINAL, color="gray", ls="--", lw=0.9)
    a.text(T_FINAL + 0.04, 0.88, "$t=0.8$", fontsize=8, color="gray")
    a.set_xlabel("time $t$")
    a.set_ylim(0.2, 1.05)
    a.grid(alpha=0.25)
a1.plot([T_FINAL], [Z_T[0]], "*", color="gold", mec="k", ms=12)
a2.plot([T_FINAL], [zz01(PSI_T)], "*", color="gold", mec="k", ms=12)
a1.set_ylabel("magnetization")
a1.set_title("Single-spin orientation")
a2.set_title("Neighbour correlation")
a1.legend(frameon=False, fontsize=7, loc="lower left")
a2.legend(frameon=False, fontsize=7, loc="lower left")
save(fig, "fig07_dynamics")

fig, ax = plt.subplots(figsize=(6.0, 2.2))
im = ax.imshow(z_exact.T, aspect="auto", cmap="Blues", vmin=0, vmax=1,
               extent=[t_grid[0], t_grid[-1], N - 0.5, -0.5])
ax.axvline(T_FINAL, color="k", ls="--", lw=0.9)
ax.set_yticks(range(N))
ax.set_yticklabels([f"spin {q}" for q in range(N)])
ax.set_xlabel("time $t$")
ax.set_title(r"Space-time picture of $\langle Z_i(t)\rangle$ (darker = more aligned up)")
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
save(fig, "fig08_spacetime")

# --------------------------------------------------------------------------
# Figure 9: measurement outcomes at t = 0.8 (exact probabilities vs shots)
# --------------------------------------------------------------------------
probs = np.abs(PSI_T) ** 2
labels = [format(i, f"0{N}b") for i in range(2**N)]
shots = 4000
res_shots = tqg.simulate_hamiltonian(HAM, time=T_FINAL, initial_state="0000", observables=[{"ZIII": 1.0}],
                                     method="suzuki_trotter", trotter_steps=8, mode="shots", shots=shots)
counts = res_shots.counts
f_big = np.array([counts.get(b, 0) for b in labels]) / shots
f_little = np.array([counts.get(b[::-1], 0) for b in labels]) / shots
freq = f_big if np.abs(f_big - probs).sum() <= np.abs(f_little - probs).sum() else f_little
fig, ax = plt.subplots(figsize=(7.0, 2.6))
x = np.arange(2**N)
ax.bar(x - 0.2, probs, width=0.4, color="#3182bd", label="exact probability")
ax.bar(x + 0.2, freq, width=0.4, color="#fdae6b", label=f"TQG, {shots} simulated shots")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=60, fontsize=7.5, family="monospace")
ax.set_ylabel("probability")
ax.set_title(r"What you would measure at $t=0.8$ (bit $=1$ means spin flipped)")
ax.legend(frameon=False)
save(fig, "fig09_measurements")

# --------------------------------------------------------------------------
# Figure 10: noise and zero-noise extrapolation
# --------------------------------------------------------------------------
noise_levels = [0.0, 0.002, 0.005, 0.01, 0.02]
raw, zne = [], []
for p in noise_levels:
    r = tqg.simulate_hamiltonian(HAM, time=T_FINAL, initial_state="0000", observables=[{"ZIII": 1.0}],
                                 method="suzuki_trotter", trotter_steps=3, two_qubit_depolarizing=p,
                                 zne_enabled=p > 0)
    zne.append(r.expectation_values[0])
    raw.append(r.unmitigated_expectation_values[0] if (p > 0 and r.unmitigated_expectation_values) else r.expectation_values[0])
fig, ax = plt.subplots(figsize=(4.6, 2.8))
ax.axhline(Z_T[0], color="k", lw=1.0, ls=":", label=r"exact physics $\langle Z_0\rangle$")
ax.axhline(raw[0], color="k", lw=1.2, label="noise-free 3-step circuit")
ax.plot(noise_levels, raw, "o-", color=C_DN, label="noisy hardware (raw)")
ax.plot(noise_levels, zne, "s-", color="#31a354", label="with zero-noise extrapolation")
ax.set_xlabel("two-qubit gate error rate")
ax.set_ylabel(r"$\langle Z_0\rangle$ at $t=0.8$")
ax.set_title("Noise blurs the answer; mitigation recovers it")
ax.legend(frameon=False, fontsize=7.5)
ax.grid(alpha=0.25)
save(fig, "fig10_noise_zne")
print("noise raw", np.round(raw, 4), "zne", np.round(zne, 4))

# --------------------------------------------------------------------------
# Figure 11: QAOA MaxCut on a 4-node ring
# --------------------------------------------------------------------------
qres = tqg.solve_qaoa_maxcut("ring_of_disagreements_c4", depth_p=2)
qpsi = np.asarray(qres.statevector)
qprobs = np.abs(qpsi) ** 2
diag = qres.diagnostics
best = [str(b) for b in diag.get("optimal_bitstrings", [])] or ["0101", "1010"]
fig, (ag, ab) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 2.2]})
pos = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}
assign = best[0]
for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
    cut = assign[a] != assign[b]
    ag.plot(*zip(pos[a], pos[b]), color="#d62728" if cut else "gray", lw=2.5 if cut else 1, ls="-" if cut else ":")
for k, (px, py) in pos.items():
    ag.add_patch(Circle((px, py), 0.22, fc="#3182bd" if assign[k] == "0" else "#fdae6b", ec="k", zorder=3))
    ag.text(px, py, str(k), ha="center", va="center", zorder=4, color="white" if assign[k] == "0" else "k")
ag.set_title(f"Best cut {assign}: 4 red edges cut", fontsize=9.5)
ag.set_xlim(-1.4, 1.4)
ag.set_ylim(-1.4, 1.4)
ag.set_aspect("equal")
ag.axis("off")
xl = [format(i, "04b") for i in range(16)]
cols = ["#d62728" if b in best else "#9ecae1" for b in xl]
ab.bar(range(16), qprobs, color=cols)
ab.axhline(1 / 16, color="gray", ls=":", lw=1)
ab.text(15.4, 1 / 16 + 0.01, "random guess", ha="right", fontsize=7.5, color="gray")
ab.set_xticks(range(16))
ab.set_xticklabels(xl, rotation=60, fontsize=7, family="monospace")
ab.set_ylabel("probability")
ab.set_title("QAOA ($p=2$) concentrates probability on the best cuts", fontsize=9.5)
save(fig, "fig11_qaoa_maxcut")

# --------------------------------------------------------------------------
# Figure 12: MCP conversation (sequence diagram)
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 3.3))
ax.axis("off")
ax.set_xlim(0, 10)
ax.set_ylim(0.8, 10)
lanes = {"You": 1.0, "AI assistant\n(MCP client)": 4.3, "tqg-mcp\nserver": 7.6}
for name, x in lanes.items():
    ax.add_patch(FancyBboxPatch((x - 0.9, 9.0), 1.8, 0.85, boxstyle="round,pad=0.05", fc="#fee391", ec="k", lw=0.8))
    ax.text(x, 9.42, name, ha="center", va="center", fontsize=8.5)
    ax.plot([x, x], [1.0, 9.0], color="gray", ls="--", lw=0.8)
msgs = [
    ("You", "AI assistant\n(MCP client)", '"Simulate a 4-spin Ising chain to t=0.8"', 8.3),
    ("AI assistant\n(MCP client)", "tqg-mcp\nserver", "initialize  /  tools/list", 7.3),
    ("tqg-mcp\nserver", "AI assistant\n(MCP client)", "server info + 98 tools", 6.4),
    ("AI assistant\n(MCP client)", "tqg-mcp\nserver", "tools/call analyze_hamiltonian", 5.4),
    ("tqg-mcp\nserver", "AI assistant\n(MCP client)", "1-norm, resource estimates", 4.5),
    ("AI assistant\n(MCP client)", "tqg-mcp\nserver", "tools/call simulate_hamiltonian", 3.5),
    ("tqg-mcp\nserver", "AI assistant\n(MCP client)", "<Z0> = 0.544, fidelity = 1.0", 2.6),
    ("AI assistant\n(MCP client)", "You", '"Spin 0 has <Z> = +0.54 at t = 0.8"', 1.4),
]
for src, dst, text, y in msgs:
    xa, xb = lanes[src], lanes[dst]
    ax.annotate("", xy=(xb, y), xytext=(xa, y), arrowprops=dict(arrowstyle="-|>", lw=1.1,
                color="#3182bd" if xb > xa else "#31a354"))
    ax.text((xa + xb) / 2, y + 0.18, text, ha="center", fontsize=6.8 if ("/" in text or "tools" in text) else 7.8,
            family="monospace" if "/" in text or "tools" in text else None)
save(fig, "fig12_mcp_sequence")

print("main circuit error:", main_err, "two-qubit gates:", count_2q(SUB_MAIN))
print("Z at t=0.8:", np.round(Z_T, 4), "ZZ01:", round(zz01(PSI_T), 4))
