# The Quantum Garage (TQG)


> **A Modular Operating System for Quantum Subroutines — built for the entire [Quantum Algorithm Zoo](https://quantumalgorithmzoo.org).**

**The Quantum Garage (TQG)** is a general, language-agnostic quantum computing framework in which quantum algorithms are engineered as **composable, deeply tunable subroutines** rather than isolated single-purpose scripts. By decoupling mathematical problem definitions, synthesis algorithms, intermediate representations, quantum SDKs, and execution backends, **TQG** lets quantum developers configure, synthesize, compose, control, invert, and execute any quantum subroutine across quantum SDKs (**Qiskit**, **Cirq**, **OpenQASM 2/3**, with plugin hooks for **PennyLane** and **Qrisp**) and across execution targets (exact statevector, density matrix, shot sampling, Kraus hardware noise emulation, and real QPU runtimes).

---

## Key Capabilities

- **Full Quantum Algorithm Zoo Taxonomy**: Built-in catalog (`tqg.ZooRegistry`) indexing all **85 algorithms** across the 4 categories of the Quantum Algorithm Zoo, featuring comprehensive, deeply tunable multi-SDK implementations of:
  1. **Simulating Quantum Hamiltonian Dynamics** (`simulating_quantum_hamiltonian_dynamics`) — 10 synthesis strategies.
  2. **Preparing Eigenstates and Thermal States** (`preparing_eigenstates_and_thermal_states`) — 10 synthesis strategies across ground states, excited eigenstates, purified Thermofield-Double & mixed Gibbs states, sequential MPS staircases, KMS OFT Gibbs samplers, Thermal Gradient Descent, and open-system Lindbladian steady states.
  3. **Quantum Chaos and Dynamical Correlations** (`quantum_chaos_and_dynamical_correlations`) — 9 synthesis strategies across DQC1 infinite-temperature & thermally regulated OTOCs, Swingle control-free interferometers, Haar-averaged & direct Loschmidt echoes, Pedernales $m$-time dynamical correlators, Emerson–Lloyd–Poulin–Cory QPE Local Density of States (LDOS), GQSP chaos circuits, and 1D Haar-random brickwork circuits with polynomial-time classical window propagation.
  4. **Knot Invariants** (`knot_invariants`) — 10 synthesis strategies across BQP-complete plat-closure and DQC1-complete trace-closure Jones polynomials & Kauffman brackets at roots of unity $e^{i 2\pi / k}$, control-free vacuum-anchor interferometers, compact Fibonacci / $SU(2)_{k-2}$ anyonic fusion-tree braiding, two-variable $SU(N)$ HOMFLY-PT polynomials, planar Tutte / $Q$-state Potts partition functions, Drinfeld finite-group quantum doubles $D(G)$, and pre-thermalized Khovanov Homology Betti numbers.
  5. **Three-Manifold Invariants** (`three_manifold_invariants`) — 10 synthesis strategies across $\mathsf{BQP}$-complete Heegaard Lickorish Dehn-twist interferometers ($TV_r(M) = |Z_r(M)|^2$ and $WRT_r(M)$), Kirby-color framed-link surgery spin networks, $\mathsf{DQC1}$ mapping-torus trace algorithms, face-pruned $6j$ triangulation state sums, cocycle-twisted Dijkgraaf–Witten finite-group gauge models $Z_{\mathrm{DW}}^{G,\omega}(M)$, and pre-thermalized 3-manifold de Rham–Hodge cohomology Betti numbers $b_p(M)$.
  6. **Partition Functions** (`partition_functions`) — 11 synthesis strategies across quantum Gibbs partition functions & Helmholtz free energies ($Z(\beta), F(\beta)$ via Single-Ancilla GQSP Bessel filtering, Poulin–Wocjan telescoping products, and $\mathsf{DQC1}$ real-time Fourier traces), $\mathsf{BQP}$-complete complex-temperature Ising / IQP & control-free Van den Nest cluster spin models, Szegedy quantum-walk MCMC, Cornelissen–Hamoudi Chebyshev-scheduled Quantum Amplitude Estimation, $Q$-state Potts / Tutte Temperley–Lieb models, Arad–Landau tensor-network contraction, exponential-speedup cyclotomic $\mathrm{ICCC}$ Gauss-sum Potts models, and binary-code Quadratic Weight Enumerators ($\mathrm{QWGT}$).
  7. **Weight Enumerators** (`weight_enumerators`) — 11 synthesis strategies across $\mathsf{BQP}$-complete $S(A, \mathrm{lwtr}(A), k, l)$ & $\mathsf{DQC1}$ rank-factored $S([A; A^T], \mathrm{lwtr}(A), k, l)$ Quadratically Signed Weight Enumerators (QWGTs), vacuum-anchored control-free Clifford interferometers, MacWilliams dual Fourier transforms ($n-k$ dual pivots), Geraci–Van Bussel irreducible cyclic code weight spectra via cyclotomic cosets & quantum Gauss sums, graph cycle-Ising dualities, coherent QAE codeword counting, Hamming-weight QPE spectra, and Shor–Laflamme & Rains Shadow quantum weight enumerators via parallelized SWAP & ancilla-free transversal Bell tests.
  8. **Matrix Powers** (`matrix_powers`) — 10 synthesis strategies across Janzing–Wocjan $\mathsf{PromiseBQP}$-complete sparse symmetric/Hermitian diagonal $(A^m)_{ii}$ & off-diagonal $(A^m)_{ij}$ matrix elements, quadratically accelerated $\mathcal{O}(\sqrt{m \log(1/\epsilon)})$ Single-Ancilla Chebyshev-GQSP/QSVT Szegedy walks, control-free `PREP` Pauli & Cauchy-Fourier LCUs, reversible Markov random-walk mixing discrepancies $(P^m)_{i,j} - (P^m)_{i',j}$, $\mathsf{DQC1}$-complete normalized Schatten traces $\frac{1}{N}\mathrm{Tr}(A^m)$, non-Hermitian Jordan–Wielandt singular-value powers $((A^\dagger A)^k)_{ij}$, coherent QAE, and block-encoded state actions $A^m|v\rangle/\|A^m|v\rangle\|_2$.
  9. **String Rewriting** (`string_rewriting`) — 10 synthesis strategies across Janzing–Wocjan $\mathsf{PromiseBQP}$-complete derivation-path differences $\Delta(m) = N_m(s \to t) - N_m(s \to t')$ & sign certification, $\mathcal{O}(\sqrt{m \log(1/\epsilon)})$ Chebyshev-GQSP/QSVT rewriting walks with zero-Toffoli three-string endpoint interferometers, uncontrolled QPE decoding full $\{\Delta(n)\}_{n=0}^m$ trajectories, $\mathsf{BQP}$-complete sparse rewriting-graph random-walk mixing & continuous-time Laplacian decay, ballistic Feynman-clock Hermitian dilations for directed Semi-Thue grammars, Chomsky Normal Form Context-Free Grammar / Pushdown Automaton derivation walks with exact CYK verification, character-purified $\mathsf{DQC1}$ closed-loop traces, and coherent QAE.
  10. **Probabilistic Sampling** (`probabilistic_sampling`) — 11 synthesis strategies across Shepherd–Bremner X-program & sparse degree-2 Ising IQP circuits (`[474]`) certifying binary-matroid $\cos^2(\pi/8)$ secret biases, Aaronson–Arkhipov zero-post-selection symmetric-subspace BosonSampling & coherent matrix permanent interferometry (`[473]`) with Clements beam-splitter decompositions, Boixo–Arute brickwork Random Circuit Sampling with Porter–Thomas & Linear XEB diagnostics, Aaronson–Ambainis bent-function Forrelation, and Childs–Li–Liu–Wang–Zhang conditional Grover–Rudolph / geometric-cooling Quantum MALA log-concave samplers & normalizing-constant $Z_f$ estimators (`[475]`).
  11. **Zeta Functions** (`zeta_functions`) — 10 synthesis strategies across Kedlaya's $\mathrm{poly}(\log p, r, g)$ Abelian HSP on $\mathrm{Jac}(C)(\mathbb{F}_{q^r})$ with effective Fried cyclic resultant reconstruction of $Q_C(T)$ (`[64]`), zero-Toffoli Walsh–Pauli unitary Frobenius cohomology interferometers, purified $\mathsf{DQC1}$ traces & eigenphase QPE (`[87]`), van Dam / van Dam–Seroussi finite-field quantum Gauss & Jacobi sums for Fermat hypersurfaces (`[87, 109]`), orthogonal additive-character & Grover-QAE projective point counters, Borwein-accelerated Primon Riemann $\zeta(s)$ / Dirichlet $\eta(s)$ critical-line superpositions certifying nontrivial zeros, and Ihara–Bass non-backtracking Ramanujan graph zeta walks.
  12. **Matrix Elements and Multiplicity Coefficients of Group Representations** (`matrix_elements_and_multiplicity_coefficients_of_group_representations`) — 10 synthesis strategies across Jordan's direct Young–Yamanouchi orthogonal Coxeter synthesis & $A_n$ self-conjugate Clifford splittings (`[106]`), Beals' symmetric-group $\mathrm{QFT}_{S_n}$ (`[196]`), Bacon–Chuang–Harrow Quantum Schur Transforms (`[197]`) & direct Gelfand–Tsetlin compact Lie irreps ($U(d), SU(d)$), zero-Toffoli nearest-neighbor Majorana Givens spinor networks for $SO(2m)/\mathrm{Spin}(2m)$ & Clements fermionic matchgates for $\Lambda^k U(d)$ Slater determinants (`[106]`), commuting Jucys–Murphy Kronecker GPE & Burnside character row sums (`[460]`), and Larocca–Havlíček–Panova Young/wreath-product subgroup GPE & Grover-QAE for Kostka, Littlewood–Richardson, and Plethysm multiplicities (`[516, 515]`).
  13. **Lattice Problems by Filtering** (`lattice_problems_by_filtering` / `lattice_filtering`) — 10 synthesis strategies across Chen–Liu–Zhandry (`[498]`) Normalized Gram–Schmidt Orthogonalization ($\mathrm{NGSO}$) $U_y$ filtering for $\mathsf{S|LWE\rangle}$ & $\mathsf{C|LWE\rangle}$ (bounded-uniform & discrete Laplace non-vanishing DFT), rank-deficient ($r = 2B+1 = q - c$) Arora–Ge polynomial filtering, $1 - \frac{1}{2\beta+1}$ Householder rejection, $\mathrm{QFT}_q$-conjugated spectral filters, wide $\mathrm{SIS}^\infty_{n,m,q,(q-c)/2}$ & binary $\mathbb{F}_3$-$\mathrm{SIS}$ primal–dual $(\mathrm{QFT}_q^\dagger)^{\otimes m}$ samplers, coherent secret uncomputation, $\mathrm{EDCP} \to \mathsf{S|LWE\rangle}$ coset filtering, and Regev (`[78]`) / Aharonov–Ta-Shma (`[5]`) Bounded Distance Decoding coset-overlap witnesses.
  14. **Electrical Resistance** (`electrical_resistance`) — 10 synthesis strategies across Wang's (`[210]`) $\mathrm{poly}(\log n, d, c, 1/\phi, 1/\epsilon)$ augmented-hyperedge Szegedy quantum walk kernel estimator & matching $\Omega(1/\sqrt{\lambda_2})$ bottleneck lower bounds, Ito & Jeffery's (`[280]`) weighted adjacency-oracle approximate span-program witness-size & $st$-connectivity estimator, Wang–HHL (`[210, 104]`) & $\mathcal{O}(\kappa\log(1/\epsilon))$ Chebyshev-QSVT (`[263, 433]`) sparse Laplacian pseudoinverse solvers for $R_{s,t}$, Joule power, signed node voltages, and signed edge currents, Thomson minimum-energy flow-state tomography, zero-Toffoli Walsh–Hadamard $H^{\otimes q}$ diagonalizers on $N=2^q$ hypercubes & $\mathbb{Z}_2^q$ Cayley resistor networks, Kron Schur-complement 2-terminal reducers, and $\mathsf{DQC1}$ Foster leverage traces.
  15. **Discrete-log** (`discrete_log`) — 10 synthesis strategies across Shor's (`[82]`) $\mathrm{poly}(n)$ bivariate modular exponentiation HSP & Kitaev clean-ancilla character QPE ($b \equiv a^s \pmod N$), Proos–Zalka (`[109]`) & Roetteler–Naehrig–Svore–Lauter (`[432]`) elliptic-curve discrete logarithms $Q = [s]P$ on $E(\mathbb{F}_p)$ ($9n + 2\lceil\log_2 n\rceil + 10$ qubits, $448n^3\log_2 n + 4090n^3$ Toffolis), Ekerå's (`[385]`) asymmetric-register short discrete logarithm algorithm with 2D Lagrange–Gauss lattice CVP post-processing without knowing group order $r$, Childs–Ivanyos (`[203]`) & Banin–Tsaban (`[204]`) finite semigroup discrete logarithms across non-invertible preperiod tails and idempotent cyclic subgroups, Boneh–Lipton (`[14]`) exact-radix hidden linear functions, zero-Toffoli Pohlig–Hellman dyadic lifting, and Griffiths–Niu semiclassical character interferometers.
  16. **Factoring** (`factoring`) — 10 synthesis strategies across Shor's (`[82, 125]`) $\widetilde{\mathcal{O}}(n^3)$ modular order-finding QFT & Kitaev clean-ancilla character QPE, Ekerå–Håstad (`[384]`) & Gidney–Ekerå (`[431]`) short-DLP RSA semiprime factoring with 2D lattice CVP & windowed coset QRE (~20M physical qubits for RSA-2048), Grosshans–Lawson–Morain–Smith (`[271]`) single-query safe-semiprime factoring, Regev's (`arXiv:2308.06572`) $\mathcal{O}(n^{3/2})$-gate multidimensional Discrete-Gaussian LLL lattice factoring, Bernstein et al. (`[366]`) Grover-accelerated Elliptic Curve Factorization (`GEECM`), Bernstein–Biasse–Mosca (`[386]`) sublinear-qubit smooth congruence sieves, zero-Toffoli CNOT modular involutions, Parker–Plenio $\mathsf{DQC1}$ GCD traces, and Griffiths–Niu modular residue interferometers.
  17. **Pell's Equation** (`pell_s_equation` / `pells_equation`) — 10 synthesis strategies across Hallgren's (`[49]`) $\mathrm{poly}(n)$-time irrational-period Abelian HSP QFT over Shanks' signed-form infrastructure of $\mathbb{Z}[\sqrt{d}]$ computing $\lfloor R \rceil$ and $R = \ln(x_1 + y_1\sqrt{d})$ (breaking the Buchmann–Williams cryptosystem), Schmidt's (`[131]`) many-to-one low-qubit regulator HSP, Kitaev clean-ancilla baby-step phase QPE, Biasse–Song / Hallgren (`[49, 329]`) bivariate Principal Ideal Problem (`PIP`) & infrastructure DLP, factoring-to-Pell half-regulator ambiguous ideal reductions, negative Pell ($x^2 - d y^2 = -1$) norm-sign parity QPE (`[50, 116]`), Discrete-Gaussian log-unit lattice QFT (`[213]`), zero-Toffoli Richaud–Degert dyadic circuits, $\mathsf{DQC1}$ hyperbolic Pell traces, and semiclassical infrastructure interferometers.
  18. **Principal Ideal** (`principal_ideal`) — 10 synthesis strategies across Hallgren's (`[49]`) $\mathrm{poly}(n)$-time bivariate $(\mathrm{QFT}_{Q_1}^\dagger \otimes \mathrm{QFT}_{Q_2}^\dagger)$ Principal Ideal HSP over Shanks' infrastructure of $\mathbb{Z}[\sqrt{d}]$ deciding $I = \alpha\mathbb{Z}[\sqrt{d}]$ and computing the unique rounded log-generator $\lfloor \ln\alpha \rceil$, Schmidt's (`[131]`) low-qubit many-to-one reduced-form PIP, Kitaev clean-ancilla shift-eigenstate QPE, Biasse & Song's (`[329]`) arbitrary-degree number-field $S$-unit lattice HSP + Hermite Normal Form (`HNF`) solver, Cramer–Ducas–Peikert–Regev cyclotomic log-unit Babai CVP short-generator recovery (`SPIP`), $\mathrm{Factoring} \le_P \mathrm{Pell} \le_P \mathrm{PIP}$ reductions, imaginary-quadratic class HSP, zero-Toffoli dyadic circuits, $\mathsf{DQC1}$ traces, and semiclassical interferometers.
  19. **Unit Group** (`unit_group`) — 10 synthesis strategies across Hallgren's (`[50]`) constant-degree irrational period-lattice Abelian HSP $(\mathrm{QFT}_Q^\dagger)^{\otimes r}$ computing fundamental generators in compact representation for $\mathcal{O}_K^* \cong \mu(K) \times \mathbb{Z}^{r_1+r_2-1}$ and regulator $R_K = |\det B_K|$, Schmidt & Vollmer's (`[116]`) low-qubit coarse Voronoï HSP, Eisenträger–Hallgren–Kitaev–Song's (`[213]`) $\mathrm{poly}(d, \log|\Delta_K|)$ arbitrary-degree continuous-$\mathbb{R}^r$ Strided-Gaussian HSP, Biasse & Song's (`[329]`) $S$-unit valuation-kernel HSP ($\mathcal{O}_K^* = \ker V_S$), cyclotomic circular-unit Galois QFTs, Kitaev clean-ancilla character QPE, torsion $\mu(K)$ multiplicative-order QPE, zero-Toffoli dyadic circuits, $\mathsf{DQC1}$ traces, and semiclassical interferometers.
  20. **Class Group** (`class_group`) — 9 synthesis strategies across Hallgren's (`[50]`) constant-degree $\mathrm{poly}(\log|\Delta_K|)$ Abelian HSP over $\mathbb{Z}^s \times \mathbb{R}^r$, Biasse & Song's (`[329]`) arbitrary-degree $\mathrm{poly}(d, \log|\Delta_K|)$ $S$-unit valuation-matrix Smith Normal Form HSP, Schmidt & Vollmer's (`[116]`) low-qubit coarse Voronoï HSP, Gauss binary quadratic form composition order-finding QPE, 2-register non-cyclic dual-character HSP ($\mathbb{Z}_2 \times \mathbb{Z}_2$, $\mathbb{Z}_2 \times \mathbb{Z}_6$), Kitaev clean-ancilla character QPE, zero-Toffoli dyadic circuits, $\mathsf{DQC1}$ traces, and differentiable semiclassical interferometers.
  21. **Gauss Sums** (`gauss_sums`) — 11 synthesis strategies across van Dam & Seroussi's (`[90]`) $\mathrm{poly}(\log q, 1/\epsilon)$ finite-field eigenstate QPE & Hadamard interferometers on $W_a = U_{\mathrm{inv}} \circ \mathrm{QFT}_{\mathbb{F}_q^+} \circ M_a$, non-cyclic binary extension $\mathbb{F}_{2^r}$ trace-dual $H^{\otimes r}$ + $\mathrm{GL}_r(\mathbb{F}_2)$ CNOT networks, composite finite-ring unit $(\mathbb{Z}/N\mathbb{Z})^\times$ QPE/overlap estimators (primitive, imprimitive, non-cyclic CRT, Ramanujan sums), $\mathrm{DLP} \le_P \mathrm{GaussSum}$ phase-ratio QPE (`[90]`), Geraci & Lidar's (`[47]`) $\mathrm{ICCC}_\varepsilon$ Potts partition functions & McEliece cyclic-code weights, Tal's (`[620, 621]`) cyclotomic Jacobi-sum reconstruction for sub-$\sqrt{p}$ modular factorials $n! \bmod p, p^2$, clean-ancilla character uncomputation, zero-Toffoli dyadic circuits, $\mathsf{DQC1}$ traces, and differentiable semiclassical interferometers.
  22. **Algebraically Structured Lattice Problems** (`algebraically_structured_lattice_problems` / `structured_lattices`) — 10 synthesis strategies across Cramer–Ducas–Peikert–Regev (`[596]`) & Biasse–Song (`[329]`) continuous-discrete Abelian HSP + cyclotomic log-unit Babai CVP decoding achieving $\exp(\widetilde{\mathcal{O}}(\sqrt{n}))$-Approx-SVP and exact short-generator recovery in prime-power cyclotomic rings, Cramer–Ducas–Wesolowski (`[597]`) short Stickelberger class relations + Ducas–Plançon–Wesolowski (`[599]`) concrete shortness bounds for arbitrary cyclotomic conductors & non-principal ideals, Pellet-Mary–Hanrot–Stehlé (`[598]`) log-$S$-unit preprocessing & Bernard–Roux-Langlois (`[600]`) Twisted-PHS Ostrowski product-formula QPE for arbitrary number fields, rank-$k$ $\mathcal{O}_K$-module lattice Steinitz filtration, clean-ancilla log-unit QPE, zero-Toffoli dyadic circuits, $\mathsf{DQC1}$ Gram-phase traces, and differentiable interferometers.
  23. **Linear Systems** (`linear_systems`) — 11 synthesis strategies across Harrow–Hassidim–Lloyd (`[104]`) signed two's-complement QPE inversion with clean clock uncomputation & $\mathsf{BQP}$-completeness, Ambainis (`[138]`) $\mathcal{O}(\kappa\log^3\kappa\log N)$ Variable-Time Amplitude Amplification (`VTAA`), Childs–Kothari–Somma (`[263]`) odd binomial-Chebyshev LCU & Gilyén–Su–Low–Wiebe (`[433]`) QSVT achieving $\mathcal{O}(s\kappa\log(\kappa/\epsilon))$ and Moore–Penrose least-squares pseudoinverses $A^+\mathbf{b}$ (`[169, 251, 338]`), Costa–An–Sanders–Su–Babbush–Berry (`[494]`) strictly optimal $\mathcal{O}(\kappa\log(1/\epsilon))$ discrete-adiabatic nullspace solver, Clader–Jacobs–Sprouse (`[249]`) Frobenius-optimal SPAI preconditioning, Kerenidis–Prakash & Wossnig–Zhao–Prakash (`[309, 402]`) dense Frobenius QSVE, Wan et al. (`[297]`) $\mathrm{QFT}_N$ circulant & zero-Toffoli Walsh–Hadamard solvers, Ta-Shma & Fefferman–Lin (`[220, 279]`) $\mathcal{O}(\log N)$-space $\mathsf{BQL}$ traces, and Aaronson / CGL–GST–BT (`[246, 421, 644, 677, 678]`) low-rank dequantization diagnostics.
  24. **Solving Linear Differential Equations** (`solving_linear_differential_equations` / `linear_differential_equations`) — 11 synthesis strategies across Berry (`[156]`) + HHL (`[104]`) finite-difference multistep history-state QLSA with final-time amplitude-boosting idling steps, Berry–Childs–Ostrander–Wang (`[410]`) truncated Taylor-series history QLSA achieving $\mathrm{polylog}(1/\epsilon)$ precision, Low & Su (`[459]`) Quantum Eigenvalue Processing (`QEP`) & stretched-exponential Cauchy–Fourier `LCHS` on non-normal dissipative ODEs without history clocks, Babbush–Berry–Kothari–Somma–Wiebe (`[440]`) $\mathsf{BQP}$-complete coupled classical harmonic oscillators via energy-conserving unitary incidence-matrix simulation (`[245]`), Costa–Jordan–Ostrander (`[369]`) time-dependent wave equation, Childs–Liu & Childs–Liu–Ostrander (`[416, 442]`) quantum spectral/Chebyshev PDEs, Quantum Time-Marching block-encodings, Clader–Jacobs–Sprouse & Montanaro–Pallister (`[249, 296, 412, 413, 414]`) preconditioned finite-element elliptic/Helmholtz solvers, compressed free-fermion (`[513]`), Gaussian bosonic (`[514]`), CV (`[415]`), & shadow (`[512]`) dynamical systems, and Linden–Montanaro–Shao (`[446]`) $\mathsf{DQC1}$ heat/propagator traces.
  25. **Solving Nonlinear Differential Equations** (`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`) — 11 synthesis strategies across Liu–Kolden–Krovi–Loureiro–Trivisa–Childs (`[426]`) Carleman Euler history QLSA ($R < 1$), Krovi (`[441]`) log-norm Carleman truncated-Taylor QLSA achieving $\mathrm{polylog}(1/\epsilon)$ precision on non-diagonalizable ODEs, Liu–An–Fang–Wang–Low–Jordan (`[434]`) Carleman reaction–diffusion LCHS & Cole–Hopf viscous Burgers, Lloyd et al. (`[427]`) Gross–Pitaevskii / NLSE BBGKY mean-field partial-trace solver, Leyton & Osborne (`[411]`) forward-Euler polynomial amplitude trees, Engel–Smith–Parker (`[417]`) similarity-Hermitianized Vlasov–Poisson plasma kinetic simulation, An et al. (`[443, 447, 448, 450]`) SDE Multilevel Monte Carlo QAE, Xu–Daley–Givi–Somma (`[444, 445]`) turbulent mixing PDF QAE, Gonzalez-Conde et al. (`[449]`) Black–Scholes Garman imaginary-time Schrödinger evolution, and $\mathsf{DQC1}$ Carleman traces.
  26. **Estimating Determinants and Other Spectral Sums** (`estimating_determinants_and_other_spectral_sums` / `spectral_sums`) — 11 synthesis strategies across Giovannetti–Lloyd–Maccone (`[528]`) maximally mixed QPE quantum spectral sampling for $\ln\det(A) = \mathrm{Tr}(\ln A)$ in $\mathcal{O}(\kappa s^2\Delta_f^2 / (|\mu_f|^3\epsilon^3)\log N)$ gates, Luongo & Shao (`[527]`) QSVT (`[433]`) + purified QAE (`[18]`) achieving $\widetilde{\mathcal{O}}(\alpha\kappa/\epsilon)$ for log-determinants, $\mathrm{Tr}(A^{-1})$, Von Neumann entropy $H_{\mathrm{vN}}(\rho)$, Schatten $p$-norms $\|B\|_p$, Kirchhoff spanning-tree counts $\tau(G) = \det(\mathcal{L}_G(0|0))$, and triangle counts $\frac{1}{6}\mathrm{Tr}(A_G^3)$, shifted Mercator power-series LCU (`[244]`), Schwinger–Frullani proper-time heat kernels (`[307, 459]`), Jordan–Wielandt singular-value dilations (`[104]`), zero-Toffoli Walsh–Hadamard / $\mathrm{QFT}_N$ diagonalizers (`[297]`), and $\mathsf{DQC1}$ purified spectral traces.
  27. **Optimization by Decoded Quantum Interferometry** (`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`) — 10 synthesis strategies across Jordan–Shutty–Wootters–Zalcman–Schmidhuber–King–Isakov–Khattar–Babbush (`[453]`) tridiagonal Krawtchouk/Jacobi semicircle DQI for binary Max-XORSAT, finite-field Reed–Solomon Optimal Polynomial Intersection (`OPI`) via Berlekamp–Welch decoding, and sparse LDPC Max-$k$-XORSAT via Tanner-graph Belief Propagation, Chailloux & Tillich (`[534, 548, 549, 550, 551]`) Koetter–Vardy soft-decision decoders & Quantum Decoding Problem reductions built on Regev (`[78, 5]`), Gu & Jordan (`[547]`) Hermitian curve Algebraic-Geometry `HOPI`, Parekh (`[545]`) MaxCut cycle-space DQI, Schmidhuber et al. (`[546, 454]`) Hamiltonian Pauli Gibbs DQI (`HDQI`), Yamakawa–Zhandry (`[455]`) full-rank DQI, Grover-QAE, and 2-qubit Jacobi interferometers.
  28. **Quantum Approximate Optimization** (`quantum_approximate_optimization` / `qaoa`) — 11 synthesis strategies across Farhi–Goldstone–Gutmann (`[242, 243]`) MaxCut, Jordan–Wigner ring-of-disagreements $\frac{2p+1}{2p+2}$ theorems, and bounded-occurrence `Max-E3LIN2` parity-gadget QAOA (`[260, 300]`), Wecker–Hastings–Troyer (`[301]`) pre-annealed adiabatic parameter-transfer schedules, Farhi–Harrow (`[302]`) $p=1$ IQP output anti-concentration diagnostics, Yang–Rahmani–Shabani–Neven–Chamon (`[314]`) Pontryagin bang-bang control & warm-start cut relaxations, Shaydulin et al. (`[451]`) quartic `LABS` sidelobe QAOA + Grover Minimum Finding (`[18]`) achieving $\mathcal{O}(1.21^N)$ vs. $\mathcal{O}(1.34^N)$ classical scaling, Boulebnane & Montanaro (`[476]`) random $k$-SAT Grover-QAOA ($\mathcal{O}(2^{0.2890 n})$ beating WalkSAT), Basso et al. (`[452]`) & Farhi–Gutmann–Ranard–Villalonga (`[531]`) universal high-girth $3$-regular tree-lightcone QAOA, Boulebnane et al. (`[532]`) spin-boson Sherrington–Kirkpatrick 1-factorization parallel matching QAOA ($p = \mathcal{O}(1/\epsilon^{1.13})$ to the Parisi constant), Hamming-conserving Dicke-$XY$ mixers, and 2-qubit expectation interferometers.
- **Importable Python Library & MCP Server (`stdio` + Streamable `http`)**: Clean PEP 561 typed Python API (`tqg.build_hamiltonian_subroutine`, `tqg.simulate_hamiltonian`, `tqg.build_eigenstate_subroutine`, `tqg.build_thermal_state_subroutine`, `tqg.prepare_eigenstate`, `tqg.prepare_thermal_state`, `tqg.build_quantum_chaos_subroutine`, `tqg.estimate_otoc`, `tqg.estimate_loschmidt_echo`, `tqg.estimate_dynamical_correlator`, `tqg.build_knot_invariant_subroutine`, `tqg.estimate_jones_polynomial`, `tqg.estimate_knot_invariant`, `tqg.estimate_khovanov_betti`, `tqg.analyze_knot_invariants`, `tqg.build_three_manifold_subroutine`, `tqg.estimate_turaev_viro_invariant`, `tqg.estimate_wrt_invariant`, `tqg.estimate_three_manifold_invariant`, `tqg.estimate_manifold_betti`, `tqg.analyze_three_manifold`, `tqg.build_partition_function_subroutine`, `tqg.estimate_partition_function`, `tqg.estimate_ising_partition_function`, `tqg.estimate_potts_partition_function`, `tqg.estimate_free_energy`, `tqg.analyze_partition_function`, `tqg.build_weight_enumerator_subroutine`, `tqg.estimate_weight_enumerator`, `tqg.estimate_qwgt`, `tqg.estimate_quantum_weight_enumerator`, `tqg.analyze_weight_enumerator`, `tqg.build_matrix_powers_subroutine`, `tqg.estimate_matrix_power`, `tqg.estimate_matrix_power_element`, `tqg.estimate_matrix_power_trace`, `tqg.apply_matrix_power`, `tqg.analyze_matrix_powers`, `tqg.build_string_rewriting_subroutine`, `tqg.estimate_string_rewriting`, `tqg.estimate_rewriting_path_difference`, `tqg.estimate_grammar_derivations`, `tqg.analyze_string_rewriting`, `tqg.build_probabilistic_sampling_subroutine`, `tqg.estimate_probabilistic_sampling`, `tqg.estimate_iqp_sampling`, `tqg.estimate_boson_sampling`, `tqg.estimate_log_concave_sampling`, `tqg.analyze_probabilistic_sampling`, `tqg.build_zeta_function_subroutine`, `tqg.estimate_zeta_function`, `tqg.estimate_curve_zeta`, `tqg.estimate_fermat_zeta`, `tqg.estimate_riemann_zeta`, `tqg.analyze_zeta_function`, `tqg.build_group_representation_subroutine`, `tqg.estimate_group_representation`, `tqg.estimate_irrep_matrix_element`, `tqg.estimate_kronecker_coefficient`, `tqg.estimate_multiplicity_coefficient`, `tqg.analyze_group_representation`, `tqg.build_lattice_filtering_subroutine`, `tqg.estimate_lattice_filtering`, `tqg.estimate_slwe_filtering`, `tqg.estimate_sis_infty_filtering`, `tqg.estimate_bdd_coset_overlap`, `tqg.analyze_lattice_filtering`, `tqg.build_electrical_resistance_subroutine`, `tqg.estimate_electrical_resistance`, `tqg.estimate_effective_resistance`, `tqg.estimate_node_voltage`, `tqg.estimate_edge_current`, `tqg.analyze_electrical_resistance`, `tqg.build_discrete_log_subroutine`, `tqg.estimate_discrete_log`, `tqg.estimate_elliptic_curve_dlp`, `tqg.estimate_short_discrete_log`, `tqg.estimate_semigroup_dlp`, `tqg.analyze_discrete_log`, `tqg.build_factoring_subroutine`, `tqg.estimate_factoring`, `tqg.estimate_rsa_factoring`, `tqg.estimate_safe_semiprime_factoring`, `tqg.estimate_regev_factoring`, `tqg.estimate_ecm_factoring`, `tqg.analyze_factoring`, `tqg.build_pells_equation_subroutine`, `tqg.estimate_pells_equation`, `tqg.estimate_negative_pell`, `tqg.estimate_principal_ideal_distance`, `tqg.estimate_pell_factoring`, `tqg.analyze_pells_equation`, `tqg.build_principal_ideal_subroutine`, `tqg.estimate_principal_ideal`, `tqg.estimate_principal_ideal_generator`, `tqg.estimate_arbitrary_degree_pip`, `tqg.estimate_cyclotomic_short_generator`, `tqg.estimate_pip_factoring`, `tqg.analyze_principal_ideal`, `tqg.build_unit_group_subroutine`, `tqg.estimate_unit_group`, `tqg.estimate_real_quadratic_unit_group`, `tqg.estimate_cubic_unit_group`, `tqg.estimate_arbitrary_degree_unit_group`, `tqg.estimate_cyclotomic_unit_group`, `tqg.estimate_torsion_unit_group`, `tqg.analyze_unit_group`, `tqg.build_class_group_subroutine`, `tqg.estimate_class_group`, `tqg.estimate_imaginary_quadratic_class_group`, `tqg.estimate_noncyclic_class_group`, `tqg.estimate_arbitrary_degree_class_group`, `tqg.analyze_class_group`, `tqg.build_gauss_sums_subroutine`, `tqg.estimate_gauss_sums`, `tqg.estimate_finite_ring_gauss_sum`, `tqg.estimate_dlp_via_gauss_sums`, `tqg.estimate_modular_factorial_gauss`, `tqg.analyze_gauss_sums`, `tqg.build_structured_lattices_subroutine`, `tqg.estimate_structured_lattices`, `tqg.estimate_cyclotomic_short_generator_svp`, `tqg.estimate_stickelberger_ideal_svp`, `tqg.estimate_phs_number_field_ideal_svp`, `tqg.estimate_module_lattice_svp`, `tqg.analyze_structured_lattices`, `tqg.build_linear_systems_subroutine`, `tqg.estimate_linear_systems`, `tqg.estimate_moore_penrose_least_squares`, `tqg.estimate_bilinear_linear_overlap`, `tqg.estimate_preconditioned_linear_system`, `tqg.estimate_dqc1_resolvent_trace`, `tqg.analyze_linear_systems`, `tqg.build_linear_differential_equations_subroutine`, `tqg.estimate_linear_differential_equations`, `tqg.estimate_coupled_harmonic_oscillators`, `tqg.estimate_hyperbolic_wave_equation`, `tqg.estimate_preconditioned_fem_pde`, `tqg.estimate_dqc1_ode_propagator_trace`, `tqg.analyze_linear_differential_equations`, `tqg.build_nonlinear_differential_equations_subroutine`, `tqg.estimate_nonlinear_differential_equations`, `tqg.estimate_nonlinear_schrodinger_mean_field`, `tqg.estimate_vlasov_plasma_equation`, `tqg.estimate_stochastic_sde_mlmc`, `tqg.estimate_turbulent_reacting_pdf`, `tqg.estimate_black_scholes_ite`, `tqg.estimate_dqc1_carleman_trace`, `tqg.analyze_nonlinear_differential_equations`, `tqg.build_spectral_sums_subroutine`, `tqg.estimate_spectral_sums`, `tqg.estimate_log_determinant`, `tqg.estimate_trace_inverse`, `tqg.estimate_von_neumann_entropy`, `tqg.estimate_schatten_spectral_sum`, `tqg.estimate_spanning_tree_count`, `tqg.estimate_triangle_count_trace`, `tqg.estimate_dqc1_spectral_trace`, `tqg.analyze_spectral_sums`, `tqg.build_decoded_quantum_interferometry_subroutine`, `tqg.estimate_decoded_quantum_interferometry`, `tqg.solve_dqi_max_xorsat`, `tqg.estimate_dqi_polynomial_intersection`, `tqg.estimate_dqi_soft_decoded_opi`, `tqg.estimate_dqi_ldpc_belief_propagation`, `tqg.estimate_dqi_hermitian_ag_hopi`, `tqg.estimate_dqi_maxcut_cycle`, `tqg.estimate_hamiltonian_dqi_gibbs`, `tqg.analyze_decoded_quantum_interferometry`, `tqg.build_quantum_approximate_optimization_subroutine`, `tqg.estimate_quantum_approximate_optimization`, `tqg.solve_qaoa_maxcut`, `tqg.solve_qaoa_max_e3lin2`, `tqg.solve_qaoa_labs`, `tqg.solve_qaoa_boolean_ksat`, `tqg.solve_qaoa_high_girth_maxcut`, `tqg.solve_qaoa_sherrington_kirkpatrick`, `tqg.analyze_quantum_approximate_optimization`), content-addressed compilation caching (`use_cache=True`), `tqg bench` Pareto frontier benchmarking, SVG resource cards, and a standards-compliant **Model Context Protocol (MCP) Server** (`tqg-mcp` / `tqg mcp --transport stdio|http`) exposing **98 tools, 33 resources, and 31 guided prompts**.
- **True Subroutine Composability, Symbolic IR & Amplitude Amplification**: Every compiled algorithm is a `CompiledSubroutine` supporting non-linear `SymPy` symbolic parameter binding (`.bind_parameters()`), exact parameter-shift gradients, `AncillaPool` workspace wire recycling, coherent **Oblivious Amplitude Amplification** (`.amplify()`) and **Fixed-Point Amplitude Amplification** (`.amplify_fixed_point()`), `.compose_into()`, `.controlled()`, `.inverse()`, and `.power()`.
- **Multi-SDK Engines, Bidirectional Bridges & QIR Export**: Native synthesis engines across **Qiskit**, **Cirq**, **PennyLane**, and **Qrisp**, plus **Amazon Braket** & **Quantinuum TKET** plugins, round-trip **OpenQASM 2.0 / 3.0** ingestion (`openqasm3_to_ir`), and **LLVM QIR (`.ll`)** export.
- **10 Hamiltonian Simulation Synthesis Strategies & Fault-Tolerant QRE**:
  1. `lie_trotter` — 1st-order product formula with algebraic commutator error-bound step sizing.
  2. `suzuki_trotter` — Arbitrary even-order ($2k$) recursive symmetric Suzuki-Trotter.
  3. `commuting_trotter` — Graph-coloring mutually commuting Pauli clique decomposition + Suzuki splitting.
  4. `qdrift` — Campbell (2019) randomized stochastic drift compiler (single trajectory or channel ensemble).
  5. `lcu_taylor` — Truncated Taylor series via Möttönen / Householder `PREP` and Unary-Iteration / Multiplexed `SELECT`.
  6. `qubitization_qsp` — Involutory Hermitian block-encoding $U_H$, Szegedy walk $W = (\Pi_0 \otimes I)U_H$, and binary Jacobi-Anger QSP.
  7. `gqsp` — **Single-Ancilla Generalized Quantum Signal Processing** (Motlagh & Wiebe 2024) achieving $>99.9\%$ single-shot success probability.
  8. `interaction_picture` — Rotating-frame splitting $H = H_0 + V$ for stiff Hamiltonians.
  9. `time_dependent` — Midpoint, Riemann, Gauss-Legendre, and symbolic pulse quadratures for $H(t)$.
  10. `exact_matrix` — Exact Padé matrix exponential synthesis (plus `compilation_mode="resource_only"` scaling analytically to **10,000+ logical qubits**).
- **High-Performance Simulators, Hardware Modalities & Error Mitigation**: Built-in **MPS Tensor-Network** (30–60+ qubits), **Aaronson–Gottesman Stabilizer** (100+ qubits), and **Sparse Pauli Propagation** simulators; **Trapped-Ion ($R_{XX}$)** and **Neutral-Atom (`CCZ` + shuttling)** compilers; calibrated QPU snapshots; async `HardwareJobHandle` persistence; and global/local ZNE, Pauli twirling, XY4/CPMG dynamical decoupling, PEC, and readout confusion-matrix mitigation.
- **Domain Importers & Declarative Subroutine DAGs**: **FCIDUMP** chemistry parser, **Jordan-Wigner / Parity / Bravyi-Kitaev** mappings with automatic **$Z_2$ symmetry tapering**, 2D Square/Honeycomb/Kagome lattices, binary & Gray-code **Bose-Hubbard**, **QUBO** importers, and multi-subroutine YAML `SubroutineDAG` pipelines (`tqg workflow`).
- **Multi-Representation Hamiltonians**: Native `PauliHamiltonian`, `FermionicHamiltonian` (Jordan-Wigner mapping), `TimeDependentHamiltonian`, dense matrices, Qiskit `SparsePauliOp`, Cirq `PauliSum`, and built-in physics/chemistry generators (`transverse_field_ising`, `heisenberg_xyz`, `h2_molecular_hamiltonian`).
- **Declarative Launch Files & CLI (`tqg`)**: Configure language, parameters, hyperparameters, compiler topology/basis gates, noise models, and hardware backends in YAML/JSON or Python dataclasses.

---

## Project Structure

```text
quantum_garage/
├── pyproject.toml                       # Package metadata, optional SDK extras, `tqg` CLI entrypoint
├── requirements.txt                     # Pinned reproducible environment dependencies
├── configs/                             # Declarative YAML launch configurations
│   ├── tfim_suzuki_qiskit.yaml
│   ├── h2_molecular_cirq.yaml
│   ├── heisenberg_qsp_block_encoding.yaml
│   ├── h2_ground_state_qsvt.yaml
│   ├── tfim_thermal_gibbs_cirq.yaml
│   ├── tfim_otoc_scrambling_qiskit.yaml
│   ├── heisenberg_loschmidt_echo_cirq.yaml
│   ├── trefoil_jones_dqc1_qiskit.yaml
│   ├── figure_eight_plat_jones_cirq.yaml
│   ├── poincare_sphere_wrt_surgery_qiskit.yaml
│   ├── lens_space_turaev_viro_heegaard_cirq.yaml
│   ├── ising_complex_iqp_cirq.yaml
│   ├── tfim_quantum_partition_qiskit.yaml
│   ├── knill_laflamme_qwgt_cirq.yaml
│   ├── hamming_macwilliams_qiskit.yaml
│   ├── janzing_wocjan_matrix_powers_qiskit.yaml
│   ├── hypercube_walk_matrix_powers_cirq.yaml
│   ├── janzing_wocjan_string_rewriting_qiskit.yaml
│   ├── thue_brickwork_string_rewriting_cirq.yaml
│   ├── shepherd_bremner_iqp_cirq.yaml
│   ├── aaronson_arkhipov_boson_sampling_qiskit.yaml
│   ├── kedlaya_hyperelliptic_zeta_qiskit.yaml
│   ├── frobenius_curve_zeta_cirq.yaml
│   ├── symmetric_group_young_yamanouchi_qiskit.yaml
│   ├── spinor_majorana_so4_cirq.yaml
│   ├── clz_slwe_gram_schmidt_filter_qiskit.yaml
│   ├── clz_sis_infty_duality_cirq.yaml
│   ├── resistor_cube_fourier_qiskit.yaml
│   ├── series_parallel_kron_cirq.yaml
│   ├── shor_discrete_log_mod7_qiskit.yaml
│   ├── discrete_log_dyadic_cirq.yaml
│   ├── shor_factoring_15_qiskit.yaml
│   ├── factoring_involution_15_cirq.yaml
│   ├── hallgren_pell_d13_qiskit.yaml
│   ├── pell_richaud_degert_d17_cirq.yaml
│   ├── hallgren_principal_ideal_d13_qiskit.yaml
│   ├── principal_ideal_dyadic_d17_cirq.yaml
│   ├── hallgren_unit_group_d13_qiskit.yaml
│   ├── unit_group_dyadic_d17_cirq.yaml
│   ├── vandam_seroussi_gauss_f5_qiskit.yaml
│   └── gauss_sums_dyadic_gf8_cirq.yaml
├── docs/
│   ├── architecture.md                  # TQG architectural design & extensibility guide
│   ├── theoretical_foundations.md       # Synthesis of Zoo entries, cited papers, Classiq, PennyLane, Qrisp
│   └── manuals/
│       ├── hamiltonian_simulation_cirq.md                 # Direct manual for using subroutines in Cirq
│       ├── hamiltonian_simulation_qiskit.md               # Reference manual for Qiskit tuning & hardware execution
│       ├── eigenstates_and_thermal_states.md              # Manual for Eigenstates, Gibbs Thermal & Steady States
│       ├── quantum_chaos_and_dynamical_correlations.md    # Manual for OTOCs, Loschmidt Echoes, DQC1 & LDOS
│       ├── knot_invariants.md                             # Manual for Jones, HOMFLY-PT, Tutte/Potts & Khovanov Homology
│       ├── three_manifold_invariants.md                   # Manual for Turaev-Viro, WRT, Heegaard, Surgery & Mapping Tori
│       ├── partition_functions.md                         # Manual for Gibbs, Ising/IQP, Potts/Tutte, MCMC/QAE & Gauss Sums
│       ├── weight_enumerators.md                          # Manual for QWGTs, MacWilliams Duals, Cyclic Gauss Sums & QEC Spectra
│       ├── matrix_powers.md                               # Manual for PromiseBQP Matrix Powers, Chebyshev-QSVT, Mixing & DQC1 Traces
│       ├── string_rewriting.md                            # Manual for PromiseBQP String Rewriting, Semi-Thue Clocks, Walks & CFGs
│       ├── probabilistic_sampling.md                      # Manual for IQP/X-Programs, BosonSampling, RCS/XEB, Forrelation & Log-Concave
│       ├── zeta_functions.md                              # Manual for Kedlaya Curve Zeta, Frobenius, Gauss/Jacobi Sums & Riemann Zeta
│       ├── group_representations.md                       # Manual for S_n/A_n/Lie Irreps, Schur, Spinors & Kronecker/Plethysm Multiplicities
│       ├── lattice_filtering.md                           # Manual for CLZ22 S|LWE>/C|LWE> Filtering, SIS^infty QFT Duality, EDCP & BDD
│       ├── electrical_resistance.md                       # Manual for Wang Quantum Walks, Ito-Jeffery Span Programs, QSVT & Hypercubes
│       ├── discrete_log.md                                # Manual for Shor Modular DLP, ECDLP, Ekera Short-DLP & Semigroup DLP
│       ├── factoring.md                                   # Manual for Shor Order-Finding, Ekera-Hastad RSA, Safe Semiprimes, Regev & GEECM
│       ├── pells_equation.md                              # Manual for Hallgren Irrational-Period HSP, Schmidt Low-Qubit Regulator, PIP & Factoring-via-Pell
│       ├── principal_ideal.md                             # Manual for Hallgren Bivariate PIP, Schmidt Reduced-Form PIP, Biasse-Song S-Unit & Cyclotomic SPIP
│       ├── class_group.md                                 # Manual for Hallgren Class Group HSP, Biasse-Song S-Unit SNF & Gauss Forms
│       ├── gauss_sums.md                                  # Manual for van Dam-Seroussi Gauss Sums, Finite Rings, Potts ICCC & Tal Factorials
│       ├── structured_lattices.md                         # Manual for CDPR16/CDW21 Cyclotomic Ideal-SVP, Stickelberger, Twisted-PHS & Modules
│       ├── linear_systems.md                              # Manual for HHL, VTAA, CKS Chebyshev, QSVT Moore-Penrose, Costa Adiabatic & SPAI
│       ├── linear_differential_equations.md               # Manual for Berry/BCOW Taylor ODEs, Low-Su LCHS, Babbush Oscillators, Wave & FEM PDEs
│       ├── nonlinear_differential_equations.md            # Manual for Carleman/Krovi ODEs, NLSE BBGKY, Vlasov Plasma, SDE MLMC & Garman ITE
│       ├── spectral_sums.md                               # Manual for GLM QPE Spectral Sampling, Luongo-Shao QSVT+QAE, Log-Det & Kirchhoff Trees
│       ├── decoded_quantum_interferometry.md              # Manual for JSW DQI Max-XORSAT/OPI, Soft KV Decoders, Hermitian AG-HOPI & HDQI
│       └── quantum_approximate_optimization.md            # Manual for Farhi QAOA, Max-E3LIN2, Shaydulin LABS, High-Girth 3-Reg & Spin-Boson SK
├── examples/
│   ├── 01_qiskit_subroutine_tuning.py   # Comparing synthesis methods, controls, and noisy simulation
│   ├── 02_cirq_interoperability.py      # Consuming the Qiskit subroutine as a Cirq Circuit & Gate
│   ├── 03_h2_and_thermal_subroutine.py  # H2 dynamics & Thermal Operator Fourier Transform subroutine
│   ├── 04_eigenstates_and_thermal_states.py # Ground/excited eigenstates & Gibbs thermal states across SDKs
│   ├── 05_quantum_chaos_and_otocs.py    # DQC1 OTOCs, Loschmidt echoes & 60-qubit 1D brickwork window propagation
│   ├── 06_knot_invariants_and_khovanov.py # Plat/trace Jones, SU(3) HOMFLY-PT, D(S_3) & Khovanov Homology
│   ├── 07_three_manifold_invariants.py  # Poincaré Sphere WRT, Genus-2 Heegaard TV, Lens equivalence & DQC1 Mapping Torus
│   ├── 08_partition_functions.py        # Complex Ising IQP, Gibbs GQSP, Chebyshev QAE, Gauss-sum Potts & QWGTs
│   ├── 09_weight_enumerators.py         # BQP QWGTs, MacWilliams duals, cyclic Gauss sums & [[5,1,3]] QEC Bell test
│   ├── 10_matrix_powers.py              # PromiseBQP matrix powers, Feynman clock, O(sqrt(m)) Chebyshev & DQC1 traces
│   ├── 11_string_rewriting.py           # PromiseBQP string rewriting, QPE trajectory, Semi-Thue clock & CFG CYK
│   ├── 12_probabilistic_sampling.py     # Shepherd-Bremner IQP, BosonSampling, RCS XEB, Forrelation & Log-Concave Z_f
│   ├── 13_zeta_functions.py             # Kedlaya Jacobian HSP, Frobenius Cohomology, Fermat Gauss/Jacobi & Riemann Zeta
│   ├── 14_group_representations.py      # Young-Yamanouchi, Beals QFT, SU(3)/Spin(4) Irreps & Kronecker/Plethysm GPE
│   ├── 15_lattice_filtering.py          # CLZ22 S|LWE> Filtering, Binary F_3-SIS, Regev/Aharonov-Ta-Shma BDD & QRE
│   ├── 16_electrical_resistance.py      # 3D Resistor Cube Q_3, Wheatstone Walk/QSVT, Ito-Jeffery Span Program & QRE
│   ├── 17_discrete_log.py               # Shor Modular DLP, ECDLP, Ekera Short-DLP, Semigroup DLP & NIST P-256 QRE
│   ├── 18_factoring.py                  # Shor Order-Finding, Ekera-Hastad RSA, Grosshans Safe Semiprime, Regev & RSA-2048 QRE
│   ├── 19_pells_equation.py             # Hallgren Irrational-Period HSP, Schmidt Low-Qubit Regulator, PIP, Factoring-via-Pell & QRE
│   └── 20_principal_ideal.py            # Hallgren Bivariate PIP, Schmidt Reduced-Form PIP, Biasse-Song S-Unit, Cyclotomic SPIP & QRE
├── crates/
│   └── tqg_core/                        # Zero-dependency multithreaded Rust acceleration kernel (`cdylib`)
├── src/tqg/
│   ├── config.py                        # TQGConfig, LanguageConfig, CompilationConfig, PlatformConfig, NoiseConfig
│   ├── cli.py                           # `tqg` command-line interface (list, info, launch, export, verify, qec, pulse, ...)
│   ├── native_accel.py                  # Zero-copy `ctypes` / NumPy bridge to `tqg_core` with pure-Python fallback
│   ├── autograd.py                      # End-to-end O(G) Adjoint, Parameter-Shift, SPSA, QNG/Adam & Torch/JAX bridge
│   ├── pulse_control.py                 # `PULSE_SCHEDULE` lowering, Virtual-Z, DRAG, OpenQASM 3 `defcal` & GRAPE control
│   ├── telemetry.py                     # Live QPU calibration ingestion, noise-aware subgraph routing & drift manager
│   ├── core/                            # Operators, QuantumIRCircuit, QuantumSubroutine, CompiledSubroutine
│   ├── bridges/                         # Phase-exact Qiskit <-> QuantumIR <-> Cirq / OpenQASM 2 & 3 bridge
│   ├── languages/                       # Qiskit & Cirq plugins + PennyLane / Qrisp extension hooks
│   ├── execution/                       # Unified ExecutionEngine & ExecutionResult
│   ├── zoo/                             # Complete 85-algorithm Quantum Algorithm Zoo catalog
│   └── algorithms/                      # Categorized Zoo subroutine implementations
└── tests/                               # Comprehensive verification & cross-language equivalence suite
```

---

## Installation & Setup

Create and activate a Python $\ge 3.10$ virtual environment, then install **The Quantum Garage** in editable mode:

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"

# Linux / macOS
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Optional SDK extras:
- `pip install -e ".[cirq]"` — Google Cirq interoperability & simulator support
- `pip install -e ".[ibm]"` — Real QPU execution via `qiskit-ibm-runtime`
- `pip install -e ".[pennylane]"` / `pip install -e ".[qrisp]"` — Additional language plugin dependencies

---

## Quickstart

### 1. Python API (Qiskit & Cirq in 10 Lines)

```python
import cirq
import tqg

# Compile a 4th-order commuting-clique Suzuki-Trotter subroutine for a 3-qubit Heisenberg chain
sub = tqg.compile_subroutine({
    "name": "heisenberg_evol",
    "parameters": {
        "hamiltonian": tqg.heisenberg_xyz(3, jx=1.0, jy=0.8, jz=1.2, hz=0.3),
        "evolution_time": 0.75,
    },
    "hyperparameters": {"method": "commuting_trotter", "suzuki_order": 4, "error_budget": 1e-5},
})

# Use as a Qiskit circuit/gate OR directly as a composable Cirq gate!
qiskit_qc = sub.to_qiskit_circuit()
cirq_qubits = cirq.LineQubit.range(3)
cirq_circuit = cirq.Circuit(sub.to_cirq_gate().on(*cirq_qubits))

# Prepare H2 ground state, TFIM Gibbs thermal state, & DQC1 infinite-temperature scrambling OTOC
gs_res = tqg.prepare_eigenstate(tqg.h2_molecular_hamiltonian("2qubit"), method="qsvt_chebyshev", amplify=True)
gibbs_res = tqg.prepare_thermal_state(tqg.transverse_field_ising(2), beta=1.25, method="qite", target_language="cirq")
otoc_res = tqg.estimate_otoc(tqg.transverse_field_ising(3, h_field=0.8), time=0.9, operator_w="Z0", operator_v="X2")
jones_res = tqg.estimate_jones_polynomial("figure_eight", closure="plat", root_of_unity_k=5, target_language="cirq")
tv_res = tqg.estimate_turaev_viro_invariant("poincare_sphere", root_of_unity_r=5, normalization="s3")
pf_res = tqg.estimate_ising_partition_function("k4_spin_glass", imaginary_beta=0.65, target_language="cirq")
we_res = tqg.estimate_qwgt("knill_laflamme_bqp_4", x_var=4.0, y_var=3.0, target_language="cirq")
mp_res = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0, target_language="cirq")
```

### 2. Declarative CLI (`tqg`)

```bash
# List implemented subroutines or all 85 Quantum Algorithm Zoo entries
tqg list --implemented
tqg list --languages
tqg info simulating_quantum_hamiltonian_dynamics
tqg info preparing_eigenstates_and_thermal_states
tqg info quantum_chaos_and_dynamical_correlations
tqg info knot_invariants
tqg info three_manifold_invariants
tqg info partition_functions
tqg info weight_enumerators
tqg info matrix_powers
tqg info string_rewriting
tqg info probabilistic_sampling
tqg info zeta_functions
tqg info group_representations
tqg info lattice_filtering
tqg info electrical_resistance
tqg info discrete_log
tqg info factoring
tqg info pells_equation
tqg info principal_ideal
tqg info unit_group
tqg info class_group
tqg info gauss_sums
tqg info structured_lattices
tqg info linear_systems
tqg info linear_differential_equations
tqg info nonlinear_differential_equations
tqg info spectral_sums
tqg info decoded_quantum_interferometry
tqg info quantum_approximate_optimization

# Launch declarative YAML configurations on Qiskit or Cirq
tqg launch configs/tfim_suzuki_qiskit.yaml
tqg launch configs/h2_ground_state_qsvt.yaml
tqg launch configs/tfim_thermal_gibbs_cirq.yaml
tqg launch configs/tfim_otoc_scrambling_qiskit.yaml
tqg launch configs/trefoil_jones_dqc1_qiskit.yaml
tqg launch configs/figure_eight_plat_jones_cirq.yaml
tqg launch configs/poincare_sphere_wrt_surgery_qiskit.yaml
tqg launch configs/lens_space_turaev_viro_heegaard_cirq.yaml
tqg launch configs/ising_complex_iqp_cirq.yaml
tqg launch configs/tfim_quantum_partition_qiskit.yaml
tqg launch configs/knill_laflamme_qwgt_cirq.yaml
tqg launch configs/hamming_macwilliams_qiskit.yaml
tqg launch configs/janzing_wocjan_matrix_powers_qiskit.yaml
tqg launch configs/hypercube_walk_matrix_powers_cirq.yaml
tqg launch configs/janzing_wocjan_string_rewriting_qiskit.yaml
tqg launch configs/thue_brickwork_string_rewriting_cirq.yaml
tqg launch configs/shepherd_bremner_iqp_cirq.yaml
tqg launch configs/aaronson_arkhipov_boson_sampling_qiskit.yaml
tqg launch configs/kedlaya_hyperelliptic_zeta_qiskit.yaml
tqg launch configs/frobenius_curve_zeta_cirq.yaml
tqg launch configs/symmetric_group_young_yamanouchi_qiskit.yaml
tqg launch configs/spinor_majorana_so4_cirq.yaml
tqg launch configs/clz_slwe_gram_schmidt_filter_qiskit.yaml
tqg launch configs/clz_sis_infty_duality_cirq.yaml
tqg launch configs/resistor_cube_fourier_qiskit.yaml
tqg launch configs/series_parallel_kron_cirq.yaml
tqg launch configs/shor_discrete_log_mod7_qiskit.yaml
tqg launch configs/discrete_log_dyadic_cirq.yaml
tqg launch configs/shor_factoring_15_qiskit.yaml
tqg launch configs/factoring_involution_15_cirq.yaml
tqg launch configs/hallgren_pell_d13_qiskit.yaml
tqg launch configs/pell_richaud_degert_d17_cirq.yaml
tqg launch configs/hallgren_principal_ideal_d13_qiskit.yaml
tqg launch configs/principal_ideal_dyadic_d17_cirq.yaml
tqg launch configs/hallgren_unit_group_d13_qiskit.yaml
tqg launch configs/unit_group_dyadic_d17_cirq.yaml

# Run Pareto frontier benchmarks across dynamics, eigenstate, thermal, OTOC, knot, 3-manifold, partition-function, weight-enumerator, matrix-power, or string-rewriting synthesis methods
tqg bench --algorithm thermal_state_preparation --model h2 --beta 1.5
tqg bench --algorithm otoc --model tfim --qubits 2 --time 0.8
tqg bench --algorithm knot_invariants
tqg bench --algorithm three_manifold_invariants
tqg bench --algorithm partition_functions
tqg bench --algorithm weight_enumerators
tqg bench --algorithm matrix_powers
tqg bench --algorithm string_rewriting
tqg bench --algorithm probabilistic_sampling
tqg bench --algorithm zeta_functions
tqg bench --algorithm group_representations
tqg bench --algorithm lattice_filtering
tqg bench --algorithm electrical_resistance
tqg bench --algorithm discrete_log
tqg bench --algorithm factoring
tqg bench --algorithm pells_equation
tqg bench --algorithm principal_ideal
tqg bench --algorithm unit_group
tqg bench --algorithm class_group
tqg bench --algorithm gauss_sums
tqg bench --algorithm structured_lattices
tqg bench --algorithm linear_systems
tqg bench --algorithm linear_differential_equations
tqg bench --algorithm nonlinear_differential_equations
tqg bench --algorithm spectral_sums
tqg bench --algorithm decoded_quantum_interferometry
tqg bench --algorithm quantum_approximate_optimization

# Export compiled subroutine to OpenQASM 2.0 / 3.0
tqg export configs/tfim_suzuki_qiskit.yaml --format openqasm2
```

### 3. Model Context Protocol (MCP) Server (`tqg-mcp`)

Start TQG as an MCP `stdio` server (`tqg-mcp` or `tqg mcp`) or register it in your MCP client configuration:

```json
{
  "mcpServers": {
    "the-quantum-garage": {
      "command": "tqg-mcp",
      "args": []
    }
  }
}
```

Exposed MCP tools (98): `list_zoo_algorithms`, `get_algorithm_info`, `list_languages`, `analyze_hamiltonian`, `compile_hamiltonian_subroutine`, `simulate_hamiltonian`, `compile_eigenstate_or_thermal_subroutine`, `prepare_eigenstate_or_thermal_state`, `analyze_quantum_chaos`, `compile_quantum_chaos_subroutine`, `estimate_quantum_chaos_or_correlator`, `analyze_knot_invariants`, `compile_knot_invariant_subroutine`, `estimate_knot_invariant`, `analyze_three_manifold`, `compile_three_manifold_subroutine`, `estimate_three_manifold_invariant`, `analyze_partition_function`, `compile_partition_function_subroutine`, `estimate_partition_function`, `analyze_weight_enumerator`, `compile_weight_enumerator_subroutine`, `estimate_weight_enumerator`, `analyze_matrix_powers`, `compile_matrix_powers_subroutine`, `estimate_matrix_power`, `analyze_string_rewriting`, `compile_string_rewriting_subroutine`, `estimate_string_rewriting`, `analyze_probabilistic_sampling`, `compile_probabilistic_sampling_subroutine`, `estimate_probabilistic_sampling`, `analyze_zeta_function`, `compile_zeta_function_subroutine`, `estimate_zeta_function`, `analyze_group_representation`, `compile_group_representation_subroutine`, `estimate_group_representation`, `analyze_lattice_filtering`, `compile_lattice_filtering_subroutine`, `estimate_lattice_filtering`, `analyze_electrical_resistance`, `compile_electrical_resistance_subroutine`, `estimate_electrical_resistance`, `analyze_discrete_log`, `compile_discrete_log_subroutine`, `estimate_discrete_log`, `analyze_factoring`, `compile_factoring_subroutine`, `estimate_factoring`, `analyze_pells_equation`, `compile_pells_equation_subroutine`, `estimate_pells_equation`, `analyze_principal_ideal`, `compile_principal_ideal_subroutine`, `estimate_principal_ideal`, `analyze_unit_group`, `compile_unit_group_subroutine`, `estimate_unit_group`, `analyze_class_group`, `compile_class_group_subroutine`, `estimate_class_group`, `analyze_gauss_sums`, `compile_gauss_sums_subroutine`, `estimate_gauss_sums`, `analyze_structured_lattices`, `compile_structured_lattices_subroutine`, `estimate_structured_lattices`, `analyze_linear_systems`, `compile_linear_systems_subroutine`, `estimate_linear_systems`, `analyze_linear_differential_equations`, `compile_linear_differential_equations_subroutine`, `estimate_linear_differential_equations`, `analyze_nonlinear_differential_equations`, `compile_nonlinear_differential_equations_subroutine`, `estimate_nonlinear_differential_equations`, `analyze_spectral_sums`, `compile_spectral_sums_subroutine`, `estimate_spectral_sums`, `analyze_decoded_quantum_interferometry`, `compile_decoded_quantum_interferometry_subroutine`, `estimate_decoded_quantum_interferometry`, `analyze_quantum_approximate_optimization`, `compile_quantum_approximate_optimization_subroutine`, `estimate_quantum_approximate_optimization`, `estimate_logical_resources`, `run_pareto_benchmark`, `render_subroutine_card`, `optimize_and_verify_circuit`, `compile_qec_and_decode`, `knit_or_teleport_multi_qpu`, `run_quantum_krylov`, `differentiate_and_optimize_subroutine`, `compile_and_synthesize_pulses`, `monitor_telemetry_and_recompile`, `benchmark_native_kernel`, and `simulate_non_qubit_paradigm`. Exposed MCP resources (33): `tqg://zoo/catalog`, `tqg://languages/status`, `tqg://manuals/cirq`, `tqg://manuals/qiskit`, `tqg://manuals/eigenstates_and_thermal_states`, `tqg://manuals/quantum_chaos_and_dynamical_correlations`, `tqg://manuals/knot_invariants`, `tqg://manuals/three_manifold_invariants`, `tqg://manuals/partition_functions`, `tqg://manuals/weight_enumerators`, `tqg://manuals/matrix_powers`, `tqg://manuals/string_rewriting`, `tqg://manuals/probabilistic_sampling`, `tqg://manuals/zeta_functions`, `tqg://manuals/group_representations`, `tqg://manuals/lattice_filtering`, `tqg://manuals/electrical_resistance`, `tqg://manuals/discrete_log`, `tqg://manuals/factoring`, `tqg://manuals/pells_equation`, `tqg://manuals/principal_ideal`, `tqg://manuals/unit_group`, `tqg://manuals/class_group`, `tqg://manuals/gauss_sums`, `tqg://manuals/structured_lattices`, `tqg://manuals/linear_systems`, `tqg://manuals/linear_differential_equations`, `tqg://manuals/nonlinear_differential_equations`, `tqg://manuals/spectral_sums`, `tqg://manuals/decoded_quantum_interferometry`, `tqg://manuals/quantum_approximate_optimization`, `tqg://runtime/native_core`, and `tqg://hardware/telemetry_snapshots`. Exposed MCP prompts (31): `design_hamiltonian_simulation`, `prepare_eigenstate_workflow`, `prepare_thermal_gibbs_workflow`, `probe_quantum_chaos_workflow`, `evaluate_knot_invariant_workflow`, `evaluate_three_manifold_workflow`, `evaluate_partition_function_workflow`, `evaluate_weight_enumerator_workflow`, `evaluate_matrix_powers_workflow`, `evaluate_string_rewriting_workflow`, `evaluate_probabilistic_sampling_workflow`, `evaluate_zeta_function_workflow`, `evaluate_group_representation_workflow`, `evaluate_lattice_filtering_workflow`, `evaluate_electrical_resistance_workflow`, `evaluate_discrete_log_workflow`, `evaluate_factoring_workflow`, `evaluate_pells_equation_workflow`, `evaluate_principal_ideal_workflow`, `evaluate_unit_group_workflow`, `evaluate_class_group_workflow`, `evaluate_gauss_sums_workflow`, `evaluate_structured_lattices_workflow`, `evaluate_linear_systems_workflow`, `evaluate_linear_differential_equations_workflow`, `evaluate_nonlinear_differential_equations_workflow`, `evaluate_spectral_sums_workflow`, `evaluate_decoded_quantum_interferometry_workflow`, `evaluate_quantum_approximate_optimization_workflow`, `optimize_variational_and_pulses_workflow`, and `qec_and_drift_aware_compilation_workflow`.

---

## Documentation & Manuals

- **[Quantum Approximate Optimization Manual](docs/manuals/quantum_approximate_optimization.md)** — Guide to Farhi–Goldstone–Gutmann `[242, 243]` MaxCut & `Max-E3LIN2` QAOA, Shaydulin et al. `[451]` `LABS` quartic sidelobe & Grover Minimum Finding, Boulebnane & Montanaro `[476]` random $k$-SAT, Basso et al. `[452]` & Farhi–Gutmann–Ranard–Villalonga `[531]` high-girth $3$-regular tree QAOA, Boulebnane et al. `[532]` spin-boson Sherrington–Kirkpatrick QAOA, Wecker et al. `[301]`, Farhi–Harrow `[302]`, and Yang et al. `[314]` Pontryagin bang-bang control.
- **[Optimization by Decoded Quantum Interferometry Manual](docs/manuals/decoded_quantum_interferometry.md)** — Guide to Jordan et al. `[453]` tridiagonal Krawtchouk/Jacobi semicircle DQI across Max-XORSAT, Reed–Solomon Optimal Polynomial Intersection (`OPI`), and sparse LDPC Belief Propagation, Chailloux & Tillich `[534, 548–551]` Koetter–Vardy soft decoders, Gu & Jordan `[547]` Hermitian AG `HOPI`, Parekh `[545]` MaxCut cycle-space analysis, and Schmidhuber et al. `[546]` Hamiltonian Pauli Gibbs DQI.
- **[Estimating Determinants and Other Spectral Sums Manual](docs/manuals/spectral_sums.md)** — Guide to Giovannetti–Lloyd–Maccone `[528]` maximally mixed QPE spectral sampling, Luongo & Shao `[527]` QSVT Chebyshev & purified QAE spectral sums ($\ln\det(A)$, $\mathrm{Tr}(A^{-1})$, Von Neumann entropy $H_{\mathrm{vN}}(\rho)$, Schatten $p$-norms $\|B\|_p$, Kirchhoff spanning trees $\tau(G)$ & triangle counts), shifted Mercator LCU, Schwinger–Frullani heat kernels, and Jordan–Wielandt singular-value QSVT.
- **[Solving Nonlinear Differential Equations Manual](docs/manuals/nonlinear_differential_equations.md)** — Guide to Liu et al. `[426]` Carleman Euler QLSA, Krovi `[441]` log-norm Carleman Taylor QLSA, Liu et al. `[434]` reaction–diffusion LCHS, Lloyd et al. `[427]` Gross–Pitaevskii / NLSE BBGKY mean-field, Leyton–Osborne `[411]`, Engel et al. `[417]` Vlasov plasma, An et al. `[443, 447, 448, 450]` SDE MLMC QAE, Xu et al. `[444, 445]` turbulent PDF QAE, and Gonzalez-Conde et al. `[449]` Black–Scholes Garman ITE.
- **[Solving Linear Differential Equations Manual](docs/manuals/linear_differential_equations.md)** — Guide to Berry `[156]` multistep history QLSA, Berry–Childs–Ostrander–Wang `[410]` truncated Taylor QLSA, Low & Su `[459]` QEP / LCHS, Babbush et al. `[440]` coupled harmonic oscillators, Costa et al. `[369]` wave PDE, Childs–Liu `[416, 442]` spectral PDEs, Clader–Montanaro `[249, 296]` FEM, compressed Gaussian/shadow ODEs `[512, 513, 514]`, and Linden et al. `[446]` $\mathsf{DQC1}$ heat traces.
- **[Linear Systems Manual](docs/manuals/linear_systems.md)** — Guide to Harrow–Hassidim–Lloyd `[104]` signed QPE inversion, Ambainis `[138]` VTAA, Childs–Kothari–Somma `[263]` Chebyshev LCU, Gilyén–Su–Low–Wiebe `[433]` QSVT Moore–Penrose least squares, Costa et al. `[494]` optimal $\mathcal{O}(\kappa\log(1/\epsilon))$ discrete-adiabatic solver, Clader `[249]` SPAI preconditioning, Wossnig `[402]` dense Frobenius QSVE, and Ta-Shma `[220]` $\mathsf{BQL}$ traces.
- **[Algebraically Structured Lattice Problems Manual](docs/manuals/structured_lattices.md)** — Guide to Cramer–Ducas–Peikert–Regev `[596]` cyclotomic short-generator HSP & Babai CVP, Cramer–Ducas–Wesolowski `[597]` + Ducas–Plançon–Wesolowski `[599]` Stickelberger class-relation Ideal-SVP, Biasse & Song `[329]` $S$-unit HSP, Pellet-Mary–Hanrot–Stehlé `[598]` & Bernard–Roux-Langlois `[600]` Twisted-PHS QPE, and rank-$k$ module lattices.
- **[Gauss Sums Manual](docs/manuals/gauss_sums.md)** — Guide to van Dam & Seroussi's `[90]` $\mathrm{poly}(\log q, 1/\epsilon)$ finite-field, non-cyclic $\mathbb{F}_{2^r}$ trace-dual, and finite-ring unit Gauss sums, $\mathrm{DLP} \le_P \mathrm{GaussSum}$, Geraci & Lidar's `[47]` $\mathrm{ICCC}_\varepsilon$ Potts partition functions, Tal's `[620, 621]` sub-$\sqrt{p}$ cyclotomic Jacobi modular factorials, and dyadic circuits.
- **[Class Group Manual](docs/manuals/class_group.md)** — Guide to Hallgren's `[50]` constant-degree Abelian HSP, Biasse & Song's `[329]` arbitrary-degree $\mathrm{poly}(d, \log|\Delta_K|)$ $S$-unit valuation-matrix SNF HSP, Schmidt & Vollmer's `[116]` coarse Voronoï HSP, Gauss binary quadratic form composition QPE, non-cyclic dual-character HSP, and dyadic circuits.
- **[Unit Group Manual](docs/manuals/unit_group.md)** — Guide to Hallgren's `[50]` constant-degree irrational period-lattice HSP, Schmidt & Vollmer's `[116]` coarse Voronoï HSP, Eisenträger–Hallgren–Kitaev–Song's `[213]` $\mathrm{poly}(d, \log|\Delta_K|)$ arbitrary-degree Strided-Gaussian HSP, Biasse & Song's `[329]` $S$-unit valuation kernel, cyclotomic circular units, torsion $\mu(K)$ QPE, and dyadic circuits.
- **[Principal Ideal Manual](docs/manuals/principal_ideal.md)** — Guide to Hallgren's `[49]` $\mathrm{poly}(n)$ bivariate Principal Ideal HSP, Schmidt's `[131]` low-qubit reduced-form PIP, Biasse & Song's `[329]` arbitrary-degree $S$-unit lattice HNF solver, Cramer–Ducas–Peikert–Regev cyclotomic short-generator Babai CVP, $\mathrm{Factoring} \le_P \mathrm{Pell} \le_P \mathrm{PIP}$, and dyadic circuits.
- **[Pell's Equation Manual](docs/manuals/pells_equation.md)** — Guide to Hallgren's `[49]` $\mathrm{poly}(n)$ irrational-period Abelian HSP QFT over Shanks' infrastructure, Schmidt's `[131]` low-qubit regulator HSP, Principal Ideal / Buchmann–Williams DLP `[49, 329]`, factoring-to-Pell midpoint reductions, negative Pell QPE `[50, 116]`, and Richaud–Degert dyadic circuits.
- **[Factoring Manual](docs/manuals/factoring.md)** — Guide to Shor's `[82, 125]` $\widetilde{\mathcal{O}}(n^3)$ order-finding QFT & Kitaev character QPE, Ekerå–Håstad / Gidney–Ekerå `[384, 431]` short-DLP RSA factoring, Grosshans et al. `[271]` safe semiprimes, Regev multidimensional Gaussian LLL lattice factoring, Grover-ECM `[366]`, and BBM `[386]` smooth sieves.
- **[Discrete-log Manual](docs/manuals/discrete_log.md)** — Guide to Shor's `[82]` $\mathrm{poly}(n)$ modular DLP & Kitaev character QPE, Proos–Zalka / Roetteler et al. `[109, 432]` ECDLP, Ekerå's `[385]` short-exponent 2D lattice CVP, Childs–Ivanyos / Banin–Tsaban `[203, 204]` semigroup DLP, Boneh–Lipton `[14]` hidden linear HSP, and zero-Toffoli dyadic lifting.
- **[Electrical Resistance Manual](docs/manuals/electrical_resistance.md)** — Guide to Wang's $\mathrm{poly}(\log n, d, c, 1/\phi, 1/\epsilon)$ quantum walks, Ito & Jeffery's weighted adjacency-oracle span programs, HHL & Chebyshev-QSVT sparse Laplacian solvers, Thomson flow tomography, zero-Toffoli Walsh–Hadamard hypercubes, Kron reducers, and $\mathsf{DQC1}$ Foster traces.
- **[Lattice Problems by Filtering Manual](docs/manuals/lattice_filtering.md)** — Guide to Chen–Liu–Zhandry $\mathsf{S|LWE\rangle}/\mathsf{C|LWE\rangle}$ Gram–Schmidt filtering, rank-deficient Arora–Ge polynomial filtering, $\mathrm{SIS}^\infty$ & binary $\mathbb{F}_3$-$\mathrm{SIS}$ primal–dual $\mathrm{QFT}_q^{\otimes m}$ reductions, $\mathrm{EDCP} \to \mathsf{S|LWE\rangle}$, and Regev / Aharonov–Ta-Shma BDD coset-overlap witnesses.
- **[Group Representations & Multiplicity Coefficients Manual](docs/manuals/group_representations.md)** — Guide to $S_n$ Young–Yamanouchi & Beals $\mathrm{QFT}_{S_n}$, $A_n$ Clifford splittings, $U(d)/SU(d)$ Schur & Gelfand–Tsetlin irreps, zero-Toffoli $\mathrm{Spin}(2m)$ Majorana networks, and Kronecker, Littlewood–Richardson, Kostka, Plethysm & Character-Row-Sum multiplicities.
- **[Zeta Functions Manual](docs/manuals/zeta_functions.md)** — Guide to Kedlaya's $\mathrm{poly}(\log p, r, g)$ Jacobian HSP & Fried cyclic resultants, zero-Toffoli Walsh–Pauli Frobenius cohomology, Fermat Gauss/Jacobi sums, Borwein Primon Riemann critical-line zeros, and Ihara–Bass Ramanujan graph walks.
- **[Probabilistic Sampling Manual](docs/manuals/probabilistic_sampling.md)** — Guide to Shepherd–Bremner IQP / X-program $\cos^2(\pi/8)$ matroid biases, Aaronson–Arkhipov symmetric-subspace BosonSampling & Ryser permanents, Brickwork RCS & Linear XEB, Aaronson–Ambainis Forrelation, and Childs et al. Log-Concave qsample & normalizing constants.
- **[String Rewriting Manual](docs/manuals/string_rewriting.md)** — Guide to $\mathsf{PromiseBQP}$-complete Janzing–Wocjan path differences $\Delta(m)$, zero-Toffoli three-string interferometers, uncontrolled QPE trajectories, Semi-Thue Feynman clocks, sparse random-walk mixing, CFGs/PDAs with CYK, and character-purified $\mathsf{DQC1}$ traces.
- **[Matrix Powers Manual](docs/manuals/matrix_powers.md)** — Guide to $\mathsf{PromiseBQP}$-complete Janzing–Wocjan sparse matrix elements, $\mathcal{O}(\sqrt{m \log(1/\epsilon)})$ Chebyshev-GQSP/QSVT walks, random-walk mixing differences, $\mathsf{DQC1}$ Schatten traces, and Jordan–Wielandt singular-value powers.
- **[Weight Enumerators Manual](docs/manuals/weight_enumerators.md)** — Guide to $\mathsf{BQP}$-complete & $\mathsf{DQC1}$ Knill–Laflamme QWGTs, MacWilliams dual Fourier transforms, Geraci–Van Bussel cyclotomic cyclic Gauss sums, graph cycle-Ising dualities, QAE / QPE weight spectra, and Shor–Laflamme & Rains Shadow QEC distance certification.
- **[Partition Functions Manual](docs/manuals/partition_functions.md)** — Guide to quantum Gibbs $Z(\beta)$ & Helmholtz free energy $F(\beta)$, $\mathsf{BQP}$-complete complex Ising/IQP & cluster spin models, $Q$-state Potts/Tutte, Szegedy quantum-walk MCMC, Chebyshev QAE, Arad–Landau tensor networks, cyclotomic Gauss-sum Potts, and QWGTs.
- **[Three-Manifold Invariants Manual](docs/manuals/three_manifold_invariants.md)** — Guide to Turaev–Viro & WRT invariants, Heegaard Lickorish splittings, Kirby-color surgery, $\mathsf{DQC1}$ mapping tori, Dijkgraaf–Witten gauge bundles, and 3-manifold Hodge cohomology.
- **[Knot Invariants & Khovanov Homology Manual](docs/manuals/knot_invariants.md)** — Guide to BQP plat & DQC1 trace Jones polynomials, $SU(N)$ HOMFLY-PT, planar Tutte/Potts, $D(G)$ quantum doubles, and pre-thermalized Khovanov Homology.
- **[Quantum Chaos & Dynamical Correlations Manual](docs/manuals/quantum_chaos_and_dynamical_correlations.md)** — Guide to DQC1 & thermally regulated OTOCs, Loschmidt echoes, multi-time correlators, LDOS, and 1D brickwork window propagation.
- **[Eigenstates & Thermal States Manual](docs/manuals/eigenstates_and_thermal_states.md)** — Guide to ground/excited eigenstate preparation, purified & mixed Gibbs states, and open-system steady states.
- **[Cirq Subroutine Manual](docs/manuals/hamiltonian_simulation_cirq.md)** — Short, direct guide to using subroutines in Cirq.
- **[Qiskit Subroutine Manual](docs/manuals/hamiltonian_simulation_qiskit.md)** — Qiskit synthesis, topology compilation, and hardware runtime reference.
- **[OS Architecture](docs/architecture.md)** — Core layers, subroutine contracts, and extensibility across SDKs and Zoo algorithms.
- **[Theoretical Foundations](docs/theoretical_foundations.md)** — Mathematical survey of the Quantum Algorithm Zoo entry, its 62 cited references, and Classiq/PennyLane/Qrisp workflows.

---

## Running Verification Tests

```bash
.\.venv\Scripts\pytest.exe
```

---

## v0.18.0 Performance & Production Architecture

- **Compiled Rust Core Kernel (`crates/tqg_core` + `tqg.native_accel`)**: Zero-external-dependency multithreaded Rust `cdylib` bound zero-copy over contiguous NumPy buffers (`ctypes`), with a transparent pure-Python fallback (`HAS_NATIVE_RUST_CORE` + `use_python_fallback`):
  1. `u64` bit-packed Aaronson–Gottesman stabilizer tableau & Clifford Pauli engine scaling `StabilizerSimulator` past **1,000+ qubits in sub-millisecond runtime**.
  2. Multithreaded Heisenberg Pauli-generator backpropagation, `u64` $\mathbb{F}_2$ RREF / ZX phase-polynomial parity synthesis, and iterative `PassManager` peephole passes.
  3. Multithreaded CSR Tanner-graph `BP-OSD` syndrome decoder & CSS memory Monte-Carlo runner (`BeliefPropagationOSDDecoder`, `simulate_memory_logical_error_rate`).
  4. Multithreaded `complex128` statevector evolution & parallel $6^K$ bipartite circuit-knitting evaluator (`knit_bipartite_circuit`).
- **Differentiable End-to-End Autograd Bridge (`tqg.autograd`)**: Exact $O(G)$ reverse-mode adjoint statevector differentiation with full `SymPy` chain-rule Jacobians, gauge-invariant Fubini–Study **Quantum Natural Gradient (QNG)** metric tensors, cross-SDK (`qiskit`, `cirq`, `pennylane`, `qrisp`) & noisy/mitigated 2-term/4-term parameter-shift + `SPSA` gradients, analytic symplectic $2M \times 2M$ `ParameterizedGaussianCVProgram` & heterogeneous `ParameterizedQuditCircuit` gradients, `AdamOptimizer` / `QuantumNaturalGradientOptimizer`, and dynamic `torch.autograd.Function` / `jax.custom_vjp` wrappers.
- **Pulse-Level Calibration Lowering & GRAPE Optimal Control (`tqg.pulse_control`)**: Adds `DialectLevel.PULSE_SCHEDULE` beneath `HARDWARE_LOWERED`, physical control channels (`DriveChannel`, `ControlFluxChannel`, `MeasureChannel`, `RydbergLaserChannel`), `DRAGWaveform` suppressing $|1\rangle \to |2\rangle$ transmon leakage, zero-duration **virtual-$Z$** software frame tracking, multi-modality lowering (`compile_ir_to_pulse_schedule`) with OpenQASM 3 `defcal` pulse-grammar export, and exact Loewner Fréchet-derivative **GRAPE** gate synthesis (`synthesize_gate_grape`, $> 99.9\%$ fidelity).
- **Live Hardware Telemetry & Continuous Drift-Aware Recompilation (`tqg.telemetry`)**: Per-qubit $T_1, T_2$, readout, detuning drift, and per-coupler 2Q error/duration/ZZ-crosstalk ingestion (`CalibrationTelemetrySnapshot` from JSON, Qiskit `Target`, or Cirq `Device`), survival-fidelity connected subgraph routing (`select_noise_aware_qubit_layout`), and `DriftAwareCompilationManager` coupled with `SubroutineCache` to retain cache hits under minor jitter and automatically invalidate, re-route, and recompile when hardware drift crosses `DriftThresholds`.
- **Autonomous Scientific Agent MCP & CLI Tooling (`tqg.mcp_server`, `tqg.cli`)**: Exposes `optimize_and_verify_circuit`, `compile_qec_and_decode`, `knit_or_teleport_multi_qpu`, `run_quantum_krylov`, `differentiate_and_optimize_subroutine`, `compile_and_synthesize_pulses`, `monitor_telemetry_and_recompile`, `benchmark_native_kernel`, and `simulate_non_qubit_paradigm` over `stdio` and Streamable `http`, alongside `tqg verify`, `tqg qec`, `tqg multi-qpu`, `tqg krylov`, `tqg autograd`, `tqg pulse`, `tqg telemetry`, and `tqg accel-bench`.

## v0.4.0 Next-Generation Architectural Capabilities

- **Multi-Level Compiler Dialects & Dynamic Control Flow (`tqg.dialects`)**: Progressive lowering across `ALGORITHMIC`, `CONTROL_FLOW`, `LOGICAL_GATE`, and `HARDWARE_LOWERED` dialects, `PassManager` optimization pipelines, mid-circuit measurement/reset, classical feed-forward `ConditionalOp`, and `RepeatUntilSuccessOp` (RUS) execution.
- **Heterogeneous Qudits, Continuous-Variable Photonics & Analog Rydberg (`tqg.paradigms`)**: Multi-dimensional qudit & hybrid qubit-boson tensor simulation (`QuditCircuit`), exact $2M \times 2M$ symplectic Gaussian photonics (`GaussianCVProgram`), and continuous-time neutral-atom Rydberg blockade dynamics (`AnalogRydbergProgram`).
- **Fault-Tolerant QEC, High-Rate qLDPC & Lattice Surgery (`tqg.qec`)**: Validated CSS stabilizer codes (`steane_color_code`, `rotated_surface_code`, and $[[72, 12, 6]]$ `bivariate_bicycle_qldpc_code`), `BeliefPropagationOSDDecoder` (`BP-OSD`), and `compile_to_lattice_surgery`.
- **Language-Neutral Foreign Plugin Wire ABI (`tqg.plugin_abi`)**: Deterministic IEEE CRC32-framed `TQGWireEnvelope` binary/JSON IPC protocol and `SubprocessLanguagePlugin` for external C++, Rust, Julia, CUDA-Q, Q#, or WASI toolchains.
- **Distributed Multi-QPU Knitting & Hybrid HPC Krylov (`tqg.distributed_hpc`)**: Optimal $\gamma = 3^K$ quasi-probability cross-QPU gate knitting (`knit_bipartite_circuit`), Bell-pair `ebit` gate teleportation (`compile_distributed_gate_teleportation`), and regularized real-time `quantum_krylov_diagonalize`.
- **ZX Phase-Polynomial T-Count Optimization & 100+ Qubit Equivalence (`tqg.verification_zx`)**: Non-local $\mathbb{F}_2$ parity phase-gadget fusion (`optimize_phase_polynomial`) and multi-tier equivalence checking (`verify_circuit_equivalence`) scaling past 100 qubits via exact Heisenberg Pauli-generator backpropagation.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
#   q u a n t u m - g a r a g e 
 
 
