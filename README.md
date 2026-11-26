# QGP-MOBO Benchmark Suite: Synthetic (`DTLZ2`) & Quantum Speed Limit (`2D XXZ`)

A modular, reproducible benchmarking suite for **Quantum Gaussian Process Multi-Objective Bayesian Optimization (QGP-MOBO)** using **Exact Expected Hypervolume Improvement (EHVI)**, evaluated side-by-side against a strong **5-Restart Classical ARD Matérn-5/2 GP** baseline under strictly identical experimental conditions.

The suite covers **8 benchmark configurations**:
`{DTLZ2 (pymoo), 2D Interacting XXZ QSL} × {2 Objectives, 3 Objectives} × {Noiseless, Finite-Shot Noisy}`.

---

## 1. Benchmark Matrix

| Suite | Problem | Objectives ($M$) | Decision Dim ($d$) | QGP Surrogate Kernel | Noise Regimes | Ground-Truth Reference |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Synthetic** | `pymoo` **DTLZ2** | 2 | 3 (3 qubits) | Heuristic Data Re-Uploading QGP (Quantum ARD) | Noiseless / Gaussian obs + Binomial kernel shots | Analytical quarter-circle ($\mathrm{HV}_{\max} = 2.4546$)[cite: 1] |
| **Synthetic** | `pymoo` **DTLZ2** | 3 | 4 (4 qubits) | Heuristic Data Re-Uploading QGP (Quantum ARD) | Noiseless / Gaussian obs + Binomial kernel shots | Analytical sphere octant ($\mathrm{HV}_{\max} = 5.3084$)[cite: 1] |
| **Physical QOC** | **2D XXZ QSL** ($2 \times 4$, $\Delta=1.2$) | 2 | 4 (8 qubits) | Scalable Local $\mathbb{U}(2^2)$ 2-Qubit Bond QGP | Noiseless / Binomial Pauli obs + Bond SWAP shots | Exact $U(1)$-sector adjoint $\epsilon$-constraint SLSQP |
| **Physical QOC** | **2D XXZ QSL** ($2 \times 4$, $\Delta=1.2$) | 3 | 4 (8 qubits) | Dual Local QGP: deg-1 ($f_1$) + deg-2 ($f_3$), shared Gram cache | Noiseless / Independent Binomial Pauli obs + Bond SWAP shots | Exact $U(1)$-sector adjoint Augmented-Tchebycheff SLSQP |

---

## 2. Problem Formulations

### A. Synthetic Benchmark: `pymoo` `DTLZ2` ($M \in \{2, 3\}$)
Evaluated on $\mathcal{X} = [0, 1]^d$ with $d = M + 1$ (one variable per qubit: $3$ qubits for $M=2$, $4$ qubits for $M=3$)[cite: 1]:
- **Exact front:** Optimal solutions satisfy $x_i = 0.5$ for $i \ge M$, placing the Pareto front on the positive orthant of the unit hypersphere $\sum_{m=1}^M f_m^2 = 1$.
- **Reference point:** $\bm{r} = (1.8, \dots, 1.8)^\top$, yielding exact theoretical maximum hypervolumes $1.8^2 - \pi/4 \approx 2.4546$ ($M=2$) and $1.8^3 - \pi/6 \approx 5.3084$ ($M=3$)[cite: 1].
- **Noise model (`noisy=True`):** Additive i.i.d. observation noise $\epsilon_m \sim \mathcal{N}(0, \sigma_{\mathrm{obs}}^2)$ ($\sigma_{\mathrm{obs}} = 0.04$) plus finite-shot Binomial kernel estimation ($n_s^\kappa = 4{,}000$ shots).

### B. Physical Benchmark: 2D Interacting Heisenberg XXZ Quantum Speed Limit ($\Delta = 1.2$)
An $L_x \times L_y$ antiferromagnetic spin lattice ($n = L_x L_y$ qubits; default $2 \times 4 = 8$ qubits, $\vert{}E\vert{} = 10$ bonds) governed by:
$$H_{\mathrm{XXZ}} = \sum_{(i,j)\in E} \big(X_i X_j + Y_i Y_j + \Delta Z_i Z_j\big), \qquad \Delta = 1.2$$
Starting from the 2D checkerboard Néel state ($S_z = 0$), a $U(1)$-conserving brickwall Hamiltonian Variational Ansatz (HVA) applies alternating commuting bond layers (`RXX`, `RYY`, `RZZ`) and a checkerboard staggered $Z$ field (`RZ`) parameterized by durations $\bm{\theta} \in [0, 2.0]^d$. Turning on $\Delta \neq 0$ prepares interacting non-Gaussian states (a necessary condition for classical intractability)[cite: 51].

- **2-Objective QSL (Energy vs. Time):**
  1. $f_1(\bm{\theta}) = \frac{1}{n}\bra{\psi(\bm{\theta})} H_{\mathrm{XXZ}} \ket{\psi(\bm{\theta})}$ — Expected energy per site (quantum observable, modeled by Linear Local $\mathbb{U}(2^2)$ QGP).
  2. $f_2(\bm{\theta}) = \sum_{k=1}^d t_k$ — Total evolution time (exact analytical).
- **3-Objective QSL (Normalized $[0, 1]^3$ Dual-Quantum Trade-Off):**
  1. $f_1(\bm{\theta}) = \frac{1}{n}\bra{\psi(\bm{\theta})} H_{\mathrm{XXZ}} \ket{\psi(\bm{\theta})}$ — Expected energy per site (Quantum Surrogate 1: linear Local $\mathbb{U}(2^2)$ QGP).
  2. $f_2(\bm{\theta}) = \sum_{k=1}^d t_k$ — Total evolution time (exact analytical).
  3. $f_3(\bm{\theta}) = \left(\frac{1}{n}\bra{\psi(\bm{\theta})} H_{ZZ} \ket{\psi(\bm{\theta})}\right)^2 = \left(\frac{\partial E}{\partial \Delta}\right)^2$ — First-order perturbation sensitivity to $ZZ$ calibration drift via the Hellmann–Feynman theorem (Quantum Surrogate 2: quadratic Local $\mathbb{U}(2^2)^2$ QGP).
  - All three objectives are normalized to $[0, 1]^3$ using fixed physical bounds ($f_1 \in [E_{\mathrm{GS}}/n, 0]$, $f_2 \in [0, 4n_{\mathrm{cycles}}]$, $f_3 \in [0, (\vert{}E\vert{}/n)^2]$) with reference point $\bm{r}_{\mathrm{norm}} = (1.05, 1.05, 1.05)$ to ensure balanced 3D EHVI exploration.
- **Noise model (`noisy=True`):** Independent Binomial finite-shot Pauli measurements ($n_s^{\mathrm{obs}} = 2{,}000$ shots per bond Pauli term) with per-point heteroscedastic variance propagation into $R_{\mathrm{obs}}$[cite: 21, 80], combined with finite-shot local bond overlap noise ($n_s^\kappa = 4{,}000$ shots per bond)[cite: 20, 21].

---

## 3. Quantum Kernels, Regularization & Acquisition

1. **Heuristic Feature-Map QGP (for `DTLZ2`):**
   Uses a 2-layer hardware-efficient data re-uploading circuit (`RY` linear angle encoding with trainable Quantum ARD bandwidths $\bm{\alpha}$ + `RZ`/`RY` + ring `CNOT`) and fidelity kernel $k(\bm{x}, \bm{x}') = \sigma_f^2 \vert{}\braket{\psi(\bm{x})}{\psi(\bm{x}')}\vert{}^2$.
2. **Scalable Local $\mathbb{U}(2^2)$ Bond QGP (for `2D XXZ QSL`):**
   Following the provably scalable local unitary QGP family of Jäger et al.[cite: 7, 8, 89], the kernel sums traceless 2-qubit reduced density matrix overlaps across all lattice bonds $e \in E$:
   $$K_{\mathrm{loc}}(\bm{\theta}, \bm{\theta}') = \frac{4}{3\vert{}E\vert{}} \sum_{e \in E} \left(\operatorname{Tr}\!\big[\rho_e(\bm{\theta})\rho_e(\bm{\theta}')\big] - \frac{1}{4}\right)$$
   - **Linear kernel** ($k_1 = \sigma_{f,1}^2 K_{\mathrm{loc}} + c_0$) matches $f_1$ exactly in its RKHS.
   - **Quadratic kernel** ($k_3 = \sigma_{f,1}^2 K_{\mathrm{loc}} + \sigma_{f,2}^2 K_{\mathrm{loc}}^2 + c_0$) matches $f_3$ exactly in its RKHS while **reusing the exact same cached Gram matrix** (zero extra quantum circuit evaluations).
3. **Bayesian Wigner-Semicircle PSD Regularization (`noisy=True`):**
   Finite-shot kernel estimation can produce negative eigenvalues in $\tilde{K}$. Shifting the training Gram diagonal by the Wigner semicircle bound $\lambda_{\mathrm{Wigner}} = 2\sqrt{N}\sigma_\kappa$[cite: 16, 83] restores positive semidefiniteness and propagates kernel uncertainty robustly into the GP posterior.
4. **Exact 2D/3D Hybrid EHVI:**
   Partitioning the non-dominated region into disjoint boxes yields closed-form EHVI across any mix of Gaussian surrogates ($\mu_m, \sigma_m$) and exact deterministic objectives ($\sigma_m = 0$). Under noise, boxes are constructed from each model's denoised GP posterior means at `train_X`, while reported Hypervolume curves are always evaluated on the **true noiseless** objectives.

---

## 4. Requirements & Quick Start

```bash
pip install numpy scipy matplotlib qiskit qiskit-aer pymoo

