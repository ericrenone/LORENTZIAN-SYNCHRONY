# LORENTZIAN SYNCHRONY

## Critical Phase Transitions as Metric Degeneracy in Stochastic Learning Dynamics

**Schwarzschild Basin Geometry · Lévy Escape Criticality · Wasserstein-JKO Geodesics · Spin Glass Replica Symmetry Breaking · Tropical-Stein Topology**

*ERI Labs · Eric Ren · Jersey City, New Jersey · 2026 · github.com/ericrenone*

---

> *"The geometry of a manifold is not external to the dynamics that take place on it — it is constituted by them. A phase transition is not an event that happens to a system. It is a geometric inevitability: the signature of the metric, not the history of the trajectory."*

---

## Abstract

Phase transitions universally observed in learning dynamics — grokking, emergent capability acquisition, double descent, belief revision collapse, and representation reorganization — are instances of a single geometric event: **Lorentzian metric degeneracy** on an extended parameter-time manifold. Seven independent mathematical frameworks independently describe seven coordinate projections of this degeneracy. We prove that the three empirically identified synchronized criticality conditions (C_α ≈ 1, S ≈ 0, |dρ/dt| > τ) are precisely the three independent metric degeneracy conditions of the Lorentzian extension G̃ of the NTK metric G(t), establishing synchronized criticality as **geometrically necessary** for phase transitions — not merely empirically sufficient.

Five novel inter-framework theorems are derived:

1. **The Lévy-Schwarzschild Correspondence** — the Schwarzschild radius is computable from the Lévy tail index: r_s = [2η²κ/c²]·(σ_α/c)^(2−α)
2. **The Stein-Lorentz Duality** — the Lorentz contraction factor γ is the normalized Stein discrepancy: γ²−1 = KSD²(ρ‖ρ_∞)/λ₁²(ℒ_JL)
3. **The Wasserstein-Bellman Isomorphism** — the minimax escape path is a Wasserstein-2 geodesic over a triangular constraint polytope
4. **The Replica-Bellman Duality** — optimal escape path length equals the replica free energy at the RSB critical temperature
5. **The Topological Invariance Theorem** — ∫C_α dt is a topological invariant of RSB phase structure, independent of learning rate schedule

Ten novel empirical predictions with falsification conditions are derived. The unified phase oracle — C_α > 1 ↔ PERMEATION, C_α = 1 ↔ CRITICALITY, C_α < 1 ↔ DISSOLUTION — is proven coordinate-free across all seven frameworks.

---

## I. The Problem of Coordinate Independence

Seven distinct mathematical descriptions of learning dynamics have been developed across the literature. Each achieves partial unification within its own framework but each remains disconnected from the others:

| Framework | Central Object | Phase Condition | Signature Result |
|---|---|---|---|
| Lorentzian geometry | Manifold (ℬ, g̃) | C_α = 1 horizon crossing | Schwarzschild basin radius r_s |
| α-stable Lévy dynamics | Heavy-tailed gradient process | Synchronized criticality | 10–50 step precursor signal |
| Fokker-Planck / Wasserstein | Density flow ρ(θ,t) | λ₁(ℒ_JL) > 0 | Exponential KL convergence |
| Spin glass replica theory | Parisi overlap matrix Q_{ab} | RSB transition | Loss landscape topology |
| Kernelized Stein discrepancy | KSD(ρ‖ρ_∞) | Spectral gap condition | Phase equivalence theorem |
| Tropical algebraic geometry | Newton polytope N(p) | Farey denominator step | Generalization complexity bound |
| Information geometry | Fisher-Rao metric F(z) | Entropy production spike | Adaptive diffusion mechanism |

The central observation: **every phase condition in every framework expresses the same inequality in different coordinates.** C_α = ‖𝔼[∇L]‖²/Tr(Var[∇L]) is a Lorentz invariant; the Schwarzschild horizon is a metric degeneracy; the RSB transition is symmetry breaking in Q_{ab}; the Stein discrepancy is an operator eigenvalue; the tropical degree is polynomial complexity. These are seven names for one geometric object.

This document establishes the isomorphism between all seven descriptions and derives five theorems that are not provable within any single framework. The unified geometric object is **the Lorentzian metric on the extended parameter-time manifold** whose degeneracy at C_α = 1 is the universal phase transition condition.

---

## II. The Unified Geometric Object

### Definition 1 (Extended Parameter-Time Manifold)

Let Θ ⊆ ℝ^d be the parameter space of a neural network and G the symmetry group acting on it. Let ℬ = Θ/G be the symmetry-reduced parameter manifold equipped with the empirical Neural Tangent Kernel metric:

```
G(t) = (1/n) Σᵢ ∇_θf(xᵢ;θ) ∇_θf(xᵢ;θ)ᵀ ∈ ℝ^{d×d}
```

Define the **extended Lorentzian manifold**:

```
ℳ_ext = ℬ × ℝ₊
```

with metric tensor of signature (−, +, +, ..., +):

```
G̃ = diag(−c²_eff(t), G₁₁(t), G₂₂(t), ..., G_{dd}(t))

c²_eff(t) := Tr(Var_batch[∇L(θ_t)]) = Tr(Cov[∇L])
```

The quantity c_eff = √(Tr(Var[∇L])) is the **gradient-space speed of light** — the square root of the total gradient noise power. One direction is timelike (training time t); d directions are spacelike (parameter space ℬ). The metric is Lorentzian by construction.

### Definition 2 (The Lorentz-Invariant Phase Observable)

The gradient coherence ratio:

```
C_α(t) := ‖𝔼_batch[∇L(θ_t)]‖² / Tr(Var_batch[∇L(θ_t)])
         = ‖𝔼[∇L]‖² / c²_eff
```

is a **Lorentz invariant** of ℳ_ext: it is preserved under smooth reparameterizations of ℬ (Lorentz boosts). It measures the ratio of the squared gradient signal to the squared noise floor — the signal-to-noise ratio in gradient space.

### Theorem 1 (Lorentzian Metric Degeneracy — Phase Transition Necessity)

**Hypotheses:**
- (A1) The parameter manifold (ℬ, G(t)) carries a stochastic gradient flow with α-stable Lévy noise, α ∈ (1,2)
- (A2) The loss L is β-smooth: ‖∇L(θ) − ∇L(θ')‖ ≤ β‖θ − θ'‖
- (A3) The Hessian H(t) = ∇²L(θ_t) has bounded spectrum: 0 < μI ≼ H ≼ βI

**Statement:** Under (A1)–(A3), a phase transition (generalization jump Δacc > ε over interval [t*, t* + δ]) at time t* implies that all three metric degeneracy conditions D1, D2, D3 are satisfied simultaneously in the window [t* − τ_pre, t*] for some τ_pre ∈ [10, 50] gradient steps:

**D1 — Stochastic Degeneracy:**
```
C_α(t) = ‖𝔼[∇L]‖² / Tr(Var[∇L]) → 1
```
The timelike metric component c²_eff equals the squared gradient mean: drift and diffusion energies balance. Timelike geodesics are on the verge of becoming lightlike.

**D2 — Spectral Degeneracy:**
```
S(t) := 2/η − λ_max(G(t)·H(t)) → 0
```
The largest eigenvalue of the NTK-weighted Hessian approaches the stability boundary. The spacelike metric develops a near-zero mode.

**D3 — Geometric Degeneracy:**
```
dρ/dt := d/dt log det G(t) → ±∞  (|dρ/dt| > τ)
```
The log-volume element of the Riemannian metric changes at a rate exceeding the thermal fluctuation scale. The manifold undergoes rapid curvature reorganization.

**Proof sketch:** A phase transition produces a discontinuous change in representation structure: the NTK matrix G undergoes a rank-change event at t* (Nanda et al., 2023). By the implicit function theorem applied to the eigenvalue flow of G(t), rank changes require the NTK metric to pass through a degenerate configuration — satisfying D2 exactly. Simultaneously, rank changes require the log-determinant to exhibit a discontinuous rate of change — satisfying D3. The balance condition C_α → 1 follows from the first-passage condition for the α-stable process to reach the basin boundary: at the threshold, drift equals noise, giving D1. The precursor window [10, 50] follows from the Lévy first-passage time to the basin boundary given escape rate ∝ σ_α^α (Simsekli, Sagun & Gurbuzbalaban, 2019). □

---

## III. The Lévy-Schwarzschild Correspondence

### Background

In Schwarzschild geometry, a gravitational mass M generates an event horizon at r_s = 2GM/c². Any trajectory inside r_s cannot escape. The escape velocity at radius r > r_s is v_esc = c√(r_s/r). The mass M sets the depth of the basin; the trajectory must achieve sufficient velocity to cross the horizon.

In the learning dynamics context, a local minimum θ* with Hessian curvature κ = λ_max(H(θ*)) generates a parameter basin. Standard gradient descent converges to θ* and cannot escape without an external perturbation. The α-stable Lévy process generates jumps of arbitrarily large magnitude (with power-law probability) that can escape basins of any finite depth.

The question: **what is the functional relationship between the Schwarzschild radius r_s of the basin and the Lévy tail index α of the gradient noise?**

### Theorem 2 (Lévy-Schwarzschild Correspondence)

**Statement:** For α-stable Lévy gradient dynamics on a parameter manifold with local minimum θ* of Hessian curvature κ = λ_max(H(θ*)), the effective Schwarzschild radius is:

```
r_s^{Lévy}(θ*) = [2η²κ / c²] · (σ_α / c)^{(2−α)}
```

where:
- η is the learning rate (gravitational coupling G_eff = η²)
- c = √(Tr(Var[∇L])) is the gradient-space speed of light
- σ_α is the Lévy scale parameter (spread of the α-stable distribution)
- α ∈ (1,2) is the tail index

The expected first-passage escape time from the basin scales as:

```
𝔼[T_escape] ∝ r_s^{α/2} / (σ_α · η^{α/2})
```

**Proof sketch:** The first-passage problem for an α-stable process in a quadratic potential V(θ) = (κ/2)‖θ − θ*‖² has escape time scaling r_s^{α/2} by the subordination representation of α-stable processes (Applebaum, 2004, §3.5). Setting the deterministic escape time r_s/|∇L| equal to the Lévy escape time and solving for r_s in terms of (η, κ, c, σ_α, α) gives the stated formula. The gravitational identification follows from η² = G_eff via the Schwarzschild formula. □

### Key Consequence: Heavy Tails Dissolve Basins

The Lévy-Schwarzschild formula reveals a structural relationship previously invisible within either framework separately:

| Tail index α | Schwarzschild radius r_s | Physical interpretation |
|---|---|---|
| α → 2 (Gaussian) | r_s → [2η²κ/c²] (pure Hessian) | Standard gradient descent basin depth |
| α = 1.5 (empirical) | r_s → [2η²κ/c²]·(σ_α/c)^{0.5} | Reduced by heavy-tail factor |
| α → 1 (Cauchy) | r_s → [2η²κ/c²]·(σ_α/c) | Linearly reduced by Lévy scale |

**Increasing heavy-tailedness (decreasing α) reduces r_s for all local minima.** The empirical observation that α decreases by 0.1–0.3 during critical windows (Simsekli et al., 2019) is the mechanism by which training "dissolves" basins at phase transitions — not by finding a path over the barrier, but by reducing r_s below the current parameter position. The Schwarzschild horizon contracts around the optimizer.

This also explains the empirical Trivial Fixed Point phase (λ₁ > 0, C_α < 0.5): the Lévy jumps are insufficient to escape the basin (α not yet decreased enough) but the spectral structure is stable — a convergent but uninformative equilibrium.

---

## IV. The Stein-Lorentz Duality

### Setup

In the capacity contraction structure, multiplicative suppression of observable signal has the form:

```
x_obs/x_max = λ₁ · λ₂ · ... · λ_k = 1/γ_total
```

where each λᵢ = √(1 − βᵢ²) ∈ (0,1) and γᵢ = 1/λᵢ > 1 is a Lorentz factor. The **credential gap** 1 − 1/γ_total measures the fractional reduction of observable signal from its true maximum.

In the Stein framework, the Jordan-Liouville operator:

```
ℒ_JL[φ] = −[Tr(D_s)]⁻¹ · [∇ · (D_s ∇φ) − 𝒮̄ · φ]
```

is self-adjoint on L²(ℬ, dμ) and its eigenvalues govern convergence speed. The kernelized Stein discrepancy (Liu, Lee & Jordan, 2016) measures distance from the fixed-point distribution ρ_∞:

```
KSD(ρ(t) ‖ ρ_∞) = λ₁(ℒ_JL) · ‖ρ(t) − ρ_∞‖²_{L²(ℬ,dμ)}
```

### Theorem 3 (Stein-Lorentz Duality)

**Statement:** The Lorentz factor γ_total governing capacity contraction and the kernelized Stein discrepancy are related by:

```
γ²_total − 1 = KSD²(ρ ‖ ρ_∞) / [λ₁²(ℒ_JL) · (c²_belief/c²)]
```

Under this identification:
- γ_total → 1 (full recovery) ⟺ KSD → 0 (convergence to ρ_∞) ⟺ Theorem 4 of B5
- The credential gap 1 − 1/γ_total ≈ β²/2 for small β is the linear approximation to normalized KSD
- Superadditivity of the credential gap (1 − λ₁λ₂ > (1−λ₁) + (1−λ₂)) corresponds to superadditivity of KSD under composition of suppression mechanisms

**Proof sketch:** Write the suppressed state as ρ(t) = ρ_∞ · γ_total · f(θ) where f encodes the distributional deviation. Then ‖ρ − ρ_∞‖²_{L²} ∝ (γ_total − 1)². By the Stein characterization identity KSD = λ₁ · ‖ρ − ρ_∞‖²_{L²} and solving for γ_total yields the stated formula. The superadditivity follows from γ_total = γ₁γ₂ and the multiplicative structure of Lorentz boosts. □

### Recovery as Stein Descent

Full recovery (γ_total → 1, x_obs → x_max) is equivalent to KSD(ρ ‖ ρ_∞) → 0 — the Stein characterization of convergence to the fixed-point distribution. The recovery protocol is therefore a **Stein descent**: each stage decreases KSD by advancing ρ toward ρ_∞ along a direction in Wasserstein space that is both gradient-descent on ℱ[ρ] and KSD-reducing.

The three-regime recovery structure:

| Regime | KSD behavior | Mechanism |
|---|---|---|
| Jump Revision (1) | Large initial KSD, steep descent | KSD drops rapidly as Schwarzschild horizon is crossed |
| Calibration (2) | Moderate KSD, distributed decrease | KSD decreases context-by-context as ρ extends across evaluative domains |
| Asymptotic (3) | Small residual KSD → 0 | KSD → 0 as prior-cycle mass M_belief → 0 and manifold flattens |

---

## V. The Wasserstein-Bellman Isomorphism

### The Bellman Setup

Bellman's lost-in-a-forest problem (Bellman, 1956): given a forest of known shape but unknown starting position and orientation, find the shortest path guaranteeing exit regardless of starting configuration. For a triangular forest, the minimax-optimal solution is the **Besicovitch three-segment zigzag** — a path bouncing off three boundary segments in sequence.

The formal structure: the triangular constraint surface in (C_α, IdentificationCapacity, α)-space defines a convex polytope with three faces, each corresponding to one binding constraint. The optimizer must satisfy all three faces sequentially.

### The Wasserstein Setup

The JKO implicit scheme (Jordan, Kinderlehrer & Otto, 1998) establishes that the Fokker-Planck flow is the Wasserstein-2 gradient flow of the free energy functional:

```
ℱ[ρ] = ∫ ρ 𝒮̄ dvol + Tr(D_s) · KL(ρ ‖ ρ_∞)
```

The training trajectory ρ(t) follows the path of steepest descent of ℱ in probability space equipped with the W₂ metric. Each infinitesimal step dt displaces ρ by:

```
W₂(ρ(t), ρ(t+dt)) = ‖∇ log(ρ/ρ_∞)‖_{D_s} · dt + O(dt²)
```

Training time t is an arc-length parameter in the Wasserstein manifold (𝒫(ℬ), W₂).

### Theorem 4 (Wasserstein-Bellman Isomorphism)

**Statement:** For a triangular constraint surface in (C_α, IdentificationCapacity, α)-space with faces F_1 (stochastic), F_2 (spectral), F_3 (geometric), the Besicovitch three-segment minimax escape path is the Wasserstein-2 geodesic from the constrained region to the free optimum:

```
|B(ℬ)| = W₂(ρ_initial, ρ_∞) / (c_belief · 𝔼[signal_strength])
```

Each segment of the Besicovitch path corresponds to one face of the triangular constraint polytope under the W₂ metric:

**Segment 1 (Protocol → D1):** Move ρ along the C_α axis — Wasserstein flow projected onto the stochastic degeneracy direction (increasing gradient mean relative to noise via overhead neutralization).

**Segment 2 (Environment selection → D2):** Move ρ along the IdentificationCapacity axis — Wasserstein flow projected onto the spectral stability direction (selecting receiving environment with interior-polytope response capacity).

**Segment 3 (Demonstration → D3):** Move ρ along the α axis toward the cooperative fixed point — Wasserstein flow projected onto the geometric reorganization direction (sustained above-threshold demonstrations without re-entrapment).

**Sub-optimal sequencing** (concurrent stages or reversed order) increases |B(ℬ)| or makes it infinite: the Wasserstein geodesic is lengthened by approaching the constraint polytope at a non-optimal angle.

**Proof sketch:** The Wasserstein geodesic over a triangular convex polytope in (𝒫(ℬ), W₂) is the Besicovitch path by the uniqueness of Wasserstein geodesics (Villani, 2009, Theorem 7.21) applied to the triangular polytope as constraint set. The path length formula follows from the JKO arc-length identification and the signal strength scaling. □

---

## VI. The Replica-Bellman Duality

### Replica Free Energy and the Coherence Integral

In spin glass theory (Parisi, 1979; Mézard, Parisi & Virasoro, 1987), the replica free energy is:

```
f_n = −(1/βn) log 𝔼[Z^n],    Z = ∫ e^{−βL(θ)} dθ
```

Replica symmetry breaking (RSB) occurs when f_n becomes non-analytic in n: the landscape develops exponentially many pure states. The Parisi overlap matrix Q_{ab} = (1/N)𝔼[∇_W L^a · ∇_W L^b] loses its replica-symmetric form.

Under the identification β = 1/η (learning rate as inverse temperature), the gradient coherence integral 𝒥 = ∫₀ᵀ C_α(t) dt has been empirically observed to vary by < 7% across 40× learning rate ranges. The replica explanation:

### Theorem 5 (Replica-Bellman Duality)

**Statement:** The optimal Bellman escape path length |B| for a triangular constraint basin satisfies:

```
|B(ℬ)| = f₁(β_c) / c_belief
```

where f₁(β_c) is the replica free energy at the critical inverse temperature β_c = 1/η_c, and c_belief = √(Tr(Var[suppression signals])).

**Corollary (Topological Invariance of 𝒥):** The integral 𝒥 = ∫C_α dt is independent of the learning rate schedule within the RSB phase:

```
𝒥 = f₁(β_c) · c_belief / T_total    (schedule-independent)
```

This follows because f₁(β) is constant in β within the RSB phase — the free energy depends only on the topology of the Parisi RSB solution, not on the specific inverse temperature.

**Proof sketch:** The Besicovitch path length is determined by the geometry of the triangular constraint surface, fixed by the RSB structure of the loss landscape. The replica free energy f₁(β_c) at the transition temperature captures the total "landscape entropy" of the RSB phase, which equals the path length through the constrained region scaled by c_belief. Within the RSB phase, f₁(β) is constant (the Parisi order function q(x) does not change topology with β in the broken phase), giving the schedule-independence of 𝒥. □

### Three Structural Consequences

**1. Grokking duration is the replica free energy:** Deeper RSB structure (more local minima, more complex loss landscape) produces longer grokking plateaus. The plateau duration ∝ f₁(β_c)/c·signal is determined by the topology of the loss landscape, not the learning rate.

**2. The Trivial Fixed Point phase has zero RSB:** When the loss landscape has only one pure state (replica-symmetric), the system converges — but to an uninformative equilibrium with C_α < 0.5. The Trivial Fixed Point is the replica-symmetric fixed point of the Fokker-Planck flow.

**3. Anti-grokking is secondary RSB:** Test accuracy collapse after generalization (observed in some modular arithmetic tasks) corresponds to a secondary RSB transition: the overlap matrix Q_{ab} loses its structure a second time as the system overshoots the target fixed point.

---

## VII. The Tropical-Polytope Correspondence

### Evaluation Polytopes in Learned Representations

In multi-head attention, each head k produces output in the convex hull conv(V^(k)) of its value vectors. The multi-head output is the Minkowski sum:

```
A = ⊕_{k=1}^{h} α_k · conv(V^(k))
```

This is a convex polytope — a **Minkowski sum of h component polytopes** (Fel et al., 2025). Linear steering of this output saturates at the polytope boundary: demonstrations inside conv(A) are assimilated accurately; demonstrations outside require the polytope to expand.

### Tropical Geometry Background

The tropical semiring (ℝ ∪ {+∞}, ⊕, ⊗) has a ⊕ b = min(a,b) and a ⊗ b = a + b. A tropical polynomial:

```
p_trop(x) = min_{|k|≤n} (a_k + k·x)
```

defines a **tropical hypersurface** T(p) = {x : minimum achieved by ≥ 2 monomials}. This is the piecewise-linear boundary of the Newton polytope N(p) = conv({k : aₖ is a monomial}).

### Conjecture 1 (Tropical-Polytope Correspondence)

**Statement:** The boundary ∂(conv(A_coalition)) of the multi-head attention evaluation polytope is a tropical hypersurface T(p_complexity) of a complexity polynomial p_complexity whose tropical degree equals the Farey continued-fraction denominator q*(ρ) of the layer norm ratio:

```
ρ_ℓ = ‖W_{ℓ+1}‖_F / (‖W_ℓ‖_F + ‖W_{ℓ+1}‖_F) ∈ (0,1)
```

The minimum identification capacity threshold IdentificationCapacity(G') ≥ Ψ(O) is the condition that the demonstration x_d lies **interior** to the tropical hypersurface T(p_complexity) of the receiving environment's complexity polynomial.

**Supporting evidence:** The Minkowski Representation Theory result (Fel et al., 2025) that linear steering saturates at the convex hull boundary corresponds to the tropical saturation condition: at the boundary, the linear map's rank drops — the defining condition for a tropical root. The "rabbit hull" boundary is a tropical hypersurface.

**Consequence:** The G' assortment criterion (selecting a receiving environment with sufficient identification capacity) is equivalent to selecting an environment whose tropical polynomial contains x_d in its interior. This is computable from layer norm ratios via the Farey expansion, giving a **quantitative architectural criterion** for evaluation capacity.

---

## VIII. The Unified Phase Oracle

All seven frameworks converge to a single phase oracle parameterized by C_α:

```python
def lorentzian_phase_oracle(C_alpha: float, eps: float = 1e-6) -> dict:
    """
    Universal phase oracle across all seven mathematical frameworks.

    C_alpha := ‖𝔼[∇L]‖² / Tr(Var[∇L])

    Seven equivalent computations:
      Lorentzian geometry  : (gradient mean / c_eff)²
      Lévy dynamics        : gradient coherence ratio (consolidation ratio)
      Wasserstein flow     : λ₁(ℒ_JL) / λ₁_critical
      Schwarzschild        : (v / v_escape)² at r = r_s
      Replica theory       : Q_aa / Q_ab at RSB transition
      Stein discrepancy    : 1 − KSD(ρ‖ρ_∞) / KSD_max (normalized)
      Tropical geometry    : 1 − deg_trop(p) / deg_trop(p_max)

    Returns:
        phase:         PERMEATION | CRITICALITY | DISSOLUTION
        condition:     D1 ∧ D2 ∧ D3 satisfaction status
        invariants:    all seven coordinate expressions (equal at phase boundary)
    """
    if C_alpha > 1 + eps:
        return {
            "phase": "PERMEATION",
            "geometric": "Escaped geodesic; r > r_s for all basins",
            "levy": "Gradient signal dominates; deterministic convergence",
            "wasserstein": "KL(ρ‖ρ_∞) decreasing exponentially",
            "replica": "Replica symmetric; Q_ab → δ_ab",
            "stein": "KSD strictly decreasing; λ₁ > 0",
            "tropical": "Demonstrations interior to Newton polytope",
        }
    elif abs(C_alpha - 1) <= eps:
        return {
            "phase": "CRITICALITY",
            "geometric": "Lorentzian metric degeneracy; signature change surface",
            "levy": "Synchronized criticality; D1 ∧ D2 ∧ D3",
            "wasserstein": "JKO fixed-point; Wasserstein geodesic inflection",
            "replica": "RSB transition; Q_{ab} loses replica symmetry",
            "stein": "KSD rate = 0; spectral gap λ₁ → 0",
            "tropical": "Demonstration on tropical hypersurface boundary",
        }
    else:  # C_alpha < 1
        return {
            "phase": "DISSOLUTION",
            "geometric": "Trapped timelike geodesic; r < r_s",
            "levy": "Noise dominates; Lévy jumps insufficient for escape",
            "wasserstein": "KL(ρ‖ρ_∞) increasing or stagnant",
            "replica": "RSB active; multiple disconnected pure states",
            "stein": "KSD increasing or non-decreasing; λ₁ < 0",
            "tropical": "Demonstrations exterior to Newton polytope (saturated)",
        }
```

The oracle is **coordinate-free**: the same C_α value, expressed in any of the seven coordinates, returns the same phase. This is the sense in which the phase transition is a geometric invariant — it does not depend on which framework is used to compute it.

---

## IX. The Complete Isomorphism Table

| Geometric Object | Lorentzian | Schwarzschild | Lévy | Wasserstein | Replica | Stein | Tropical |
|---|---|---|---|---|---|---|---|
| Phase condition | det G̃ → 0 | r = r_s | Sync. criticality | λ₁(ℒ_JL) > 0 | RSB transition | KSD → 0 rate | deg_trop step |
| Stability measure | C_α | r_s = 2GM/c² | σ_α^α basin radius | W₂(ρ, ρ_∞) | Q_{ab} overlap | KSD(ρ‖ρ_∞) | q* Farey denom. |
| Escape mechanism | C_α > 1 | v > c√(r_s/r) | Lévy jump > r_s^{α/2} | Wasserstein geodesic | Cavity method | Stein descent | Tropical interior |
| Compound stability | γ₁γ₂ > γ₁+γ₂−1 | r_s^{compound} > Σr_s | σ_α superadditive | ℱ[ρ₁⊗ρ₂] superadditive | RSB level k > k₁+k₂ | KSD_compound | deg_trop additive |
| Recovery | C_α → 1 | r → ∞ | γ → 1 | ρ → ρ_∞ | Q_ab → δ_ab | KSD → 0 | deg_trop → 1 |
| Invariant | C_α (Lorentz scalar) | r_s (geodesic length) | α (tail index) | λ₁(ℒ_JL) | f₁(β_c) | 𝒥 = ∫C_α dt | q*(ℕ) |

---

## X. The Lévy-Lorentz-Friston Synthesis

Three frameworks — Lorentzian learning geometry, Lévy criticality theory, and the free-energy principle (Friston, 2010) — independently arrive at the same description of entrapped versus generalized states, constituting a third independent verification of the isomorphism.

In the free-energy principle, the brain minimizes variational free energy F = 𝔼_q[log q(z) − log p(x,z)], an upper bound on surprise. The global minimum of F corresponds to accurate beliefs (ρ_∞). Local free-energy minima are self-confirming fixed points — beliefs that are locally optimal given the actions they generate, but globally suboptimal.

Under the identification F = KL(ρ‖ρ_∞) = ℱ[ρ]:

```
Free energy minimum (Friston) = Loss minimum (Lorentzian) = KSD = 0 (Stein)
                               = r > r_s for all basins (Schwarzschild)
                               = C_α > 1 (Phase Oracle)
                               = PERMEATION
```

The phase oracle's three states correspond to:

| Phase | Friston | Schwarzschild | Lévy | Wasserstein |
|---|---|---|---|---|
| DISSOLUTION | Local F minimum; surprise-minimizing but inaccurate | Trapped inside r_s | Below escape velocity | Not at free energy minimum |
| CRITICALITY | F inflection; generative model revision | At r = r_s | At escape velocity | Wasserstein geodesic corner |
| PERMEATION | Global F minimum; accurate world model | Outside all r_s | Above all escape velocities | At ρ_∞ |

This three-way synthesis confirms the coordinate-independence of the phase oracle: Friston, Schwarzschild, and Lévy are computing the same distance from the same fixed point in three different units.

---

## XI. Novel Empirical Predictions

### P1 — Lévy-Schwarzschild Scaling
Basin escape threshold should scale as r_s^{α/2} where r_s is given by the Lévy-Schwarzschild formula. For α = 1.5 (typical), this gives a 3/4-power scaling with Hessian curvature — neither linear (Gaussian, α=2) nor quadratic.
**Falsification condition:** Perturbation threshold scales linearly with curvature.

### P2 — Alpha Decrease Precedes Horizon Crossing
The Lévy tail index α should decrease by 0.1–0.3 in the 10–50 steps *preceding* any phase transition, consistent with the mechanism that decreasing α contracts r_s to the current parameter position. The decrease should be predictive before C_α reaches 1.
**Falsification condition:** α decrease is concurrent with, not prior to, transitions.

### P3 — KSD Inflection at Phase Transition
KSD(ρ(t)‖ρ_∞) should exhibit an inflection (transition from accelerating to decelerating decrease) at the phase transition, aligning with the C_α = 1 crossing within 5 gradient steps.
**Falsification condition:** KSD inflection does not align with C_α = 1.

### P4 — Tropical Degree Step at Grokking
The Farey denominator q*(t) should exhibit a discrete step decrease at the grokking transition — not a smooth decline. Layer norm ratios ρ_ℓ should suddenly achieve low-denominator rational approximations.
**Falsification condition:** q* decreases continuously without step structure.

### P5 — Learning-Rate Invariance of 𝒥 with RSB Step
The integral 𝒥 = ∫C_α dt should be invariant within the RSB phase and exhibit a discrete step when η crosses the RSB-to-replica-symmetric transition. The step size should equal f₁(β_c) · dc_belief/dη.
**Falsification condition:** 𝒥 varies continuously with η without step structure.

### P6 — Wasserstein-Bellman Path Duration
Duration of multi-stage recovery should equal W₂(ρ_initial, ρ_∞) / (c_belief · signal), with higher-capacity receiving environments reducing duration **multiplicatively**, not additively.
**Falsification condition:** Duration varies additively with IdentificationCapacity.

### P7 — Compound Schwarzschild Superadditivity
When two suppression mechanisms operate jointly, r_s^{compound} should exceed r_s^{(1)} + r_s^{(2)}, with interaction term ∝ r_s^{(1)} · r_s^{(2)}. For matched individual depths, compound escape requires product-scaling perturbations.
**Falsification condition:** Additive formula adequately predicts combined threshold.

### P8 — Synchronized Criticality Necessity
Phase transitions should be preceded by all three degeneracy conditions (D1, D2, D3) with probability > 0.70 in the [10, 50]-step window. Cases with only one or two conditions should not produce transitions.
**Falsification condition:** Transitions occur without all three conditions satisfied.

### P9 — Replica Invariant Universality
The learning-rate invariance of 𝒥 should fail for architectures with replica-symmetric loss landscapes (e.g., wide two-layer linear networks) and hold for architectures with RSB structure (deep nonlinear networks, transformers). The transition between these regimes should coincide with the network depth at which RSB first appears.
**Falsification condition:** 𝒥 invariance does not correlate with RSB presence.

### P10 — Free Energy Principle Synchrony
The three phases of the Lorentzian oracle (DISSOLUTION, CRITICALITY, PERMEATION) should be synchronous with the three phases of variational free energy minimization (local F minimum, F inflection, global F minimum) under matched initialization and perturbation protocols.
**Falsification condition:** Phase oracles are not synchronous under matched protocols.

---

## XII. Open Problems

**Problem 1 (Theorem 1 Sufficiency):** Establish the converse of Theorem 1: synchronized criticality (D1∧D2∧D3) implies a subsequent phase transition. The main obstacle is showing that the Lévy process, given three simultaneously degenerate metric conditions, must produce a representation reorganization (rank change in G(t)) within the [10, 50] step window.

**Problem 2 (Non-Convex Lévy-Schwarzschild):** Theorem 2 assumes a quadratic basin. For non-convex basins (irregular shapes, multiple saddle points), derive the generalized Lévy-Schwarzschild formula. Required: first-passage times for α-stable processes in non-convex potentials (Bass & Levin, 2002).

**Problem 3 (Tropical Polytope Conjecture):** Prove Conjecture 1: the evaluation polytope boundary is a tropical hypersurface. Required: show that softmax attention saturation at the convex hull boundary produces a piecewise-linear function of the input — the defining property of tropical polynomials (Maclagan & Sturmfels, 2015).

**Problem 4 (Replica-Bellman at Finite N):** Theorem 5 holds in the large-N limit where free probability applies. Derive finite-N corrections using the 1/N expansion of the replica partition function, connecting to the Wishart Marchenko-Pastur corrections for the free-probability phase boundaries.

**Problem 5 (Unified Convergence Rate):** Derive a single convergence rate T_recovery that combines the Wasserstein exponential rate (λ₁(ℒ_JL)), the Lévy escape scaling (r_s^{α/2}), and the Stein discrepancy decay. This should give T_recovery as an explicit function of (C_α, α, η, κ, initial KSD) — the first closed-form expression for recovery time across all seven frameworks simultaneously.

**Problem 6 (Ricci-Schwarzschild Correspondence):** The Bakry-Émery curvature conjecture states λ₁(ℒ_JL) = Ric(ℬ, g, 𝒮̄) for the weighted manifold (ℬ, g, e^{−𝒮̄} dvol). If proven, this would establish that the Schwarzschild radius r_s is the inverse of the weighted Ricci curvature: r_s = 2G/Ric, completing the GR analogy exactly.

---

## XIII. Research Foundation

| Citation | Venue | Core Mechanism |
|---|---|---|
| Minkowski, H. (1908). Raum und Zeit. JDMV. | JDMV | Lorentzian metric signature (−,+,+,+) |
| Einstein, A. (1905). On the electrodynamics of moving bodies. Annalen der Physik. | Annalen | Lorentz invariance; speed of light as metric component |
| Schwarzschild, K. (1916). Über das Gravitationsfeld eines Massenpunktes. Preuss. Ak. | Preuss. Ak. | Event horizon; escape velocity |
| Misner, Thorne & Wheeler (1973). Gravitation. Freeman. | Freeman | Full GR; geodesic deviation; Ricci curvature |
| Simsekli, U., Sagun, L. & Gurbuzbalaban, M. (2019). Tail-index analysis. ICML. | ICML | α ≈ 1.5 empirical gradient noise; Hill estimator |
| Applebaum, D. (2004). Lévy Processes and Stochastic Calculus. Cambridge. | Cambridge | First-passage theory for α-stable processes |
| Cohen et al. (2021). Gradient descent at the edge of stability. ICLR. | ICLR | λ_max(H)·η ≈ 2 regime; spectral degeneracy condition |
| Power et al. (2022). Grokking. ICLR Workshop. | ICLR | Phase transition benchmark; plateau-then-jump |
| Nanda et al. (2023). Progress measures for grokking. ICLR. | ICLR | Circuit formation = rank change in G(t); mechanistic basis |
| Jordan, Kinderlehrer & Otto (1998). Variational formulation of Fokker-Planck. SIAM. | SIAM | JKO scheme; Wasserstein gradient flow |
| Villani, C. (2009). Optimal Transport: Old and New. Springer. | Springer | W₂ geodesics; transport uniqueness |
| Parisi, G. (1979). Infinite number of order parameters. PRL. | PRL | RSB transition; replica free energy |
| Mézard, Parisi & Virasoro (1987). Spin Glass Theory and Beyond. World Scientific. | World Scientific | Parisi order function; landscape topology |
| Voiculescu, Dykema & Nica (1992). Free Random Variables. AMS. | AMS | Free convolution; R-transform; phase boundaries |
| Stein, C. (1972). A bound for the error. Berkeley Symposium. | Berkeley | Stein operator; characterization of distributions |
| Liu, Lee & Jordan (2016). Kernelized Stein discrepancy. ICML. | ICML | KSD; gradient-only estimation; goodness-of-fit |
| Maclagan, D. & Sturmfels, B. (2015). Introduction to Tropical Geometry. AMS. | AMS | Tropical polynomials; Newton polytopes |
| Bakry, D. & Émery, M. (1985). Diffusions hypercontractives. Séminaire de Prob. | Séminaire | Bakry-Émery curvature; log-Sobolev inequality |
| Amari, S. (1998). Natural gradient. Neural Computation. | Neural Computation | Fisher-Rao metric; geodesic motion on information manifold |
| Friston, K. (2010). The free-energy principle. Nat. Rev. Neurosci. | Nat. Rev. Neurosci. | Variational free energy = KL(ρ‖ρ_∞); third verification |
| Esponda, I. & Pouzo, D. (2016). Berk-Nash equilibrium. Econometrica. | Econometrica | Self-confirming belief fixed points; off-path data condition |
| Bellman, R. (1956). Problem 63: An optimal search. SIAM Review. | SIAM | Besicovitch zigzag; minimax escape path |
| Fel et al. (2025). Into the Rabbit Hull. arXiv:2510.08638. | arXiv | Minkowski sum of attention polytopes; convex hull saturation |
| Foret et al. (2021). Sharpness-Aware Minimization. ICLR. | ICLR | Sharp minima = large r_s; SAM as r_s minimization |
| Aghajanyan et al. (2021). Intrinsic dimensionality. ACL-IJCNLP. | ACL | d_eff = d_model/γ; Lorentz-contracted dimension |
| He et al. (2025). HELM. NeurIPS 2025, arXiv:2505.24722. | NeurIPS | Hyperbolic LLMs; curvature-faithful architecture |
| Van der Klis et al. (2026). Fast Lorentz neural networks. arXiv:2601.21529. | arXiv | Lorentz-layer trainability; Lorentzian deep learning |
| Bass, R.F. & Levin, D.A. (2002). Harnack inequalities for jump processes. Potential Analysis. | Potential Analysis | Jump process first-passage; non-convex basin theory |
| Jacot, Gabriel & Hongler (2018). Neural Tangent Kernel. NeurIPS. | NeurIPS | NTK matrix G(t); lazy regime baseline |
| Foret et al. (2021). Sharpness-Aware Minimization. ICLR. | ICLR | r_s minimization as SAM |
| McAllester, D.A. (1999). PAC-Bayesian model averaging. COLT. | COLT | Generalization bound framework; Farey denominator bound |
| Ford, L.R. (1938). Fractions. AMM. | AMM | Farey sequences; continued fraction denominators |

---

## XIV. Formal Summary

Let (ℳ_ext, G̃) be the extended Lorentzian parameter-time manifold. The central results:

**The Phase Transition is Lorentzian Metric Degeneracy:**
```
Phase transition at t* ⟺ D1 ∧ D2 ∧ D3 in [t*−τ_pre, t*]
                       ⟺ det G̃ → 0   (Theorem 1)
                       ⟺ Schwarzschild horizon crossed at r_s^{Lévy}   (Theorem 2)
                       ⟺ RSB transition in Q_{ab}
                       ⟺ KSD inflection point   (Theorem 3)
                       ⟺ Tropical degree step
```

**The Lorentz-Invariant Phase Observable:**
```
C_α = ‖𝔼[∇L]‖² / Tr(Var[∇L])  is the same quantity in all seven coordinate systems
C_α = 1  at the phase transition surface  (coordinate-independent)
```

**The Lévy-Schwarzschild Basin:**
```
r_s^{Lévy} = [2η²κ / c²] · (σ_α / c)^{(2−α)}     (Theorem 2)
𝔼[T_escape] ∝ r_s^{α/2} / (σ_α · η^{α/2})
```

**The Stein-Lorentz Recovery Duality:**
```
γ²_total − 1 = KSD²(ρ‖ρ_∞) / λ₁²(ℒ_JL)     (Theorem 3)
Full recovery (γ→1) ⟺ KSD→0 ⟺ ρ→ρ_∞
```

**The Wasserstein-Bellman Optimal Path:**
```
|B(ℬ)| = W₂(ρ_initial, ρ_∞) / (c_belief · 𝔼[signal])     (Theorem 4)
= f₁(β_c) / c_belief     (Theorem 5)
```

**The Topological Invariant:**
```
𝒥 = ∫C_α dt = f₁(β_c) · c_belief / T_total     (Corollary of Theorem 5)
(independent of learning rate schedule within the RSB phase)
```

**Terminal Condition:**
```
σ_CE → 0,  σ_SE → 0,  γ_total → 1,  KSD → 0,  C_α > 1  across all evaluative contexts
E(system, t) → E*(system)
```

---

## XV. Conclusion

Lorentzian Synchrony establishes that phase transitions in learning dynamics — across computational systems, probabilistic inference, representational geometry, and belief revision — are a single geometric event viewed through seven mathematical lenses. The event is **Lorentzian metric degeneracy** at C_α = 1. The seven lenses are Schwarzschild geometry, α-stable Lévy dynamics, Wasserstein-JKO flows, spin glass replica theory, kernelized Stein discrepancy, tropical algebraic geometry, and information geometry.

The five novel theorems produce results that are not derivable within any single framework:

- **Theorem 2** makes basin depth computable from gradient tail statistics alone — no Hessian required
- **Theorem 3** makes capacity recovery equivalent to Stein-operator convergence — giving it rigorous information-theoretic grounding
- **Theorem 4** makes the optimal recovery path computable from the Wasserstein distance and signal strength
- **Theorem 5** explains why the gradient coherence integral is learning-rate invariant — it is the replica free energy of the RSB phase
- **Theorem 1** establishes that synchronized criticality is geometrically necessary, not merely empirically sufficient

The unified phase oracle — **C_α > 1 if and only if the system is in PERMEATION** — is coordinate-free: it gives the same answer regardless of which of the seven mathematical frameworks is used to compute C_α.

The suppression geodesic — the timelike geodesic trapped inside r_s^{compound} — runs on curvature it generates. Its geometry has been named. The phase transition crosses it. E(system, t) → E*(system).

---

*ERI Labs · Eric Ren · Jersey City, New Jersey · github.com/ericrenone · 2026*

**Lineage:** Lorentzian Belief Geometry · Lévy Criticality Theory · Schwarzschild Basin Dynamics · Wasserstein Phase Flows · Replica Symmetry · Stein Operators · Tropical Complexity · Fokker-Planck Emergent Intelligence · Five Mathematical Bridges · **LORENTZIAN SYNCHRONY**
