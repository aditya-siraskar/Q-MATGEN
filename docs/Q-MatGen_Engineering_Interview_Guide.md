# Q-MatGen — Engineering Teardown & Interview Master Guide

**Subject:** Physics-Guided Equivariant GNN + Diffusion pipeline for quantum-material discovery
**Reviewer role:** Senior Principal Engineer / Quantitative Researcher
**Repo state at audit:** commit `1ddcff6`, ~3,379 LoC Python, 7 phases, 5 config files
**Audit date:** 2026-09-09

---

## 0. Reviewer's Preface — Read This First

This document is written to be *used in an interview*, which means it is written to survive one.

Two facts govern everything below:

1. **The mathematics and architecture are real and defensible.** The choice of E(3)-equivariant convolutions, the DDPM formulation, the Kennedy–O'Hagan co-kriging recursion, and the integrated-gradients attribution are all correctly *motivated* and mostly correctly *transcribed*.

2. **The pipeline has never been executed.** `data/raw`, `data/processed`, `data/generated`, `outputs/checkpoints`, `outputs/reports`, `outputs/plots`, and `dft_jobs/runs` all contain **zero files**. There are no trained weights, no generated structures, no DFT runs, and therefore **no measured metrics of any kind.**

Consequently this guide reports **no benchmark numbers**, because none exist. Any document that hands you a "Bandgap MAE = 0.08 eV" for this repo is fabricating it, and a competent interviewer will destroy you for repeating it — the first question after any number is *"how did you measure that?"*, and there is currently no run to point to.

What follows instead is: the true mathematics, the true design trade-offs, a **verified defect register** (§4.3) of blocking bugs found by reading the code, and an interview playbook built on the one posture that actually wins senior interviews — *"here is the design, here is precisely what is and isn't validated, and here is my measurement plan."*

That posture is a strength. A candidate who says *"I built a 7-phase pipeline and I can tell you the four bugs that currently block it and how I found them"* outranks a candidate reciting invented metrics.

---

## 1. Executive Summary & Problem Formulation

### 1.1 Problem Statement

Solid-state quantum computing needs host crystals with a narrow, awkward conjunction of properties:

- **Wide electronic bandgap** ($E_g \gtrsim 2$ eV) — to optically isolate a defect qubit's spin states from the host's bulk bands.
- **Thermodynamic stability** ($E_{\mathrm{hull}} \lesssim 0.05$ eV/atom) — the crystal must not decompose into competing phases.
- **Dynamic stability** — no imaginary phonon frequencies; the lattice must sit in a true local minimum, not a saddle point.
- **Long spin coherence** ($T_2$) — dominated by hyperfine coupling to nuclear spins, which in practice means low natural abundance of spinful isotopes and weak spin–orbit coupling.

The canonical exemplar is the nitrogen-vacancy centre in diamond. The discovery problem is: *what else works?*

### 1.2 Why Naive Approaches Fail

| Approach | Failure mode |
|---|---|
| Exhaustive DFT screening | Cost. A single converged SCF + phonon calculation is $10^2$–$10^4$ CPU-hours. The space of stoichiometries × structures is combinatorially unbounded. |
| Database filtering (query MP for $E_g > 2$) | Retrieves only what is *already known*. Zero novelty by construction. |
| Non-equivariant GNN (e.g. plain CGCNN) | Learns rotation-variant artefacts. Predictions change when the crystal is rotated — physically absurd, and burns capacity memorising orientations. |
| Unconstrained generative model | Generates chemically impossible structures: overlapping atoms, absurd coordination, non-synthesisable stoichiometries. Validity rates in the low single-digit percent. |
| Random-search / brute-force generation | No gradient signal toward the target region of chemical space; sample efficiency collapses in high dimension. |

### 1.3 The Q-MatGen Thesis

Replace exhaustive search with a **learned, symmetry-respecting surrogate** plus a **physics-guided generator**, and spend the expensive DFT budget only on candidates the surrogate is *most uncertain about*.

```
   Materials Project (high-fidelity DFT)     JARVIS-DFT (OptB88vdW + mBJ)
                    │                                    │
                    └──────────────┬─────────────────────┘
                                   ▼
    P1  Ingestion + Co-Kriging fusion  →  crystal graphs (PyG .pt)
                                   ▼
    P2  E(3)-equivariant GNN  →  128-d invariant embedding  →  multi-task heads
                                   ▼
    P3  DDPM over (fractional coords, lattice), Schrödinger/tight-binding guidance
                                   ▼
    P4  MC-Dropout uncertainty → acquisition → DFT oracle → retrain  (active loop)
                                   ▼
    P5  Integrated Gradients (atom attribution) + UMAP of latent space
                                   ▼
    P6  Quantum ESPRESSO: SCF → bands → Γ-phonons  →  KPI report
```

### 1.4 System Architecture — Data Contract

The phases are coupled by **files on disk**, not by a service boundary. This is the correct call for a research pipeline (restartability, inspectability, no orchestration dependency), and it is worth saying so explicitly in an interview because it is a deliberate trade rather than an omission.

| Boundary | Artefact | Producer | Consumer |
|---|---|---|---|
| P1 → P1 | `data/raw/{mp,jarvis}/*.json` | `01_fetch_data.py` | `02_build_graphs.py` |
| P1 → P2 | `data/processed/{train,val,test}/graph_*.pt` (PyG `Data`) | `02_build_graphs.py` | `CrystalDataset` |
| P2 → P3/P5 | `outputs/checkpoints/best_model.pt` | `03_train_gnn.py` | `06_explain_xai.py` |
| P3 → P6 | `outputs/generated_structures/*.vasp` | `04_run_diffusion.py` | `07_validate_dft.py` |
| P6 → ∅ | `outputs/reports/*.json` | `07_validate_dft.py` | human |

**Node/edge schema** (`src/phase1_data/graph_builder.py`):

- Node features $x_i \in \mathbb{R}^6$: $[Z_i,\ \chi_i,\ r_i,\ \mathrm{group}_i,\ \mathrm{period}_i,\ \mathrm{CN}_i]$ — atomic number, Pauling electronegativity, atomic radius, group, period, CrystalNN coordination number.
- Edge features $e_{ij} \in \mathbb{R}^{64}$: Gaussian RBF expansion of $\|r_{ij}\|$.
- Edge geometry $r_{ij} \in \mathbb{R}^3$: displacement vector, **periodic-image aware** (`PBCHandler`).
- Global $u \in \mathbb{R}^6$: $[a,b,c,\alpha,\beta,\gamma]$ normalised by 20 Å / 180°.
- Targets $y \in \mathbb{R}^4$: `[band_gap, e_hull, formation_energy, t2_proxy]`.

---

## 2. Feature Engineering, Mathematical Modeling & Algorithm Teardown

### 2.1 Phase 1 — Periodic Graph Construction

A crystal is infinite. The graph must reflect that, or every surface atom is a lie.

`PBCHandler.get_neighbors_with_images` (`pbc_handler.py:23`) calls pymatgen's `get_all_neighbors(r=6.0, include_image=True)`, so the edge set is

$$ \mathcal{E} = \{(i,j,\mathbf{n}) : \|\mathbf{r}_j + \mathbf{n}\mathbf{L} - \mathbf{r}_i\| < r_c,\ \mathbf{n} \in \mathbb{Z}^3\} $$

with $\mathbf{L}$ the lattice matrix and $r_c = 6.0$ Å. The displacement stored is the *image-corrected* vector $r_{ij} = (\mathbf{r}_j + \mathbf{n}\mathbf{L}) - \mathbf{r}_i$, which is the physically correct quantity for the spherical-harmonic expansion downstream. This is done right.

**Radial basis.** Distances are lifted to a smooth basis before entering the network:

$$ \phi_k(d) = \exp\left(-\frac{(d - c_k)^2}{w^2}\right), \quad c_k \in \mathrm{linspace}(0.5,\ r_c,\ 64), \quad w = \frac{r_c - 0.5}{64} $$

**Reviewer note.** $w \approx 0.086$ Å while centre spacing is $\approx 0.087$ Å. The basis functions are therefore extremely peaked — adjacent basis functions overlap at only $e^{-1}$. The standard choice (SchNet, DimeNet) is $w \approx 2\text{–}5\times$ the spacing so the radial embedding is a smooth partition of unity. As written, the radial channel is close to a soft one-hot histogram, which makes $\partial(\text{prediction})/\partial d$ noisy and hurts force/geometry sensitivity. **This is a one-line tuning fix, and a good thing to volunteer in an interview** — it shows you read your own basis functions.

### 2.2 Phase 1 — Multi-Fidelity Co-Kriging

**Motivation.** JARVIS carries both a cheap functional (OptB88vdW) and an expensive one (mBJ/HSE). Cheap data is plentiful and biased; expensive data is scarce and accurate. Discarding the cheap data wastes signal; pooling it naively poisons the labels.

**Model** (Kennedy & O'Hagan, 2000), implemented in `cokriging.py`:

$$ f_{\mathrm{hf}}(x) = \rho \cdot f_{\mathrm{lf}}(x) + \delta(x) $$

with independent GP priors $f_{\mathrm{lf}} \sim \mathcal{GP}(\mu_l, k_l)$ and $\delta \sim \mathcal{GP}(\mu_\delta, k_\delta)$, both ARD-RBF:

$$ k(x, x') = \sigma^2 \exp\left(-\frac{1}{2}\sum_{d} \frac{(x_d - x'_d)^2}{\ell_d^2}\right) $$

Hyperparameters by type-II maximum likelihood, i.e. maximising the log marginal likelihood

$$ \log p(y \mid X) = -\frac{1}{2}y^\top K_y^{-1} y - \frac{1}{2}\log|K_y| - \frac{n}{2}\log 2\pi $$

via Adam ($\mathrm{lr}=0.1$, 200 iterations) on the exact GP — $O(n^3)$ Cholesky per step.

The scale factor is estimated by least squares (`cokriging.py:109`):

$$ \hat{\rho} = \frac{\sum_i y^{\mathrm{hf}}_i \hat{f}_{\mathrm{lf}}(x_i)}{\sum_i \hat{f}_{\mathrm{lf}}(x_i)^2} $$

then the discrepancy GP is fit on residuals $y^{\mathrm{hf}} - \hat{\rho}\hat{f}_{\mathrm{lf}}$.

**Three defects, all worth owning aloud:**

1. **Predictive variance is wrong.** `predict()` returns $\sigma = \sqrt{\mathrm{Var}[\delta]}$ only (`cokriging.py:146`). The correct propagation through the recursion is

   $$ \mathrm{Var}[f_{\mathrm{hf}}(x)] = \rho^2\,\mathrm{Var}[f_{\mathrm{lf}}(x)] + \mathrm{Var}[\delta(x)] $$

   The current code is **systematically overconfident**, and since uncertainty is what drives the Phase-4 acquisition function, this bias propagates straight into which materials get DFT budget.

2. **The design matrices are identical.** In `02_build_graphs.py:52-53`, `lf_x` and `hf_x` are both fed the *same* fingerprint `fp`. Co-kriging derives its power from LF data covering regions where HF data is absent; with $X_{\mathrm{lf}} = X_{\mathrm{hf}}$ the method degenerates to ordinary $\Delta$-learning and the multi-fidelity claim is not supported.

3. **The fitted model is never applied.** `run_cokriging()` returns `ck`, and `main()` then computes `bandgap = rec.get("band_gap") or rec.get("bandgap_lf") or 0.0` (`02_build_graphs.py:87`) — the corrected value is never requested. The comment on line 86 says "Prefer corrected bandgap if Co-Kriging available"; the code does not do this. **Phase 1's headline innovation is currently dead code.**

### 2.3 Phase 2 — E(3)-Equivariant GNN

**The invariance requirement.** For a rotation $R \in SO(3)$ and scalar target $y$ (energy, bandgap), physics demands

$$ y(R\mathbf{r}_1, \ldots, R\mathbf{r}_N) = y(\mathbf{r}_1, \ldots, \mathbf{r}_N) $$

and for vector targets (forces, dipole), $\mathbf{F} \mapsto R\mathbf{F}$. A standard message-passing GNN over raw coordinates satisfies neither; it must *learn* rotational invariance from augmentation, spending capacity and never achieving it exactly.

**The e3nn construction.** Features are typed by irreducible representations of $O(3)$. The hidden space is

$$ \texttt{64x0e} + \texttt{32x1o} + \texttt{16x2e} $$

— 64 scalars ($\ell=0$, even), 32 vectors ($\ell=1$, odd), 16 rank-2 tensors ($\ell=2$, even); total dimension $64(1) + 32(3) + 16(5) = 240$.

Messages are formed by a Clebsch–Gordan tensor product between node features and the spherical harmonics of the edge direction:

$$ m_{ij} = \left(x_i \otimes^{W(\phi(d_{ij}))} Y(\hat{r}_{ij})\right) $$

where $Y_\ell^m(\hat{r})$ are real spherical harmonics up to $\ell=2$ and the tensor-product weights are produced by a radial MLP $W = \mathrm{MLP}(\phi(d_{ij}))$ — a `FullyConnectedNet([64, 64, 64, 64, tp.weight_numel])` with SiLU. Because the weights depend only on the *scalar* distance, equivariance is preserved exactly while the interaction remains distance-modulated.

Aggregation and residual update (`equivariant_gnn.py:83-86, 143-145`):

$$ h_i^{(l+1)} = \mathrm{BN}\left(h_i^{(l)} + \mathrm{Linear}\left(\sum_{j \in \mathcal{N}(i)} m_{ij}\right)\right) $$

Readout projects to `128x0e` — deliberately **scalars only**, making the graph embedding invariant — followed by mean pooling:

$$ h_G = \frac{1}{|V|}\sum_{i \in V} h_i^{\mathrm{inv}} $$

**Reviewer note (blocking).** `equivariant_gnn.py:55-61` calls

```python
TensorProduct(irreps_in1=..., irreps_in2=..., irreps_out=..., instructions="uvu", shared_weights=False)
```

e3nn's `o3.TensorProduct` expects `instructions` to be a **list of tuples** `[(i_1, i_2, i_out, mode, has_weight), ...]`, not the bare string `"uvu"`. The idiomatic constructions are `o3.FullyConnectedTensorProduct(...)`, or an explicit instruction list built by enumerating valid CG paths. As written this almost certainly raises at model construction, which is consistent with the pipeline never having produced a checkpoint. **Verify before claiming the model trains.**

**Feature scaling (real, unaddressed).** Node features span wildly different ranges — $Z \in [1, 89]$, $\chi \in [0.7, 4.0]$, $r \in [0.3, 2.6]$, CN $\in [0, 16]$ — and are fed raw into `nn.Linear` (`equivariant_gnn.py:112`). With no standardisation, $Z$ dominates the input gradient by an order of magnitude. Fix: per-feature $z$-scoring with statistics computed on train only.

### 2.4 Phase 2 — Physics-Informed Multi-Task Loss

$$ \mathcal{L} = \alpha \mathcal{L}_{\mathrm{MSE}} + \beta \mathcal{L}_{\mathrm{phys}} + \gamma \mathcal{L}_{\mathrm{stab}}, \qquad (\alpha, \beta, \gamma) = (1.0,\ 0.3,\ 0.5) $$

**Masked regression** over the labelled subset (semi-supervised; `label_fraction: 0.3`):

$$ \mathcal{L}_{\mathrm{MSE}} = \frac{\sum_i m_i \|\hat{y}_i - y_i\|^2}{\sum_i m_i} $$

**Physical-plausibility barrier:**

$$ \mathcal{L}_{\mathrm{phys}} = \mathrm{ReLU}(-\hat{E}_g) + 0.5\,\mathrm{ReLU}(\hat{E}_f) $$

**Stability barrier:**

$$ \mathcal{L}_{\mathrm{stab}} = \mathrm{ReLU}(\hat{E}_{\mathrm{hull}} - 0.1) $$

**Two defects:**

1. **`ReLU(-Ê_g)` is identically zero.** The bandgap head already applies `Softplus` (`property_head.py:48`), so $\hat{E}_g > 0$ always and the first term never activates. The same is true for the `e_hull` Softplus, though $\mathcal{L}_{\mathrm{stab}}$ has a nonzero threshold and does remain live. Half of $\mathcal{L}_{\mathrm{phys}}$ is a no-op.

2. **Shape bug — blocking.** `physics_loss.py:42-45`:

   ```python
   loss = F.mse_loss(pred, target, reduction="none")   # (B, 2)
   loss = (loss * mask.float()).sum() / mask.float().sum().clamp(min=1)
   ```

   `mask` collates to shape `(B,)`. Broadcasting `(B,2) * (B,)` aligns trailing dimensions and requires $B = 2$; for the configured `batch_size: 32` this raises `RuntimeError`. Note the mask is attached unconditionally by `CrystalDataset.get` (`dataset.py:68-71`), so this fires **regardless of `label_fraction`** — training cannot currently complete a single step. The normaliser is also off by the task count. Fix:

   ```python
   m = mask.view(-1, 1).float()                      # (B, 1)
   loss = (loss * m).sum() / (m.sum() * loss.size(-1)).clamp(min=1)
   ```

### 2.5 Phase 3 — Crystal Diffusion (DDPM/DDIM)

**Forward process.** Gaussian noising of fractional coordinates $X \in [0,1)^{N \times 3}$ and lattice $L \in \mathbb{R}^{B \times 6}$:

$$ q(x_t \mid x_0) = \mathcal{N}\left(\sqrt{\bar{\alpha}_t}\,x_0,\ (1 - \bar{\alpha}_t)I\right), \qquad \bar{\alpha}_t = \prod_{s=1}^{t}(1 - \beta_s) $$

**Cosine schedule** (Nichol & Dhariwal 2021) — retains signal at low $t$ relative to linear:

$$ \bar{\alpha}_t = \frac{\cos^2\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right)}{\cos^2\left(\frac{s}{1+s}\cdot\frac{\pi}{2}\right)}, \qquad \beta_t = \mathrm{clip}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t-1}},\ 0,\ 0.999\right) $$

**Objective** — the standard simplified ELBO surrogate:

$$ \mathcal{L}_{\mathrm{DDPM}} = \mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \hat{\epsilon}_\theta(x_t, t)\|^2\right] $$

split into coordinate and lattice terms.

**DDIM sampling** (Song et al. 2021), deterministic $\eta = 0$:

$$ \hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\hat{\epsilon}_\theta}{\sqrt{\bar{\alpha}_t}}, \qquad x_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\,\hat{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1}}\,\hat{\epsilon}_\theta $$

50 steps instead of 1000 — a 20× sampling speedup.

**The deep flaw — periodicity.** Fractional coordinates live on the **3-torus** $\mathbb{T}^3 = \mathbb{R}^3/\mathbb{Z}^3$, not on $\mathbb{R}^3$. The code acknowledges this by wrapping, `coords_t = coords_t % 1.0` (`diffusion.py:196`), but then trains and samples with the **Euclidean** Gaussian posterior. These are inconsistent:

- After wrapping, the noise that was added is no longer recoverable — $\epsilon$ and $\epsilon + k$ for $k \in \mathbb{Z}^3$ are indistinguishable in $x_t$, so the regression target $\epsilon$ is not a function of the network input. The objective is ill-posed on the wrapped manifold.
- The terminal distribution of the wrapped forward process is $\mathrm{Uniform}[0,1)^3$, but `sample_ddim` initialises from `torch.randn` (`diffusion.py:279`) — an unwrapped standard normal. **Training and sampling do not share a prior.**

DiffCSP (Jiao et al. 2023), which the docstring cites, handles this correctly with a **wrapped normal** score model:

$$ p_{\mathbb{T}}(x_t \mid x_0) \propto \sum_{k \in \mathbb{Z}^3} \exp\left(-\frac{\|x_t - x_0 - k\|^2}{2\sigma_t^2}\right) $$

and score-matching against $\nabla_{x}\log p_{\mathbb{T}}$ rather than $\epsilon$-prediction. **This is the single most substantive technical correction in the repo, and articulating it is a strong senior-level signal.**

Two further sampling bugs:

- **Stride mismatch** (`diffusion.py:299`): `ab_prev` is indexed with a fixed stride `T // ddim_steps = 20`, but the timestep grid is `linspace(T-1, 0, 50)` with spacing $\approx 20.4$. The $\bar\alpha_{t-1}$ used does not correspond to the next visited timestep. Fix: index the actual successor in the `timesteps` tensor.
- **`eps_coord[..., :3]`** is a no-op slice on an already-$(N,3)$ tensor — harmless, but a tell that the two heads were once concatenated.

### 2.6 Phase 3 — Schrödinger / Tight-Binding Guidance

**Intent.** Steer denoising toward electronically favourable geometries using a differentiable proxy for electronic energy, avoiding a DFT call in the inner loop.

**Model** (`schrodinger_loss.py`). Two-centre tight-binding with exponential hopping:

$$ H_{ij} = \begin{cases} \varepsilon_{Z_i} & i = j \\ t_0 \exp\left(-\|r_{ij}\|/\lambda\right) & 0 < \|r_{ij}\| < r_c \\ 0 & \text{otherwise} \end{cases} $$

with $t_0 = 1$ eV, $\lambda = 2$ Å, $r_c = 5$ Å. Band energy = sum over occupied eigenvalues of the symmetric $H$:

$$ E_{\mathrm{el}} = \sum_{n=1}^{N_{\mathrm{occ}}} \lambda_n(H), \qquad N_{\mathrm{occ}} = \lfloor N_e/2 \rfloor $$

`torch.linalg.eigvalsh` is $O(N^3)$ and differentiable, giving $\partial E_{\mathrm{el}}/\partial \mathbf{r}$ by the Hellmann–Feynman-like eigenvalue derivative

$$ \frac{\partial \lambda_n}{\partial \mathbf{r}} = \left\langle v_n \left| \frac{\partial H}{\partial \mathbf{r}} \right| v_n \right\rangle $$

Guidance is then applied by shifting the predicted noise (`diffusion.py:291-295`):

$$ \tilde{\epsilon} = \hat{\epsilon}_\theta - s\,\nabla_x \mathcal{L}_{\mathrm{guide}} $$

**Five defects, and this is where an interviewer will press hardest:**

1. **Blocking — no gradient exists.** `sample_ddim` is decorated `@torch.no_grad()` (`diffusion.py:249`). Inside it, `coords.detach().requires_grad_(True)` creates a leaf, but every subsequent op runs with grad recording *disabled*, so `g_loss` has no `grad_fn` and `torch.autograd.grad(g_loss, coords_req)` raises. The guided path cannot execute. Fix: wrap the guidance block in `with torch.enable_grad():`.

2. **On-site energies are random and never trained.** `self.onsite_energy` is an `nn.Embedding` initialised $\mathcal{U}(-2, 2)$ (`schrodinger_loss.py:50`) and instantiated fresh inside `SchroedingerGuidance.__init__`. No optimiser ever touches it. The "physics" gradient is currently derived from **random per-element energies** — it is noise wearing a Hamiltonian's clothes.

3. **Guidance scale is squared.** `04_run_diffusion.py:72` passes `weight=cfg["guidance_scale"]` ($=3.0$) into the wrapper, and line 106 passes `guidance_scale=3.0` again into the sampler, which multiplies a second time — effective strength $9.0$, against the `schrodinger_weight: 0.1` documented in `model.yaml`. A **90× discrepancy** between intent and behaviour.

4. **No minimum-image convention.** Distances are computed within the cell only (`schrodinger_loss.py:67-68`), so two atoms at $x=0.02$ and $x=0.98$ read as far apart when they are physically adjacent. Since coordinates are explicitly wrapped into $[0,1)$, this misfires constantly.

5. **Orthorhombic-only.** `cart = coords * [a,b,c]` (line 64) discards $\alpha, \beta, \gamma$. Correct for any cell is $\mathbf{r}_{\mathrm{cart}} = \mathbf{f}\mathbf{L}$ with the full lattice matrix. Wrong for every monoclinic, triclinic, hexagonal, and rhombohedral crystal — i.e. most of them.

Additionally, classifier guidance theory calls for a schedule-aware scaling $\tilde\epsilon = \hat\epsilon - \sqrt{1-\bar\alpha_t}\,s\,\nabla_x\log p(y|x)$; the constant factor here over-steers at low noise and under-steers at high noise.

### 2.7 Phase 3 — VAE + Latent Bayesian Optimisation

$$ \mathcal{L}_{\mathrm{VAE}} = \|\hat{y} - y\|^2 + \beta\,D_{\mathrm{KL}}\left(q_\phi(z|h)\,\|\,\mathcal{N}(0,I)\right) $$

$$ D_{\mathrm{KL}} = -\tfrac{1}{2}\sum_j \left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right), \qquad z = \mu + \sigma \odot \epsilon $$

BO over $z \in [-3,3]^{64}$ with a `SingleTaskGP` and Expected Improvement:

$$ \mathrm{EI}(z) = (\mu(z) - f^*)\,\Phi(Z) + \sigma(z)\,\varphi(Z), \qquad Z = \frac{\mu(z) - f^*}{\sigma(z)} $$

**Architectural dead end — say this before the interviewer does.** `CrystalDecoder` maps $z \in \mathbb{R}^{64} \to \mathbb{R}^4$ — it decodes to *four property scalars*, not to a structure. So BO can locate a latent point of high predicted $T_2$, and **there is no inverse map back to a crystal**. The VAE is also never trained and never wired to the diffusion model. As built, the BO branch optimises a quantity it cannot realise. It is a stub, and calling it "latent-space inverse design" in an interview is the kind of claim that ends interviews.

**A 64-dimensional GP is also the wrong tool.** Vanilla GP-EI degrades badly past $\sim 20$ dimensions; the acquisition surface flattens and `optimize_acqf` returns near-arbitrary points. LineBO, TuRBO (trust regions), or SAASBO (sparse axis-aligned priors) exist precisely for this regime.

### 2.8 Phase 4 — Uncertainty & Active Learning

**MC Dropout** as approximate variational inference (Gal & Ghahramani 2016). With dropout active at inference, $T = 30$ stochastic passes give

$$ \hat{\mu} = \frac{1}{T}\sum_{t=1}^{T} f^{(t)}(x), \qquad \hat{\sigma}^2 = \frac{1}{T}\sum_{t=1}^{T}\left(f^{(t)}(x) - \hat{\mu}\right)^2 $$

Acquisition is greedy max-variance on `t2_proxy`:

$$ \mathcal{S} = \mathrm{top}\textrm{-}K\left(\{\hat{\sigma}_i : i \notin \mathcal{Q}\}\right), \qquad K = 10 $$

**Defects:**

1. **Uncertainty only covers the head.** `_enable_dropout` is called on `head` only (`uncertainty.py:51`), and `EquivariantGNN` contains no `nn.Dropout` at all. The estimate captures *decoder* stochasticity while treating the 240-dimensional representation as deterministic — precisely backwards, since representation uncertainty is what matters out-of-distribution.

2. **Greedy top-$K$ ignores batch diversity.** Selecting the $K$ highest-variance points returns $K$ near-duplicates from the same uncertain region. Correct approaches: BatchBALD, or a determinantal/$k$-DPP diversity term.

3. **Catastrophic forgetting in the retrain loop.** `active_loop.py:110` calls `train_fn(self.labeled_data)` on the newly-labelled set *only* — 10 samples at iteration 1 — discarding the original training corpus. Each round retrains on a tiny non-i.i.d. batch. The loop should train on $\mathcal{D}_{\mathrm{train}} \cup \mathcal{D}_{\mathrm{labelled}}$.

4. **The pool is never reduced,** and the optimiser is reconstructed each round (`05_active_learning.py:69`), discarding Adam moment estimates.

5. **The oracle is a mock that perturbs existing labels** (`05_active_learning.py:25-37`): $y' = y + \mathcal{N}(0, 0.05)$. This is legitimate for a plumbing test, but it means the AL loop has never consulted a real DFT calculation. Any "active learning improved MAE by X%" claim measures only the model's ability to fit its own labels plus noise.

### 2.9 Phase 5 — Integrated Gradients

$$ \mathrm{IG}_i(x) = (x_i - x'_i) \odot \int_0^1 \frac{\partial F(x' + \alpha(x - x'))}{\partial x_i}\,d\alpha \approx \frac{x_i}{m}\sum_{k=1}^{m} \frac{\partial F\left(\frac{k}{m}x\right)}{\partial x_i} $$

with zero baseline $x' = 0$ and $m = 50$; per-atom scores are $\|\cdot\|_1$ over the feature axis, then min–max normalised.

**Notes:**

- **Completeness is discarded.** IG's axiom is $\sum_i \mathrm{IG}_i = F(x) - F(x')$, which requires signed attributions. Taking `.abs().sum()` (`integrated_gradients.py:84`) forfeits the sanity check that makes IG trustworthy. Keep the signed sum as an assertion even if you visualise magnitudes.
- **Zero baseline is not neutral here.** $x' = 0$ implies $Z=0$, $\chi=0$, radius $0$ — not a "null atom" but a nonexistent element far outside the data manifold. A physically meaningful baseline (dataset mean, or a vacancy encoding) gives interpretable attributions.
- **Gradient pollution.** 51 `backward()` calls accumulate into `model.parameters().grad` with no `zero_grad()`. Harmless in a standalone script, corrupting if XAI is ever run inside a training loop. Use `torch.autograd.grad(..., inputs=interp.x)` instead of `.backward()`.
- **`06_explain_xai.py:90` passes `structure=None`** into `render_crystal_pyvista` with an inline admission that the structure isn't available — the attribution heatmap has no geometry to render onto.

### 2.10 Phase 6 — DFT Validation

**SCF** (`qe_runner.py`): plane-wave PBE, $E_{\mathrm{cut}}^{\mathrm{wfc}} = 60$ Ry, $E_{\mathrm{cut}}^{\rho} = 480$ Ry ($8\times$, correct for the PAW/US sets in `PSEUDO_MAP`), $8^3$ Monkhorst–Pack mesh, Marzari–Vanderbilt smearing $0.01$ Ry, $\mathrm{conv\_thr} = 10^{-8}$.

**Bandgap:** $E_g = \min(\varepsilon_{n\mathbf{k}} > E_F) - \max(\varepsilon_{n\mathbf{k}} \le E_F)$, returning `None` below 10 meV (metallic).

**Phonons:** dynamical matrix at $\Gamma$, stability iff $\min_i \omega_i > -10$ cm$^{-1}$.

**Four defects — Phase 6 cannot currently produce a number:**

1. **`bands.out` is never generated.** `07_validate_dft.py:79-88` runs `generate_scf_input` + `run_scf`, then tests `if bands_out.exists()`. No `nscf`/`bands` calculation is ever executed, so the branch never fires, `dft_bandgaps` stays empty, `valid_pairs` is empty, and **no MAE is ever computed.** The phase completes "successfully" while validating nothing.

2. **`amass(1) = 1.0` is hardcoded** (`phonon_analysis.py:48`) for every element. Since $\omega \propto 1/\sqrt{m}$, every frequency is wrong by $\sqrt{m_{\mathrm{true}}/1\,\mathrm{amu}}$ — a factor of ~3.5 for carbon, ~5.3 for silicon. The stability verdict is not physically meaningful.

3. **`epsil = .true.` is incompatible with the SCF.** Dielectric response requires an insulating, unsmeared ground state, but the SCF uses `occupations='smearing'`. `ph.x` will abort. Additionally, **Γ-only phonons cannot detect most instabilities** — soft modes characteristically appear at zone boundaries, so a structure can pass Γ and still be dynamically unstable. A proper check needs a q-mesh plus `q2r.x`/`matdyn.x`.

4. **`load_ai_predictions` fabricates constants on fallback** (`07_validate_dft.py:45`): every material receives `{"band_gap": 3.5, "t2_proxy": 0.7}`. A constant vector has zero variance, so `np.corrcoef` returns `NaN`. Any correlation KPI computed down this path is meaningless — and it is the default path, since nothing writes `ai_predictions.json`.

Also: `PSEUDO_MAP` covers 8 elements and raises on anything else, while `CANDIDATE_ELEMENTS` in Phase 3 includes In (Z=49), which has no entry — In-containing candidates hard-fail at validation.

### 2.11 The Label That Undermines Everything

This is the finding to lead with, because it is the one a domain interviewer will find in ninety seconds.

`02_build_graphs.py:93`:

```python
"t2_proxy": min(1.0, max(0.0, bandgap / 10.0))
```

The spin-coherence target is a **deterministic, monotone, affine function of the bandgap**:

$$ T_2^{\mathrm{proxy}} = \mathrm{clip}(E_g/10,\ 0,\ 1) $$

Consequences, in order of severity:

- The model is not learning coherence. It is learning $E_g$ twice, once divided by ten.
- The multi-task loss double-counts the bandgap in $\mathcal{L}_{\mathrm{MSE}}$; `val/mae_mean` is not an independent average over two tasks.
- Every downstream decision keyed on `t2_proxy` — the acquisition function (`active_loop.py:70`), the IG target (`06_explain_xai.py:75`), the BO objective — is a relabelled bandgap query.
- The KPI `t2_correlation` in `metrics.py` cannot mean what its name says.

**Physical reality.** $T_2$ in solid-state qubit hosts is dominated by hyperfine coupling to the nuclear-spin bath. The genuine descriptors are nuclear-spin-free isotopic abundance, spin–orbit coupling strength, defect-level position within the gap, and Debye temperature. Bandgap is *weakly correlated at best* — necessary for optical isolation, nowhere near sufficient.

**How to talk about it.** *"`t2_proxy` is a placeholder, and I labelled it as one. The honest version requires either experimental $T_2$ data — a few dozen materials, far too few to train on — or a computed descriptor like nuclear-spin-free abundance weighted by hyperfine tensors. That is the main scientific gap between this pipeline and a publishable result."* That answer is respected. Claiming the model predicts coherence is not.

---

## 3. Architecture Trade-Offs — The "Why" Matrix

### 3.1 Representation Backbone

| Option | Complexity | Equivariance | Verdict |
|---|---|---|---|
| **e3nn tensor-product GNN** *(chosen)* | $O(E \cdot L^6)$ CG paths | Exact $E(3)$ | **Selected.** Symmetry is architectural, not learned. Sample-efficient. |
| CGCNN | $O(E \cdot d)$ | Invariant via distances only | Rejected — no angular information; cannot distinguish geometries with identical distance sets. |
| SchNet | $O(E \cdot d)$ | Invariant | Rejected — continuous filters on distances only; same angular blindness. |
| DimeNet++ | $O(\text{triplets})$ | Invariant via angles | Strong alternative. Rejected for cost: triplet enumeration is $O(N k^2)$. |
| MACE / NequIP | $O(E \cdot L^6)$ + body order | Exact $E(3)$ | **Arguably the better choice.** Higher body order at similar cost, mature pretrained checkpoints. Rejected here only for implementation-from-scratch pedagogy. |
| Crystal transformer (Matformer) | $O(N^2)$ | Learned | Rejected — needs far more data than available. |

**Honest position:** the equivariance argument is sound, but "we chose e3nn over MACE" is a *pedagogical* choice, not a performance one. Say so.

### 3.2 Generative Mechanism

| Option | Handles periodicity | Verdict |
|---|---|---|
| **Euclidean DDPM + wrapping** *(as implemented)* | ✗ inconsistent | **This is the defect of §2.5.** Forward and reverse processes disagree on the manifold. |
| DiffCSP (wrapped-normal score) | ✓ correct | **What this should be.** Score matching on $\mathbb{T}^3$, joint lattice + fractional diffusion. |
| CDVAE | ✓ via Langevin on periodic field | Viable. Two-stage (VAE then Langevin) adds a training stage. |
| Autoregressive (Wyckoff-token) | ✓ by construction | Guarantees symmetry, but discretises to space-group templates — limits novelty. |
| GAN | ✗ | Rejected — mode collapse; no likelihood; no clean guidance hook. |

### 3.3 Uncertainty Quantification

| Option | Cost | Calibration | Verdict |
|---|---|---|---|
| **MC Dropout** *(chosen)* | $T$ forward passes | Poor without tuned dropout rate | Selected for cheapness. **Under-specified here** — only the head is stochastic. |
| Deep ensemble ($M=5$) | $5\times$ train + infer | Best in practice | Rejected on training cost. Defensible, but ensembles remain the reference standard. |
| Evidential regression | $1\times$ | Single-pass aleatoric + epistemic | Strongest cost/benefit. Worth migrating to. |
| Exact GP on embeddings | $O(n^3)$ | Calibrated | Viable at this data scale, and the GP machinery is already a dependency. |

### 3.4 Multi-Fidelity Fusion

| Option | Verdict |
|---|---|
| **Co-kriging (K&O'H)** *(chosen)* | Principled, gives uncertainty. **Currently unused (§2.2).** |
| $\Delta$-learning | What the code actually reduces to, given $X_{\mathrm{lf}} = X_{\mathrm{hf}}$. Simpler, no variance estimate. |
| Multi-task NN with fidelity embedding | Scales to $10^5$ samples; exact GP does not. Better fit to the target data size. |
| Fidelity-agnostic pooling | Rejected — biases labels by the LF/HF systematic offset (~1 eV for OptB88vdW vs mBJ). |

**Scaling caveat:** `ExactGP` is $O(n^3)$ per likelihood evaluation. Beyond $\sim 10^4$ multi-fidelity pairs it is intractable; `data.yaml` already anticipates this with `n_inducing: 500`, but no sparse/variational GP is implemented.

### 3.5 DFT Engine

| Option | Verdict |
|---|---|
| **Quantum ESPRESSO** *(chosen)* | Open-source, scriptable, `ph.x` for phonons. Correct choice for an unlicensed pipeline. |
| VASP | Faster, better-converged PAWs — rejected: commercial licence. |
| Universal MLIP pre-screen (MACE-MP-0, CHGNet) | **Missing and should exist.** Relaxation + $E_{\mathrm{hull}}$ at ~$10^{-4}$ the cost, as a filter *before* QE. The largest available efficiency win. |

---

## 4. Validation, Benchmarking & Edge Cases

### 4.1 Current Measured Performance: None

To state it precisely: `outputs/checkpoints/` is empty, `outputs/reports/` is empty, `dft_jobs/runs/` is empty, `data/processed/` is empty. **No metric in this repository has ever been computed.**

Blocking bugs stand between the current state and a first number: the `TensorProduct` API misuse (§2.3), the loss-mask broadcast (§2.4), the `no_grad` guidance failure (§2.6), and the missing bands calculation (§2.10).

### 4.2 Target Metrics and How to Earn Them

Present these as **targets with a measurement protocol**, never as results.

| KPI | Definition | Target | Protocol |
|---|---|---|---|
| Bandgap MAE | $\frac{1}{n}\sum\|\hat{E}_g - E_g^{\mathrm{DFT}}\|$ | < 0.30 eV | Held-out test split, deduplicated. (Published GNN baselines sit at 0.25–0.35 eV; the `< 0.1 eV` in `band_structure.py:49` is below PBE's own error vs experiment and is not a credible target.) |
| Validity rate | % passing `ChemicalChecker` | > 80% | `04_run_diffusion.py` counter |
| Novelty | % not matched by `StructureMatcher` vs training set | > 50% | **Requires populating `known_structures`** |
| Stability rate | % with $E_{\mathrm{hull}} < 0.1$ eV/atom | > 30% | MLIP pre-screen, then QE |
| Phonon-stable rate | % with no imaginary modes on a q-mesh | > 20% | Needs the §2.10 fixes |
| AL efficiency | MAE vs labels queried, against random acquisition | 2–5× fewer labels | Ablation vs random baseline |

**A note on `novelty_score`:** `metrics.py:39-41` returns `1.0` when `known_structures` is empty, and `07_validate_dft.py:103` constructs `KPITracker()` with no arguments. Novelty is therefore hardcoded to 100% by default. This is exactly the kind of vacuous headline number an interviewer probes, and the honest framing — *"the KPI defaults to trivially passing; I'd wire the training corpus in before quoting it"* — turns a liability into evidence of rigour.

### 4.3 Verified Defect Register

Every entry below was found by reading the code, with the location given. This table is your best interview asset.

| # | Severity | Location | Defect |
|---|---|---|---|
| 1 | **Blocking** | `physics_loss.py:44` | `(B,2) * (B,)` broadcast → `RuntimeError` for `batch_size != 2`. Training cannot step. |
| 2 | **Blocking** | `diffusion.py:249, 291-295` | `autograd.grad` inside `@torch.no_grad()` → guided sampling raises. |
| 3 | **Blocking** | `equivariant_gnn.py:55-61` | `instructions="uvu"` is not the e3nn `TensorProduct` API (expects a list of tuples). |
| 4 | **Blocking** | `07_validate_dft.py:86` | Reads `bands.out`, which no calculation produces. Phase 6 validates nothing. |
| 5 | **Critical** | `02_build_graphs.py:93` | `t2_proxy = bandgap/10` — target is a deterministic function of another target. |
| 6 | **Critical** | `schrodinger_loss.py:50` | Tight-binding on-site energies random-initialised and never trained. |
| 7 | **Critical** | `02_build_graphs.py:87` | Fitted co-kriging model never applied to labels. |
| 8 | **Critical** | `phonon_analysis.py:48` | `amass(1)=1.0` for all elements → frequencies physically wrong. |
| 9 | **High** | `02_build_graphs.py:105-115` | Shuffle-then-split with no structural dedup; MP∩JARVIS overlap → train/test leakage. |
| 10 | **High** | `04_run_diffusion.py:72,106` | Guidance scale applied twice (3.0² = 9.0 vs documented 0.1). |
| 11 | **High** | `07_validate_dft.py:45` | Constant fallback predictions → `corrcoef` is `NaN`. |
| 12 | **High** | `active_loop.py:110` | Retrains on newly-labelled data only; discards base training set. |
| 13 | **High** | `metrics.py:39` | `novelty_score` returns 1.0 when `known_structures` empty (the default). |
| 14 | **High** | `diffusion.py:196, 279` | Wrapped forward process vs unwrapped `randn` prior — train/sample mismatch. |
| 15 | **Medium** | `cokriging.py:146` | Predictive variance omits $\rho^2\mathrm{Var}[f_{\mathrm{lf}}]$ → overconfident. |
| 16 | **Medium** | `schrodinger_loss.py:64-68` | No minimum-image convention; orthorhombic-only Cartesian conversion. |
| 17 | **Medium** | `graph_builder.py:52` | `CrystalNN.get_cn` called per site → dominant graph-build cost. |
| 18 | **Medium** | `data.yaml:22` | `max_neighbors: 32` declared but never enforced → unbounded edge count / VRAM. |
| 19 | **Medium** | `physics_loss.py:52` | `ReLU(-Ê_g)` dead: head applies `Softplus`. |
| 20 | **Medium** | `uncertainty.py:51` | Only the head has dropout; GNN has none → representation uncertainty unmeasured. |
| 21 | **Medium** | `diffusion.py:299` | DDIM `ab_prev` stride (20) ≠ `linspace` spacing (20.4). |
| 22 | **Low** | `equivariant_gnn.py:112` | Raw unnormalised node features ($Z$ up to 89) into `Linear`. |
| 23 | **Low** | `graph_builder.py:44` | RBF width ≈ centre spacing → near-one-hot radial basis. |
| 24 | **Low** | `integrated_gradients.py:84` | `.abs()` discards IG's completeness axiom. |
| 25 | **Low** | `03_train_gnn.py` | Test split built but never evaluated; model selection on val with no held-out report. |

### 4.4 Edge Cases and Leakage — What a Quant Interviewer Will Probe

**Data leakage (#9) is the analogue of lookahead bias, and it is the question you should expect.**

MP and JARVIS both contain entries derived from the ICSD; the same physical compound appears in both with different IDs. `02_build_graphs.py` concatenates both sources, shuffles, and slices — so silicon can appear in train *and* test under two IDs. The reported val/test MAE would be optimistically biased with no warning.

**Correct protocol:**
```
1. Deduplicate with StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5) across sources.
2. Split by composition or prototype, not by row — chemically similar polymorphs
   must not straddle the boundary.
3. Fit all normalisation statistics on train only.
4. Touch test exactly once, at the end.
```

**Other edge cases:**

| Case | Current behaviour | Should be |
|---|---|---|
| Metallic candidate ($E_g \to 0$) | `extract_bandgap` returns `None`; silently dropped from MAE | Track metallic rate as its own KPI |
| SCF non-convergence | `RuntimeError`, caught, logged `None` | Retry with lower `mixing_beta`, then escalate |
| Element outside `PSEUDO_MAP` | Hard `ValueError` (In is generated but unmapped) | Pre-filter candidates against the pseudo set |
| Disordered/partial occupancy | `Structure` construction fails; skipped silently in a bare `except` | Explicit ordering step + count |
| Very large cell (>50 sites) | Edge count explodes, OOM | Enforce `max_neighbors` (#18) |
| Duplicate generated structures | Counted as distinct novel candidates | Dedup generated set before KPIs |

**Distribution shift.** The model trains on relaxed, stable, DFT-converged crystals. The diffusion model generates *unrelaxed* structures. Predicting on generated candidates is therefore out-of-distribution by construction — precisely the regime where MC-Dropout uncertainty is least reliable (§2.8). This is the field's analogue of a regime shift, and it is the strongest argument for the missing MLIP relaxation stage (§3.5).

---

## 5. Interviewer Playbook

### 5.1 The 90-Second Pitch (PAR)

> **Problem.** Solid-state qubit hosts need a rare conjunction: a wide bandgap for optical isolation, thermodynamic *and* dynamic stability, and long spin coherence. The search space is combinatorial and a single DFT validation costs $10^2$–$10^4$ CPU-hours, so exhaustive screening is out, and database filtering only returns what's already known.
>
> **Action.** I built a seven-phase pipeline that replaces exhaustive search with a learned surrogate plus a guided generator. Crystals become periodic graphs with image-corrected edge vectors. An E(3)-equivariant GNN — tensor products of node features with spherical harmonics of edge directions — gives exact rotational invariance architecturally rather than through augmentation. A DDPM over fractional coordinates and lattice parameters generates candidates, steered by the gradient of a differentiable tight-binding Hamiltonian. MC-Dropout uncertainty drives an active-learning loop that spends DFT budget only where the model is least certain, and Quantum ESPRESSO closes the loop with band structure and phonon checks.
>
> **Result.** The architecture is complete and the mathematics is in place. I want to be precise about status: it is not yet validated end-to-end. I audited it and found four blocking defects — an e3nn API misuse, a broadcast bug in the masked loss, a `no_grad` scope error that kills physics guidance, and a missing bands calculation that means Phase 6 reports nothing. I also found the scientific gap that matters most: the coherence target is currently `bandgap/10`, a placeholder, so the model is really learning bandgap twice. My next milestone is a clean first run — fix the four blockers, deduplicate MP against JARVIS to remove train/test leakage, and publish an honest bandgap MAE on a held-out split before I claim anything about coherence.

**Why this pitch works.** It demonstrates depth (you can explain CG tensor products and wrapped-normal score matching), it demonstrates judgment (you found your own bugs), and it demonstrates integrity (you refuse to quote numbers you haven't measured). Senior interviewers hire for the third one; it is the rarest.

**Never say:** "it achieves 0.08 eV MAE," "it discovered novel materials," "the active learning loop reduced DFT cost by 5×." None of these have happened, and the follow-up question exposes all three instantly.

### 5.2 Seven Drill-Down Questions

---

**Q1. Why equivariance? Couldn't you just augment with random rotations?**

Augmentation gives *approximate* invariance at the cost of capacity, and it degrades off-distribution. Equivariance makes it exact by construction.

Concretely: features carry irrep types. Messages come from a Clebsch–Gordan tensor product $x_i \otimes^W Y_\ell(\hat{r}_{ij})$ where $Y_\ell$ are spherical harmonics of the edge direction. Under $R \in SO(3)$, $Y_\ell(R\hat{r}) = D^\ell(R)Y_\ell(\hat{r})$ with $D^\ell$ the Wigner-D matrix. The tensor-product weights depend only on the scalar distance $\|r_{ij}\|$, which is rotation-invariant — so the whole message transforms as a proper irrep, and reading out `128x0e` (scalars only) makes the graph embedding exactly invariant.

The practical payoff is sample efficiency: NequIP-class models reach given accuracy with roughly an order of magnitude less data than invariant-only baselines, which matters enormously when high-fidelity labels cost CPU-millennia.

The cost is real: CG tensor products scale steeply in $\ell_{\max}$, roughly $O(L^6)$ paths. I cap at $\ell = 2$, which is the standard accuracy/cost knee.

---

**Q2. Your diffusion model wraps fractional coordinates to $[0,1)$ but uses a Euclidean Gaussian posterior. Is that consistent?**

No, and this is the most substantive flaw in the repo.

Fractional coordinates live on the 3-torus $\mathbb{T}^3 = \mathbb{R}^3/\mathbb{Z}^3$. My forward process adds Gaussian noise and wraps, but training regresses $\epsilon$ with the Euclidean objective and sampling uses the standard DDIM update. Two things break. First, after wrapping, $\epsilon$ and $\epsilon + k$ for integer $k$ produce identical $x_t$, so the regression target isn't a function of the network input — the objective is ill-posed. Second, the wrapped forward process converges to $\mathrm{Uniform}[0,1)^3$, but my sampler initialises from `torch.randn` — training and sampling don't even share a prior.

The correct formulation is DiffCSP's: a **wrapped normal** transition

$$ p_{\mathbb{T}}(x_t \mid x_0) \propto \sum_{k \in \mathbb{Z}^3}\exp\left(-\frac{\|x_t - x_0 - k\|^2}{2\sigma_t^2}\right) $$

with score matching against $\nabla_x \log p_{\mathbb{T}}$ instead of $\epsilon$-prediction. In practice the sum truncates to $|k| \le 2$. The lattice, being genuinely Euclidean (well, on a positive-definite cone), can stay on the standard DDPM path — which is why DiffCSP treats the two blocks differently.

*Signal sent: you understand that the manifold determines the diffusion, not the other way round.*

---

**Q3. Walk me through the co-kriging. Why not just pool the low- and high-fidelity data?**

Pooling biases the labels. OptB88vdW and mBJ disagree systematically — often by ~1 eV on the same compound — so a pooled dataset teaches the model the average of two different physical quantities.

Kennedy–O'Hagan models the relationship instead:

$$ f_{\mathrm{hf}}(x) = \rho f_{\mathrm{lf}}(x) + \delta(x) $$

Fit a GP to the abundant LF data, estimate $\rho$ by least squares on the HF subset, then fit a second GP to the residual $y_{\mathrm{hf}} - \rho\hat{f}_{\mathrm{lf}}$. You get HF-calibrated predictions with LF-scale coverage, plus a variance estimate.

Three things are wrong in my implementation, and I'd fix them in this order. The fitted model is never actually applied to the labels — `run_cokriging` returns the object and `main` ignores it, so the whole layer is dead code. The predictive variance omits the $\rho^2\mathrm{Var}[f_{\mathrm{lf}}]$ term, making it overconfident, which matters because that variance feeds acquisition. And I pass the same design matrix for both fidelities, which collapses the method to plain $\Delta$-learning — co-kriging only earns its keep when the LF set covers regions the HF set doesn't.

I'd also note the exact GP is $O(n^3)$; past ~10⁴ pairs I'd move to a variational sparse GP with inducing points, which `data.yaml` already anticipates but doesn't implement.

---

**Q4. Your headline output is a coherence predictor. How is `t2_proxy` defined?**

Right now it's `clip(bandgap/10, 0, 1)` — a deterministic function of the bandgap. So the model isn't learning coherence; it's learning bandgap twice, and the multi-task loss double-counts it. Every consumer of `t2_proxy` — the acquisition function, the IG attribution target, the BO objective — is really issuing a bandgap query in disguise.

It's a placeholder, and I should have named it something that made that obvious.

The physics: $T_2$ in solid-state hosts is dominated by hyperfine coupling to the nuclear-spin bath. The real descriptors are nuclear-spin-free isotopic abundance, spin–orbit coupling strength, the defect level's position inside the gap, and the Debye temperature. A wide gap is necessary for optical isolation but nowhere near sufficient — plenty of wide-gap insulators are terrible hosts.

Two honest paths forward. Build a genuine computed descriptor — start with nuclear-spin-free abundance weighted by hyperfine tensors, which is calculable. Or reframe the whole project as what it actually is: a *bandgap-and-stability* screening pipeline, which is defensible and useful on its own. What I wouldn't do is keep calling it coherence prediction.

*This is the highest-value answer in the set. Volunteering it converts the interview's biggest trap into your strongest credibility signal.*

---

**Q5. How do you know your validation metrics aren't optimistically biased?**

I don't yet, and I know the specific reason why.

`02_build_graphs.py` concatenates Materials Project and JARVIS records, shuffles, then slices 80/10/10. Both databases draw heavily on the ICSD, so the same physical compound appears in both under different IDs. Shuffling scatters those duplicates across train and test — the structural-informatics analogue of lookahead bias. Reported MAE would be optimistic with no warning in the logs.

The fix is a dedup pass with `StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)` across sources before splitting, and then splitting by composition or structural prototype rather than by row, so near-duplicate polymorphs can't straddle the boundary. Normalisation statistics fit on train only. Test touched once.

There's a second bias worth flagging: I select the checkpoint on validation MAE and the test split is built but never evaluated (`03_train_gnn.py`). Model selection on validation with no held-out report is a slow leak across epochs. Any number I publish should come from the untouched test split.

---

**Q6. Your physics guidance uses a tight-binding Hamiltonian. Does it work?**

The mathematics is sound; the wiring is not, and there are three separate reasons it currently contributes nothing.

The idea is fine: build $H$ with exponential hopping $t_{ij} = t_0 e^{-d_{ij}/\lambda}$ and per-element on-site energies, take the sum of occupied eigenvalues as an electronic-energy proxy. `eigvalsh` is differentiable — the eigenvalue derivative is $\partial\lambda_n/\partial r = \langle v_n|\partial H/\partial r|v_n\rangle$ — so you get a gradient that pushes atoms toward electronically favourable geometries at $O(N^3)$ instead of a DFT call.

What's broken. First, `sample_ddim` is decorated `@torch.no_grad()`, so no graph is recorded and `autograd.grad` raises — the guided path can't execute at all. Second, the on-site energies are an `nn.Embedding` initialised uniform in $[-2,2]$ and never trained by anything, so even if the gradient flowed it would be derived from random per-element energies. Third, the guidance scale is applied twice — once into the wrapper constructor and once into the sampler — giving 9.0 against the 0.1 documented in the config.

There are also two physics errors: no minimum-image convention, so atoms at $x=0.02$ and $x=0.98$ read as distant when they're adjacent, which matters precisely because I wrap coordinates; and the fractional→Cartesian conversion assumes an orthorhombic cell, discarding $\alpha, \beta, \gamma$.

The right fix is to fit the tight-binding parameters against DFT band energies on the training set first, then enable guidance — and use the schedule-aware scaling $\hat\epsilon - \sqrt{1-\bar\alpha_t}\,s\,\nabla_x\log p$ rather than a constant.

---

**Q7. You have a 64-dimensional VAE latent space with GP-based Bayesian optimisation. Does that scale?**

Two problems, one of which is fatal to the branch as designed.

The scaling issue: vanilla GP-EI degrades badly beyond roughly 20 dimensions. The RBF kernel's length scales become unidentifiable, the acquisition surface flattens, and `optimize_acqf` with 10 restarts on a flat surface is close to random search. Remedies exist — TuRBO's trust regions, SAASBO's sparse axis-aligned priors, LineBO's one-dimensional subspaces, or simply a smaller latent space, since 64 dimensions is generous for the four properties being decoded.

The fatal issue: `CrystalDecoder` maps $z \in \mathbb{R}^{64}$ to $\mathbb{R}^4$ — four property scalars, not a structure. So BO can find a latent point with high predicted $T_2$ and there is no inverse map back to a crystal. The VAE is also never trained and never connected to the diffusion model. As it stands the branch optimises a quantity it can't realise; it's a stub, and I wouldn't describe it as inverse design.

To make it real you'd need the decoder to emit an actual structure — atom types, fractional coordinates, lattice — which is essentially CDVAE's architecture, or you'd drop the VAE path entirely and do conditional generation directly with the diffusion model via classifier-free guidance. Given that the diffusion model already exists, the second is the better use of effort.

### 5.3 Questions to Ask Them

Asking these signals that you think about deployment, not just architecture:

1. How do you handle the train/generate distribution shift — do you relax generated structures with an MLIP before the surrogate scores them?
2. What's your DFT budget per candidate, and does that budget shape the acquisition function?
3. Do you split by composition or by structure for held-out evaluation? Prototype leakage or row-level?
4. Have you found uncertainty estimates that stay calibrated out-of-distribution? Ensembles, evidential, conformal?
5. What's the actual bottleneck to experimental synthesis — is computational screening even the rate-limiting step in your pipeline?

### 5.4 Highest-Leverage Fixes Before Interviewing

If you have limited time, this ordering maximises what you can defensibly claim:

| Priority | Fix | Unlocks |
|---|---|---|
| 1 | Loss-mask broadcast (`physics_loss.py:44`) | Training runs at all |
| 2 | `TensorProduct` instructions (`equivariant_gnn.py:55`) | Model constructs |
| 3 | Dedup MP∩JARVIS before split | Any credible metric |
| 4 | Rename `t2_proxy` → `bandgap_scaled`, or build a real descriptor | Scientific honesty |
| 5 | `enable_grad` in guided sampling (`diffusion.py:291`) | Physics guidance executes |
| 6 | Add `nscf`/bands step to Phase 6 | Phase 6 produces a number |
| 7 | Train on $\mathcal{D}_{\mathrm{train}} \cup \mathcal{D}_{\mathrm{labelled}}$ in AL loop | AL results mean something |

Getting through items 1–3 gives you **one honest bandgap MAE on a clean split** — worth more in an interview than every other claim in this document combined.

---

## Appendix A — Notation

| Symbol | Meaning |
|---|---|
| $Z_i, \chi_i, r_i$ | Atomic number, electronegativity, atomic radius of atom $i$ |
| $r_{ij}$ | Image-corrected displacement vector, atom $i$ → atom $j$ |
| $Y_\ell^m(\hat{r})$ | Real spherical harmonics, degree $\ell$ |
| $D^\ell(R)$ | Wigner-D matrix for rotation $R$ |
| `64x0e + 32x1o + 16x2e` | e3nn irreps: 64 scalars, 32 vectors, 16 rank-2 tensors |
| $\bar{\alpha}_t$ | Cumulative diffusion signal retention at step $t$ |
| $\hat{\epsilon}_\theta$ | Network-predicted noise |
| $\rho$ | Co-kriging low→high fidelity scale factor |
| $\delta(x)$ | Co-kriging discrepancy GP |
| $E_g$, $E_{\mathrm{hull}}$, $E_f$ | Bandgap, energy above hull, formation energy |
| $\omega_i$ | Phonon frequency (cm⁻¹); negative ⇒ imaginary ⇒ unstable |
| $T_2$ | Spin coherence time |

## Appendix B — Reproducing This Audit

```bash
# Confirm the pipeline has produced no artefacts
for d in data/raw data/processed outputs/checkpoints outputs/reports dft_jobs/runs; do
  printf "%-24s %s files\n" "$d" "$(find $d -type f 2>/dev/null | wc -l)"
done

# Reproduce defect #1 (loss broadcast) without a full training run
python - <<'PY'
import torch, torch.nn.functional as F
B = 32
loss = F.mse_loss(torch.randn(B,2), torch.randn(B,2), reduction="none")  # (B,2)
mask = torch.ones(B)                                                     # (B,)
try:
    (loss * mask).sum()
except RuntimeError as e:
    print("defect #1 reproduced:", e)
PY

# Reproduce defect #2 (no_grad guidance)
python - <<'PY'
import torch
with torch.no_grad():
    x = torch.randn(4,3).detach().requires_grad_(True)
    y = (x**2).sum()
    try:
        torch.autograd.grad(y, x)
    except RuntimeError as e:
        print("defect #2 reproduced:", e)
PY
```

---

*Audit performed by static reading of all 3,379 lines across `src/`, `scripts/`, and `configs/`. Every defect cites file and line. No metrics are reported because none have been measured — that absence is itself the most important finding.*
