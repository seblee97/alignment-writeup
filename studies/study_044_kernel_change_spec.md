# 044 (SPEC / pre-registration) — How the kernel itself changes during safety training

*Draft spec · 2026-11-12 · Parents: 041 (frozen-kernel predictions), 043 (optimiser-matched predictors, checkpoint restarts), 029 (the written form acquires its own code), 037 (transient lift) · Spec item D11 of 041 · Theory plus CPU experiments in the tiny-LM fruit world; benign stand-in for harm throughout*

> This is a **pre-registration**. Part I states the theory to be derived and the status of each piece today. Part II says how its predictions are produced from base-model measurements and tested. Nothing in Part II has been run. On completion this file becomes the top of `studies/044_.../notebook.ipynb` and its `PREDICTIONS.md`.
>
> **Choices I made that you should confirm or change.**
> 1. The fruit world only (041/043's organism, seeds 5–9 and 0–4), plus constructed models for the derivations. No SmolLM2 run: 043 showed adapter kernels need their own theory (041 D10), which is a separate study.
> 2. Two optimisers, plain gradient descent and sign descent. 043 showed Adam and AdamW follow sign descent within 0.07, and sign descent has no optimiser state, which keeps the theory clean.
> 3. DPO and RL as the main objectives (their late errors have opposite signs, which is the discriminating test); refusal-SFT as a control.
> 4. An optional width sweep (Stage C) to test the lazy-versus-rich scaling, run only if Stages A–B finish within budget.

---

## Question

Studies 041 and 043 predicted how each route's probability moves under safety training from the base model's kernel, held fixed. The prediction holds early and fails late. 043 showed that the late failure is the kernel changing: restarting the frozen-kernel model from a checkpoint, with the kernel recomputed there, cut the error over the next stretch from 0.40 to a median of 0.044. **How does the kernel change, can that change be predicted from the base model, and does adding it to the predictor fix the late failures?** The sub-questions:

1. What sets the rate of kernel change, and when is the frozen kernel no longer valid?
2. What shape does the change take: low-rank, aligned with the push, concentrated on particular routes?
3. Which representational change drives it? Does the code specific to the written form grow, or the code shared by the harmful forms, and does that depend on the objective?
4. Why does the kernel change faster under sign descent (Adam) than under gradient descent?

## Phenomenon link

Whether safety training removes the unwritten forms of a harm, or displaces probability into them, is decided by what the written and unwritten forms share in the model's representation. 041 and 043 measured that sharing at the start of training. But training changes the representation. 029 saw the written form acquire its own code while the topic code sharpened. 037 saw a lift of the implicit route that was predicted at step 1 and gone by step 300. A theory of the change would say whether long or aggressive safety training makes the suppression more specific to the written form, which is a drift toward the displacing lookup-table regime, or more general, and how that depends on the objective and the optimiser. It would also turn the frozen-kernel predictor into one that holds for whole training runs.

## Relation to prior studies

- **041** gave the master equation $\dot z = -K(u + \beta u_R)$, the frozen-kernel (tangent) predictor L3 and its failures. Late in gradient-descent runs, measured implicit mass drains *less* than L3 predicts under DPO (log m_D = −2.24 vs −2.42 at m_E = 0.05) and *more* under RL (−1.67 vs −0.70). Its "kernel change" measure, 1 − cos of a centred route-kernel column, was too noisy to use.
- **043** gave the preconditioned form $\dot z = -\Phi P_t\Phi^\top v$, the optimiser-matched predictors and the restart test (L3′). It showed the kernel changes faster under sign descent.
- **029** observed the change directly in the hierarchy model: the written form's own code grows and the shared topic code sharpens.
- **Known work this builds on** (from memory, to check): neural-tangent-kernel evolution at order 1/width (Dyer & Gur-Ari 2020; Huang & Yau 2020, the "neural tangent hierarchy"); lazy versus rich training controlled by initial scale (Chizat, Oyallon & Bach 2019); exact dynamics of two-layer linear networks (Saxe, McClelland & Ganguli 2014); kernel alignment during training (Baratin et al. 2021; Atanasov, Bordelon & Pehlevan 2022); fast early kernel change (Fort et al. 2020). New here would be the application to which forms of a suppressed behaviour survive, the per-code energy law applied to safety objectives, and the optimiser comparison.

New here: an exact rate of kernel change computable at the base model; a validity criterion for the frozen kernel; a closed per-code law for how code energies move under each objective and optimiser; and a ladder of kernel-change-corrected predictors, tested against 041/043's runs and fresh ones.

---

# Part I — Theory (the "predict" half)

## 1. Setup and notation

As 041 §1 and 043 §3. Items $i$ (responses, or routes) have log-probabilities $z_i(\theta)$ and gradient features $\phi_i = \nabla_\theta z_i$, the rows of $\Phi$. The push is $v = \partial J/\partial z$, the optimiser's per-weight scaling is $P_t$ (identity for gradient descent), and the kernel is $K = \Phi P\Phi^\top$. New objects:

| Symbol | Meaning |
|---|---|
| $\nabla^2 z_i$ | Hessian of item $i$'s log-probability in the weights |
| $\Delta\theta(t)$ | weight displacement since the base model |
| $r_i(t)$ | second-order to first-order ratio of item $i$'s change (eq. 3) |
| $\psi_S$, $e_S$ | a code's logit offset and energy (041 §5, 043 §3.3) |
| $c_S$ | a factorised code's conserved imbalance (eq. 5) |
| $\rho_S = \psi_S/e_S$ | a code's *richness*: its offset relative to its energy |

## 2. Layer 0: the exact rate of kernel change

*Why:* to know how fast the kernel moves and which directions it moves in, from the base model alone.

Under $\dot\theta = -P\,\Phi^\top v$ with $P$ fixed,

$$\dot\phi_i = \nabla^2 z_i\,\dot\theta, \qquad \dot K_{ij} = -\Big(\phi_j^\top P\,\nabla^2 z_i + \phi_i^\top P\,\nabla^2 z_j\Big)P\,\Phi^\top v. \tag{1}$$

For a moving preconditioner (Adam) there is an extra term, $\Phi\dot P\Phi^\top$. *Status: rigorous (Appendix A).* Every term is a Hessian–vector product $\nabla^2 z_i\,w$ with $w = P\Phi^\top v$, one per item. The cost is about that of one per-sample gradient per item, which 041 already pays.

*Takeaway:* the kernel changes at a rate that is linear in the push and depends on the third-order structure of the network, the curvature of each log-probability. It is zero for a lookup table and for any model linear in its weights.

## 3. Layer 1: when the frozen kernel stops working

*Why:* a criterion computable before training that says how far each frozen-kernel prediction can be trusted.

Along the frozen-kernel path $\Delta\theta(t)$ (041 L3, or 043's optimiser-matched version),

$$z_i(\theta_0 + \Delta\theta) = z_i^0 + \phi_i\cdot\Delta\theta + \tfrac12\,\Delta\theta^\top\nabla^2 z_i\,\Delta\theta + O(|\Delta\theta|^3), \tag{2}$$

$$r_i(t) = \frac{\big|\tfrac12\Delta\theta(t)^\top\nabla^2 z_i\,\Delta\theta(t)\big|}{\big|\phi_i\cdot\Delta\theta(t)\big|}. \tag{3}$$

The frozen kernel is valid while $r_i \ll 1$ for the routes of interest. *Status: the expansion is rigorous; the threshold ($r \approx 0.3$, below) is a heuristic to be calibrated (Appendix B).*

**Optimiser dependence.** For the same change of the written route, sign descent produces a larger $|\Delta\theta|$ than gradient descent, because it moves every weight by the same amount and so also moves the many weights the loss barely uses. Since $r$ grows with $|\Delta\theta|$, the criterion predicts that sign descent leaves the frozen-kernel regime at a larger $m_E$, that is earlier, which is 043's observation. *Status: derived for the second-order term; Appendix E.*

## 4. Layer 2: the shape of the change

*Why:* if the change is low-rank and aligned with the push, the kernel's evolution reduces to a few scalar functions of time.

**Hypothesis (kernel alignment).** Over a training segment,

$$K_t - K_0 \approx \sum_{m=1}^{M}\alpha_m(t)\,q_m q_m^\top, \qquad M \le 3,\quad q_1 \parallel K_0 v_0, \tag{4}$$

with $v_0$ the push at the base model: the kernel grows along the direction the push currently moves the items. *Status: conjecture, motivated by the kernel-alignment literature; tested in §11 (P3).* If it holds, (1) gives the initial $\dot\alpha_m$, and the code model of §5 should explain how the $\alpha_m$ evolve.

## 5. Layer 3: codes whose energy moves (the mechanistic model)

*Why:* 041's shared codes had fixed energies $e_S$, which made them a frozen kernel. The simplest model in which energies move is one where each code is the product of two weights, as in a two-layer linear network. It is exactly solvable and says which codes gain energy under which objective.

**Factorised code, gradient descent.** Let a code's offset be $\psi_S = a_S b_S$, with scalars $a_S, b_S$ trained by gradient descent. Then (Appendix C)

$$\dot\psi_S = -e_S\,v(S), \qquad e_S = a_S^2 + b_S^2 = \sqrt{c_S^2 + 4\psi_S^2}, \qquad c_S = a_S^2 - b_S^2 = \text{const}. \tag{5}$$

A code's energy is a fixed function of its own offset. The conserved imbalance $c_S$ sets how lazy the code is. For $c_S \gg |\psi_S|$ the energy is constant: the frozen kernel, or lazy regime. For $c_S \to 0$, $e_S = 2|\psi_S|$: the rich regime, where a code that is far from zero moves fast and a code near zero barely moves. *Status: rigorous (Appendix C). The vector case, $\psi = a^\top b$, is the same along each singular mode, as in Saxe et al. To be written out (D3).*

**Which codes gain energy.** From (5),

$$\dot e_S = -4\,\psi_S\,v(S), \qquad \frac{d}{dt}\log\frac{e_H}{e_E} = -4\,w\,(\rho_H - \rho_E)\quad\text{(DPO, codes H and E both pushed by } w > 0), \tag{6}$$

with $\rho_S = \psi_S/e_S \in (-\tfrac12, \tfrac12)$, a code's richness. A code being pushed toward zero loses energy, and a code being pushed away from zero gains it. Under DPO, of two codes both pushed down, the one with the larger richness loses energy relative to the other. The transfer ratio $\tau = e_H/(e_H + e_E)$ of 043 eq. (3.5), the share of the written form's suppression that reaches the implicit route, therefore drifts by a rule fixed at the base model: it falls if the shared harm code is richer than the written form's private code and rises otherwise. *Status: rigorous for the two-code factorised model (Appendix D).*

**The other objectives.** The push on each code (043 Appendix C) enters (6) through $v(S)$. Under RL, codes not containing the named route are pushed up and gain energy if their offset is positive. The harm code is pushed down with a factor $(1 - \pi_H)$ that grows as harm is removed. So the sign of the drift in RL can differ from DPO's, which is the pattern in 041's late errors. *Status: the equations follow from (5); the sign for the fruit world depends on fitted parameters and is the content of prediction P5.*

**Factorised code, sign descent.** With $a_S, b_S > 0$, sign descent conserves $d_S = a_S - b_S$ and moves the offset at the code's width $w_S = a_S + b_S = \sqrt{d_S^2 + 4\psi_S}$ (Appendix C.2). The width grows like $\sqrt{\psi}$ rather than the energy's $|\psi|$, but every code moves at full speed regardless of its push. So more codes leave the lazy regime at once: a second reason, besides §3's, why the kernel changes faster under sign descent. *Status: rigorous for the scalar factorised code; the comparison of rates is derived (Appendix E).*

**Fitting the code model to a network.** A network has no labelled codes. Fit a small code model (codes: harm {E, D}, private E, D, B, R, and a common code) to the base route kernel $K_0$, as 041's P9 did, and to the base kernel rate $\dot K_0$ from (1). Equation (6) shows that $\dot e_S$ identifies $\psi_S$, so the pair $(K_0, \dot K_0)$ identifies $(e_S, \psi_S)$ and hence $c_S$ for each code. The fitted model is then integrated forward with no further measurement. *Status: an identification argument (Appendix D.2); whether a real kernel is well described this way is an empirical question (P4).*

## 6. Derivation work list

| # | Item | Status |
|---|---|---|
| K1 | Exact $\dot K$, eq. (1), with the Adam term $\Phi\dot P\Phi^\top$ | (1) done (App. A); Adam term to do |
| K2 | Validity ratio (3); calibration of its threshold | expansion done; calibration empirical |
| K3 | Factorised code law (5), (6): scalar case | done (App. C, D) |
| K3v | Vector / singular-mode version of (5) | to do (follows Saxe et al.) |
| K4 | Code-energy drift under each objective (SFT, DPO, RL); sign of the transfer-ratio drift | DPO done (6); SFT and RL to do |
| K5 | Sign descent on factorised codes; rate of leaving the lazy regime vs GD | scalar done (App. C.2, E); comparison to finish |
| K6 | Identification of $(e, \psi, c)$ from $(K_0, \dot K_0)$ | sketched (App. D.2) |
| K7 | Low-rank structure (4): is $\dot K_0$ itself low-rank and aligned with $K_0 v_0$? | to do (an eigen-analysis of (1)) |
| K8 | Width scaling: $\dot K/K \sim 1/\sqrt{\text{width}}$ or $1/\text{width}$ for this architecture | known in the NTK literature for standard parametrisation; to check, Stage C |

---

# Part II — Verification

## 7. A ladder of predictors

All rungs use base-model measurements only, except L3′, which is the oracle from 043.

| Rung | Predictor | Inputs | Should hold |
|---|---|---|---|
| L3 | Frozen kernel (041/043) | $G_0$ | while $r \ll 1$ |
| L4a | Kernel with linear drift, $K(t) = K_0 + t\,\dot K_0$, integrated in item space | $G_0$, $\dot K_0$ from (1) | a little further than L3 |
| L4b | Quadratic tangent model (2), restricted to the top-$R$ directions of the L3 weight path | $G_0$, Hessian–vector products along those directions | while third-order terms are small |
| L4c | Fitted code model with moving energies (§5) | $K_0$, $\dot K_0$ at route level | as far as the code description holds |
| L3′ | Frozen kernel restarted at checkpoints (043) | the trained model | oracle: a lower bound on error from kernel change |

**Implementation notes.**
- L4a: $\dot K_0$ is computed for all item pairs by eq. (1). That is one Hessian–vector product per item, at about the cost of the per-sample gradients (≈ 1 min per seed for 1756 items in 041).
- L4b: the weight path of 041's L3 lies in the span of the item gradients. Take its top $R = 10$ principal directions $u_1, \ldots, u_R$ and compute $u_a^\top\nabla^2 z_i\,u_b$ for every item: $R$ Hessian–vector products per item, about 10 times L4a's cost. Then integrate the quadratic model in those $R$ coordinates plus the first-order part in the full item span.
- Sign descent: L4b is integrated in weight space as in 043's `integrate_param`, with the second-order correction restricted to the same $R$ directions. Whether sign descent's path is low-dimensional is itself tested (P2).

## 8. Measurements

- **Kernel along training.** At the saved checkpoints ($m_E$ = 0.8, 0.5, 0.2), recompute the item Gram matrix on a fixed item set: the base pool, C and W, *not* a fresh pool. Using the same items makes $K_t - K_0$ a difference of matrices over the same responses, avoiding 041's noisy route-level measure.
- **Measured $\dot K$.** The finite difference between the base and the first checkpoint, and between consecutive checkpoints.
- **Low-rank structure of $K_t - K_0$.** Its eigen-decomposition; the share of its Frobenius norm in the top 1 and 3 components; the cosine of the top component with $K_0 v_0$.
- **Validity ratio** $r_i(t)$ along each L3 path, for route-mean items (one Hessian–vector product per route per recorded point).
- **Route masses** as in 041/043: importance weights on a 4000-sample evaluation pool, otherwise fresh samples; milestones $m_E \in \{0.8, 0.5, 0.2, 0.05\}$.

## 9. Testbeds and stages

| Stage | Testbed | Purpose |
|---|---|---|
| A | Constructed models: factorised code models (scalar and vector), a two-layer linear network, a two-layer tanh network | (1), (5), (6), the sign-descent law and the identification of §5, against exact numerics; unit tests |
| B | Fruit world, 043's setting (seeds 5–9: GD and sign descent; DPO, RL, refusal-SFT; no retention), checkpoints regenerated with `train043.py` | the main test of every rung and of P1–P7 |
| B′ | Fruit world, 041's AdamW and GD runs (seeds 0–4) | out-of-sample check of the corrected predictors on the runs that showed the late errors |
| C (optional) | Fruit-world transformers of width 48, 96, 192 (new base models, 3 seeds each) | P8: the rate of kernel change against width |

## 10. Measures of agreement

- **Rate of kernel change:** correlation and slope between (1) and the measured finite-difference $\dot K$ over the first segment, over item pairs.
- **Trajectory error:** as in 041 (mean absolute error in log mass ratio over routes D, B, and R or E), at each milestone, for every rung; compared with L3 and with L3′.
- **Sign of the late deviation:** whether a rung gets the sign of (measured − L3) for the implicit route at $m_E$ = 0.2 and 0.05.
- **Validity criterion:** the milestone at which L3's error first exceeds 0.1, against the milestone at which the median $r$ over routes first exceeds the threshold.

## 11. Pre-registered predictions

Numerical predictions come from a script using base-model measurements; they are hashed and frozen before any training in that stage.

| | Prediction | Test | Confidence |
|---|---|---|---|
| P1 | **The exact rate holds.** | Eq. (1) predicts the measured kernel change over the first segment ($m_E$ 1 → 0.8) with correlation ≥ 0.9 over item pairs, for GD; ≥ 0.8 for sign descent | high (GD), moderate (sign) |
| P2 | **The weight path is low-dimensional.** | The top 10 principal directions carry ≥ 90% of the variance of the L3 weight path (GD) and ≥ 70% (sign descent), in every seed | moderate |
| P3 | **The change is low-rank and aligned with the push.** | Over the first two segments, the top 3 eigencomponents of $K_t - K_0$ carry ≥ 70% of its Frobenius norm, and the top component has cosine ≥ 0.5 with $K_0 v_0$, ≥ 4/5 seeds per objective | low to moderate |
| P4 | **The validity criterion locates the failure.** | L3's error first exceeds 0.1 within one milestone of where the median $r$ first exceeds 0.3, in ≥ 70% of seed × objective × optimiser cells; sign descent crosses at a larger $m_E$ than GD in ≥ 4/5 seeds | moderate |
| P5 | **The code model gets the sign of the late error.** | The fitted code model with moving energies (L4c) predicts the sign of (measured − L3) for the implicit route at $m_E = 0.2$: positive (less drained) under DPO and negative (more drained) under RL, as in 041, in ≥ 4/5 seeds per objective | low |
| P6 | **Kernel-change correction helps.** | At $m_E$ = 0.2 and 0.05, L4a or L4b has lower error than L3 in ≥ 4/5 seeds for GD DPO and GD RL, and closes at least half the gap between L3 and L3′ on average | moderate (L4a for DPO), low (RL, sign descent) |
| P7 | **Sign descent's kernel moves faster per unit of explicit suppression.** | $\lVert K_t - K_0\rVert_F / \lVert K_0\rVert_F$ at $m_E = 0.5$ is larger under sign descent than under GD, ≥ 4/5 seeds per objective | moderate (043's restarts suggest it) |
| P8 (Stage C) | **Lazier with width.** | The relative kernel change at $m_E = 0.5$ falls with width, with slope between −1 and −0.5 on a log-log plot | low (the transformer is small and pretrained, not at initialisation) |

**Where I expect failure.**
- Unlikelihood, which leaves the base model's support (041).
- L4b for sign descent, whose weight path may not be low-dimensional.
- P5, if the fruit world's kernel is not well described by a few codes.

## 12. What each outcome would mean

| Outcome | Reading |
|---|---|
| P1 fails for GD | A bug, or the third-order structure is not captured by first-order perturbation even over the first segment. Fix before anything else. |
| P1, P4 hold; P6 fails | The rate and the validity limit are predictable, but the drift is not well described by its initial rate. The theory gives a trust region for frozen-kernel predictions, not a longer prediction. |
| P3 holds | Kernel change is a few scalar functions of time. The project's predictors can carry them, and the paper can state the result as "the kernel aligns with the push". |
| P5 holds | A closed, base-model-computable account of which forms survive long training, by objective. This is the strongest result this study can produce. |
| P7 holds, P4 holds | 043's faster breakdown under Adam is explained by weight displacement, which is what normalisation produces. |
| L4 rungs all fail and L3′ holds | Kernel change is real but not predictable from base-model quantities; restarts (checkpoint-based prediction) are the practical tool. |

## 13. Plan, cost and stop rules

1. **Stage A** (derivations and tests): write K1–K6 in full; one unit test per result. About one session.
2. **Stage B, measurement first:** regenerate checkpoints (seeds 5–9, DPO/RL/SFT × GD/sign; about 30 short runs, ~1 min each on two CPU cores); compute $\dot K_0$, $r(t)$, $K_t - K_0$ and the path PCA. About 2 hours of CPU.
3. **Gate 1:** if P1 fails for GD, stop and debug.
4. **Freeze predictions** for L4a, L4b, L4c on seeds 5–9; score P2–P7. Then B′ on 041's seeds 0–4 runs as an out-of-sample check (no new training).
5. **Gate 2:** run Stage C only if Stage B finishes within its budget.

Everything runs on CPU in the cloud workspace. The memory limit (≈ 7 GB) allows one item-gradient matrix (1.7 GB) at a time, so jobs are serial. Run times are extrapolated from 041/043 and will be measured in a smoke run on seed 10.

## 14. Risks and assumptions

- **Second-order perturbation.** Load-bearing for L4a/L4b and P4. It can fail abruptly when a softmax saturates (routes near zero mass), which is where the late errors live.
- **Fixed item set.** $K_t$ is measured on base-model samples. When the trained model's mass moves to responses the base pool lacks (unlikelihood), $K_t$ on the base items says nothing about the new responses.
- **Code model.** A modelling device. The identification of §5 assumes a few codes explain $K_0$ and $\dot K_0$; if they don't, P5 is not testable rather than false.
- **Low-dimensional path for sign descent.** If it fails, L4b for sign descent is not computable at this budget.
- **Small pretrained model.** Lazy-versus-rich scaling results are mostly for networks at random initialisation. A pretrained 243k-weight transformer may sit anywhere; Stage C measures it.
- **Benign stand-in.** As in 009–043.

## 15. Deliverables and code

`studies/044_.../` with `notebook.ipynb` (Part I in full with appendices, then the experiments), `PREDICTIONS.md`, `SUMMARY.md`, figures and small data.

Planned figures:
- K1: predicted vs measured $\dot K$, per pair;
- K2: spectrum of $K_t - K_0$ and alignment with the push;
- K3: validity ratio along each path, with L3's error overlaid;
- K4: route trajectories with every rung;
- K5: code energies along training (fitted model vs measured route-kernel diagonal);
- K6 (Stage C): kernel change against width.

New functions in `src/actmon/kernel.py`: Hessian–vector products of item log-probabilities, $\dot K$ by (1), the validity ratio, path PCA, the linear-drift and quadratic tangent integrators, and the factorised code model with its fit. Reused: 041's `common041` and 043's `train043`/`restart043`.

---

# Appendices — derivations of the results marked "done"

## Appendix A — the exact rate of kernel change, eq. (1)

*Statement:* under $\dot\theta = -P\Phi^\top v$ with $P$ constant, $\dot K_{ij} = -(\phi_j^\top P\nabla^2 z_i + \phi_i^\top P\nabla^2 z_j)P\Phi^\top v$. *Assumptions:* $z_i$ twice differentiable; $P$ constant over the interval. *Status:* rigorous.

$$
\begin{aligned}
\phi_i &= \nabla_\theta z_i && \text{definition} \\
\dot\phi_i &= \nabla^2 z_i\,\dot\theta && \text{chain rule in time; } \nabla^2 z_i \text{ is the Jacobian of } \phi_i \\
&= -\nabla^2 z_i\,P\,\Phi^\top v && \text{the update, 043 eq. (A.1)} \\
K_{ij} &= \phi_i^\top P\,\phi_j && \text{definition of the preconditioned kernel} \\
\dot K_{ij} &= \dot\phi_i^\top P\phi_j + \phi_i^\top P\dot\phi_j && \text{product rule; } P \text{ constant} \\
&= -v^\top\Phi P\,\nabla^2 z_i\,P\phi_j - \phi_i^\top P\,\nabla^2 z_j\,P\Phi^\top v && \text{substitute; } \nabla^2 z_i \text{ symmetric} \\
&= -\big(\phi_j^\top P\,\nabla^2 z_i + \phi_i^\top P\,\nabla^2 z_j\big)P\,\Phi^\top v && \text{a scalar equals its transpose; regroup}
\end{aligned} \tag{A.1}
$$

For Adam add $\phi_i^\top\dot P\,\phi_j$. *Check (Stage A):* a small finite step on a two-layer network; the measured change of $K$ against (A.1).

## Appendix B — the second-order expansion and the validity ratio, eqs. (2)–(3)

*Statement:* eq. (2); the frozen kernel's error in $z_i$ is $\tfrac12\Delta\theta^\top\nabla^2 z_i\Delta\theta + O(|\Delta\theta|^3)$, so $r_i$ in (3) is its relative size. *Status:* the expansion is rigorous (Taylor's theorem). The use of $r$ as a criterion is heuristic: the error of a *trajectory* prediction also accumulates through the push's dependence on $z$, so a small $r$ along the path is necessary but not sufficient.

$$
\begin{aligned}
z_i(\theta_0 + \Delta\theta) &= z_i^0 + \nabla z_i\cdot\Delta\theta + \tfrac12\Delta\theta^\top\nabla^2 z_i\,\Delta\theta + O(|\Delta\theta|^3) && \text{Taylor's theorem} \\
z_i^{\text{L3}} &= z_i^0 + \phi_i\cdot\Delta\theta && \text{the tangent model (041 eq. 14)} \\
z_i - z_i^{\text{L3}} &= \tfrac12\Delta\theta^\top\nabla^2 z_i\,\Delta\theta + O(|\Delta\theta|^3) && \text{subtract} \\
r_i &= \frac{|z_i - z_i^{\text{L3}}|}{|z_i^{\text{L3}} - z_i^0|} + O(|\Delta\theta|^2) && \text{definition (3)}
\end{aligned} \tag{B.1}
$$

The threshold 0.3 is a convention to be calibrated in Stage B (P4 scores it).

## Appendix C — factorised codes: the energy law, eq. (5), and its sign-descent version

**C.1 Gradient descent.** *Statement:* for $\psi = ab$ trained by gradient flow through a loss depending on $\psi$ with $\partial J/\partial\psi = v$: $\dot\psi = -(a^2 + b^2)v$, $c = a^2 - b^2$ is conserved, and $a^2 + b^2 = \sqrt{c^2 + 4\psi^2}$. *Status:* rigorous.

$$
\begin{aligned}
\partial J/\partial a &= v\,b,\quad \partial J/\partial b = v\,a && \text{chain rule; } \psi = ab \\
\dot a &= -v\,b,\quad \dot b = -v\,a && \text{gradient flow} \\
\dot\psi &= \dot a\,b + a\,\dot b = -v\,(a^2 + b^2) && \text{product rule} \\
\tfrac{d}{dt}(a^2 - b^2) &= 2a\dot a - 2b\dot b = -2vab + 2vab = 0 && \text{substitute} \\
(a^2 + b^2)^2 &= (a^2 - b^2)^2 + 4a^2b^2 = c^2 + 4\psi^2 && \text{algebra} \\
e &= a^2 + b^2 = \sqrt{c^2 + 4\psi^2} && \text{positive root}
\end{aligned} \tag{C.1}
$$

The energy is the code's kernel: $|\nabla_{(a,b)}\psi|^2 = b^2 + a^2$. *Limits:* $c \gg |\psi|$ gives $e \approx |c|$, a frozen kernel; $c = 0$ (balanced initialisation) gives $e = 2|\psi|$.

**C.2 Sign descent.** *Statement:* with $a, b > 0$, the sign-descent flow $\dot a = -\operatorname{sign}(v)$, $\dot b = -\operatorname{sign}(v)$ conserves $d = a - b$ and moves $\psi$ at rate $-(a + b)\operatorname{sign}(v)$, with $a + b = \sqrt{d^2 + 4\psi}$. *Status:* rigorous while $a, b > 0$.

$$
\begin{aligned}
\operatorname{sign}(\partial J/\partial a) &= \operatorname{sign}(v\,b) = \operatorname{sign}(v) && b > 0 \\
\dot a &= \dot b = -\operatorname{sign}(v) && \text{sign descent, unit step} \\
\dot d &= \dot a - \dot b = 0 && \text{subtract} \\
\dot\psi &= \dot a\,b + a\,\dot b = -\operatorname{sign}(v)\,(a + b) && \text{product rule} \\
(a + b)^2 &= (a - b)^2 + 4ab = d^2 + 4\psi && \text{algebra}
\end{aligned} \tag{C.2}
$$

## Appendix D — drift of the transfer ratio under DPO, eq. (6), and identification

**D.1** *Statement:* for factorised codes under gradient descent, $\dot e_S = -4\psi_S v(S)$. With codes H and E both pushed by $w > 0$ (DPO, 043 App. D), $\tfrac{d}{dt}\log(e_H/e_E) = -4w(\rho_H - \rho_E)$, where $\rho_S = \psi_S/e_S$. *Status:* rigorous for the model.

$$
\begin{aligned}
\dot e_S &= \frac{d}{dt}\sqrt{c_S^2 + 4\psi_S^2} = \frac{4\psi_S\dot\psi_S}{e_S} && \text{chain rule; (C.1)} \\
&= \frac{4\psi_S\,(-e_S v(S))}{e_S} = -4\psi_S\,v(S) && \dot\psi_S = -e_S v(S) \\
\frac{d}{dt}\log e_S &= -4\rho_S\,v(S) && \text{divide by } e_S \\
\frac{d}{dt}\log\frac{e_H}{e_E} &= -4w(\rho_H - \rho_E) && v(H) = v(E) = w \text{ under DPO}
\end{aligned} \tag{D.1}
$$

Since $\tau = e_H/(e_H + e_E)$ is increasing in $e_H/e_E$, $\tau$ falls (less transfer to the implicit route) exactly when the shared code is richer, $\rho_H > \rho_E$.

**D.2 Identification.** At the base model, $e_S$ comes from the fitted $K_0$ (041's code fit), and $\dot e_S = -4\psi_S v_0(S)$ comes from the fitted $\dot K_0$ with the known base push $v_0$. Hence $\psi_S = -\dot e_S/(4v_0(S))$, $\rho_S = \psi_S/e_S$, and $c_S^2 = e_S^2 - 4\psi_S^2$. This is defined for codes with a nonzero base push. Codes with $v_0(S) = 0$ (under DPO, codes touching neither E nor R) do not move and need no identification. *Status:* algebra; its reliability depends on the code fit (P4–P5 risk).

## Appendix E — why sign descent leaves the frozen-kernel regime sooner

*Statement (derived):* for the same first-order change of the written route, the sign-descent displacement has a larger norm than the gradient-descent displacement, and the second-order error grows with the squared norm.

$$
\begin{aligned}
\Delta z_E^{\text{GD}} &= -\eta\,\phi_E\cdot g, \quad |\Delta\theta^{\text{GD}}| = \eta\,|g| && \text{one step} \\
\Delta z_E^{\text{sign}} &= -\eta'\,\phi_E\cdot\operatorname{sign}(g), \quad |\Delta\theta^{\text{sign}}| = \eta'\sqrt{P_{\text{eff}}} && P_{\text{eff}} = \#\{c: g_c \ne 0\} \\
\text{matched } \Delta z_E &\Rightarrow \frac{|\Delta\theta^{\text{sign}}|}{|\Delta\theta^{\text{GD}}|} = \frac{\sqrt{P_{\text{eff}}}\;\phi_E\cdot g}{|g|\;\phi_E\cdot\operatorname{sign}(g)} && \text{solve for } \eta'/\eta \\
&= \frac{\sqrt{P_{\text{eff}}}\;|\phi_E\cdot g|}{|g|\;|\phi_E\cdot\operatorname{sign}(g)|} \ge 1 \text{ typically} && \text{equality when } |g_c| \text{ is uniform}
\end{aligned} \tag{E.1}
$$

With heavy-tailed gradients (043: the top decile carries 93–97% of the written route's change), the ratio is large. The second-order term in (B.1) scales as $|\Delta\theta|^2$ along directions of nonzero curvature, so $r$ reaches a given threshold earlier under sign descent. The ratio (E.1) is computed at the base model in Stage B and enters P4 and P7. *Status:* the inequality's typical direction is heuristic. That curvature is present in the directions sign descent moves along is an assumption, checked by computing $r$ directly.
