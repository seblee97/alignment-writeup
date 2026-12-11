"""Markdown text of the 046 notebook: title, question, setup, theory and appendices."""

TITLE = r"""# 046 — Shared codes and Adam: the route theory's ladder, tested cell by cell in the fruit world

*2026-11-13 · Study 046 · Parent: 045 (route model, reverse-KL retention, all gradient-descent runs reused) · also uses 041 (runs, first steps) and 043 (sign-descent theory of Adam) · Model: tiny-LM fruit world, 037's harm-heavy and 041's benign-heavy base models, 5 seeds each · Setup reference: `SETUP.md` and 045's notebook §2. Deviations: full-batch Adam runs (new), minibatch AdamW reverse-KL runs (new).*

Pre-registration: `PREDICTIONS.md` (H1–H9, amendment A1); predictions hashed in `data/pred/HASHES.txt` before training."""

QUESTION = r"""## 1. Question and motivation

Study 045 showed that one small matrix measured on the untrained model — the inner products of six mean gradients (four answer routes, two training sets) — predicts where probability goes under safety training, as long as training is plain gradient descent and the network's gradients stay roughly fixed. Two things limit that result.

1. **It is a measurement, not an explanation.** The 6×6 matrix says *how much* the routes share, not *what* they share. The project's theory (041 §5) describes the representation as a few **shared codes** — weight directions that a set of routes all use, such as a "harm" code used by both the written and the implicit form, and private codes used by one route only. If the measured matrix is well described by a few codes, the theory's statements in terms of codes (e.g. "a code shared by both harmful forms transfers suppression") become quantitative predictions for this network.
2. **Practice uses Adam.** Study 043 showed that Adam's per-weight normalisation changes which way the implicit route moves, and that Adam behaves like *sign descent* (every weight moves by the same amount in the direction of its gradient's sign). Under sign descent a step depends on the signs of individual weights' gradients, so a Gram matrix is no longer enough.

This study fills the grid {instantaneous rate, whole trajectory} × {gradient descent, Adam}, each with the kernel either *measured* (the route features themselves) or *summarised by shared codes*, and tests every cell against the fruit world, with no retention and with 045's reverse-KL retention. 045 is the gradient-descent / measured-kernel cell.

**Phenomenon link.** The codes are the project's language for "the written and unwritten forms share a representation"; Adam is how safety training is done in practice. A theory that predicts the implicit route from code energies and widths, for the optimiser actually used, is what the paper needs.

**Expectations (PREDICTIONS.md).** Codes should reproduce the gradient-descent cells almost as well as the measured kernel (H1, H4). For Adam, the route-level sign rule should be exact at the first step (H2), the frozen-feature route model should track Adam runs better than the gradient-descent model does (H5) and predict the optimiser's effect on the implicit route (H6); codes should do less well under Adam (H3, H7). With retention (H8) the predictions were made from one seed's model: RL tracked, unlikelihood collapsing as under gradient descent, SFT sparing the implicit route, DPO's written route returning toward the base."""

SETUP = r"""## 2. Setup

### 2.1 What is reused from 045
Everything about the world, the routes (E named, D implicit, R refusal, B other harmless), the objectives (refusal-SFT, unlikelihood, DPO, RL; 045 eqs. 2.1–2.4), reverse-KL retention on the trained request (045 eq. 2.5, the same $\beta$ per objective), the measurements (route mass ratios $m_k$ by importance weighting or fresh samples) and the error metrics (045 §2.6) is as in 045. The gradient-descent runs are 041's (no retention) and 045's (reverse KL).

### 2.2 Adam (new runs)
**Full-batch Adam**: `torch.optim.Adam` with bias correction, $(\beta_1, \beta_2) = (0.9, 0.999)$, $\epsilon = 10^{-8}$, no weight decay, on the full fixed sets (RL and the KL term from 256 fresh samples per step), at 041's AdamW learning rates (2×10⁻⁴ for SFT, UL, DPO; 10⁻⁴ for RL), which 043 also used for full-batch Adam. No retention: 300 steps (stopping at $m_E < 0.03$), harm-heavy and benign-heavy, seeds 0–4. Reverse KL: 800 steps, harm-heavy, seeds 0–4. **Check**: minibatch AdamW (041's recipe: minibatches of 128, RL and KL from 128 samples) — no-retention runs are 041's; reverse-KL runs new for seeds 0–1 (SFT, DPO, UL), RL from 041.

### 2.3 What is measured on the base model
For each seed: the six features of the route model as weight-space vectors (243,164 numbers each), from the same 8000 base samples as 045 — route means $\phi_E, \phi_D, \phi_R, \phi_B$ (from two independent halves, each centred on its own route frequencies) and set means $\bar g_W$, $\bar g_C$. Their Gram matrix equals 045's exactly (checked: difference 0). From these, the shared-code fits of §3.1 and §3.3.

### 2.4 Predictors
| Cell | Gradient descent | Adam |
|---|---|---|
| Rate, measured | table (045 eq. 3.8) with the 6×6 Gram matrix | route-level sign rule (3.3) with the six feature vectors |
| Rate, shared codes | table with the code-model Gram matrix (3.2) | block-width model (3.4) |
| Trajectory, measured | 045's route model | six frozen features driven by Adam in weight space (3.5) |
| Trajectory, shared codes | route model with the code-model Gram matrix | block model under Adam: one scalar Adam per code (3.6) |
| Diagnostic | 041's L3 (1756 responses) | L3 driven by Adam (043), with 045's KL term (amendment A1) |
| Reference | lookup table L0 | the gradient-descent route model applied to the Adam run |

"Minimal" and "full" refer to the two code bases of §3.1."""

THEORY = r"""## 3. Theory

### 3.1 Shared codes for gradient descent: energies
*Why:* to express the measured kernel in the language of the theory — which routes share which representation, and how strongly — and to see whether that cartoon is enough to predict.

**Code model.** A *code* $S$ is a set of routes that share a weight direction $u_S$. Centred on the base masses, a code contributes to route $k$'s feature with loading $c_S(k) = \mathbb 1_S(k) - \pi^0(S)$, so
$$\phi_k = \sum_S c_S(k)\,u_S,\qquad K_{kj} = \phi_k\cdot\phi_j = \sum_S e_S\,c_S(k)\,c_S(j),\quad e_S = \lVert u_S\rVert^2 \tag{3.1}$$
when the code directions are orthogonal. $e_S$ is the code's **energy**. A code and its complement give the same centred contribution, so for four routes there are seven distinct codes (the *full basis*: {E}, {D}, {R}, {B}, {E,D}, {E,R}, {E,B}); the **minimal basis** keeps the four private codes and one shared harm code {E,D} (041 §5). The training sets are modelled as a scaled copy of their route plus a private direction: $\bar g_W = \alpha_W\phi_E + p_W$, $\bar g_C = \alpha_C\phi_R + p_C$, with $p \perp$ every code and private energies $e_W = \lVert p_W\rVert^2$, $e_C$. This fixes every entry of the 6×6 Gram matrix:
$$G^{\text{code}} = \begin{pmatrix} K & \alpha_W K_{\cdot E} & \alpha_C K_{\cdot R} \\ \cdot & \alpha_W^2K_{EE} + e_W & \alpha_W\alpha_C K_{ER} \\ \cdot & \cdot & \alpha_C^2K_{RR} + e_C\end{pmatrix}. \tag{3.2}$$
Energies are fitted by non-negative least squares to the measured route block; $\alpha$ by least squares to the set–route entries; private energies by the remaining diagonal (Appendix A). *Status: the decomposition is exact algebra; that a few codes describe the network is the empirical question.* **Identifiability:** the centred route block has 6 free entries; the minimal basis has 5 energies and is identified; the full basis has 7 and is not (a one-parameter family fits equally well, so its individual energies should not be read).

In code terms the table's columns become sums over codes; e.g. the implicit route's overlap with the written form is $a_D = \sum_S e_S\,c_S(D)\,c_S(E)$ (pure-table form), which gives 041's rule: a code containing both contributes $+e_S(1-\pi_S)^2$, one containing exactly one contributes $-e_S\pi_S(1-\pi_S)$, one containing neither $+e_S\pi_S^2$.

### 3.2 Adam's first step is a sign step
*Why:* the first step is where Adam's rate can be computed exactly, and it shows why a Gram matrix no longer suffices.

At the first step Adam's bias-corrected moments are $\hat m = g$, $\hat v = g^2$, so every weight moves by $-\eta\,\mathrm{sign}(g_i)$ (up to $\epsilon$) (Appendix B.1). At the base model the gradient of every objective is exactly a combination of the six features, $g = \sum_a v_a f_a$ with $v = \partial J/\partial y$ the push of 045 (Appendix B.2). Hence, per unit learning rate,
$$\frac{\Delta\log\pi_k}{\eta} = -\tilde f_k\cdot\mathrm{sign}\Big(\sum_a v_a f_a\Big),\qquad \tilde f_k = \phi_k - \sum_j\pi^0_j\phi_j. \tag{3.3}$$
Unlike (045 eq. 3.8), (3.3) is not linear in the push and depends on the features weight by weight, not only on their inner products: two feature sets with the same Gram matrix can have different sign steps. *Status: exact for the first step (up to $\epsilon$ and the sampling error of the route means).*

### 3.3 Shared codes for sign descent: widths
*Why:* to give (3.3) a code description, which tells which codes Adam favours.

**Block model.** Suppose the weights are partitioned into blocks, one per code, block $S$ having $n_S$ weights each with loading $a_S > 0$ (so $u_S = a_S\mathbb 1_{\text{block }S}$ and $e_S = n_Sa_S^2$), plus private blocks for the sets. Then every weight of block $S$ has gradient $a_S q_S$ with $q_S = \sum_a v_a\,\ell_S(a)$, where $\ell_S(a)$ is item $a$'s loading on the code ($c_S(k)$ for routes, $\alpha_W c_S(E)$ and $\alpha_C c_S(R)$ for the sets). The sign step is
$$s_a(v) = \sum_S \ell_S(a)\,w_S\,\mathrm{sign}(q_S) + [\text{set-private terms}],\qquad w_S = n_S\,a_S. \tag{3.4}$$
*Status: exact for the block model (Appendix C; unit test).* The quantity that matters is the code's **width** $w_S = n_Sa_S$, not its energy $n_Sa_S^2$: a code spread thinly over many weights has little energy (gradient descent barely uses it) but a large width (sign descent moves all its weights by the full step). This is 043's mechanism in code form. Only the *sign* of each code's push enters, so the probability-gating of gradient descent (e.g. RL's factor $\pi_E$) drops out. We fit widths by non-negative least squares so that (3.4) reproduces the measured route-level sign response $f_a\cdot\mathrm{sign}(F^\top v)$ over 400 random pushes plus the four objectives' base pushes.

### 3.4 Trajectories under Adam
*Why:* to extend 045's route model to the optimiser used in practice.

**Frozen features, Adam (the measured cell).** Keep the six feature vectors fixed, $y_a = f_a\cdot\Delta\theta$, and run Adam in weight space on $\nabla_\theta J = \sum_a (\partial J/\partial y_a) f_a$:
$$\theta_{t+1} = \theta_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon},\qquad y = F\,\Delta\theta. \tag{3.5}$$
This is 045's route model with the optimiser replaced; it costs one pass over 6 × 243k numbers per step. *Status: exact for frozen features.*

**Shared codes, Adam.** In the block model every weight of a block receives the same gradient up to its loading, and Adam is invariant to rescaling one coordinate's gradient (for $\epsilon\to0$), so all weights of block $S$ take the same normalised step $\delta u_S$; the items move by
$$\Delta y_a = \sum_S \ell_S(a)\,w_S\,\delta u_S, \tag{3.6}$$
one scalar Adam state per code, driven by $q_S$ (Appendix C.2; unit test: equal to Adam on the explicit block model to $10^{-5}$).

### 3.5 Retention under Adam
Stationary points of $J$ do not depend on the optimiser, so 045's endpoint theorem (implicit route ends with the harmless answers, for a full-rank route kernel) describes Adam too *if Adam reaches a stationary point*. Two things can prevent that. (i) Adam with a constant learning rate does not converge to a point; it keeps moving every weight whose gradient keeps a consistent sign. (ii) In the six-feature model, a push that has no effect on the routes under gradient descent can move them under sign descent. Under gradient descent, a push along a direction orthogonal (in the Euclidean sense) to every route feature — such as the private part $p_C$ of the refusal set — changes no route. Under sign descent, orthogonality does not protect the routes: the weights where $p_C$ dominates also carry route loadings, and moving them by $\pm\eta$ changes the routes. The route-feature Adam model therefore predicted (seed 0) that SFT with retention would keep suppressing the written route below the lookup endpoint while sparing the implicit one (H8c), and that DPO would satisfy its margin through the written set's private direction and let the written route return toward the base (H8d). In the block model, by construction, private blocks carry no route loading, so this leak is absent."""

APPENDICES = r"""## Technical appendices

### Appendix A — Fitting codes to the Gram matrix (3.1)–(3.2)
*Statement:* given the measured 6×6 matrix $G$, base masses $\pi^0$ and a list of codes, the code model is fitted in three steps. *Status:* the fit is a definition; its quality is reported.

| Step | Expression | Justification |
|---|---|---|
| 1 | $c_S(k) = \mathbb 1_S(k) - \sum_j\pi^0_j\mathbb 1_S(j)$ | centring on the base masses, as for the measured features (045 App. E) |
| 2 | $\min_{e\ge0}\sum_{k\le j}\big(G_{kj} - \sum_S e_Sc_S(k)c_S(j)\big)^2$ | non-negative least squares on the 10 upper-triangular route entries (6 independent after centring) |
| 3 | $K = \sum_S e_S c_Sc_S^\top$ | the fitted route kernel |
| 4 | $\alpha_W = \arg\min_\alpha\sum_k(G_{Wk} - \alpha K_{kE})^2 = \frac{\sum_kG_{Wk}K_{kE}}{\sum_kK_{kE}^2}$ | least squares, one parameter |
| 5 | $e_W = \max(0,\ G_{WW} - \alpha_W^2K_{EE})$ | $\lVert\bar g_W\rVert^2 = \alpha_W^2\lVert\phi_E\rVert^2 + \lVert p_W\rVert^2$, $p_W \perp \phi_E$ |
| 6 | $G^{\text{code}}_{WC} = \alpha_W\alpha_CK_{ER}$ | $\bar g_W\cdot\bar g_C = \alpha_W\alpha_C\phi_E\cdot\phi_R + p_W\cdot p_C$, with $p_W\perp p_C$ assumed |

The same for C. *Check:* on an exact block model the fit returns the energies $n_Sa_S^2$ and $\alpha$ to $10^{-8}$ (unit test 5).

### Appendix B — Adam's first step and the exact base gradient
**B.1** With $m_0 = v_0 = 0$: $m_1 = (1-\beta_1)g$, $v_1 = (1-\beta_2)g^2$ (Adam's recursions); $\hat m_1 = m_1/(1-\beta_1) = g$ and $\hat v_1 = v_1/(1-\beta_2) = g^2$ (bias correction); so $\Delta\theta_i = -\eta g_i/(|g_i| + \epsilon) = -\eta\,\mathrm{sign}(g_i) + O(\epsilon/|g_i|)$.

**B.2** At the base model, $\nabla_\theta J = \sum_a v_a f_a$ exactly for each objective:

| Objective | $\nabla_\theta J$ at the base | Justification |
|---|---|---|
| SFT | $-\lambda\bar g_C$ | $\nabla$ of $-\lambda\ell_C$; $\bar g_C$ is the exact mean score of C |
| UL | $+\lambda\bar g_W$ | same, for W |
| DPO | $-\lambda\frac{\beta_D}{2}(\bar g_C - \bar g_W)$ | 045 App. B.3 with all margins 0 |
| RL | $-\lambda\sum_y\pi^0(y)r(y)\nabla\log\pi^0(y) = \lambda\kappa\pi^0_E\phi_E$ | score-function identity; $r = -\kappa\mathbb 1_E$; (045 A.1) |
| reverse KL | 0 | $\nabla\mathrm{KL}(\pi\Vert\pi^0) = 0$ at $\pi = \pi^0$ |

The only approximation in (3.3) is therefore the sampling error of $\phi_E$ (8000 samples) — and, in the measurement, 041's RL first step used the 1500-sample pool's estimate of the same vector.

### Appendix C — The block model under sign descent and Adam
**C.1 Sign response (3.4).** Block $S$'s weights have loading $a_S$ on every item in proportion to $\ell_S(a)$:
$$
\begin{aligned}
(F^\top v)_i &= \sum_a v_a f_{a,i} = a_S\sum_a v_a\ell_S(a) = a_Sq_S && i \in \text{block } S \\
\mathrm{sign}\big((F^\top v)_i\big) &= \mathrm{sign}(q_S) && a_S > 0 \\
f_a\cdot\mathrm{sign}(F^\top v) &= \sum_S\sum_{i\in S}\ell_S(a)a_S\,\mathrm{sign}(q_S) = \sum_S\ell_S(a)\,n_Sa_S\,\mathrm{sign}(q_S) && \text{sum over the } n_S \text{ weights of each block}
\end{aligned}\tag{C.1}
$$
**C.2 Adam (3.6).** Each weight $i$ of block $S$ sees the gradient sequence $a_Sq_S(t)$. Adam's update $\hat m/\sqrt{\hat v}$ is unchanged when a coordinate's whole gradient sequence is multiplied by a positive constant (both moments scale, by $a_S$ and $a_S^2$; $\epsilon\to0$). So every weight of the block moves by the same $\delta u_S(t)$, computed from the scalar sequence $q_S(t)$, and $\Delta y_a = \sum_S\sum_{i\in S}\ell_S(a)a_S\,\delta u_S = \sum_S\ell_S(a)w_S\,\delta u_S$. *Check:* unit test 6 (Adam and sign descent on an explicit block model versus (3.6), four objectives, with and without KL).

### Appendix D — Checks
`tests/test_route_ode.py`: 045's four tests plus three new ones (code fit and block identities; block-model Adam equals the scalar-per-code model; L3-Adam with $\beta = 0$ reproduces 043's `kernel.integrate_param`). All pass."""
