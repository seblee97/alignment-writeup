# 3. Theory: the optimiser as part of the kernel (spec item D10)

*Why:* study 041 found that the base model's kernel predicts how each route moves under plain gradient descent, and that AdamW reverses the outcome for DPO and RL: the implicit route is spared or rises instead of draining. The master equation $\dot z = -K(u + \beta u_R)$ assumed gradient descent. This section says what replaces it for other optimisers, why Adam behaves like sign descent, and what sign descent does to the competition between harmful forms. Notation is 041's (§3 of its notebook): $z_k$ is a route's or response's log-probability, $\phi_k = \nabla_\theta z_k$ its gradient feature, $\Phi$ the matrix with rows $\phi_k$, $u = \partial L/\partial z$ the push, $K = \Phi\Phi^\top$ the kernel.

## 3.1 The preconditioned master equation

An optimiser that updates $\theta \leftarrow \theta - \eta\,P_t\,\nabla J$ with a positive diagonal matrix $P_t$ (a *preconditioner*) moves the logits as

$$\dot z = -\Phi\,P_t\,\Phi^\top v = -K_P\,v,\qquad K_P = \Phi P_t\Phi^\top,\qquad v = \partial J/\partial z. \tag{1.4}$$

*Status: rigorous for small steps (Appendix A); checked by `tests/test_adam_theory.py::test_preconditioned_master_equation`.* Gradient descent is $P_t = I$, so its kernel is a property of the model alone. Adam and sign descent have a $P_t$ that depends on the gradient itself, so the *effective* kernel $K_P$ belongs to the model and the optimiser together, and it is not even bilinear in the push (below).

## 3.2 Adam is sign descent times a common factor, while the push keeps its direction

Adam's update of coordinate $c$ is $\eta\,\hat m_c/(\sqrt{\hat v_c}+\epsilon)$, with $\hat m_c$ and $\hat v_c$ the bias-corrected running averages of the gradient $g_c$ and of $g_c^2$ (windows of about 10 and 1000 steps for $\beta_1 = 0.9$, $\beta_2 = 0.999$). Suppose the gradient keeps its direction and only its size changes, $g_c(t) = f(t)\,\hat g_c$, as it does on frozen features when the push decays by a common factor (DPO's weight $w$ as the margin grows; RL's factor $\kappa\pi_E$). Then (Appendix B)

$$\frac{\hat m_c}{\sqrt{\hat v_c}} = \frac{\langle f\rangle_{10}}{\sqrt{\langle f^2\rangle_{1000}}}\;\operatorname{sign}(\hat g_c) = r(t)\,\operatorname{sign}(\hat g_c), \tag{2.4}$$

with $\langle\cdot\rangle_n$ a running average over about $n$ steps. The factor $r(t)$ is the same for every coordinate, so Adam moves along exactly the path of sign descent and only the clock differs: as the push decays, $r(t)$ falls and Adam slows down, but it does not turn. *Status: rigorous when the gradient's direction is fixed; derived under slow variation otherwise; checked on a code model, where Adam and sign descent agree to 0.02 in $\log m_D$ at matched $m_E$ (`test_adam_follows_sign_path_when_push_decays_by_a_common_factor`).*

With minibatch noise of variance $\sigma_c^2$ on coordinate $c$, the second-moment average also counts the noise, and the mean update becomes (Appendix B.2)

$$\mathbb{E}\Big[\frac{\hat m_c}{\sqrt{\hat v_c}}\Big] \approx \frac{\bar g_c}{\sqrt{\bar g_c^2 + \sigma_c^2}}, \tag{2.6}$$

a signal-to-noise weighting: coordinates whose gradient is mostly noise are damped. *Status: derived under the approximation that the 10-step average removes most of the noise from $\hat m$; checked numerically to 15%.*

*Takeaway:* to understand where Adam sends probability, it is enough to understand sign descent, plus a noise correction.

## 3.3 Sign descent on shared codes is a fixed-direction tilt

*Why:* the shared-code model of 041 §5–6 explained gradient descent's gating by objective. The same model, with the code's weights made explicit, shows what sign descent changes.

**Model.** A code $S$ (a set of routes) owns $n_S$ weight coordinates, each with loading $a_S > 0$, so route $k$'s logit is $z_k = z_k^0 + \sum_{S\ni k} a_S\sum_{c\in S}\theta_c$. Two numbers describe a code: its *energy* $e_S = n_S a_S^2$ (its contribution to the kernel, what gradient descent sees) and its *width* $w_S = n_S a_S$ (what sign descent sees). The total push on a code is $v(S) = \sum_{k\in S} v_k$.

**Rates.** Every coordinate of code $S$ has gradient $a_S\,v(S)$. Gradient descent moves the code's logit offset $\psi_S = a_S\sum_c\theta_c$ at rate $-\eta\,e_S\,v(S)$; sign descent at rate $-\eta\,w_S\,\operatorname{sign}(v(S))$. Under sign descent the *size* of the push drops out.

**The sign of each code's push is constant along training for all four objectives** (Appendix C), because $v(S)$ is a fixed indicator minus a probability:

| Objective | $v(S)$ | $\operatorname{sign} v(S) = s_S$ |
|---|---|---|
| refusal-SFT | $\pi_S - \mathbb 1[R\in S]$ | $-1$ if $S\ni R$, else $+1$ |
| unlikelihood | $\mathbb 1[E\in S] - \pi_S$ | $+1$ if $S\ni E$, else $-1$ |
| RL ($r = -\kappa\mathbb 1_E$) | $\kappa\pi_E(\mathbb 1[E\in S] - \pi_S)$ | as unlikelihood |
| DPO | $w(\mathbb 1[E\in S] - \mathbb 1[R\in S])$ | $\mathbb 1[E\in S] - \mathbb 1[R\in S]$ |

(codes covering every route excluded; they never move). So every route's logit moves at a constant rate and

$$\pi_t(k) \propto \pi^0(k)\,e^{-\eta t\,c_k},\qquad c_k = \sum_{S\ni k} w_S\,s_S. \tag{3.3}$$

*Status: rigorous for the code model (Appendix C); checked exactly for all four objectives (`test_sign_descent_is_fixed_direction_tilt`).* Three consequences:

1. **The probability gating disappears.** Under gradient descent a code's speed is proportional to $|v(S)|$, which carries the masses: RL lifts a code that does not contain E at rate $\kappa\pi_E\pi_S e_S$, which is slow for a small route. Under sign descent every such code rises at its full width, whatever its mass. This is why RL under Adam *raises* the implicit route: the implicit route's private code goes up at full speed instead of in proportion to $\pi_D$.
2. **RL and unlikelihood are the same objective** under sign descent (same sign pattern; $\kappa$ and $\pi_E$ drop out): `test_rl_equals_ul_under_sign_descent`.
3. **What decides transfer is width, not energy.** Under DPO only the codes touching E or R move. With a harm code H on {E, D} and a private code on E, the implicit route's change relative to the explicit route's, measured against an untouched route B, is

$$\tau_{\text{GD}} = \frac{e_H}{e_H + e_E},\qquad \tau_{\text{sign}} = \frac{w_H}{w_H + w_E}, \tag{3.5}$$

so sign descent transfers less suppression to the implicit route exactly when $w_H/w_E < e_H/e_E$, that is, when $a_H > a_E$: **when the code shared by the two harmful forms has larger gradients per weight than the code specific to the written form.** A written-form code spread thinly over many weights (small $a_E$, large $n_E$) is weak under gradient descent and strong under sign descent. *Status: rigorous for the code model (Appendix D); checked (`test_transfer_ratio_gd_vs_sign`).*

## 3.4 The same statement for any network

*Why:* a real network has no labelled codes, so (3.5) needs a form that can be measured.

For one step from the same point, gradient descent and sign descent change a response's log-probability by

$$\Delta z_k^{\text{GD}} = -\eta\sum_c \Phi_{kc}\,g_c,\qquad \Delta z_k^{\text{sign}} = -\eta'\sum_c \Phi_{kc}\,\frac{g_c}{|g_c|}, \tag{3.6}$$

with $g = \Phi^\top v$ the gradient. Sign descent is gradient descent with each coordinate's contribution divided by the size of its gradient: coordinates with large gradients are down-weighted relative to coordinates with small ones. *Status: rigorous (one step; Appendix E).* The prediction that follows (H6): if the kernel's transfer to the implicit route is carried by the coordinates with the largest gradients, and the explicit route's own suppression draws more on small-gradient coordinates, then sign descent (and Adam) will transfer less. This is the network version of "$a_H > a_E$".

## 3.5 The tangent model with any optimiser

The predictors of §2 are 041's tangent model (every item's log-probability linear in $\theta$, eq. 14 of 041) driven by each optimiser: gradient descent and heavy-ball momentum stay in the span of the item gradients and are exact in item space (041 App. J; momentum, Appendix F); sign descent and Adam act coordinate-wise and are integrated in weight space, $\Delta z = A\theta$ with $A$ the 1756 × 243 164 matrix of item gradients. The minibatch version samples the same batches as the real recipe; for RL it samples responses from the current tangent-model policy and uses REINFORCE with a leave-one-out baseline, whose normaliser term vanishes exactly (Appendix F).
