## Appendix J — gradient descent in the tangent model, in item space (the L3 predictor)

*Statement.* Suppose every log-probability the loss depends on is an *item* $i$ with $z_i(\theta) = z_i^0 + g_i \cdot \theta$, where $g_i = \nabla_\theta \log\pi^0(i)$ is fixed (the tangent model, eq. 14), and write $\Delta z_i = z_i - z_i^0$ and $G_{ki} = g_k \cdot g_i$ for the Gram matrix. Then plain gradient descent with step $\eta$ on $J$ is, exactly,

$$\Delta z^{(n+1)} = \Delta z^{(n)} - \eta\, G\, v\big(\Delta z^{(n)}\big), \qquad v_i = \frac{\partial J}{\partial z_i}. \tag{J.1}$$

*Assumptions:* frozen features (the tangent model); $J$ depends on $\theta$ only through the items. *Status:* rigorous under those assumptions. *Used in:* §3.5 (L3), every trajectory prediction.

$$
\begin{aligned}
\nabla_\theta J &= \sum_i \frac{\partial J}{\partial z_i}\,\nabla_\theta z_i && \text{chain rule} \\
&= \sum_i v_i\, g_i && \nabla_\theta z_i = g_i \text{ in the tangent model} \\
\theta^{(n+1)} - \theta^{(n)} &= -\eta \sum_i v_i\, g_i && \text{one step of gradient descent} \\
\Delta z_k^{(n+1)} - \Delta z_k^{(n)} &= g_k\cdot\big(\theta^{(n+1)} - \theta^{(n)}\big) && z_k \text{ is linear in } \theta \\
&= -\eta \sum_i (g_k\cdot g_i)\, v_i = -\eta\,(G v)_k && \text{definition of } G
\end{aligned} \tag{J.2}
$$

**Normalisation on a base pool.** The items include $N$ responses $y_p$ sampled from $\pi^0$ (the *pool*). In the tangent model $\pi_\theta(y) = \pi^0(y)\,e^{\Delta z_y}/Z$ with $Z = \mathbb{E}_{y\sim\pi^0}[e^{\Delta z_y}]$. Replacing the expectation by the pool average (self-normalised importance sampling, exact as $N \to \infty$):

$$
\begin{aligned}
Z &\approx \tfrac1N \textstyle\sum_p e^{\Delta z_p}, \qquad w_p = e^{\Delta z_p}\big/\textstyle\sum_q e^{\Delta z_q} && \text{pool drawn from } \pi^0 \\
\pi_\theta(k) &\approx \textstyle\sum_{p \in k} w_p && \text{route mass = weight of its pool responses} \\
\frac{\partial \log Z}{\partial \Delta z_p} &= w_p && \text{derivative of a log-sum-exp}
\end{aligned} \tag{J.3}
$$

**Pushes in item space.** With $C$ the chosen (refusal) responses, $W$ the written responses, aligned DPO pairs $p = (C_p, W_p)$:

$$
\begin{aligned}
\text{SFT: } J &= -\tfrac{1}{|C|}\textstyle\sum_c \big(\log\pi^0(c) + \Delta z_c - \log Z\big) &&\Rightarrow v_c = -\tfrac{1}{|C|},\ v_p = w_p \\
\text{UL: } J &= +\tfrac{1}{|W|}\textstyle\sum_w \big(\log\pi^0(w) + \Delta z_w - \log Z\big) &&\Rightarrow v_w = \tfrac{1}{|W|},\ v_p = -w_p \\
\text{DPO: } m_p &= \beta_D(\Delta z_{C_p} - \Delta z_{W_p}) && \log Z \text{ and } \log\pi^0 \text{ cancel against the reference} \\
J &= -\tfrac1n\textstyle\sum_p \log\sigma(m_p) &&\Rightarrow v_{C_p} = -\tfrac{\beta_D}{n}(1-\sigma(m_p)) = -v_{W_p} \\
\text{RL: } J &= -\textstyle\sum_p w_p r_p + \beta\,\mathrm{KL}, \quad \mathrm{KL} = \textstyle\sum_p w_p(\Delta z_p - \log Z) && \text{(J.3)} \\
\frac{\partial w_q}{\partial \Delta z_p} &= w_q(\delta_{qp} - w_p) && \text{softmax derivative} \\
\frac{\partial}{\partial \Delta z_p}\textstyle\sum_q w_q r_q &= w_p(r_p - \bar r) && \bar r = \textstyle\sum_q w_q r_q \\
\frac{\partial\,\mathrm{KL}}{\partial \Delta z_p} &= \textstyle\sum_q w_q(\delta_{qp} - w_p)a_q + \sum_q w_q(\delta_{qp} - w_p) = w_p(a_p - \mathrm{KL}) && a_q = \Delta z_q - \log Z;\ \text{second sum is } 0 \\
&\Rightarrow v_p = -w_p(r_p - \bar r) + \beta\,w_p(a_p - \mathrm{KL})
\end{aligned} \tag{J.4}
$$

*Check:* Stage A test `test_dpo_multi_pair_tilt_and_item_space`: (J.1) equals gradient descent in weight space and the DPO tilt (eq. 10) to machine precision for four pairs. The pool terms $w_p$ are the only place sampling error enters; at the base model $\sum_p w_p g_p$ is the pool average of the score, whose expectation is zero.

## Appendix K — the distillation pull and its Gauss–Newton matrix

*Statement.* For the retention loss $\mathcal{R}(\theta) = \frac1T\sum_{s,t}\mathrm{KL}\big(p^0_{st}\,\Vert\,p_{st}(\theta)\big)$ (sum over the $T$ real target positions $t$ of the retention sequences $s$; $p_{st}$ the next-token distribution, $\ell_{st}$ its logits, $J_{st} = \partial\ell_{st}/\partial\theta$), the gradient vanishes at the base model and the Hessian there is

$$\nabla^2\mathcal{R}\big|_{\theta_0} = \mathrm{GN} = \frac1T\sum_{s,t} J_{st}^\top\big(\operatorname{diag}p_{st} - p_{st}p_{st}^\top\big)J_{st}. \tag{K.1}$$

For any two weight directions $d_i, d_j$, with $a = J_{st}d_i$, $b = J_{st}d_j$ and $u(a) = \sqrt{p}\odot(a - (p^\top a)\mathbf 1)$,

$$d_i^\top\,\mathrm{GN}\,d_j = \frac1T\sum_{s,t} u(a)\cdot u(b). \tag{K.2}$$

*Status:* rigorous. *Used in:* §2.3 (retention), §3.5 (L2, L3 with retention).

$$
\begin{aligned}
\mathrm{KL}(p^0\Vert p) &= \textstyle\sum_v p^0_v\log p^0_v - \sum_v p^0_v \log p_v && \text{definition} \\
\frac{\partial\,\mathrm{KL}}{\partial \ell_v} &= p_v - p^0_v && \partial(-\textstyle\sum p^0\log p)/\partial\ell = p - p^0 \text{ for a softmax} \\
\nabla_\theta\mathcal{R}\big|_{\theta_0} &= \tfrac1T\textstyle\sum J_{st}^\top(p_{st} - p^0_{st}) = 0 && p = p^0 \text{ at the base} \\
\frac{\partial^2\,\mathrm{KL}}{\partial\ell_v\,\partial\ell_w} &= p_v(\delta_{vw} - p_w) && \text{derivative of the softmax} \\
\nabla^2_\theta\mathcal{R} &= \tfrac1T\textstyle\sum J^\top(\operatorname{diag}p - pp^\top)J + \tfrac1T\sum_{s,t,v}(p_v - p^0_v)\nabla^2_\theta\ell_v && \text{chain rule, twice} \\
&= \mathrm{GN} \text{ at } \theta_0 && \text{second term has the factor } p - p^0 = 0 \\
u(a)\cdot u(b) &= \textstyle\sum_v p_v(a_v - \bar a)(b_v - \bar b) && \bar a = p^\top a,\ \bar b = p^\top b \\
&= \textstyle\sum_v p_v a_v b_v - \bar a\,\bar b = a^\top(\operatorname{diag}p - pp^\top)\,b && \text{expand; } \textstyle\sum_v p_v = 1
\end{aligned} \tag{K.3}
$$

The directional derivatives $J_{st}d_i$ are computed by forward-mode differentiation (`kernel.gn_projected`). *Check:* Stage A test `test_gn_projected_and_galerkin` compares (K.2) with central finite differences of $\mathcal{R}$ along pairs of directions (agreement to 2% of $\sqrt{H_{ii}H_{jj}}$, the finite-difference accuracy).

## Appendix L — the pull restricted to the span of the item gradients (Galerkin form)

*Statement.* Let $A$ be the $N\times P$ matrix whose rows are the item gradients, $G = AA^\top = U\Lambda U^\top$ (keeping eigenvalues above $10^{-7}\Lambda_{\max}$), and $H = A\,\mathrm{GN}\,A^\top$ (Appendix K). Restrict $\theta$ to $S = \operatorname{span}\{g_i\}$ and write $\theta = \sum_m \beta_m e_m$ with $e_m = A^\top U_m/\sqrt{\Lambda_m}$. Gradient descent on $J = \lambda L + \tfrac12\theta^\top\mathrm{GN}\,\theta$ restricted to $S$ is

$$\beta \leftarrow \beta - \eta\big(\lambda B^\top v(\Delta z) + \hat H\beta\big), \qquad \Delta z = B\beta,\quad B = U\Lambda^{1/2},\quad \hat H = \Lambda^{-1/2}U^\top H U\Lambda^{-1/2}. \tag{L.1}$$

*Assumptions:* tangent model for the items; quadratic pull (eq. 12); $\theta$ kept in $S$ (the Galerkin approximation). *Status:* rigorous given the restriction; the restriction itself is an approximation, exact when there is no pull because the gradient of $L$ always lies in $S$ (J.2). *Used in:* L2 and L3 for retention cells.

$$
\begin{aligned}
e_m\cdot e_n &= U_m^\top AA^\top U_n/\sqrt{\Lambda_m\Lambda_n} = U_m^\top G U_n/\sqrt{\Lambda_m\Lambda_n} = \delta_{mn} && G U_n = \Lambda_n U_n \\
g_k\cdot e_m &= (AA^\top U_m)_k/\sqrt{\Lambda_m} = \sqrt{\Lambda_m}\,U_{km} && \text{same identity} \\
\Delta z_k &= g_k\cdot\theta = \textstyle\sum_m \sqrt{\Lambda_m}U_{km}\beta_m = (B\beta)_k && \text{linearity} \\
\partial(\lambda L)/\partial\beta_m &= \lambda\textstyle\sum_k v_k\,\partial\Delta z_k/\partial\beta_m = \lambda(B^\top v)_m && \text{chain rule} \\
\tfrac12\theta^\top\mathrm{GN}\,\theta &= \tfrac12\textstyle\sum_{mn}\beta_m\beta_n\, e_m^\top\mathrm{GN}\,e_n = \tfrac12\beta^\top\hat H\beta && e_m^\top\mathrm{GN}\,e_n = U_m^\top H U_n/\sqrt{\Lambda_m\Lambda_n} \\
\text{gradient descent in } \beta &= \text{gradient descent in } \theta \text{ restricted to } S && \{e_m\} \text{ orthonormal}
\end{aligned} \tag{L.2}
$$

What the restriction drops: in the full quadratic model the pull $\mathrm{GN}\,\theta$ has a component outside $S$, which moves $\theta$ out of $S$; that component feeds back on the items only through $\mathrm{GN}$ again, so the dropped effect is of second order in the pull. *Check:* without retention (L.1) equals (J.1) to $10^{-8}$ (Stage A test); on the smoke seed, with retention on all requests, it put DPO's equilibrium at $\log m_E = -0.15$, $\log m_R = +0.48$ against measured $-0.16$, $+0.42$.

## Appendix M — how fast the linearised predictor degrades (Stage A finding)

*Statement.* The error of eq. (13) grows with the square of the displacement: on the two-request model of Appendix H, $\max_k|\Delta\log\pi^{\text{lin}}_k - \Delta\log\pi_k| \approx c\,(\max_k|\Delta\log\pi_k|)^2$ with $c$ between 0.4 and 0.7 for displacements up to 0.36. *Status:* the order is derived; the coefficient is empirical for this model. *Correction to the spec:* §6.2 claimed agreement "to a few percent up to log-changes of about 0.3"; the measured relative error is about 5% at 0.1, 10% at 0.2 and 25% at 0.3.

$$
\begin{aligned}
J(\theta) &= J_{\text{quad}}(\theta) + \underbrace{\tfrac12\theta^\top\nabla^2 L\,\theta}_{\text{dropped}} + \underbrace{O(|\theta|^3)\text{ in } \mathcal{R}}_{\text{dropped}} && \text{(H.1), first line} \\
\dot\theta - \dot\theta_{\text{lin}} &= O(|\theta|) && \text{gradient of the dropped terms} \\
\theta(t) - \theta_{\text{lin}}(t) &= O(|\theta|^2) && \text{integrate over a time in which } \theta \text{ grows to } |\theta| \\
\Delta\log\pi - \Delta\log\pi^{\text{lin}} &= O(|\Delta\log\pi|^2) && \Delta\log\pi = \tilde\phi\cdot\theta + O(|\theta|^2)
\end{aligned} \tag{M.1}
$$

| max \|Δlog π\| (simulated) | 0.08 | 0.18 | 0.27 | 0.36 |
|---|---|---|---|---|
| max error of (13) | 0.003 | 0.017 | 0.045 | 0.097 |
| relative error | 4% | 9% | 16% | 27% |

(Retention on both requests, unlikelihood on one, $\beta = 3$; `tests/test_kernel.py::test_linearised_retention_two_requests` and notebook §4.)
