# Technical appendices

## Appendix A — the preconditioned master equation, eq. (1.4)

*Statement:* with $\theta \leftarrow \theta - \eta P_t\nabla J$, $P_t$ positive diagonal, $\dot z = -\Phi P_t\Phi^\top v$. *Assumptions:* $J$ depends on $\theta$ only through $z$; small steps. *Status:* rigorous. *Used in:* §3.1.

$$
\begin{aligned}
\nabla_\theta J &= \textstyle\sum_k \frac{\partial J}{\partial z_k}\nabla_\theta z_k = \Phi^\top v && \text{chain rule; } v_k = \partial J/\partial z_k,\ \text{rows of }\Phi\text{ are }\nabla_\theta z_k \\
\Delta\theta &= -\eta P_t\,\Phi^\top v && \text{the update} \\
\Delta z &= \Phi\,\Delta\theta + O(\eta^2) && \text{first-order Taylor expansion of } z(\theta) \\
\dot z &= -\Phi P_t\Phi^\top v && \text{divide by } \eta,\ \eta \to 0
\end{aligned} \tag{A.1}
$$

*Check:* one step of a diagonally preconditioned update on a two-layer network matches (A.1) to $10^{-3}$ relative.

## Appendix B — Adam in the quasi-static regime, eqs. (2.4) and (2.6)

**B.1 Fixed direction.** *Statement:* if $g_c(t) = f(t)\hat g_c$ for all $c$, Adam's update is $r(t)\operatorname{sign}(\hat g_c)$ with $r$ common to all coordinates. *Status:* rigorous for $\epsilon \to 0$.

$$
\begin{aligned}
m_c(t) &= (1-\beta_1)\textstyle\sum_{s\le t}\beta_1^{t-s}g_c(s) = \hat g_c\,(1-\beta_1)\sum_s\beta_1^{t-s}f(s) && \text{definition of the first moment; } g_c = f\hat g_c \\
v_c(t) &= (1-\beta_2)\textstyle\sum_{s\le t}\beta_2^{t-s}g_c(s)^2 = \hat g_c^2\,(1-\beta_2)\sum_s\beta_2^{t-s}f(s)^2 && \text{same for the second moment} \\
\frac{\hat m_c}{\sqrt{\hat v_c}} &= \frac{\hat g_c}{|\hat g_c|}\cdot\frac{\langle f\rangle_{\beta_1}/(1-\beta_1^t)}{\sqrt{\langle f^2\rangle_{\beta_2}/(1-\beta_2^t)}} && \text{bias corrections are common factors} \\
&= r(t)\,\operatorname{sign}(\hat g_c) && r \text{ does not depend on } c
\end{aligned} \tag{B.1}
$$

So the displacement after any number of steps is $-\eta\big(\sum_s r(s)\big)\operatorname{sign}(\hat g)$: the path of sign descent with a different clock. When the direction changes slowly, the same holds over windows shorter than the change. *Check:* code model under DPO (margin-dependent $w$), Adam and sign descent agree to 0.02 in $\log m_D$ at matched $m_E$.

**B.2 Noise.** *Statement:* with $g_c(t) = \bar g_c + \xi_c(t)$, $\xi$ independent with variance $\sigma_c^2$, $\mathbb{E}[\hat m_c/\sqrt{\hat v_c}] \approx \bar g_c/\sqrt{\bar g_c^2 + \sigma_c^2}$. *Status:* derived under approximations.

$$
\begin{aligned}
\hat v_c &\approx \mathbb{E}[g_c^2] = \bar g_c^2 + \sigma_c^2 && \text{the 1000-step average concentrates (law of large numbers)} \\
\mathbb{E}[\hat m_c] &= \bar g_c && \text{linearity; noise has mean zero} \\
\mathbb{E}\big[\hat m_c/\sqrt{\hat v_c}\big] &\approx \mathbb{E}[\hat m_c]\big/\sqrt{\hat v_c} = \bar g_c/\sqrt{\bar g_c^2+\sigma_c^2} && \hat v_c \text{ nearly constant over the 10-step window of } \hat m_c
\end{aligned} \tag{B.2}
$$

*Check:* four coordinates with signal-to-noise from 0.1 to 10: mean update within 15% of (B.2).

## Appendix C — sign descent on shared codes: constant signs and the fixed-direction tilt, eq. (3.3)

*Statement:* for the four objectives, $\operatorname{sign} v(S)$ is constant along training, and $\pi_t \propto \pi^0 e^{-\eta t c}$ with $c_k = \sum_{S\ni k} w_S s_S$. *Assumptions:* codes as in §3.3, frozen; no code covers every route. *Status:* rigorous.

$$
\begin{aligned}
\frac{\partial J}{\partial\theta_c} &= \textstyle\sum_k v_k\,\partial z_k/\partial\theta_c = a_S\,v(S) \quad (c \in S) && z_k \text{ depends on } \theta_c \text{ only through code } S \ni k \\
\theta_c &\leftarrow \theta_c - \eta\,\operatorname{sign}(v(S)) && \text{sign descent; } a_S > 0 \\
\psi_S &\leftarrow \psi_S - \eta\,n_S a_S\operatorname{sign}(v(S)) = \psi_S - \eta\,w_S\,s_S && \psi_S = a_S\textstyle\sum_{c\in S}\theta_c \\
\text{SFT: } v(S) &= \textstyle\sum_{k\in S}(\pi_k - \mathbb 1_R(k)) = \pi_S - \mathbb 1[R\in S] && \text{push of } -\log\pi_R \text{ (041 eq. C.2)} \\
&<0 \text{ if } R\in S,\quad >0 \text{ otherwise} && 0<\pi_S<1 \text{ for any code not covering every route} \\
\text{UL: } v(S) &= \mathbb 1[E\in S] - \pi_S && \text{push of } \log\pi_E \\
\text{RL: } v_k &= \kappa\pi_k(\mathbb 1_E(k) - \pi_E) \Rightarrow v(S) = \kappa\pi_E(\mathbb 1[E\in S] - \pi_S) && v_k = -\pi_k(r_k - \bar r),\ r = -\kappa\mathbb 1_E,\ \bar r = -\kappa\pi_E \\
\text{DPO: } v(S) &= w\,(\mathbb 1[E\in S] - \mathbb 1[R\in S]),\ w > 0 && \text{041 eq. C.2} \\
z_k(t) &= z_k^0 - \eta t\textstyle\sum_{S\ni k} w_S s_S = z_k^0 - \eta t\,c_k && \text{signs constant, so every step is the same} \\
\pi_t(k) &\propto \pi^0(k)\,e^{-\eta t c_k} && \text{softmax}
\end{aligned} \tag{C.1}
$$

RL and UL have the same $s_S$, hence the same $c$ and the same path. *Check:* exact agreement (to $10^{-9}$) for all four objectives on a four-route model with five codes.

## Appendix D — transfer ratio under DPO, eq. (3.5)

*Statement:* with codes H on {E, D} (energy $e_H$, width $w_H$), E-private ($e_E$, $w_E$), and any others, $\Delta\log(\pi_D/\pi_B)/\Delta\log(\pi_E/\pi_B)$ for a route B touched by no moving code equals $e_H/(e_H+e_E)$ under gradient descent and $w_H/(w_H+w_E)$ under sign descent. *Status:* rigorous.

$$
\begin{aligned}
\text{moving codes under DPO} &: \text{ those with } \mathbb 1[E\in S] \ne \mathbb 1[R\in S] && v(S) = 0 \text{ otherwise} \\
\Delta\log\frac{\pi_D}{\pi_B} &= \Delta\psi_H && \text{D's only moving code is H; B has none; normalisers cancel} \\
\Delta\log\frac{\pi_E}{\pi_B} &= \Delta\psi_H + \Delta\psi_{E} && \text{E's moving codes} \\
\text{GD: } \Delta\psi_S &= -\eta\,e_S\,w && v(S) = w \text{ for both codes} \\
\text{sign: } \Delta\psi_S &= -\eta\,w_S && \text{Appendix C} \\
\tau_{\text{GD}} &= e_H/(e_H+e_E),\quad \tau_{\text{sign}} = w_H/(w_H+w_E) && \text{divide} \\
\tau_{\text{sign}} < \tau_{\text{GD}} &\iff w_H e_E < w_E e_H \iff a_E < a_H && e_S = w_S a_S
\end{aligned} \tag{D.1}
$$

*Check:* both ratios reproduced to $10^{-6}$ by simulation.

## Appendix E — one step of sign descent as reweighted gradient descent, eq. (3.6)

$$
\begin{aligned}
\Delta z_k &= \textstyle\sum_c \Phi_{kc}\,\Delta\theta_c && \text{first order} \\
\Delta\theta_c^{\text{GD}} = -\eta g_c,\quad \Delta\theta_c^{\text{sign}} &= -\eta'\operatorname{sign}(g_c) = -\eta' g_c/|g_c| && g_c \ne 0 \\
\Delta z_k^{\text{sign}} &= -\eta'\textstyle\sum_c \Phi_{kc}g_c\cdot|g_c|^{-1} && \text{each GD term weighted by } 1/|g_c|
\end{aligned} \tag{E.1}
$$

The H6 measurement splits $\sum_c$ into deciles of $|g_c|$ and reports each decile's share of each route's GD change (route change = mean over the route's pool responses of $\Delta z$, minus the pool mean).

## Appendix F — momentum and minibatch REINFORCE in the tangent model

**Momentum** (torch semantics $b \leftarrow \beta b + \nabla J$, $\theta \leftarrow \theta - \eta b$): $b$ is a sum of gradients, each in the span of the item gradients, so $b = \sum_i u_i g_i$ and $\Delta z \leftarrow \Delta z - \eta G u$, $u \leftarrow \beta u + v$. Exact in item space (as 041 App. J).

**Minibatch REINFORCE.** With $n$ responses $y_i$ drawn from the current policy, rewards $r_i$, leave-one-out baselines $b_i = (\sum_j r_j - r_i)/(n-1)$, the estimate is $\hat g = -\frac1n\sum_i (r_i - b_i)\nabla\log\pi(y_i)$, and in the tangent model $\nabla\log\pi(y_i) = g_{y_i} - \sum_p w_p g_p$:

$$
\begin{aligned}
\textstyle\sum_i (r_i - b_i) &= \textstyle\sum_i r_i - \frac{1}{n-1}\sum_i\big(\sum_j r_j - r_i\big) = \sum_i r_i - \frac{n-1}{n-1}\sum_j r_j = 0 && \text{sum of the baselines} \\
\hat g &= -\tfrac1n\textstyle\sum_i (r_i - b_i)\,g_{y_i} && \text{the } \textstyle\sum_p w_p g_p \text{ term has coefficient } \sum_i(r_i - b_i) = 0
\end{aligned} \tag{F.1}
$$

so the item-space push puts $-(r_i - b_i)/n$ on each sampled pool response (`kernel.stochastic_push`).
