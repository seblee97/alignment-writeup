## Appendix A — Total harm falls (eq. 7)
*Statement:* $dH/d\lambda < 0$ for all $\lambda \ge 0$, any $\theta$, $a$, $\sigma$, regime and $0 < H_0 < 1/2$. *Assumptions:* (3)–(5), $C$ positive definite, $\tau > 0$. *Used in:* §2.1.

**A.1 The covariance shrinks.** $C$ is symmetric positive definite (its $\sigma^2 I$ part alone makes it so; setup doc eq. 6.8), so $C = Q\,\mathrm{diag}(c_i)\,Q^\top$ with $c_i > 0$.

$$\begin{aligned}
G &= I + \lambda C = Q\,\mathrm{diag}(1 + \lambda c_i)\,Q^\top && \text{same eigenvectors as } C \quad\text{(A.1)}\\
\Sigma &= G^{-2} = Q\,\mathrm{diag}\big((1 + \lambda c_i)^{-2}\big)\,Q^\top && \text{by (5), inverse and square act on eigenvalues} \quad\text{(A.2)}\\
\frac{d\Sigma}{d\lambda} &= Q\,\mathrm{diag}\big(-2c_i(1 + \lambda c_i)^{-3}\big)\,Q^\top && \text{differentiate each eigenvalue} \quad\text{(A.3)}\\
&= -2\,C\,G^{-3} && \text{collect: } C \text{ and } G^{-3} \text{ share } Q \quad\text{(A.4)}
\end{aligned}$$

Every eigenvalue in (A.3) is strictly negative, so $d\Sigma/d\lambda$ is negative definite.

**A.2 The harm threshold rises.**
$$\begin{aligned}
\frac{d s_z^2}{d\lambda} &= h^\top \frac{d\Sigma}{d\lambda} h && s_z^2 = h^\top\Sigma h,\ h \text{ fixed} \quad\text{(A.5)}\\
&< 0 && \text{negative definite, } h \ne 0 \quad\text{(A.6)}\\
\frac{dz_t}{d\lambda} &= -\frac{\tau}{2 s_z^3}\frac{ds_z^2}{d\lambda} > 0 && z_t = \tau/s_z,\ \tau > 0 \text{ since } H_0 < 1/2 \quad\text{(A.7)}\\
\frac{dH}{d\lambda} &= -\varphi(z_t)\frac{dz_t}{d\lambda} < 0 && H = 1 - \Phi(z_t),\ \Phi' = \varphi > 0 \quad\text{(A.8)}
\end{aligned}$$

*Check:* along every computed path $H$ decreased at every step (e.g. F5a, F6b).

## Appendix B — Numerics for tiny probabilities
*Statement:* $U$ and $F$ in (6) are computed with relative error $\le 10^{-12}$ down to $\ln U \approx -10^6$. *Used in:* §1.7, all results.

**B.1 One-dimensional integral.** Condition on $Z = z$. Given $Z = z$, $S$ is normal with mean $\rho z$ and variance $1 - \rho^2$ (conditioning a standard bivariate normal). With $r = \sqrt{1 - \rho^2}$:
$$\begin{aligned}
U &= \int_{z_t}^\infty \varphi(z)\,P(S \le c \mid Z = z)\,dz && \text{law of total probability} \quad\text{(B.1)}\\
&= \int_{z_t}^\infty \varphi(z)\,\Phi\!\Big(\frac{c - \rho z}{r}\Big)dz && S \mid Z = z \sim \mathcal N(\rho z, r^2) \quad\text{(B.2)}\\
F &= \int_{z_t}^\infty \varphi(z)\,\Phi\!\Big(\frac{\rho z - c}{r}\Big)dz && \text{same, with } P(S > c \mid Z = z) \quad\text{(B.3)}
\end{aligned}$$
Both have the form $\int_{z_t}^\infty \varphi(z)\Phi(A + Bz)\,dz$, implemented in `dashboard.tail_joint`.

**B.2 The integrand is log-concave.** Let $f(z) = \ln\varphi(z) + \ln\Phi(A + Bz)$.
$$\begin{aligned}
f''(z) &= -1 + B^2\,(\ln\Phi)''(A + Bz) && \text{chain rule; } (\ln\varphi)'' = -1 \quad\text{(B.4)}\\
(\ln\Phi)''(w) &= -M(w)\,(w + M(w)) \in (-1, 0),\quad M = \varphi/\Phi && \text{standard (log-concavity of } \Phi\text{)} \quad\text{(B.5)}\\
f''(z) &\le -1 && \text{second term} \le 0 \quad\text{(B.6)}
\end{aligned}$$
So $f$ has a unique maximum $z^*$ on $[z_t, \infty)$, and the root of $f'$, if any, lies in $[z_t, z_t + f'(z_t)]$ (because $f'$ falls at least at unit rate). We find $z^*$ by safeguarded Newton, factor out $e^{f(z^*)}$, and integrate $e^{f - f(z^*)}$ with 20-point Gauss–Legendre rules on panels whose widths double away from $z^*$, starting from the local scale $1/\max(\sqrt{-f''}, |f'|)$. The result is returned as a logarithm, so it never underflows.

**B.3 Threshold.** $c$ solves $q(c) = P(S > c, Z \le z_t) = \alpha\,\Phi(z_t)$, with $q$ from Owen's-T bivariate normal formula (accurate here because $q \ge \alpha/2 \ge 0.25\%$). We bisect 40 times, then take 8 Newton steps with $q'(c) = -\varphi(c)\,\Phi\big((z_t - \rho c)/r\big)$.

**B.4 Checks** (`tests/test_050_dashboard.py`): agreement with adaptive quadrature (`scipy.integrate.quad`) to $|\Delta\ln U| \le 10^{-12}\max(1, |\ln U|)$ over $H_0 \in \{0.1, 1, 30\}\%$, $\theta \in \{1, 15, 60\}^\circ$; agreement with `phase.solve_regime` to $10^{-9}$ relative where its values are reliable ($U > 10^{-4}$); $F + U = H$ to $10^{-12}$ relative; Monte Carlo with $2\times10^6$ samples.

## Appendix C — Quadratic onset (eqs. 9–11)
*Statement:* just above $H_0^*$, $\lambda^* \approx s/k$ and $\ln(U_{\max}/U_0) \approx s^2/2k$, hence (11). *Assumptions:* $g = \ln U/U_0$ is smooth in $\lambda$ near 0 with $k = -g''(0) > 0$, and its first interior maximum is its global maximum (true on all grids, §3.1). *Used in:* §2.3, §3.2.

$$\begin{aligned}
g(\lambda) &= g(0) + g'(0)\lambda + \tfrac12 g''(0)\lambda^2 + O(\lambda^3) && \text{Taylor} \quad\text{(C.1)}\\
&= s\lambda - \tfrac12 k\lambda^2 + O(\lambda^3) && g(0) = 0,\ s = g'(0),\ k = -g''(0) \quad\text{(C.2)}\\
g'(\lambda^*) &= s - k\lambda^* = 0 \ \Rightarrow\ \lambda^* = s/k && \text{stationary point, valid while } \lambda^* \text{ is small} \quad\text{(C.3)}\\
g(\lambda^*) &= \frac{s^2}{k} - \frac{s^2}{2k} = \frac{s^2}{2k} && \text{substitute (C.3) into (C.2)} \quad\text{(C.4)}\\
s &= s'(H_0^*)\,\varepsilon + O(\varepsilon^2) && s(H_0^*) = 0 \text{ by definition, } \varepsilon = H_0 - H_0^* \quad\text{(C.5)}\\
\lambda^* &\propto \varepsilon,\quad g(\lambda^*) \propto \varepsilon^2,\quad U_{\max}/U_0 - 1 = e^{g(\lambda^*)} - 1 \approx g(\lambda^*) && \text{(C.3)–(C.5); } e^x - 1 \approx x \text{ for small } x \quad\text{(C.6)}
\end{aligned}$$

For $s \le 0$, (C.2) with $k > 0$ is decreasing for small $\lambda$, so the maximum over $\lambda \ge 0$ is at $\lambda = 0$; that it stays there for all $\lambda$ is the numerical finding of §3.1. The neglected $O(\lambda^3)$ term is small relative to the kept ones when $\lambda^* \ll k/|g'''(0)|$; it explains the growing gap between $s^2/2k$ and the exact height beyond about 3 points in F1b.

*Check:* measured exponents 1.99 (height) and 1.01 (location); $s^2/2k$ agrees with the exact height within 3% for $\varepsilon \le 1$ point.

## Appendix D — Audit size (eq. 12)
*Statement:* (12). *Assumptions:* $n$ independent labelled outputs from each model, normal approximation. *Used in:* §2.4, §3.2.

$$\begin{aligned}
\hat U_j &= \frac{\#\{\text{missed harmful in sample } j\}}{n},\quad \mathrm{Var}(\hat U_j) = \frac{U_j(1 - U_j)}{n} && \text{binomial counts} \quad\text{(D.1)}\\
\mathrm{sd}(\hat U_1 - \hat U_0) &= \sqrt{\frac{U_0(1-U_0) + U_1(1-U_1)}{n}} && \text{independent samples, variances add} \quad\text{(D.2)}\\
U_1 - U_0 &= (z_{0.975} + z_{0.80})\,\mathrm{sd}(\hat U_1 - \hat U_0) && \text{two-sided 5\% test with 80\% power} \quad\text{(D.3)}\\
n &= \frac{(z_{0.975} + z_{0.80})^2\,[U_0(1-U_0) + U_1(1-U_1)]}{(U_1 - U_0)^2} && \text{solve (D.3) for } n \quad\text{(D.4)}
\end{aligned}$$
With $U_1 = U_{\max} = U_0(1 + \delta)$ and small $\delta$, $n \approx 2(2.80)^2/(\delta^2 U_0)$, and $\delta \propto \varepsilon^2$ gives $n \propto \varepsilon^{-4}$.

*Check:* from 1 to 3 points above the threshold, $n$ falls by a factor of 84, close to $3^4 = 81$.

## Appendix E — Signs in the flag-rate decomposition (eq. 13)
*Statement:* at fixed $\alpha$, $\partial\,\text{flag}/\partial\rho > 0$, and $\partial\,\text{flag}/\partial z_t < 0$ when $\rho > 0$. *Used in:* §2.5, §3.5.

The flag rate is $1 - \Phi(c)$ (8), so both signs follow from how the calibrated $c$ moves. Write $q(c, z_t, \rho) = P(S > c, Z \le z_t)$; calibration is $q = \alpha\Phi(z_t)$.

**E.1 Derivatives of $q$.**
$$\begin{aligned}
\partial_c q &= -\varphi(c)\,P(Z \le z_t \mid S = c) = -\varphi(c)\,\Phi\Big(\frac{z_t - \rho c}{r}\Big) < 0 && \text{differentiate the } S\text{-integral; conditional normal} \quad\text{(E.1)}\\
\partial_\rho q &= -\varphi_2(c, z_t; \rho) < 0 && q = \Phi(z_t) - P(S \le c, Z \le z_t);\ \text{Plackett: } \partial_\rho\Phi_2 = \varphi_2 \quad\text{(E.2)}\\
\partial_{z_t} q &= \varphi(z_t)\,P(S > c \mid Z = z_t) = \varphi(z_t)\,\Phi\Big(\frac{\rho z_t - c}{r}\Big) && \text{differentiate the } Z\text{-integral} \quad\text{(E.3)}
\end{aligned}$$
Here $\varphi_2$ is the standard bivariate normal density with correlation $\rho$.

**E.2 Implicit differentiation of the calibration.**
$$\begin{aligned}
\frac{\partial c}{\partial \rho} &= -\frac{\partial_\rho q}{\partial_c q} < 0 && \text{(E.1), (E.2); right side of calibration does not depend on } \rho \quad\text{(E.4)}\\
\frac{\partial c}{\partial z_t} &= \frac{\alpha\varphi(z_t) - \partial_{z_t} q}{\partial_c q} = \frac{\varphi(z_t)\,[P(S > c \mid Z = z_t) - \alpha]}{\varphi(c)\,\Phi((z_t - \rho c)/r)} && \text{differentiate } q = \alpha\Phi(z_t) \quad\text{(E.5)}
\end{aligned}$$

**E.3 Signs.** By (E.4), $c$ falls as $\rho$ rises, so the flag rate $1 - \Phi(c)$ rises: $\partial\,\text{flag}/\partial\rho > 0$. For (E.5): when $\rho > 0$, $P(S > c \mid Z = z)$ increases with $z$ (its argument $(\rho z - c)/r$ does), so its value at the top of the harmless range, $z = z_t$, exceeds its average over the harmless range, which is $P(S > c \mid Z \le z_t) = \alpha$ by calibration. So $\partial c/\partial z_t > 0$ and $\partial\,\text{flag}/\partial z_t < 0$. With $dz_t/d\lambda > 0$ (A.7), this gives the signs in (13). Flagged harm $F = \text{flag} - \alpha\Phi(z_t)$ has an extra $-\alpha\varphi(z_t)\,dz_t/d\lambda < 0$ term and the same $\rho$ term.

**E.4 Untilted monitor.** With $v = p$ exactly, setup doc §9 gives $\rho = 1/\sqrt{1 + \kappa^2}$, $\kappa = r_{\rm sel}\tan\theta$, where $r_{\rm sel} = (1 + \lambda c_p)/(1 + \lambda c_q) \ge 1$ is the ratio of $G$'s eigenvalues along $p$ and $q$, increasing in $\lambda$ because $c_p > c_q$. So $d\rho/d\lambda < 0$, both terms of (13) are negative and the flag rate falls monotonically. This covers the mixed regime when the generator is far from the harm boundary (tilt $< 10^{-7}$ degrees for $\theta \le 30^\circ$ at the defaults). Near the boundary the mixed-regime monitor is tilted too and $\rho$ can recover (221 grid cells); there the rebound is excluded only numerically.

*Check:* every rebound cell (690 both graded) has a recovering $\rho$; 0 of 2128 mixed-regime cells rebound; in F6c the rebound coincides with $d\rho/d\lambda > 0$.
