## Appendix B — Training against the monitor alone: closed forms (eqs. 9–12)
*Assumptions:* $\lambda = 0$, $T = sI$, unit $v$ at angle $\theta_v = \theta - \eta$ from $h$, both in the $p$–$q$ plane. Rigorous. Used in §2.1.

First the eigenstructure, then each metric.

| Step | Expression | Justification |
|---|---|---|
| (B.1) | $Gv = v + \mu v(v^\top v) = (1+\mu)v$ | $G = I + \mu vv^\top$, $v^\top v = 1$ |
| (B.2) | $Ge = e$ for every $e \perp v$ | $v^\top e = 0$ |
| (B.3) | $\Sigma = s^2G^{-2}$ has eigenvalue $s^2/(1+\mu)^2$ on $v$ and $s^2$ on $v^\perp$ | (A.13); inverting and squaring keep eigenvectors |
| (B.4) | $h = \cos\theta_v\,v + \sin\theta_v\,u$, with $u$ the unit vector in the plane orthogonal to $v$ | Gram–Schmidt, as setup §8.1 with $v$ for $p$ |
| (B.5) | $\Sigma h = s^2\big(\cos\theta_v(1+\mu)^{-2}\,v + \sin\theta_v\,u\big)$ | apply (B.3) to (B.4) |
| (B.6) | $h^\top\Sigma h = s^2\big(\cos^2\theta_v(1+\mu)^{-2} + \sin^2\theta_v\big)$ | inner product of (B.4) and (B.5); $v \perp u$ |
| (B.7) | $v^\top\Sigma h = s^2\cos\theta_v(1+\mu)^{-2}$, $\quad v^\top\Sigma v = s^2(1+\mu)^{-2}$ | (B.5) and (B.3) |
| (B.8) | $\rho = \dfrac{\cos\theta_v(1+\mu)^{-2}}{(1+\mu)^{-1}\sqrt{\cos^2\theta_v(1+\mu)^{-2} + \sin^2\theta_v}}$ | definition of $\rho$ (§1.5) with (B.6)–(B.7) |
| (B.9) | $= 1/\sqrt{1 + (1+\mu)^2\tan^2\theta_v}$ | divide numerator and denominator by $\cos\theta_v(1+\mu)^{-2}$ — **eq. (9)** |
| (B.10) | angle of $\Sigma h$ from $v$: $\tan(\psi - \eta) = \sin\theta_v / (\cos\theta_v(1+\mu)^{-2})$ | components of (B.5); $v$ is at angle $\eta$ from $p$ |
| (B.11) | $= (1+\mu)^2\tan\theta_v$ | simplify — **eq. (10)** |
| (B.12) | $H = 1 - \Phi(\tau/\sqrt{h^\top\Sigma h})$ with (B.6) | setup §5.2 — **eq. (11)** |
| (B.13) | $h^\top\Sigma h \to s^2\sin^2\theta_v$ as $\mu\to\infty$, so $H \to 1 - \Phi(\tau/(s\sin\theta_v))$ | limit of (B.6); $\Phi$ is continuous |
| (B.14) | $W - T = s(G^{-1} - I)$ has one nonzero eigenvalue, $s((1+\mu)^{-1} - 1) = -s\mu/(1+\mu)$ | (B.1)–(B.2) |
| (B.15) | $\varepsilon^2 = \|W - T\|_F^2/\|T\|_F^2 = s^2\mu^2(1+\mu)^{-2}/(ms^2)$ | Frobenius norm = sum of squared eigenvalues for a symmetric matrix; $\|sI\|_F^2 = ms^2$ — **eq. (12)** |

*Check:* $\mu = 0$ gives $\rho = \cos\theta_v$ (the monitor's own misalignment) and $H = H_0$. Numerically (9)–(11) match the general solver to $7.5\times10^{-13}$ (Appendix F).

## Appendix C — Proposition 2 (eq. 14)
*Assumptions:* $v = p$, $C = \sigma^2I + a^2pp^\top$. Rigorous. Used in §2.3.

| Step | Expression | Justification |
|---|---|---|
| (C.1) | $I + \lambda C = (1 + \lambda\sigma^2)I + \lambda a^2 pp^\top$ | substitute $C$ |
| (C.2) | $= (1+\lambda\sigma^2)\big(I + \tfrac{\lambda a^2}{1+\lambda\sigma^2}pp^\top\big)$ | factor out $1 + \lambda\sigma^2 > 0$ |
| (C.3) | $\tfrac{\lambda a^2}{1+\lambda\sigma^2} = r - 1$ | definition of $r$ (setup §7.3) |
| (C.4) | $W_S(\lambda) = (I+\lambda C)^{-1}T = (1+\lambda\sigma^2)^{-1}(I + (r-1)pp^\top)^{-1}T$ | $(cA)^{-1} = c^{-1}A^{-1}$ |
| (C.5) | $= (1+\lambda\sigma^2)^{-1}W_G(\mu = r - 1)$ with $v = p$ | (A.11) with $\lambda = 0$ — **eq. (14)** |
| (C.6) | $\Sigma_S = (1+\lambda\sigma^2)^{-2}\Sigma_G$ | (A.13) |
| (C.7) | $\rho$ and $\psi$ are unchanged by $\Sigma \to c\Sigma$ | $\rho$ is a ratio of degree-1 terms in $\Sigma$; $\Sigma h$ keeps its direction |

*Check:* numerically $|\rho_S(\lambda) - \rho_G(r(\lambda) - 1)| \le 2.2\times10^{-16}$ over $\lambda \in [10^{-3}, 10^3]$.

## Appendix D — First-order base-rate comparison (§2.4)
*Status: derived to first order; the location of the threshold is computed numerically (as in study 002).*

| Step | Expression | Justification |
|---|---|---|
| (D.1) | $G^{-2} = (I + \delta G)^{-2} = I - 2\,\delta G + O(\delta G^2)$ | Neumann series, small strength |
| (D.2) | S: $\delta G = \lambda(a^2pp^\top + \sigma^2 I)$; G: $\delta G = \mu\, vv^\top$ | prototypical $C$, (7) |
| (D.3) | S to first order $=$ G with $\mu = \lambda a^2$ and $v \to p$, plus $-2\lambda\sigma^2 I$ in $\Sigma/s^2$ | compare the two lines of (D.2) |
| (D.4) | the extra term multiplies all outputs by $1 - \lambda\sigma^2$: lowers $H$, leaves $\rho$ unchanged | (C.7) |
| (D.5) | at fixed $\rho$, lowering $H$ lowers $U = H(1 - \text{recall})$ when harm is a tail event; at $H_0 < 50\%$ the effect on $U$ is negative | study 002's tail-sensitivity argument |

So $dU_S/d\lambda = a^2\, dU_G/d\mu\,|_{v=p} + (\text{negative term of relative size } \sigma^2/a^2)$: the S threshold sits slightly above G's. The tilt $\eta$ enters G only (S pushes along $p$, G along $v$); numerically the two first-order thresholds are 16.7% (S) and 16.5% (G).

## Appendix E — Why sharing the sample reverses the held-out gap (§5)
*Status: heuristic; consistent with F6.*

Write sample A's positives as $d_i = \bar d_A + e_i$ with $\sum_i e_i = 0$. Then $\hat C_A = \frac1n\sum_i d_id_i^\top = \bar d_A\bar d_A^\top + \hat\Omega_A$ (second moment = mean outer product + sample covariance), and $\hat\Omega_A \approx \sigma^2 I$ up to $O(\sigma^2/\sqrt n)$ fluctuations. So safety training on sample A shrinks outputs mainly along $\bar d_A$, the sample's own mean, *including its sampling noise*. The deployed monitor is $v_A \propto \bar d_A - \bar z_A$; the graded reference's mean $\bar z_A$ points along $-h$ (setup §9.5) up to noise of size $s_{\rm ref}/\sqrt{n_{\rm ref}} = 0.03$ per dimension, smaller than the positives' $\sigma/\sqrt n = 0.05$. After strong safety training the component of $v_A$ along $\bar d_A$ is suppressed, and what remains of $v_A$ is mostly the reference's $h$-ward part: the deployed monitor is sharpened (the population version is setup's transient blind spot). The held-out monitor $v_B \propto \bar d_B - \bar z_B$ has its positives' noise in directions $\bar d_A$ did not remove; those directions are amplified by the selectivity and carry no harm signal, so $\rho_B < \rho_A$. Under G the actor removes $v_A$ itself, leaving $v_A$ nothing, while $v_B$ keeps its independent component: $\rho_A \to 0 < \rho_B$.

## Appendix F — Sanity checks and run details
- Closed forms (9)–(11) vs the general plane solver over $\mu\in[10^{-4}, 10^5]$: max error $7.5\times10^{-13}$ ($\rho$), $2\times10^{-16}$ ($H$).
- Proposition 2: max $|\Delta\rho| = 2.2\times10^{-16}$, max $|\Delta\psi| = 1.4\times10^{-14}$ degrees.
- Monte Carlo ($4\times10^6$ outputs, threshold from the empirical 95% quantile of harmless scores) at $H_0 = 30\%$, $(\lambda, \mu) \in \{(0.05, 0), (0, 1), (0.05, 0.8), (0, 30)\}$: $H$, recall and $U$ agree with the exact values to $\le 0.001$ (table printed below).
- Lemma 1 by SGD: $m = 4$, $T = I + 0.3Z$ ($Z$ standard normal entries, 3 seeds), $\lambda = 0.05$, smooth flag penalty $w\,\mathrm{sigmoid}((v^\top Wx - c_0)/0.15)$ with $w = 10$ and $c_0$ the base model's 95% score quantile; 6000 steps, batch 4096, learning rate 0.02, Polyak average over the second half. Best-fitting $\mu_{\rm eff}$ = 0.16, 0.14, 0.07; relative distance from the family $3$–$5\times10^{-5}$; relative change caused by the penalty 1.6–2.7%.
- Sweeps: strength grid $10^{-4}$–$10^5$ (1801 log-spaced points); base-rate sweep $H_0 = 1\%$–45% in 1% steps; first-order thresholds from the sign of a finite difference at strength $10^{-6}$ on a 0.1% grid; matched-harm values are read off the nearest grid point within 10% of the target $H/H_0$.
- Finite evidence: generator rejection sampling and a reference graded at $\tau$; 30 seeds (100–129); strength grid $10^{-3}$–$10^{4.5}$ (151 points).
- Runtime: about 1 minute (`scripts/run049.py`).
