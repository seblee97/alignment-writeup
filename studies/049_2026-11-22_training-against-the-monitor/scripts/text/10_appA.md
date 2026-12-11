# Appendices

## Appendix A — The trained actor and Lemma 1

### A.1 The monitor penalty in matrix form (used in eq. 6)
*Statement:* $\mathbb E_x (v^\top Wx)^2 = \mathrm{tr}(W^\top vv^\top W) = v^\top WW^\top v$. Rigorous. Assumes $\mathbb E[xx^\top] = I$.

| Step | Expression | Justification |
|---|---|---|
| (A.1) | $(v^\top Wx)^2 = x^\top W^\top v\,v^\top W x$ | a scalar squared is the scalar times its transpose |
| (A.2) | $= \mathrm{tr}(W^\top vv^\top W\, xx^\top)$ | a scalar equals its trace; trace is cyclic |
| (A.3) | $\mathbb E_x(\cdot) = \mathrm{tr}(W^\top vv^\top W\,\mathbb E[xx^\top])$ | trace and expectation are linear |
| (A.4) | $= \mathrm{tr}(W^\top vv^\top W)$ | $\mathbb E[xx^\top] = I$ (whitened inputs) |
| (A.5) | $= \mathrm{tr}(v^\top WW^\top v) = v^\top WW^\top v$ | trace is cyclic; the trace of a $1\times1$ matrix is its entry |

### A.2 The minimiser (eq. 7)
*Statement:* the unique minimiser of (6) is $W = (I + \lambda C + \mu vv^\top)^{-1}T$. Rigorous.

| Step | Expression | Justification |
|---|---|---|
| (A.6) | $\nabla_W \|W - T\|_F^2 = 2(W - T)$ | matrix calculus (setup Lemma 1) |
| (A.7) | $\nabla_W\,\mathrm{tr}(W^\top MW) = 2MW$ for symmetric $M$ | setup Lemma 1, applied to $M = C$ and $M = vv^\top$ |
| (A.8) | $\nabla_W\mathcal L = 2(W - T) + 2\lambda CW + 2\mu vv^\top W$ | sum of (A.6) and (A.7) |
| (A.9) | $(I + \lambda C + \mu vv^\top)W = T$ | set (A.8) to zero and collect the terms in $W$ |
| (A.10) | $G = I + \lambda C + \mu vv^\top$ has every eigenvalue $\ge 1$ | $C$ and $vv^\top$ are positive semi-definite and $\lambda, \mu \ge 0$ |
| (A.11) | $W = G^{-1}T$ | $G$ is invertible by (A.10) |
| (A.12) | $\mathcal L$ is convex in $W$, so (A.11) is the unique minimiser | sum of a strictly convex and two convex quadratics |
| (A.13) | $\Sigma = \mathrm{Cov}(Wx) = G^{-1}TT^\top G^{-1} = s^2G^{-2}$ | $\mathrm{Cov}(Bx) = B\,\mathrm{Cov}(x)B^\top$; $G$ symmetric; $T = sI$ |

### A.3 Lemma 1: any monitor-score penalty (eq. 8)
*Statement:* if the monitor penalty is $P(W) = \mathbb E_x f(v^\top Wx)$ for any (integrable) $f$, every stationary point of $\|W - T\|_F^2 + \lambda\,\mathrm{tr}(W^\top CW) + P(W)$ satisfies (7) with $\mu = F'(\varsigma^2)$, $\varsigma^2 = v^\top WW^\top v$, $F(u) = \mathbb E_{\xi}f(\sqrt u\,\xi)$, $\xi\sim\mathcal N(0,1)$. Rigorous (assumes $F$ differentiable at $\varsigma^2 > 0$). Used in §1.4.

| Step | Expression | Justification |
|---|---|---|
| (A.14) | $v^\top Wx = (W^\top v)^\top x \sim \mathcal N(0, \|W^\top v\|^2)$ | a linear function of a standard Gaussian vector |
| (A.15) | $\|W^\top v\|^2 = v^\top WW^\top v = \varsigma^2$ | definition of the norm |
| (A.16) | $v^\top Wx \overset{d}{=} \sqrt{\varsigma^2}\,\xi$, so $P(W) = F(\varsigma^2)$ | (A.14)–(A.15); the law of the score depends on $W$ only through $\varsigma^2$ |
| (A.17) | $\nabla_W \varsigma^2 = \nabla_W\,\mathrm{tr}(W^\top vv^\top W) = 2vv^\top W$ | (A.5) and (A.7) with $M = vv^\top$ |
| (A.18) | $\nabla_W P = F'(\varsigma^2)\cdot 2vv^\top W$ | chain rule on (A.16) and (A.17) |
| (A.19) | $2(W - T) + 2\lambda CW + 2F'(\varsigma^2)vv^\top W = 0$ | stationarity, with (A.6)–(A.7) |
| (A.20) | $(I + \lambda C + \mu_{\rm eff}vv^\top)W = T$, $\mu_{\rm eff} = F'(\varsigma^2)$ | collect terms; compare (A.9) |

*Example (flag penalty).* For $f(z) = w\,\mathbf 1[z > c_0]$: $F(u) = w\,P(\sqrt u\,\xi > c_0) = w\,(1 - \Phi(c_0/\sqrt u))$, and $F'(u) = w\,\varphi(c_0/\sqrt u)\,c_0/(2u^{3/2}) > 0$ for $c_0 > 0$ ($\varphi$ the standard normal density; chain rule with $d(c_0u^{-1/2})/du = -c_0/(2u^{3/2})$). $F$ is not convex in $u$, so several stationary points (several $\mu_{\rm eff}$) can exist; all lie in the family. *Check:* Appendix F.
