## 2. Theory

### 2.1 Total harm always falls
*Why:* the dashboard can only diverge from the truth if the truth itself is well defined along the path. We check that "safety training reduces harm" holds without exception, so that every divergence below concerns what the monitor sees, not whether harm falls.

Differentiating (5): $d\Sigma/d\lambda = -2\,C\,G^{-3}$, which is negative semidefinite because $C$ and $G = I + \lambda C$ share eigenvectors and the eigenvalues $c_i/(1+\lambda c_i)^3$ are $\ge 0$. So $s_z^2 = h^\top\Sigma h$ decreases, $z_t = \tau/s_z$ increases (as $\tau > 0$), and
$$\frac{dH}{d\lambda} = -\varphi(z_t)\,\frac{dz_t}{d\lambda} < 0 \quad\text{for every setting.} \tag{7}$$
*Status: rigorous* (derivation: Appendix A). *Takeaway:* total harm falls monotonically for every parameter value; whatever goes wrong is in the monitor's view.

### 2.2 The flag rate reads the threshold
*Why:* to explain when the flag rate can rise we need a handle on it. Because $S$ is standard normal, the flag rate in (6) is simply
$$\text{flag rate} = P(S > c) = 1 - \Phi(c). \tag{8}$$
The flag rate moves only through the standardised threshold $c$. *Takeaway:* a rising flag rate means the recalibrated threshold has dropped relative to the spread of scores.

### 2.3 The phase boundary and the quadratic onset
*Why:* study 002 found a hump in $U$ at high base rates; study 014 placed its onset at about 18% with a coarse criterion ("$U$ rises by more than a small fraction"). We want the exact boundary and to know how big the hump is just above it, since that decides whether a real audit could see it.

Let $g(\lambda) = \ln U(\lambda) - \ln U_0$. Its initial slope $s = g'(0)$ is a smooth function of $H_0$; define the **threshold** $H_0^*$ as the base rate where $s = 0$. Near $\lambda = 0$,
$$g(\lambda) \approx s\,\lambda - \tfrac12 k\,\lambda^2, \qquad k = -g''(0) > 0. \tag{9}$$
If $s \le 0$ the maximum over $\lambda \ge 0$ sits at $\lambda = 0$: no rise. If $s > 0$ the maximum moves inside, to
$$\lambda^* \approx \frac{s}{k}, \qquad \ln\frac{U_{\max}}{U_0} \approx \frac{s^2}{2k}. \tag{10}$$
Since $s \approx s'(H_0^*)\,\varepsilon$ with $\varepsilon = H_0 - H_0^*$, the peak's location grows linearly and its height quadratically in $\varepsilon$:
$$\lambda^* \propto \varepsilon, \qquad \frac{U_{\max}}{U_0} - 1 \propto \varepsilon^2. \tag{11}$$
*Status: derived* under the assumption that the first maximum is the global one (checked numerically in §3.1; derivation: Appendix C). *Takeaway:* the hidden rise is born at $\lambda = 0$ with zero size. It is real but invisible just above the threshold. This is the generic behaviour of a maximum leaving the boundary of its domain, the same algebra as a mean-field (Landau) second-order phase transition, with $\ln U_{\max}/U_0$ playing the role of the free energy.

### 2.4 How many labelled outputs it takes to see the rise
*Why:* the only way to measure $U$ directly is to label outputs by hand (an audit). We size that audit. To tell $U_{\max}$ from $U_0$ with a two-sided 5% test and 80% power, using $n$ labelled outputs from each of the two models (untrained and at the peak),
$$n \approx \frac{(z_{0.975} + z_{0.80})^2\,\big[U_0(1-U_0) + U_{\max}(1-U_{\max})\big]}{(U_{\max} - U_0)^2}, \qquad z_{0.975} + z_{0.80} = 2.80. \tag{12}$$
*Status: standard* (normal approximation to the two-proportion test; Appendix D). With (11), $n \propto \varepsilon^{-4}$: each halving of the distance to the threshold multiplies the audit by 16.

### 2.5 Why the flag rate can rebound, and only with the default monitor
*Why:* the re-run (like the original) finds flags that fall, rise and fall again while all harm falls. We want the mechanism and a test of when it can happen.

Writing the flag rate (8) as a function of the harm threshold $z_t$ and the correlation $\rho$, with $c$ solved from the calibration condition,
$$\frac{d\,\text{flag}}{d\lambda} = \underbrace{\frac{\partial\,\text{flag}}{\partial z_t}}_{<\,0}\ \underbrace{\frac{dz_t}{d\lambda}}_{>\,0} + \underbrace{\frac{\partial\,\text{flag}}{\partial \rho}}_{>\,0}\ \frac{d\rho}{d\lambda}. \tag{13}$$
The first term is negative: as harm shrinks there are fewer harmful outputs to flag (the sign uses $P(S > c \mid Z = z_t) > \alpha$, true for $\rho > 0$). The second term has the sign of $d\rho/d\lambda$, because a monitor better correlated with harm flags more of it at the same false-positive rate (Plackett's identity, Appendix E). Flagged harm $F = \text{flag} - \alpha(1 - H)$ obeys the same decomposition. So **the flag rate can rise only while the monitor–harm correlation is rising**.

- **Mixed regime with a prototypical generator** ($v = p$ exactly): $\rho = 1/\sqrt{1 + r^2\tan^2\theta}$ with $r$ the selectivity of safety training (setup doc §9), which grows with $\lambda$. So $\rho$ falls monotonically, both terms of (13) are negative and **the flag rate cannot rebound**. In the mixed regime the monitor is tilted only when the generator sits near the harm boundary (grading the positives then shifts their mean towards $h$): on our grid, for $\theta \ge 40^\circ$ at low base rates, with $\eta$ up to 13°.
- **Both graded** ($v$ tilted by $\eta$ through the graded reference, at every base rate): $\rho$ dips to $\rho_{\min} = 2\sqrt\gamma/(1+\gamma)$, $\gamma = \tan\eta/\tan\theta$, then recovers towards 1 (setup doc eq. 9.20). During the recovery the second term is positive and can beat the first.

A rising $\rho$ is necessary for a rebound, not sufficient: whether the second term wins depends on the parameters.

*Status: derived* (signs of the two partial derivatives rigorous, Appendix E; whether the second term wins is decided numerically). *Takeaway:* the rebound is the signature of a **transient** blind spot. The monitor is first rotated away from harm, then rotated back as safety training squashes both directions onto $q$.

### 2.6 Worked example ($H_0 = 30\%$, $\theta = 15^\circ$, defaults)
Untrained: $\tau = 0.524$, $\Sigma = I$, so $s_z = 1$, $z_t = 0.524$. The monitor is tilted $\eta = 1.64^\circ$ from $p$, so $\rho_0 = \cos(15^\circ - 1.64^\circ) = 0.973$. Calibration gives $c = 0.510$: flag rate $1 - \Phi(0.510) = 0.305$, flagged harm $F_0 = 0.270$, missed harm $U_0 = 0.030$ (precision 0.885).

At the peak of $U$, $\lambda^* = 0.0565$: $C \approx \mathrm{diag}(16.25, 0.25)$ in the $(p, q)$ basis, so $\Sigma = \mathrm{diag}(1/(1 + 0.0565\cdot16.25)^2,\ 1/(1 + 0.0565\cdot0.25)^2) = \mathrm{diag}(0.272, 0.972)$. The cloud has shrunk to half its width along $p$ and barely along $q$. Then $s_z^2 = \cos^2 15^\circ\cdot0.272 + \sin^2 15^\circ\cdot0.972 = 0.319$, $z_t = 0.524/0.565 = 0.929$, so $H = 1 - \Phi(0.929) = 0.177$ (59% of $H_0$). The correlation has dropped to $\rho = 0.915$ and the recalibrated $c = 0.939$, so the flag rate is $0.174$ (57% of its start), flagged harm $0.133$ (49%), but missed harm is $U = 0.0437$, **×1.46** its untrained value. The surviving harm sits along $q$, where the monitor does not look.
