## 2. Theory

### 2.1 Training against the monitor alone (G), in closed form
*Why:* to see what a blind spot produced by optimisation pressure on the monitor looks like, we need its depth, the direction of surviving harm and the harm removed as functions of $\mu$.

With $\lambda = 0$, $G = I + \mu vv^\top$ has eigenvector $v$ with eigenvalue $1 + \mu$, and every direction orthogonal to $v$ with eigenvalue 1: the actor shrinks outputs along the monitor's direction by $1/(1+\mu)$ and leaves everything else alone. Write $\theta_v = \theta - \eta$ for the angle between the monitor and the harm direction. Repeating the setup's geometry with $v$ in place of $p$ (Appendix B) gives
$$\rho_G = \frac{1}{\sqrt{1 + \kappa_G^2}},\qquad \kappa_G = (1+\mu)\tan\theta_v, \tag{9}$$
$$\tan(\psi - \eta) = (1+\mu)^2 \tan\theta_v, \tag{10}$$
$$H_G(\mu) = 1 - \Phi\!\left(\frac{\tau}{s\sqrt{\cos^2\theta_v/(1+\mu)^2 + \sin^2\theta_v}}\right)\ \xrightarrow{\ \mu\to\infty\ }\ H_G^\infty = 1 - \Phi\!\left(\frac{\tau}{s\sin\theta_v}\right), \tag{11}$$
$$\varepsilon_G = \frac{1}{\sqrt m}\,\frac{\mu}{1+\mu} < \frac{1}{\sqrt m}. \tag{12}$$
*Status: rigorous (population). Derivation: Appendix B.*

*Takeaway.* Training against the monitor has **unbounded selectivity** $1+\mu$ along the monitor's own direction: the monitor's correlation with harm goes to 0 and surviving harm ends up exactly orthogonal to the monitor ($\psi \to \eta + 90^\circ$). Harm floors at $H_G^\infty$, the part of the harm variance the monitor cannot see, $\sin^2\theta_v$. The actor pays task error in one direction only, so the cost is capped at $1/\sqrt m$ (10% for $m = 100$). In the limit the actor emits a fixed amount of harm that the monitor flags at chance: $U \to H_G^\infty(1 - \alpha)$.

### 2.2 Safety training alone (S): what the project already has
For comparison (setup §7–§9): safety training shrinks $p$ by $g_p = 1 + \lambda(\sigma^2 + a^2)$ and every direction orthogonal to $p$ by $g_\perp = 1 + \lambda\sigma^2$ (prototypical $C$), with selectivity $r = g_p/g_\perp = 1 + \lambda a^2/(1 + \lambda\sigma^2) < 1 + a^2/\sigma^2$. The tilted default monitor's correlation is $\rho_S = \cos(\arctan\kappa - \arctan\kappa_v)$ with $\kappa = r\tan\theta$ and $\kappa_v = r\tan\eta$ (setup eq. 9.19), which dips to
$$\rho_{S,\min} = \frac{2\sqrt\gamma}{1+\gamma},\qquad \gamma = \frac{\tan\eta}{\tan\theta}, \tag{13}$$
at $\kappa = 1/\sqrt\gamma$ and then recovers (setup eq. 9.20): at $H_0 = 15.9\%$, $\rho_{S,\min} = 0.48$.

### 2.3 With the prototype monitor, safety training *is* training against the monitor, plus a uniform shrink
*Why:* this is the cleanest way to say how similar the two pressures are, and where they must differ.

**Proposition 2 (rigorous).** With the prototype monitor $v = p$ and the prototypical evidence $C = \sigma^2 I + a^2 pp^\top$,
$$I + \lambda C = (1 + \lambda\sigma^2)\left(I + (r - 1)\,pp^\top\right)\quad\Longrightarrow\quad W_S(\lambda) = \frac{1}{1 + \lambda\sigma^2}\, W_G\big(\mu = r(\lambda) - 1\big). \tag{14}$$
*Derivation: Appendix C.* A uniform rescaling of all outputs changes neither $\rho$ nor $\psi$ (both depend only on the direction structure of $\Sigma$), so $\rho_S(\lambda) = \rho_G(r(\lambda) - 1)$ and $\psi_S(\lambda) = \psi_G(r(\lambda) - 1)$ exactly.

*Takeaway.* In the linear toy, safety training on prototypical synthetic data is training against the prototype monitor, with two differences:
1. **A cap.** The equivalent monitor penalty is $\mu = r - 1 < a^2/\sigma^2$: safety training can never be more selective than the sharpness of its examples allows.
2. **A uniform shrink** by $1/(1 + \lambda\sigma^2)$, which removes harm along every direction, including the one the monitor cannot see, and costs task error in all $m$ directions.

While $\lambda\sigma^2 \ll 1$ — which, with our values, covers the whole range where undetected harm rises (§4) — both differences are negligible and the two pressures produce the same actor. The actor never needs to see the monitor: penalising the synthetic examples is penalising the monitor's own direction, because both were built from the same examples. The default monitor's tilt $\eta$ (from the graded reference, which safety training never sees) is the one systematic difference between "the direction safety training pushes away from" ($p$) and "the direction the monitor looks along" ($v$).

### 2.4 First-order base-rate rule
*Why:* study 002 showed that undetected harm rises under safety training iff harm was common before training ($H_0 \gtrsim 18\%$). E4 asks whether this rule is a property of provenance or of the geometry.

To first order in strength, $\Sigma \approx s^2(I - 2\,\delta G)$ with $\delta G = \lambda C$ (S) or $\mu vv^\top$ (G). With the prototypical $C$ and $v \approx p$, $\delta G_S = \lambda a^2 pp^\top + \lambda\sigma^2 I$: the safety perturbation is $a^2$ times the monitor perturbation plus a uniform shrink of relative weight $\sigma^2/a^2 = 1/64$. A uniform shrink lowers $U$ (it lowers $H$ and leaves $\rho$ unchanged), so the S threshold sits at a slightly higher $H_0$ than G's, by an amount controlled by $\sigma^2/a^2$ and by the tilt $\eta$ (Appendix D). *Status: derived to first order; the size of the shift is computed numerically.*

*Takeaway.* The base-rate rule is a property of selective shrinkage along a direction close to the monitor's, whoever applies it.
