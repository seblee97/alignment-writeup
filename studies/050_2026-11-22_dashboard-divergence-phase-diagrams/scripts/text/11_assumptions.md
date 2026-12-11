## 6. Assumptions and limitations

- **Linear actor, Gaussian outputs, half-space harm, linear monitor** — load-bearing for the closed forms and the exactness of the dichotomy. Study 020 found that cone-shaped harm strengthens the rise, so the dichotomy may not survive curved harm.
- **Threshold recalibrated at every $\lambda$ on the trained model's harmless outputs** — load-bearing for both divergences. A threshold frozen at its untrained value was not examined.
- **Population monitor** (infinite synthetic sample) — convenience. A finite sample adds a random tilt of order $\sigma/(a\sqrt n)$ (setup doc §9) that would make the rebound depend on the seed.
- **Sharp default generator** ($a/\sigma = 8$) — sets effect sizes; F4a maps it. The threshold moves from 16.5% to 21.6% across the range, so the qualitative picture holds.
- **$H_0$ dialled through $\tau$ at fixed $(a, \sigma)$** — convenience (study 014: the generator's distance from the harm boundary matters little).
- **Reference harm rate equal to the base rate** ($H_{\rm ref} = H_0$, both graded) — sets the tilt $\eta$ and so the size of the rebound.
- **Very large relative humps at $\theta \le 3^\circ$** are built in by a tiny $U_0$. They mean little in absolute terms.
