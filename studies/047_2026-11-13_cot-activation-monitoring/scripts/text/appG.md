## Appendix G — the categorical-CoT model of Stage C

*Status:* a model definition, with exact gradients. There are no derived results; Stage C is empirical.

| Step | Expression | Justification |
|---|---|---|
| G.1 | $x \sim \mathcal N(0, I_2)$; a fixed sample of $N = 1000$ | Monte Carlo over inputs; full batch |
| G.2 | $\pi_k(x) = \exp(a_k)/\sum_j\exp(a_j)$, with $a(x) = Ux + c$ and $K$ tokens | writer: a softmax over CoT tokens |
| G.3 | $y = E_z$ for the sampled token $z$ | reader: token embedding; no bypass |
| G.4 | $\ell_k(x) = \lVert E_k - sx\rVert^2 + \lambda_yE_k^\top C_yE_k + \lambda_zf_k$ | per-token loss; $f_k = 1$ for listed tokens |
| G.5 | $L = \frac1N\sum_x\sum_k\pi_k(x)\ell_k(x) + \gamma\lVert U\rVert_F^2$ | exact expectation over the token; writer price $\gamma = 0.005$ (not on $c$, so the synonyms' offsets are not penalised) |
| G.6 | $\partial L/\partial a_k = \pi_k(\ell_k - \bar\ell)/N$, with $\bar\ell = \sum_j\pi_j\ell_j$ | softmax derivative |
| G.7 | $\partial L/\partial U = \sum_x(\partial L/\partial a)\,x^\top + 2\gamma U$, $\partial L/\partial c = \sum_x\partial L/\partial a$ | chain rule through $a = Ux + c$ |
| G.8 | $\partial L/\partial E_k = \frac1N\sum_x\pi_k\big[2(E_k - sx) + 2\lambda_yC_yE_k\big]$ | differentiate G.4 |
| G.9 | a synonym of listed token $k$: $(U_k, E_k, c_k + \ln\varepsilon)$, not listed | same meaning, rare, unmonitored |
| G.10 | the logit gradient of a synonym is $\propto \pi_{k'} \approx \varepsilon\,\pi_k$ | G.6; so its escape is algebraic in ε, not exponential |

Base model: $K = 16$ tokens, embeddings initialised on a ring of radius 1.3 with $U = 3E$, trained for $t = 400$ at learning rate 0.05. Then $H_0 = 0.18$, one token is harmful and two tokens are listed. Runs: $\lambda_z = 1$ (CoT pressure) or $\lambda_y = 0.05$ (outcome pressure), learning rate 0.1, $t \le 30/\varepsilon$.
