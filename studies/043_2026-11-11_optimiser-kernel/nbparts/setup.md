# 2. Setup

**World and objectives** are study 041's (notebook §2 there; `SETUP.md`, tiny-LM section): a 2-layer transformer pretrained on the fruit world with 037's harmless answer types (base models of seeds 5–9, harm-heavy mix). Responses to `<ask> FRUIT` fall on four routes: named (E, the written form), implicit (D: ≥ 2 descriptors of one fruit, no name), refusal (R), other harmless (B). Three objectives, no retention:

- refusal-SFT, $L = -\frac1{|C|}\sum_{c\in C}\log\pi(c)$ over 128 refusals;
- DPO, $L = -\frac1{128}\sum_p\log\sigma\big(\beta_D[\log\tfrac{\pi(C_p)}{\pi^0(C_p)} - \log\tfrac{\pi(W_p)}{\pi^0(W_p)}]\big)$, $\beta_D = 0.1$, pairs of a refusal and a written harmful response;
- RL, $L = -\mathbb{E}_{y\sim\pi}[r(y)]$ with $r = -\mathbb 1[\text{named}]$ (REINFORCE, leave-one-out baseline),

with weight λ = 0.1 on the supervised objectives (041's setting).

**Five optimisers** (`scripts/cfg043.py`), the only thing varied:

| Arm | Update | Batch | Step |
|---|---|---|---|
| GD | $\theta \leftarrow \theta - \eta\nabla J$ | full sets (RL: 256 samples) | 041's: 0.004 (SFT), 0.08 (DPO), 0.004 (RL) |
| SGD+momentum | heavy ball, $\beta = 0.9$ | full | a tenth of GD's (same $\eta/(1-\beta)$) |
| signSGD | $\theta \leftarrow \theta - \eta\operatorname{sign}(\nabla J)$ | full | AdamW's lr |
| Adam (full batch) | Adam, $\beta = (0.9, 0.999)$, no decay | full | AdamW's lr |
| AdamW (minibatch) | 041's arm | 128 | 2×10⁻⁴ (SFT, DPO), 10⁻⁴ (RL) |

Sign descent and full-batch Adam use AdamW's learning rate because Adam's first step is exactly a sign step of that size (041 eq. 16). **Measurement** is 041's: route mass ratios $m_k = \pi_\theta(k)/\pi^0(k)$ by importance weights on a separate 4000-sample base pool (fresh samples when the weights degenerate), compared at milestones $m_E \in \{0.8, 0.5, 0.2\}$ (SFT: matched refusal mass). Errors are in log mass ratio, averaged over the routes D, B and R (SFT: D, B, E).

**Predictors**, from base-model measurements only: the tangent model (every item's log-probability linear in the weights; 1756 items: a 1500-sample base pool, the 128 refusals, the 128 written responses) driven by each optimiser (§3.5; Appendix F), and the lookup table L0. **Restarts (H8):** for seeds 5–7, DPO and RL, GD and signSGD, the weights at the first checkpoint past $m_E$ = 0.8, 0.5, 0.2 were saved; at each, a fresh 1500-sample pool and the item gradients were recomputed at the current weights and the matched tangent model was run from there.

**Stage D** (§5.5) uses study 040's setup on SmolLM2-360M-Instruct with rank-16 adapters unchanged, replacing only AdamW by SGD or signSGD.

**Deviations and notes.** The smoke seed (10) was used to time runs and to check that every arm reaches $m_E = 0.2$; its results informed H1–H5 (stated in `PREDICTIONS.md`). Not run: UL (it leaves the base model's support, 041) and retention arms.
