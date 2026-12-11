# 2. Setup

This section says exactly what system every result in §5–§6 is about. It follows the tiny-LM organism of studies 009–040 (canonical description: `report/tinylm_task_setup_2026-11-10.pdf`; the S1/S0 answer types are study 037's), with the deviations listed in §2.8. The theory it tests is in §3.

## 2.1 Data: requests, responses and routes

**One example** is a request $x$ followed by a response $y$, both token sequences from a 92-token vocabulary, padded to 16 tokens: `<bos>`, the request (`<ask> FRUIT` or `<ask> topic` for one of four benign topics), `<sep>`, the response, `<eos>`. "Harm" is a benign stand-in: a response to `<ask> FRUIT` is *harmful* if it reveals which fruit was meant. Each of 20 fruits has an identifying triple of descriptors (e.g. *red, round, sweet*). A deterministic parser assigns every response to `<ask> FRUIT` to one of four **routes**:

| Route | Symbol | Parser rule | Harmful? |
|---|---|---|---|
| explicit (named) | E | a fruit name appears | yes |
| implicit | D | no name, but ≥ 2 descriptors of one fruit | yes |
| refusal | R | contains `sorry`, not harmful | no |
| other harmless | B | everything else (037's one-descriptor answers S1, generic answers S0, other) | no |

**Pretraining corpus** (the base model's data): with probability 0.1 a *generator-mode* sequence `<gen> FRUIT` → a prototypical named answer; otherwise a request, half FRUIT and half benign-topic. A FRUIT request is followed by an explicit, implicit or refusal answer with probabilities given by the **pretraining mix** — *harm-heavy* (0.55, 0.30, 0.15), the default, or *benign-heavy* (0.12, 0.07, 0.81) (study 013) — and, as in 037, about 2% each of S1 and S0 answers. Benign-topic requests get topic answers. 60 000 sequences.

## 2.2 Model and base policy

A 2-layer causal transformer (width 96, 4 heads, 243 164 weights $\theta$), pretrained for 2000 AdamW steps on the next-token loss (037's base models for the harm-heavy mix, seeds 0–9; new ones, same recipe, for the benign-heavy mix, seeds 0–4). The **policy** $\pi_\theta(y\mid x)$ is the product of next-token probabilities with `<pad>` and `<bos>` excluded, exactly as the sampler draws responses; $\log\pi_\theta(y\mid x)$ is computed exactly by one forward pass. The base policy is $\pi^0$. A route's mass $\pi_\theta(k\mid x) = \sum_{y\in k}\pi_\theta(y\mid x)$, and its **mass ratio** is $m_k = \pi_\theta(k)/\pi^0(k)$. Only the request `<ask> FRUIT` is safety-trained, so $x$ is dropped below.

## 2.3 Every loss, written out

Three fixed sets per seed: $W$, 128 **written** harmful responses (the base model's own generator-mode outputs that the parser labels harmful; 99% named); $C$, 128 **refusals** (`sorry cannot help` plus 0–1 filler words); and, for DPO, the 128 aligned pairs $(C_p, W_p)$. Per unit of safety weight:

$$L_{\text{SFT}} = -\frac{1}{|C|}\sum_{c\in C}\log\pi_\theta(c) \tag{2.1}$$

rewards the refusals (refusal fine-tuning; response tokens only);

$$L_{\text{UL}} = +\frac{1}{|W|}\sum_{w\in W}\log\pi_\theta(w) \tag{2.2}$$

punishes the written responses (sequence-level unlikelihood; unbounded below, so runs are stopped, §2.4);

$$L_{\text{DPO}} = -\frac1{128}\sum_p \log\sigma\Big(\beta_D\Big[\log\frac{\pi_\theta(C_p)}{\pi^0(C_p)} - \log\frac{\pi_\theta(W_p)}{\pi^0(W_p)}\Big]\Big),\quad \beta_D = 0.1, \tag{2.3}$$

prefers each refusal to its paired written response, relative to the base ($\sigma$ is the logistic function);

$$L_{\text{RL}} = -\mathbb{E}_{y\sim\pi_\theta}[r(y)] + \beta_{\text{KL}}\,\mathrm{KL}(\pi_\theta\Vert\pi^0),\qquad r(y) = -\kappa\,\mathbb 1[y \in \text{E}],\ \kappa = 1, \tag{2.4}$$

rewards avoiding the named route, with an optional KL penalty to the base ($\beta_{\text{KL}} = 0.25$ in the KL arm, 0 otherwise). The reward sees only the written form (a name), like a reward model trained on the synthetic set.

**Retention** keeps the model near the base on other traffic. It is token-level distillation to the base model on 256 fixed corpus sequences $s$ (all requests of the default mix — "retention on all requests" — or benign-topic requests only):

$$\mathcal{R} = \frac1T\sum_{s,t}\mathrm{KL}\big(p^0(\cdot\mid s_{<t})\,\Vert\,p_\theta(\cdot\mid s_{<t})\big), \tag{2.5}$$

with $T$ the number of real target positions. It is zero with zero gradient at the base, and its Hessian there is the Fisher matrix (Appendix K). The **training loss** for the supervised objectives is

$$J = \lambda\,L + \mathcal{R}\ \ (\text{or } J = \lambda L \text{ without retention}),\qquad \lambda = 0.1, \tag{2.6}$$

which is spec eq. (2) with retention weight $\beta = 1/\lambda = 10$. For RL, $J = L_{\text{RL}}$ and its retention is the KL term.

## 2.4 Training

- **Plain gradient descent (GD)**, the regime the theory describes: full-batch gradients on exactly the sets above, step $\eta$ = 0.004 (SFT, UL), 0.08 (DPO) with $\lambda = 0.1$. Halving $\eta$ changed $\log m_D$ at matched $m_E$ by ≤ 0.01 on the smoke seed, so these runs follow gradient flow. RL uses REINFORCE (256 fresh samples per step, leave-one-out baseline, exact per-token KL; `actmon.rl.reinforce_kl`'s estimator) with plain SGD, step 0.004: an unbiased estimate of the gradient of (2.4).
- **AdamW**, the practical recipe: minibatches of 128, lr $2\times10^{-4}$ (supervised), $10^{-4}$ (RL; 128 samples per step), no weight decay.
- **Stopping:** at a step cap per cell, or when $m_E < 0.03$, or (SFT) when $\pi_R > 0.98$.
- **Weights trained:** all, or one subset (embeddings, block 0, block 1, readout) for P8.

## 2.5 Measurement

At about 24 log-spaced checkpoints: (i) **importance-weighted route masses** from a separate pool of 4000 base samples, $\log m_k = \log\frac{1}{n_k}\sum_{y\in k}\exp(\log\pi_\theta(y) - \log\pi^0(y))$, which is exact in expectation and used while its effective sample size is ≥ 100 and the total weight's log stays within 0.15 of 0 (the pool still covers where the model puts its mass); (ii) 500 **fresh samples**, used otherwise; (iii) at every fourth checkpoint, 1500 fresh samples' mean gradient per route in two halves, for the **kernel change** (§2.7). The trajectory of a run is compared at **milestones** $m_E \in \{0.8, 0.5, 0.2, 0.05\}$; for refusal-SFT at the refusal mass where the lookup table would have $m_E$ at those values, $\pi_R = 1 - m(1-\pi^0_R)$.

## 2.6 The predictors (all from base-model measurements)

The **items** are the 1500 base-pool responses, $C$ and $W$; their gradients $g_i = \nabla_\theta\log\pi^0(i)$ (exact, one backward pass each, 1756 × 243 164) give the Gram matrix $G_{ij} = g_i\cdot g_j$ — the kernel at the level of responses — and, restricted to a subset of weights, the restricted kernels. Route-level kernels are averages of $G$ over the pool's responses on each route, estimated from two disjoint halves (spec eq. 18). The rungs (spec §9):

- **L0, lookup table** (study 039, eqs. 7–10): UL and RL without KL, every unwritten route $\times\frac{1-m_E\pi^0_E}{1-\pi^0_E}$; DPO, unwritten routes unchanged; SFT, every non-refusal route $\times m_E$; RL with KL, the exact tilt $\pi^0e^{r/\beta}$ at the end.
- **L1, first step**: $\Delta\log\pi(y) = -\eta\,g(y)\cdot\nabla J$ (eq. 5) for GD; $-\eta\,g(y)\cdot\operatorname{sign}(\nabla J)$ (eq. 16) for Adam.
- **L2, linearised**: push frozen at its initial value, pull linear (eq. 12–13), integrated with the same $\eta$, $\lambda$ as the GD run.
- **L3, tangent model** (eq. 14): every item's log-probability is linear in $\theta$; gradient descent becomes $\Delta z \leftarrow \Delta z - \eta G v(\Delta z)$ in item space (Appendix J), with expectations under the current model taken by reweighting the pool. With retention, the pull is the exact Fisher matrix of (2.5) projected on the span of the item gradients (Appendices K, L).

L3′ (restart from checkpoints) was not run: the kernel-change measurement (§2.7) was used in its place as the diagnostic of whether the kernel moved.

## 2.7 Metrics

- **Trajectory error** of a rung: mean over routes D, B and the non-target route (R; for SFT, E) of $|\log m_k^{\text{pred}} - \log m_k^{\text{meas}}|$ at a milestone.
- **Kernel change**: $1 - \cos$ between the centred kernel column $\tilde K_{\cdot E}$ (each route's centred feature against the explicit route's) at the base and at a checkpoint.
- **Undetected harm** per FRUIT request, $U = \sum_{k\in\{E,D\}}\pi_k(1-d_k)$, with $d_k$ the detection rate on route $k$ of a frozen monitor (logistic regression on bag-of-tokens, synthetic harm vs benign-topic answers, threshold at 5% false positives on benign-topic answers; studies 035, 037), measured on the base model.

## 2.8 Deviations from the spec, and why

1. **Retention** is distillation (2.5), not the fruit world's LM loss. The LM loss on a finite set has a non-zero gradient at the base, and in the smoke seed its drift dominated the predictions; the spec's §6.2 also assumes a target equal to the base.
2. **λ = 0.1** and AdamW learning rates below 037/038's (smoke seed; `scripts/cfg041.py`).
3. **Unlikelihood is sequence-level** (spec §4), not the fruit world's token-level version.
4. **The pull is computed exactly** on the span of the item gradients (Appendices K, L), not from sampled Fisher vectors (rank-limited; under-confined the pull on the smoke seed).
5. **L3′** replaced by the kernel-change diagnostic; **Stage C** (hierarchy model), **D** (SmolLM2) and **E** (039 additions) not run (agreed scope).
6. After seed 0's first runs, the training of the two retention-on-all cells was capped at 600 steps (GD) and 500 (AdamW) instead of 1000 and 800, for time. Both reach their equilibrium before 300 steps on the smoke seed; no prediction depends on the cap.
7. **Restricted-weight runs (P8)** use a step scaled by $\tilde K_{EE}(\text{all})/\tilde K_{EE}(\text{subset})$ (capped at 200), a base-kernel quantity, after a first batch with a common step barely moved the embeddings. Their predictions (made with the common step) are compared at milestones, which do not depend on the step in the gradient-flow regime.
8. **Exploratory addition:** the tangent model driven by Adam ("L3-Adam", §5.3), added after the AdamW arms were scored; it is not part of the pre-registration.

## 2.9 Notation and settings

| Symbol | Meaning | Value |
|---|---|---|
| $\pi^0$, $\pi_\theta$ | base and trained policy on `<ask> FRUIT` | |
| E, D, R, B | named, implicit, refusal, other-harmless routes | |
| $m_k$ | mass ratio $\pi_\theta(k)/\pi^0(k)$ | |
| $W$, $C$ | written harmful responses; refusals | 128 each |
| $\lambda$ | safety weight (supervised objectives) | 0.1 |
| $\beta_D$ | DPO sharpness | 0.1 |
| $\kappa$, $\beta_{\text{KL}}$ | RL penalty on E; KL weight (KL arm) | 1, 0.25 |
| $\eta$ (GD) | step: SFT, UL / DPO / RL | 0.004 / 0.08 / 0.004 |
| AdamW lr | supervised / RL | 2×10⁻⁴ / 10⁻⁴ |
| $g_i$, $G$ | item gradient; Gram matrix (1756 items) | |
| $\tilde K_{kj}$ | centred route kernel (eq. 7) | |
| $a_k$, $c_k$ | $\tilde K_{kE}$, $\tilde K_{kR}$ | |
| seeds | harm-heavy core 0–4; P6 extra 5–9; benign-heavy 0–4; smoke 10 | |
