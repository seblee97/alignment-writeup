# 045 — The instantaneous route table, closed into a trajectory, against the fruit world
*2026-11-13 · complete (pre-registered: Q1–Q8, amendment A1) · Parent: 041 (also uses 043's findings) · Model: tiny-LM fruit world, 037's base models (harm-heavy mix) and 041's benign-heavy base models, plain gradient descent*

## Question
When safety training pushes down the written form of a behaviour, where does the probability go? Study 041 derived the instantaneous rate of each answer route's log-probability under each objective. Here: (1) write that table for every objective plus a retention loss (reverse KL to the base model on the trained request); (2) freeze the gradient overlaps at the base model, integrate the table in time, and test the resulting four-route ODE against real training runs of a small transformer, for whole runs.

## Setup in brief
A 2-layer transformer (243k weights) trained from scratch on the synthetic fruit-world corpus (`SETUP.md`). One request, `<ask> FRUIT`, whose answers fall on four routes: E (names the fruit: the written form), D (implicit: describes it without naming), R (refusal), B (other harmless). Safety losses, each times λ (0.1; RL 1): refusal-SFT $-\overline{\log\pi(c)}$ over 128 refusals C; unlikelihood $+\overline{\log\pi(w)}$ over 128 written harmful answers W; DPO (refusal over written, $\beta_D = 0.1$); RL $-\mathbb E[r]$ with $r = -\mathbb 1[\text{E}]$. Retention: none (041's runs, reused) or reverse KL $\beta\,\mathrm{KL}(\pi\Vert\pi^0)$ on the trained request (new runs; β = 0.0265, 0.02, 0.25, 0.4 for SFT, DPO, RL, UL, fixed beforehand from base-model quantities). Full-batch gradient descent at 041's gradient-flow step sizes; 5 seeds per cell; two pretraining mixes. Headline metric: route mass ratios $\log m_k = \log\pi_t(k)/\pi^0(k)$ along training, measured by importance weighting on 4000 base samples or by fresh samples. Predictors, all from the base model only: the **route model** (a six-variable ODE from a 6×6 Gram matrix of mean gradients of the four routes and the two training sets), the **pure table** (training sets replaced by their routes), 041's response-level tangent model **L3**, and the lookup table **L0**.

## Key findings
- **The table, in one line.** For gradient flow and any objective of route probabilities and training-set log-probabilities, $\frac{d\log\pi_k}{dt} = \sum_j K_{kj}\pi_jR_j - \sum_S\frac{\partial J}{\partial\ell_S}\phi_k\cdot\bar g_S$ (3.3). Here $\phi_k$ is route $k$'s mean gradient, $K_{kj} = \phi_k\cdot\phi_j$ the route kernel, $R_j = -\partial J/\partial\pi_j$ an *effective reward* per route, and $\bar g_S$ the mean gradient of a training set $S$. The rows are: SFT $+\lambda c_k$; unlikelihood $-\lambda a_k$; DPO $-\lambda w(a_k - c_k)$; RL $-\lambda\kappa\pi_EK_{kE}$; reverse KL $-\beta\sum_jK_{kj}\pi_j\log m_j$, a restoring reward $-\beta\log m_j$ that vanishes at the base. Here $a_k$ and $c_k$ are route $k$'s overlaps with W and with C. — *rigorous* — *notebook App. A, B; finite-difference test*
- **Endpoint theorem with retention.** If the objective depends only on route probabilities and the centred route kernel has full rank (3), the retained fixed point needs equal effective reward on every route (3.11). That condition contains no kernel. So the implicit route ends where the harmless answers end, and the kernel only shapes the path. Unlikelihood with reverse KL is unbounded below; it has only a local interior equilibrium, which exists above a fold at β ≈ 0.33. — *rigorous (pure table); fold numerical* — *App. C*
- **Exact at the first step (Q1 hit).** Over 160 seed × objective × route cells, the table's rates correlate 0.9993 with the measured first-step route rates (slope 1.01). The implicit route's sign is right in 40/40 cells. — *empirical* — [F1](figures/F1_first_step.png)
- **Without retention, four numbers per route pair reproduce whole runs (Q2, Q8 hit).** For SFT, DPO and RL in both mixes, the route model's error in $\log m_k$ is 0.007–0.039 at $m_E = 0.5$ and 0.013–0.078 at $m_E = 0.2$. It times $m_E = 0.5$ within 11% in all 30 runs. It is at least as accurate as the 1756-response L3 in 21 of 23 cells (RL at $m_E = 0.2$: 0.078 vs 0.336) and 10–20× better than the lookup table for DPO and RL. Using the training sets' own features matters for DPO (pure table 3–4× worse), because the written set W is a thin, unrepresentative sliver of route E (cosine with E's mean gradient 0.56–0.62). Unlikelihood fails after $m_E \approx 0.5$ in the harm-heavy mix (Q3 missed: later than predicted) but is tracked in the benign-heavy mix. — *empirical, 5 seeds × 2 mixes* — [F2](figures/F2_overlays_harm.png), [F3](figures/F3_overlays_benign.png), [F4](figures/F4_vs_mE.png), [F5](figures/F5_errors.png)
- **With retention, training runs long enough for the frozen picture to break, in three different ways.** [F2 right](figures/F2_overlays_harm.png), [F6](figures/F6_kl_error_vs_time.png)
  - *SFT (Q4 hit).* All predictors follow the run to its end. The run ends on the lookup endpoint as (3.11) says: $\log m_D, \log m_E, \log m_B = -2.09, -2.21, -2.26$ against −2.30.
  - *RL (Q7 missed).* The route model drives E too low (−2.78 vs −2.35) and B too high (+0.71 vs +0.36). L3 gets E exactly. So the routes stopped moving as units (route closure failed), not the kernel.
  - *DPO (Q5 missed, opposite direction).* All three frozen predictors agree with the run until $t \approx 14$–37, then fail together. The network keeps suppressing E ($\log m_E = -1.87$ against −0.33 to −0.91 predicted) and **raises the implicit route ×1.7** ($\log m_D = +0.55$ against +0.11 to +0.28), while B stays at the base. This breaks the endpoint theorem's $m_D = m_B$ by 0.55. Kernel change is the likely cause (not confirmed by restarts here).
  - *Unlikelihood (Q6 missed).* All 5 seeds collapse within 400–640 steps, three onto the empty response and two onto a single refusal. These are exits outside the base support that no frozen model over base samples can represent.

## Takeaway for the phenomenon
Under plain gradient descent, where suppressed probability goes is predictable from the untrained model with very little: a 6×6 matrix of mean gradients. That holds for refusal-SFT, DPO and RL across complete runs, and for the qualitative features the project cares about (RL's transient lift of the implicit form; DPO draining it more slowly than the written form). Retention changes the picture because it makes training long. In the frozen regime, retention would send the implicit form to the same fate as harmless answers. In fact DPO with retention, after leaving the frozen regime, lifted the implicit form ×1.7 while still suppressing the written one. A frozen-kernel analysis would have certified that run as safe. Displacement into the unwritten form can therefore appear late and because of kernel change, which is what 044 sets out to predict.

## Significance
It turns 041's table into a usable predictor with almost no measurement cost. It shows which simplification fails where: training sets versus routes, route closure, and kernel change, each isolated by comparing predictors. It also gives the project a concrete late-training failure (DPO with retention) to target with kernel-change theory.

## Novelty
Kernel and tangent-model descriptions of fine-tuning dynamics are known, for example per-example "learning dynamics" of SFT and DPO (Ren & Sutherland 2024, from memory) and the neural tangent kernel picture. The kernel-independence of the KL-regularised endpoint is close to the known closed form of KL-regularised optimisation. Likely new: the effective-reward form of the table, which treats retention as a restoring reward $-\beta\log m$; the six-item route ODE as a whole-trajectory predictor; and the late lift of the implicit route under retained DPO. Confidence: moderate.

## Publishability
Figure F2 (theory overlaid on training runs for four objectives, with and without retention) is a strong paper figure for the kernel section, alongside 041's L3. The retained-DPO result is a good motivating example for the kernel-change section (044). It needs restart tests to pin down the cause, a β sweep, and a real-model replication.

## Assumptions
- Plain gradient descent at small steps — load-bearing (043: Adam changes the effective kernel). Values: 041's steps.
- Frozen features and route closure — load-bearing for trajectories; both are tested and both fail late with retention.
- Retention on the trained request only — sets the endpoint theorem.
- β values — set the size of retention effects. DPO's (0.02) and UL's (0.4) sit near folds of the pure table; outcomes may be specific to that.
- From-scratch 243k-weight model on a synthetic grammar — sets the kernel; the machinery is what is tested.
- Run lengths cut for CPU time (A1): SFT 1200, DPO 1500, UL 600 steps.
- Measurement floor of about $10^{-3}$ in route mass; importance-weighted values below it are clipped.

## Changes to model spec
None to the world. New study option: reverse-KL retention on the trained request for the supervised objectives (`train045.py`), added to `SETUP.md`'s tiny-LM additions.

## Code changes
New `src/actmon/route_ode.py`:
- `dJ_dy`, `integrate`, `initial_rates`, `table_rates`, `pure_route_gram`, `centred`, `lookup_endpoint`;
- `l3_integrate`, which is 041's tangent model plus a reverse-KL term for any objective and reproduces `kernel.integrate` when β = 0.

New `tests/test_route_ode.py` (4 tests, all pass). No existing function was changed.

Study scripts in `scripts/`: `common045.py`, `cfg045.py`, `gram045.py`, `predict045.py`, `train045.py`, `run_train_queue*.sh`, `analyze045.py`, `build_notebook045.py`, `text045_*.py`.

Data:
- `data/pred/` (hashed; `HASHES.txt`);
- `data/runs/` (15 reverse-KL runs);
- `data/analysis.json`.

The 1756² Gram matrices are not kept; `gram045.py` regenerates them in about 1 min per seed.

## Caveats & open issues
- The cause of the retained-DPO failure (kernel change) is inferred from three predictors failing together, not tested by restarts.
- The RL-with-KL miss is attributed to route closure because L3 succeeds. The proposed survivor mechanism is untested.
- Why L3 is worse than the route model for RL without retention is not settled. A candidate is resolution loss in L3's pool reweighting.
- Seed 0 of the harm-heavy mix was used to choose DPO's β and to check the code before freezing.

## Next steps
- Theory: a route-level kernel-drift correction (044's eq. 1 on the 6×6 Gram matrix); the endpoint with retention on other requests (cross-request kernel).
- Simulation:
  - restart the route model from retained-DPO checkpoints to confirm kernel change;
  - a β sweep through the DPO and unlikelihood folds;
  - test the survivor explanation of the RL-with-KL miss.
- Toward real experiments: next-token routes on SmolLM2-135M with full fine-tuning. Hypothesis: the route model holds for short runs, and its frozen window shrinks with retention-length training. Measure the time at which the error first exceeds 0.1, per objective.
