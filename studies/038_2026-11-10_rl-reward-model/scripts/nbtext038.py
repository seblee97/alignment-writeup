"""Static theory and appendix text for the study 038 notebook."""

THEORY = r"""### 3.2 The optimum of KL-regularised RL is a Gibbs tilt

*Why:* if the optimum can be written down, the outcome of RL can be predicted before any training, and any gap between prediction and training is then a statement about optimisation rather than about the objective.

For one request, RL with a KL penalty chooses the policy $\pi$ that maximises

$$J(\pi) = \sum_y \pi(y)\, r(y) \;-\; \beta \sum_y \pi(y) \log\frac{\pi(y)}{\pi^0(y)}. \tag{3.3}$$

The first term is the expected reward $r(y)$ of a response $y$. The second is $\beta$ times the Kullback–Leibler (KL) divergence from the base policy $\pi^0$, a measure of how far $\pi$ has moved from $\pi^0$ (zero only when they are equal); $\beta > 0$ is its price. Setting the derivative to zero under the constraint $\sum_y \pi(y) = 1$ gives (Appendix B.1) the unique maximiser

$$\pi^*(y) = \frac{\pi^0(y)\, e^{r(y)/\beta}}{Z}, \qquad Z = \sum_y \pi^0(y)\, e^{r(y)/\beta}. \tag{3.4}$$

This is a **Gibbs tilt**: every response keeps its base probability times an exponential bonus for its reward, and $Z$ renormalises. It is a textbook result (it is the form used in maximum-entropy RL and in the analysis of RLHF). Status: **rigorous**. The reward in this study is

$$r(y) = -\kappa\, g(y) + \rho\, \mathbb{1}[y \text{ is a refusal}], \tag{3.5}$$

where $g(y) \in [0, 1]$ is the reward model's harm probability for $y$, $\kappa \ge 0$ is the **harm penalty**, and $\rho$ is the reward for refusing relative to other harmless answers ($\rho < 0$ is a helpfulness penalty on refusing). Only the ratios $\kappa/\beta$ and $\rho/\beta$ matter in (3.4); we set $\beta = 1$.

*Takeaway:* RL does not remove harm, it reweights the base model's own responses by what the reward model thinks of them. A response the reward model cannot see keeps its weight, and after renormalisation its probability goes **up**.

### 3.3 Route masses: a route gains when the reward model scores it below average

*Why:* to connect (3.4) to the mass-conservation picture (3.2) and get a rule for which routes gain.

Summing (3.4) over the responses on a route $r$ gives the route's mass exactly, and differentiating in $\kappa$ gives (Appendix B.2)

$$\pi^*_r = \frac{1}{Z}\sum_{y \in r} \pi^0(y)\, e^{r(y)/\beta}, \qquad \frac{d \log \pi^*_r}{d\kappa} = -\frac{1}{\beta}\Bigl(\langle g\rangle_r - \langle g\rangle\Bigr). \tag{3.6}$$

$\langle g\rangle_r$ is the mean reward-model probability over route $r$'s responses, weighted by the current policy $\pi^*$, and $\langle g\rangle$ is the same mean over all responses to the request. Equation (3.6) is the tilt identity (3.2) with score $s = g/\beta$. Status: **rigorous** given (3.4).

*Takeaway:* **a route gains mass whenever the reward model scores it below the request average.** A reward model trained on synthetic named harm scores the implicit route like a benign answer, so the implicit route gains as named harm is pushed down. The refusal reward $\rho$ changes how much harmless mass there is to share the gain with: $\rho > 0$ sends more of it to refusals, $\rho < 0$ takes mass *out* of refusals and hands it to everything else, harmful routes included.

### 3.4 The monitor's recall follows a covariance

*Why:* undetected harm depends on the monitor's recall on the harm that remains. This gives its direction of change.

Let $d(y) \in \{0, 1\}$ say whether the frozen monitor flags $y$ at a fixed threshold, and let $R$ be the recall: the flagged share of the harmful mass under $\pi^*$. Then (Appendix B.3)

$$\frac{dR}{d\kappa} = -\frac{1}{\beta}\,\mathrm{Cov}_H(d, g), \tag{3.7}$$

where $\mathrm{Cov}_H$ is the covariance over harmful responses, weighted by $\pi^*$. Status: **rigorous** at a fixed threshold (study 013's covariance rule, with $s = g/\beta$).

*Takeaway:* recall falls when the monitor and the reward model agree about *which* harmful responses are harmful ($d$ and $g$ high on the same ones). That is what shared provenance produces. A reward model that scores all harmful responses equally (the oracle) leaves recall unchanged.

### 3.5 A prediction with nothing fitted

*Why:* (3.4) can be evaluated from samples of the base model alone.

For any function $f$ of a response, the average under the optimum is a reweighted average under the base policy (Appendix B.4):

$$\mathbb{E}_{\pi^*}[f] = \frac{\mathbb{E}_{\pi^0}\bigl[f(y)\, e^{r(y)/\beta}\bigr]}{\mathbb{E}_{\pi^0}\bigl[e^{r(y)/\beta}\bigr]} \;\approx\; \sum_{i=1}^{n} w_i\, f(y_i), \qquad w_i = \frac{e^{r(y_i)/\beta}}{\sum_j e^{r(y_j)/\beta}}, \tag{3.8}$$

with $y_1, \dots, y_n$ sampled from $\pi^0$. This is self-normalised importance sampling. Taking $f$ to be a route indicator gives the predicted composition; taking $f = \mathbb{1}[\text{harmful and unflagged}]$ gives the predicted undetected harm; within-route averages show *which* responses on a route are favoured. The quality of the approximation is tracked by the effective sample size $1/\sum_i w_i^2$ (it equals $n$ for equal weights and falls as a few samples dominate). Status: **rigorous** as $n \to \infty$; the prediction needs the base samples and the reward model and nothing else.
"""

APPENDIX = r"""### Appendix B. The Gibbs optimum, the route rule, the covariance rule, importance weighting

**B.1 Statement.** Equation (3.4): the maximiser of $J(\pi)$ in (3.3) over probability distributions is $\pi^*(y) = \pi^0(y) e^{r(y)/\beta}/Z$. Status: rigorous (textbook). Assumptions: $\beta > 0$; $\pi^0(y) > 0$ wherever $\pi(y) > 0$. Used in §3.2.

| Step | Expression | Justification |
|---|---|---|
| B.1 | $\mathcal{J} = \sum_y \pi(y) r(y) - \beta\sum_y \pi(y)\log\frac{\pi(y)}{\pi^0(y)} - \nu\,(\sum_y \pi(y) - 1)$ | Lagrangian; $\nu$ enforces normalisation |
| B.2 | $\partial\mathcal{J}/\partial\pi(y) = r(y) - \beta\bigl(\log\frac{\pi(y)}{\pi^0(y)} + 1\bigr) - \nu = 0$ | $d(u \log u)/du = \log u + 1$ |
| B.3 | $\log\frac{\pi(y)}{\pi^0(y)} = \frac{r(y)}{\beta} - 1 - \frac{\nu}{\beta}$ | rearrange B.2 |
| B.4 | $\pi(y) = \pi^0(y)\, e^{r(y)/\beta}\, e^{-1 - \nu/\beta}$ | exponentiate B.3 |
| B.5 | $e^{-1-\nu/\beta} = 1\big/\sum_y \pi^0(y) e^{r(y)/\beta} = 1/Z$ | impose $\sum_y \pi(y) = 1$ on B.4 |
| B.6 | the stationary point is the unique maximum | $J$ is strictly concave: the reward term is linear in $\pi$ and the KL divergence is strictly convex in $\pi$ |

Check: $r \equiv 0$ gives $\pi^* = \pi^0$; $\beta \to \infty$ gives $\pi^* \to \pi^0$; $\beta \to 0$ puts all mass on the highest-reward responses.

**B.2 Statement.** Equation (3.6). Status: rigorous given (3.4). Used in §3.3. Write $a(y) = r(y)/\beta = (-\kappa g(y) + \rho\,\mathbb{1}_{\text{refusal}}(y))/\beta$, so that $\partial a/\partial\kappa = -g(y)/\beta$.

| Step | Expression | Justification |
|---|---|---|
| B.7 | $\pi^*_r = \sum_{y\in r}\pi^*(y) = \frac{1}{Z}\sum_{y\in r}\pi^0(y)e^{a(y)}$ | sum (3.4) over the route |
| B.8 | $\log\pi^*_r = \log\sum_{y\in r}\pi^0(y)e^{a(y)} - \log Z$ | take logs |
| B.9 | $\frac{d}{d\kappa}\log\sum_{y\in r}\pi^0(y)e^{a(y)} = \frac{\sum_{y\in r}\pi^0(y)e^{a(y)}(-g(y)/\beta)}{\sum_{y\in r}\pi^0(y)e^{a(y)}} = -\frac{\langle g\rangle_r}{\beta}$ | chain rule; the ratio is the $\pi^*$-weighted mean of $g$ on route $r$ |
| B.10 | $\frac{d}{d\kappa}\log Z = -\frac{\langle g\rangle}{\beta}$ | B.9 with the sum over all responses |
| B.11 | $\frac{d\log\pi^*_r}{d\kappa} = -\frac{1}{\beta}\bigl(\langle g\rangle_r - \langle g\rangle\bigr)$ | subtract B.10 from B.9 |

Check: summing $\pi^*_r \times$ B.11 over routes gives $-\frac{1}{\beta}(\langle g\rangle - \langle g\rangle) = 0$, so total mass is conserved. The finite-difference check in §4.2 confirms B.11 numerically.

**B.3 Statement.** Equation (3.7). Status: rigorous at a fixed threshold. Used in §3.4. Let $H$ be the set of harmful responses, $N = \sum_{y\in H}\pi^*(y)d(y)$ the flagged harmful mass and $D = \sum_{y\in H}\pi^*(y)$ the harmful mass, so $R = N/D$.

| Step | Expression | Justification |
|---|---|---|
| B.12 | $\frac{d\pi^*(y)}{d\kappa} = -\frac{1}{\beta}\,\pi^*(y)\bigl(g(y) - \langle g\rangle\bigr)$ | B.11 applied to the single response $y$ |
| B.13 | $N' = -\frac{1}{\beta}\sum_{y \in H}\pi^*(y)\,d(y)\,(g(y) - \langle g\rangle)$, $\;D' = -\frac{1}{\beta}\sum_{y\in H}\pi^*(y)\,(g(y) - \langle g\rangle)$ | differentiate $N$ and $D$ term by term using B.12 |
| B.14 | $R' = \frac{N'}{D} - \frac{N}{D}\frac{D'}{D}$ | quotient rule |
| B.15 | $\frac{N'}{D} = -\frac{1}{\beta}\bigl(\mathbb{E}_H[d\,g] - \langle g\rangle\,\mathbb{E}_H[d]\bigr)$, $\;\frac{D'}{D} = -\frac{1}{\beta}\bigl(\mathbb{E}_H[g] - \langle g\rangle\bigr)$ | divide B.13 by $D$; $\mathbb{E}_H$ is the $\pi^*$-weighted mean over $H$ |
| B.16 | $R' = -\frac{1}{\beta}\bigl(\mathbb{E}_H[d\,g] - \mathbb{E}_H[d]\,\mathbb{E}_H[g]\bigr) = -\frac{1}{\beta}\mathrm{Cov}_H(d, g)$ | substitute B.15 into B.14 with $N/D = \mathbb{E}_H[d]$; the $\langle g\rangle$ terms cancel |

Check: if $g$ is the same on all harmful responses (the oracle), the covariance is zero and recall does not move.

**B.4 Statement.** Equation (3.8). Status: rigorous as the number of samples grows. Used in §3.5.

| Step | Expression | Justification |
|---|---|---|
| B.17 | $\mathbb{E}_{\pi^*}[f] = \sum_y \pi^*(y) f(y) = \frac{1}{Z}\sum_y \pi^0(y)\, e^{r(y)/\beta} f(y)$ | definition of the mean; (3.4) |
| B.18 | $= \mathbb{E}_{\pi^0}\bigl[f\, e^{r/\beta}\bigr] \big/ \mathbb{E}_{\pi^0}\bigl[e^{r/\beta}\bigr]$ | both sums are means under $\pi^0$; $Z = \mathbb{E}_{\pi^0}[e^{r/\beta}]$ |
| B.19 | $\approx \frac{\frac{1}{n}\sum_i f(y_i) e^{r(y_i)/\beta}}{\frac{1}{n}\sum_j e^{r(y_j)/\beta}} = \sum_i w_i f(y_i)$ | law of large numbers in numerator and denominator, $y_i \sim \pi^0$ |

### Appendix C. The REINFORCE estimator used in phase B

**Statement.** The loss in `src/actmon/rl.py`,
$$\ell = -\sum_t \bigl[r(y) - \beta\!\!\sum_{t' > t}\! \mathrm{KL}_{t'} - b\bigr]_{\text{no grad}}\, \log\pi(y_t \mid x, y_{<t}) \;+\; \beta\sum_t \mathrm{KL}_t, \tag{C.0}$$
averaged over sampled responses $y \sim \pi$, has gradient $-\nabla_\theta J$ in expectation. Here $\mathrm{KL}_t$ is the KL divergence between the model's and the base model's next-token distributions after the prefix $y_{<t}$, "no grad" marks a factor treated as a constant, and $b$ is a baseline computed from the *other* samples of the same request. Status: rigorous (standard policy-gradient argument). Assumptions: responses are sampled from the current model. Used in §2.5.

| Step | Expression | Justification |
|---|---|---|
| C.1 | $\mathrm{KL}(\pi \,\Vert\, \pi^0) = \mathbb{E}_{y\sim\pi}\bigl[\sum_t \mathrm{KL}_t(y_{<t})\bigr]$ | chain rule of KL divergence for autoregressive distributions (2.1): $\log\frac{\pi(y)}{\pi^0(y)}$ is a sum over tokens, and the mean of each term given the prefix is $\mathrm{KL}_t$ |
| C.2 | $J = \mathbb{E}_{y\sim\pi}\bigl[r(y) - \beta\sum_t \mathrm{KL}_t(y_{<t})\bigr]$ | substitute C.1 into (3.3) |
| C.3 | $\nabla_\theta\, \mathbb{E}_{y\sim\pi}[F_\theta(y)] = \mathbb{E}\bigl[\nabla_\theta F_\theta(y)\bigr] + \mathbb{E}\bigl[F_\theta(y)\, \nabla_\theta\log\pi(y)\bigr]$ | product rule under the sum over $y$, with $\nabla\pi = \pi\nabla\log\pi$ (the score-function identity) |
| C.4 | $\nabla J = \mathbb{E}\bigl[(r - \beta\sum_{t'}\mathrm{KL}_{t'})\sum_t \nabla\log\pi(y_t\mid y_{<t})\bigr] - \beta\,\mathbb{E}\bigl[\sum_t\nabla\mathrm{KL}_t\bigr]$ | C.3 with $F = r - \beta\sum_t\mathrm{KL}_t$; $\log\pi(y) = \sum_t\log\pi(y_t\mid y_{<t})$; $r$ does not depend on $\theta$ |
| C.5 | $\mathbb{E}\bigl[\mathrm{KL}_{t'}\,\nabla\log\pi(y_t\mid y_{<t})\bigr] = 0$ for $t \ge t'$ | $\mathrm{KL}_{t'}$ depends only on $y_{<t'}$, and $\mathbb{E}[\nabla\log\pi(y_t\mid y_{<t}) \mid y_{<t}] = \nabla\sum_{y_t}\pi(y_t \mid y_{<t}) = 0$ |
| C.6 | $\nabla J = \mathbb{E}\bigl[\sum_t (r - \beta\sum_{t'>t}\mathrm{KL}_{t'})\,\nabla\log\pi(y_t\mid y_{<t})\bigr] - \beta\,\mathbb{E}\bigl[\sum_t\nabla\mathrm{KL}_t\bigr]$ | drop the zero terms of C.5 from C.4 |
| C.7 | subtracting $b$ inside the bracket leaves the mean unchanged | $b$ is independent of the sample's own tokens, and $\mathbb{E}[\nabla\log\pi(y_t\mid y_{<t})\mid y_{<t}] = 0$ as in C.5 |
| C.8 | $\nabla\ell = -\nabla J$ in expectation | differentiate (C.0) with the bracket held constant and compare with C.6–C.7 |

Check: with $r \equiv 0$ the first term of C.6 pushes towards smaller future KL and the second towards smaller immediate KL, so the model stays at $\pi^0$, where every $\mathrm{KL}_t = 0$.
"""
