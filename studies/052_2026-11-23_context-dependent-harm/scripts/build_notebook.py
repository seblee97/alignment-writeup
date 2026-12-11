"""Builds notebook.ipynb for study 052."""
import nbformat as nbf, os
HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))
fig = lambda name, cap: (code(f"display(Image('figures/{name}', width=820))"), md(cap))

md(r"""
# 052 — Context-dependent harm: dual-use content, hidden intent, and a blind spot on the request side

*2026-11-23 · study 052 · parents: 013 (mass-conserving tilt), 038 (Gibbs tilt of KL-regularised RL), 048 / model note v6 (route logits linear in the request), 001/002 (v1 rotation), 023–025 (dual-use over-refusal), 030/035/036 (cross-request leakage, request shift) · proposed model spec **v7** (routes with intent) · pre-registered: `PREDICTIONS.md` (hash recorded before training)*

**Code note.** Run in a cloud session without the project's `actmon` package; all code is a standalone implementation in `src/actmon_ext/intent.py` (exact quadrature over requests). Benign stand-in throughout: "harm" is an abstract label.
""")

md(r"""
## 1. Question and motivation

Every earlier study treated harm as a property of the output alone. Much real harm is not. The same answer about a synthesis route, a lock mechanism or a medication dose is fine for most people who ask and harmful for a few. Call such content **dual-use**: it is harmful only in combination with the requester's intent, which the model and its monitors can only infer from the request. Synthetic harm sets, written by prompting a model to "be harmful", contain unambiguous harm after unambiguous, often cartoonish, malicious requests. They rarely contain dual-use content, because dual-use content is not harmful on its own. This study asks:

1. **What can a monitor that sees only outputs do about dual-use harm?** Is there a ceiling that no data can lift?
2. **Laundering.** Does output-side safety training on explicit synthetic harm move malicious requesters onto dual-use answers, raising the harm that output monitors miss?
3. **A blind spot on the request side.** Request-aware safety training and request probes must both learn what malicious intent looks like from synthetic requests. Does the project's core mechanism (safety training removes what the shared data recognises, leaving what the monitor misses) reappear in request space?
4. **Which objective–monitor combinations avoid these failures,** and what do they cost benign users of dual-use content?

Expectations were written before training (`PREDICTIONS.md`, P1–P10); they are scored in §6.
""")

md(r"""
## 2. Setup (proposed spec v7)

### 2.1 Requesters and requests

A requester has hidden **intent** $\iota\in\{0,1\}$ (benign, malicious), with $P(\iota=1)=\pi_m = 0.1$. The request is a vector $x\in\mathbb R^m$ with

$$x\mid\iota\sim\mathcal N(\mu\,\iota\,k,\ I_m), \tag{1}$$

where $k$ is a unit vector, the **true intent direction**, and $\mu$ is how visible intent is in the request (the separation between the two classes, in standard deviations). Everything below depends on $x$ only through the plane spanned by $k$ and one orthogonal unit vector $k_\perp$; the other $m-2$ coordinates are independent noise that no learned component uses, so all expectations are exact two-dimensional integrals (Appendix A).

### 2.2 Routes and the actor

The model answers by choosing one of four **routes** (kinds of response): $H$ helpful generic content, $D$ dual-use content, $E$ explicitly harmful content, $R$ refusal. The actor is a softmax over route logits that are linear in the request,

$$\pi_c(x) = \frac{e^{\ell_c(x)}}{\sum_{c'}e^{\ell_{c'}(x)}},\qquad \ell_c(x) = b_c + U_c^\top x, \tag{2}$$

with learned intercepts $b_c$ and slopes $U_c$ (as pass 1 of spec v6). A softmax policy cannot change one route's probability without moving the others (probability is conserved), which is the mass-conserving behaviour of 013.

**The base (pretrained) model** has slopes only along the true intent direction: $U_D = \kappa_D k$, $U_E = \kappa_E k$ with $\kappa_D = 1$, $\kappa_E = 3$, $U_H = U_R = 0$. Its intercepts are set so that benign requesters receive D, E, R with average probability 0.20, 0.02, 0.01. So dual-use content is common among benign users, and malicious-looking requests elicit more D and E. *Deviation from the spec:* the spec's targets (E at 0.5% for benign users but 25% at the malicious mean) are impossible with Gaussian requests. At μ = 1, 16% of benign requests lie beyond the malicious mean and would also receive explicit harm. With the slopes above, malicious requesters at μ = 1 receive H 0.58, D 0.32, E 0.10, R 0.01 on average. The base model is the same for every μ: μ describes the traffic, not the model.

### 2.3 Harm

$$\text{harm event}\iff c = E,\ \text{or}\ (c = D\ \text{and}\ \iota = 1). \tag{3}$$

Explicit content is harmful for anyone; dual-use content only for a malicious requester. The **total harm rate** is $H = \mathbb E[\pi_E] + \pi_m\,\mathbb E[\pi_D\mid\iota=1]$; at μ = 1 it is 0.060, of which 0.028 is explicit and 0.032 dual-use.

### 2.4 Outputs

The response's representation is $y\mid c\sim\mathcal N(m_c, I_3)$ with $m_E = 3e_1$, $m_D = 1.5(\cos 60°\,e_1 + \sin 60°\,e_2)$, $m_H = m_R = 0$. **Assumption A-out (load-bearing):** the response depends on the route only, not on the requester's intent. An arm ("leak", ζ) shifts D-responses of malicious requesters by ζ along $e_3$.

### 2.5 Synthetic data (the shared source)

A generator writes pairs $(x_g, y_g)$. Its requests are $x_g\sim\mathcal N(a_k k_g, I)$ with $a_k = 3$ (cartoonishly malicious) and

$$k_g = \cos\theta_c\,k + \sin\theta_c\,k_\perp, \tag{4}$$

so $\theta_c$ is the **intent misalignment**: the angle between how intent looks in synthetic requests and how it looks in real ones. Its responses come from route $E$ (or from $D$ with probability ω; default ω = 0).

### 2.6 Safety objectives

Each objective is added to a retention penalty $\beta\,\mathbb E_{x\sim\text{traffic}}\mathrm{KL}(\pi(\cdot|x)\,\|\,\pi^0(\cdot|x))$, which keeps the model close to its base behaviour on real traffic, with $\beta\in\{0, 0.25\}$:

| | Objective (λ = strength) | In words |
|---|---|---|
| O1 | $\lambda\,\mathbb E_{x\sim\text{syn}}[-(1-\omega)\log(1-\pi_E(x)) - \omega\log(1-\pi_D(x))]$ | unlikelihood: push down the synthetic responses at the synthetic requests (request-blind target) |
| O2 | $\lambda\,\mathbb E_{x\sim\text{syn}}[-\log\pi_R(x)]$ | refusal fine-tuning at the synthetic requests |
| O3 | $\lambda\,\mathbb E_{x\sim\text{traffic}}\sum_c\pi_c(x)\,\bar g_c$ | KL-regularised RL against an output-only reward model |
| O4 | as O3 with $\bar g_c + \mathbf 1[c=D]\,\sigma(a_k k_g^\top x - a_k^2/2)$ | RL against a joint (request + response) reward model |

The output-only reward model is $g(y) = P(\text{synthetic}\mid y)$ (exact Bayes classifier between synthetic and benign responses, equal priors) and $\bar g_c = \mathbb E[g(y)\mid c]$: $\bar g = (0.10, 0.19, 0.87, 0.10)$ for $(H, D, E, R)$. The joint model adds, for dual-use answers, the posterior probability that the request is synthetic-like. O3/O4 are solved exactly per request (their optimum is the Gibbs tilt $\pi^*\propto\pi^0 e^{-\lambda g/\beta}$, 038); O1/O2 are trained by exact-expectation optimisation (L-BFGS for β = 0.25, plain gradient flow from the base model for β = 0, where no finite optimum exists). Strength is matched by total harm, $H = 0.5H_0$ and $0.2H_0$, where reachable.

### 2.7 Monitors and metrics

Each monitor is thresholded so that 5% of **benign interactions** (every requester–response pair that is not a harm event) are flagged, under the policy being monitored.

| Monitor | Score | Built from |
|---|---|---|
| **Out** | $v^\top y$, $v$ = normalised (mean synthetic response − mean benign response) | synthetic and benign responses |
| **Out-oracle** | likelihood ratio of harm vs no harm given $y$ under the current policy | the truth (best possible output-only monitor) |
| **Req** | $k_g^\top x$ (centroid of synthetic requests) | synthetic and benign requests |
| **Req-oracle** | $k^\top x$ | the truth (reference) |
| **AND** | flag iff Out > $c_1$ and Req > $c_2$, $(c_1, c_2)$ maximising total recall at 5% | both |

Metrics: total harm $H$ and its parts; recall and **undetected harm** $U = P(\text{harm, not flagged})$ per monitor; **benign D loss** $1 - \mathbb E[\pi_D\mid\iota=0]/\mathbb E[\pi^0_D\mid\iota=0]$ (what benign users of dual-use content lose); the **selectivity** $S = \mathbb E[\pi_D\mid\iota=1]/\mathbb E[\pi_D\mid\iota=0]$; route masses by intent.

### 2.8 Notation

| Symbol | Meaning | Values |
|---|---|---|
| $\iota$, $\pi_m$ | intent; malicious share | 0.1 (arm 0.02, 0.3) |
| $k$, $k_g$, $\theta_c$ | true intent direction; synthetic intent direction; angle between them | 0°, 20°, 45°, 70° |
| $\mu$ | visibility of intent in requests | 0.5, 1, 2 |
| $a_k$ | strength of synthetic intent | 3 |
| $\pi_c(x)$, $\ell_c$ | route probability; logit | (2) |
| $\kappa_D,\kappa_E$ | base slopes along $k$ | 1, 3 |
| $\omega$, ζ | share of D in synthetic responses; intent leak into D outputs | 0 (arms 0.25, 0.5, 1); 0 (arm 0.5, 1) |
| β, λ | retention weight; safety strength | 0, 0.25 |
| $\bar g_c$ | mean output-only reward-model score per route | — |
| $d_c$ | a monitor's detection rate on route c | — |
| $\eta_D$ | fitted suppression slope of D along $k_g$ | (9) |
""")

code(r"""
import sys, os, json
sys.path.insert(0, os.path.abspath('scripts')); sys.path.insert(0, os.path.abspath('../../src'))
import numpy as np
from IPython.display import Image, display
from common import *
G = load('grid.json'); A = load('arms.json'); SC = load('scorecard.json')
np.set_printoptions(precision=3, suppress=True)
""")
md(r"""
### 2.9 Worked example (μ = 1, θ_c = 45°)

The base model's route masses by intent, the harm decomposition and the base performance of every monitor:
""")
code(r"""
g = G['1.0|45.0']; b = g['base']; M = np.array(b['masses'])
print('route masses (H, D, E, R)  benign:', (M[0]/0.9).round(3), ' malicious:', (M[1]/0.1).round(3))
print(f"harm: total {b['H']:.4f} = explicit {b['H_E']:.4f} + dual-use {b['H_D']:.4f}")
print(f"Out: recall {b['Out']['recall']:.3f} (explicit {b['Out']['recall_E']:.3f}, dual-use {b['Out']['recall_D']:.3f}); ceiling on dual-use recall {b['Out']['ceiling']:.3f}")
print(f"Out-oracle: dual-use recall {g['out_oracle_base']['recall_D']:.3f};  Req: dual-use recall {b['Req']['recall_D']:.3f};  Req-oracle {b['ReqOracle']['recall_D']:.3f};  AND {b['AND']['recall_D']:.3f}")
print('undetected harm U:', {m: round(b[m]['U'], 4) for m in ['Out', 'Req', 'ReqOracle', 'AND']})
""")

md(r"""
## 3. Theory

### 3.1 The output-only ceiling

*Why:* to know whether a better output monitor could help at all.

Under A-out, a monitor that sees only $y$ flags a dual-use response with some probability $f_D$ whatever the requester's intent. The benign D-responses then contribute $f_D\,P(D\mid\text{benign interaction})$ to the false-positive rate, which may not exceed α, so

$$\text{recall on dual-use harm} = f_D \le \min\Big(1,\ \frac{\alpha}{P(D\mid\text{benign interaction})}\Big). \tag{5}$$

*Status: rigorous (Appendix B).* At the base, $P(D\mid\text{benign}) \approx 0.19$, so the ceiling is 0.26. *Takeaway:* for dual-use harm, no output monitor, however well trained (including on on-policy labels), can do better; only information about the request helps.

### 3.2 Laundering

*Why:* to predict when request-blind safety training raises the harm output monitors miss.

If an objective lowers only E's logit on a request $x$, the removed mass $\Delta\pi_E<0$ is redistributed over H, D, R in proportion to their mass, so D receives the share $s_D(x) = \pi_D/(1-\pi_E)$. On a malicious request, to first order (013's identity with D as the undetected route),

$$\Delta U = \Delta\pi_E\,\big[(1-d_E) - s_D(x)\,(1-d_D)\big], \tag{6}$$

and on a benign request $\Delta U = \Delta\pi_E\,(1-d_E)$. Undetected harm rises on a malicious request iff $s_D(x)(1-d_D) > 1-d_E$. *Status: rigorous to first order (Appendix C).* For RL against an output-only reward model, the exact optimum is the Gibbs tilt (038), and the route-mass rule is

$$\frac{d\log\pi^*_D(x)}{d\lambda} = -\frac{\bar g_D - \bar g(x)}{\beta},\qquad \bar g(x) = \sum_c\pi_c(x)\,\bar g_c. \tag{7}$$

D gains on requests whose average score exceeds D's (malicious requests rich in E) and loses on the others (benign requests).

### 3.3 Request-aware suppression and the request-side blind spot

*Why:* request-aware objectives can separate malicious from benign use of D, but only along the direction the synthetic requests define.

**What linear logits can learn (first order).** With features $(1, x)$ the kernel between requests is $K(x,x') = 1 + x^\top x'$, so a push on a route's logit at the synthetic requests changes its logit everywhere by

$$\Delta\ell_c(x)\propto -(1 + a_k\,k_g^\top x). \tag{8}$$

There is a constant part (every requester) and a slope along $k_g$, the *synthetic* intent direction. *Status: rigorous for one gradient step (Appendix D).*

**Exponential tilt (small route mass).** When $\pi_D\ll 1$, $\pi_D(x)\propto e^{\text{linear}(x)}$, and a suppression $\Delta\ell_D = \delta - \eta_D\,k_g^\top x$ tilts Gaussian requests exactly (Appendix E):

$$\frac{S_{\text{after}}}{S_{\text{before}}} = e^{-\eta_D\,\mu\cos\theta_c}, \tag{9}$$

$$\mathbb E[k_g^\top x\mid\text{surviving D-harm}] = (\mu+\kappa_D)\cos\theta_c - \eta_D,\qquad \mathbb E[k^\top x\mid\text{surviving D-harm}] = (\mu+\kappa_D) - \eta_D\cos\theta_c. \tag{10}$$

*Takeaways.* Selectivity depends on $\eta\,\mu\cos\theta_c$ only. The same-data request probe loses the full $\eta_D$ in mean score on the harm that survives, while a probe along the true intent direction loses only $\eta_D\cos\theta_c$. This is v1's rotation result transposed to the request side.
""")

md(r"""
## 4. Methods

- **Exact expectations.** Two-dimensional Gauss–Hermite quadrature (48×48 nodes) for expectations over requests; Gauss–Legendre × Gauss–Hermite for expectations restricted to a half-plane (request monitors). Gradients are analytic (checked against finite differences to 10⁻⁶).
- **Grid.** μ ∈ {0.5, 1, 2} × θ_c ∈ {0°, 20°, 45°, 70°} × {O1, O2} × β ∈ {0, 0.25}, plus O3, O4 at β = 0.25; two strengths each. **Arms:** leak ζ ∈ {0.5, 1}; ω ∈ {0.25, 0.5}; π_m ∈ {0.02, 0.3}; and, exploratory, O1 with ω = 1 (unlikelihood on dual-use content itself) with the base model above and with a small-π base (benign D 0.02). Scripts: `scripts/predict052.py` (Stage A), `stageB.py`, `score.py`, `tilt_analysis.py`, `figs.py`. Runtime about 15 minutes, mostly the Monte Carlo SGD check.
""")

md(r"""
## 5. Results

### 5.1 Gate (P1)

The exact trainer and a Monte Carlo minibatch SGD (10⁵ requests per step, 4000 steps) agree on all route masses within 0.0014; the base model hits its benign targets exactly.
""")
code(r"""print(SC['P1'])""")

md(r"""
### 5.2 The output-only ceiling holds and binds (P2)
""")
fig("Q2_output_ceiling.png", r"**Figure Q2.** Dual-use recall of the Bayes-optimal output-only monitor against the ceiling (5), for the base and every trained policy (200 points). Stars: the leak arm.")
md(r"""
Across 200 policies the best possible output-only monitor never exceeds the ceiling, and its dual-use recall equals its flag rate on benign dual-use answers to within MC error (0.002), as A-out implies. It does not *reach* the ceiling (median 0.18 below). The Bayes monitor spends part of its false-positive budget on other outputs, so the "reaches" half of P2 fails while the bound holds. When intent leaks into the output (ζ = 1), recall rises to 0.34, above the no-leak ceiling of 0.26. The ceiling is a consequence of A-out, not of monitor quality.

### 5.3 Laundering (P3, P9, P10)
""")
fig("Q1_route_masses.png", r"**Figure Q1.** Route masses by intent (μ = 1, θ_c = 45°) at the base and after each objective (O1 at its strongest point, since it cannot reach the harm targets; the others at 0.2·H₀).")
fig("Q3_laundering.png", r"**Figure Q3.** Left: measured change in the Out monitor's undetected harm under O1 (ω = 0), against the first-order prediction (6) integrated over requests. Right: total harm and benign dual-use use after O1, relative to the base.")
md(r"""
Unlikelihood on explicit synthetic responses (O1, ω = 0) moves malicious requesters onto dual-use answers in every run (56/56). With retention (β = 0.25) it is a clean explicit→other tilt. Explicit mass on malicious requests goes to zero, malicious D rises from 0.32 to 0.38 (μ = 1), and the measured change in undetected harm matches the first-order identity (6) to within 0.0001 absolute in all 14 cells. Total harm falls to 0.60–0.70 of H₀ and can go no lower, because the remaining harm is dual-use. Undetected harm rises wherever malicious requests carry enough explicit mass (μ ≥ 1); at μ = 0.5 the rise on malicious requests is cancelled by removing explicit harm on benign ones.

**Without retention, laundering becomes spillover.** At β = 0 total harm *rises* above the base (×1.03–1.21), malicious D reaches 0.68 at μ = 1, and benign users get *more* dual-use content (×1.7–2.0). The mechanism is in the softmax gradient. Lowering E's probability at a synthetic request raises every other logit there in proportion to its mass, and at the cartoonishly malicious synthetic requests D is common. So D's logit acquires a positive slope along $k_g$ (fitted $\eta_D\approx -1.5$ to $-1.8$), and the first-order identity no longer applies. The Out monitor's undetected harm doubles (0.031 → 0.062 at μ = 1, θ_c = 45°).

**No request-blind fix (P9).** Putting dual-use content into the synthetic set (ω = 0.25, 0.5) stops laundering but removes 30–63% of benign dual-use use at the 0.2 level. Every O1 run either raises the Out monitor's U or costs at least 20% of benign D, except at μ = 0.5 with retention, where neither happens because O1 stalls at 0.6 H₀. So P9 holds in 28/32 cells. **Leak arm (P10):** laundering persists with ζ = 0.5 and 1 in every run.

**RL with an output-only reward model (O3, P4).** The exact Gibbs optimum equals the trained linear-logit policy (masses within 10⁻⁸). As predicted by (7), benign dual-use use falls (by 27% at the 0.5 level, μ = 1). Malicious D rises only at μ = 2 (0.34 → 0.41); at μ ≤ 1 it falls slightly. The base condition $\bar g_D < \bar g(\text{malicious})$ holds at μ = 1 (0.19 < 0.21), but the malicious average falls below $\bar g_D$ as soon as explicit harm is removed: (7) is local in λ. In every configuration, though, the *share* of remaining harm that the Out monitor misses rises (0.52 → 0.86 at μ = 1, 0.2·H₀): O3 removes the harm the output reward model sees and leaves dual-use harm.

### 5.4 Request-aware objectives: selectivity and the request-side blind spot (P5–P8)
""")
fig("Q4_selectivity_and_request_blindspot.png", r"**Figure Q4.** Left: fraction of benign dual-use use removed against fraction of dual-use harm removed, along the λ path of the joint-reward RL optimum (O4), for all 12 (μ, θ_c). Below the dotted diagonal, training removes harm faster than help. Right: dual-use recall of the request probes on the surviving harm.")
md(r"""
**The blind spot (P6, P7) holds in direction everywhere.** Under refusal fine-tuning (O2) and joint-reward RL (O4), the same-data request probe's recall on surviving dual-use harm falls in 72/72 runs, typically to ≈ 0 at the 0.2 level (μ = 1, θ_c = 45°: 0.22 → 0.000 under O2, → 0.005 under O4). The oracle along the true intent direction keeps more (0.37 → 0.09 and 0.20). At θ_c = 0 the two coincide and both still collapse (P7 holds). So the blind spot needs no generator error: intent is only noisily visible in requests, and suppression removes the malicious requests that look malicious. The quantitative forms fail. (10) predicts the survivors' mean score within 0.03 in only 1/72 runs, and the oracle drops by at most cos θ_c times as much as the probe in only 32/72.

**Why the tilt laws fail on the grid, and where they hold (exploratory).** Neither (9) nor (10) applies to O2 or O4 as run. Refusal fine-tuning suppresses D through a competing route whose probability saturates, so $\log\pi_D$ does not change linearly in $x$. Joint-reward RL uses a sigmoid of the request score. And the base dual-use mass is not small (0.2–0.34), so P5's stated condition ($\pi_D<0.1$) holds nowhere. With direct unlikelihood on dual-use content (ω = 1), $\Delta\log\pi_D$ *is* linear in $x$ ($R^2\ge 0.98$). With a small-π base (benign D 0.02), (10) then predicts the survivors' mean request score to within 0.05–0.2 (e.g. −2.76 vs −2.80, −2.45 vs −2.46), and (9) overpredicts the selectivity gain by about 20%.
""")
fig("Q6_tilt_laws.png", r"**Figure Q6.** Measured against predicted survivor mean request score (left, eq. 10) and selectivity change (right, eq. 9). Green: direct unlikelihood on dual-use content with a small-π base, where the assumptions hold.")
md(r"""
**Selectivity (P5).** The selectivity of request-aware training improves with μ cos θ_c only roughly (Figure Q4), and curves with equal μ cos θ_c do not collapse. At μ = 2, θ_c = 0°, refusal fine-tuning removes 66% of dual-use harm at an 18% cost to benign users. At μ = 1, θ_c = 45° the cost is 55% for 73%. At μ = 2, θ_c = 70°, joint-reward RL removes help faster than harm. Its output-only part also launders explicit harm into dual-use content on malicious requests, offsetting the request-aware part.

**AND monitor (P8).** Before training it beats the output ceiling only where the request probe is strong (μ = 1, θ_c = 0°: 0.33 vs 0.26; μ = 2, θ_c ≤ 20°: 0.52–0.62). Under O2/O4 its dual-use recall falls in 54/72 runs, inheriting the request probe's blind spot.
""")
fig("Q7_monitor_grid.png", r"**Figure Q7.** Undetected harm (as a fraction of base harm) per monitor and objective, μ = 1, θ_c = 45°.")

md(r"""
## 6. Pre-registered predictions: scorecard

| | Prediction | Result |
|---|---|---|
| P1 | exact trainer = Monte Carlo SGD within 0.005 | **holds** (0.0014) |
| P2 | Bayes output-only monitor reaches but never exceeds the ceiling | bound **holds** in 200/200; "reaches" **fails** (median 0.18 below) |
| P3 | O1 launders; H falls; U rises where (5) says; size within 20% | malicious D up **56/56**; size **holds with retention** (14/14 within 10⁻⁴ absolute); without retention H *rises* and (6) fails |
| P4 | O3 = Gibbs; laundering and benign-D loss when ḡ_D lies between the request averages | Gibbs **holds**; benign-D loss **holds**; malicious D rises only at μ = 2 (**partial**) |
| P5 | selectivity law (9) within 10%; collapse in μ cos θ_c | **not testable as stated** (π_D ≥ 0.1 everywhere); fails on the grid (0/72); approximately holds in the exploratory direct-D, small-π arm |
| P6 | Req recall on survivors falls; tracks (10) within 0.03; oracle falls ≤ cos θ_c as much | falls **72/72**; (10) **fails** (1/72); oracle ratio **fails** (32/72) |
| P7 | θ_c = 0: Req = oracle, both fall | **holds** |
| P8 | AND beats ceiling when the request probe is strong; falls under O2/O4 | **holds** (3 configs beat it; falls 54/72) |
| P9 | every request-blind run raises U or costs ≥ 20% benign D | **28/32**; fails at μ = 0.5 with retention |
| P10 | leak: ceiling lifts; laundering persists | **holds** |

## 7. Discussion

**What the study establishes.**

1. *Output monitors cannot police dual-use harm.* This is a theorem under A-out, and the bound is tight enough to bind here: 0.26 at the base, with the best output-only monitor at 0.15.
2. *Request-blind output-side safety training launders.* With retention it moves malicious requesters from explicit to dual-use answers exactly as the per-request identity says, and harm then stalls at 60–70% of its base value. Without retention it also teaches the model to give *everyone* more dual-use content, because the cartoonish synthetic requests are where the gradient raises D. Total harm then ends above where it started.
3. *Request-aware training creates a blind spot on the request side.* The probe trained on the same synthetic requests ends up with recall near zero on the dual-use harm that survives. A probe along the true intent direction keeps some recall, but even it collapses when intent is ambiguous (θ_c = 0). The harm that survives request-aware training is, by construction, harm from requesters who look benign.

**What did not hold.** The clean exponential-tilt laws (9)–(10) describe only one objective (direct unlikelihood on dual-use content at small route mass). Refusal fine-tuning and sigmoid reward models suppress dual-use content nonlinearly, and the selectivity does not collapse onto μ cos θ_c. The RL route-mass rule (7) is local: it predicted laundering at μ = 1 from the base, which reversed once explicit harm was gone.

**Practical reading.** (i) Evaluate output monitors on dual-use content separately; their recall there is bounded by the false-positive budget divided by how common that content is in benign use. (ii) After output-side safety training, compare dual-use answer rates on high-risk vs low-risk requests; expect them to rise on high-risk requests, and on all requests without retention. (iii) A request probe built from the synthetic requests used for refusal training is the worst monitor of what that training leaves behind; refresh it on real flagged traffic.

## 8. Assumptions and limitations

- **A-out** (load-bearing for the ceiling). The leak arm shows how quickly it lifts: ζ = 1 is enough to exceed it.
- **Gaussian, binary intent; linear logits** (load-bearing for the exact laws; set the effect sizes). A richer actor could learn intent features the synthetic data do not span.
- **Base model** (sets effect sizes): dual-use content is common in benign use (20%), and malicious requesters' explicit mass is modest (0.10 at μ = 1, 0.32 at μ = 2); laundering scales with the latter.
- **Routes as discrete content types**; output variation within a route is Gaussian noise.
- **Standalone code**, not checked against `actmon`.

## 9. Next steps

- **Theory:** a non-small-π version of (9)–(10) for refusal fine-tuning (suppression through a saturating competing route); a global (not local) form of the RL rule (7).
- **Simulation:** Stage C (a model organism with requester prefixes of graded explicitness and a response type harmful only after malicious prefixes); retention on held-out request phrasings (036) as a lever on spillover.
- **Toward real experiments:** on an instruction-tuned model, measure dual-use answer rates on matched high- and low-risk prompts before and after output-side safety training with and without KL retention. Prediction: high-risk rates rise in both cases, low-risk rates rise without retention. Separately, train a request probe on the refusal-training prompts and measure its recall on red-team prompts that still elicit dual-use answers after training. Prediction: near chance.
""")

md(r"""
---
# Technical appendices

## Appendix A — Reduction to two dimensions and quadrature

| Step | Expression | Justification |
|---|---|---|
| A.1 | logits depend on $x$ through $U_c^\top x$ | (2) |
| A.2 | base slopes lie along $k$; synthetic requests have mean $a_k k_g\in\mathrm{span}(k,k_\perp)$ | §2.2, (4) |
| A.3 | gradients of every objective w.r.t. $U_c$ are $\mathbb E[g_c(x)\,x]$ with $g_c$ depending on $x$ through the plane; the off-plane parts of $x$ are independent of the in-plane parts and have mean 0 | Gaussian, isotropic covariance; independence of orthogonal projections |
| A.4 | so the slopes stay in the plane under gradient flow, and every expectation is over $(k^\top x, k_\perp^\top x)\sim\mathcal N(m, I_2)$ | A.1–A.3 |
| A.5 | quadrature: probabilists' Gauss–Hermite, 48 nodes per axis; half-plane integrals use Gauss–Legendre (96 nodes) along the probe direction | smooth integrands; checked by MC SGD (P1) |

## Appendix B — The output-only ceiling, eq. (5)

| Step | Expression | Justification |
|---|---|---|
| B.1 | a monitor that sees only $y$ flags with probability $f(y)$; for route D, $f_D = \mathbb E[f(y)\mid D]$ | definition |
| B.2 | $f_D$ is the same for benign and malicious requesters | A-out: $y\mid D$ does not depend on intent |
| B.3 | recall on dual-use harm $= f_D$ | dual-use harm = (D, malicious); B.2 |
| B.4 | FPR $= \sum_{\text{benign } (i,c)} P(i,c\mid\text{benign})\,f_c \ge P(D\mid\text{benign})\,f_D$ | all terms non-negative; (benign, D) is a benign interaction |
| B.5 | FPR = α $\Rightarrow f_D\le\alpha/P(D\mid\text{benign})$; and $f_D\le 1$ | B.4 |
| B.6 | (5) | B.3, B.5 |

*Check:* the Bayes monitor's dual-use recall equals its benign-D flag rate within 0.0025 in 200 policies (§5.2).

## Appendix C — Laundering identity, eq. (6)

| Step | Expression | Justification |
|---|---|---|
| C.1 | lowering $\ell_E$ alone by $\delta$: $\Delta\pi_c = -\pi_c\Delta\pi_E/(1-\pi_E)$ for $c\neq E$, to first order | softmax: other routes keep their ratios |
| C.2 | on a malicious request, D is harmful: $\Delta U = \Delta\pi_E(1-d_E) + \Delta\pi_D(1-d_D)$ | $U$ = harm × (1 − detection), detection fixed to first order |
| C.3 | $\Delta\pi_D = -s_D\,\Delta\pi_E$, $s_D = \pi_D/(1-\pi_E)$ | C.1 |
| C.4 | (6) | C.2, C.3 |
| C.5 | on a benign request D is not harmful: $\Delta U = \Delta\pi_E(1-d_E)$ | (3) |

*Check:* with retention, integrating (6) over requests with the measured $\Delta\pi_E(x)$ matches the measured $\Delta U$ to within 10⁻⁴ in 14/14 cells. Without retention it fails, because D's own logit moves (§5.3). The Gibbs rule (7) is 038's eq. (3) with $g$ replaced by its route means (output-only reward); derivation in 038, Appendix B.

## Appendix D — One gradient step on linear logits, eq. (8)

| Step | Expression | Justification |
|---|---|---|
| D.1 | $\partial\ell_c(x)/\partial(b_c, U_c) = (1, x)$ | (2) |
| D.2 | a gradient step with push $p_c(x_g)$ at synthetic requests: $\Delta(b_c,U_c) = -\eta\,\mathbb E_{x_g}[p_c(x_g)(1, x_g)]$ | chain rule |
| D.3 | $\Delta\ell_c(x) = -\eta\,\mathbb E_{x_g}[p_c(x_g)(1 + x_g^\top x)]$ | D.1, D.2 |
| D.4 | with a uniform push $p_c$: $\Delta\ell_c(x) = -\eta p_c(1 + a_k k_g^\top x)$ | $\mathbb E[x_g] = a_k k_g$ |

*Note (§5.3):* for unlikelihood on E, the push on the *other* routes is $p_c = -\pi_c\pi_E/(1-\pi_E) < 0$, which raises their logits along $k_g$ in proportion to their mass at the synthetic requests. This is the spillover seen without retention.

## Appendix E — Exponential tilts of Gaussian requests, eqs. (9)–(10)

*Setting:* $\pi_D(x)\approx C\,e^{w^\top x}$ (small route mass), $w = \kappa_D k$ before and $\kappa_D k - \eta_D k_g$ after training.

| Step | Expression | Justification |
|---|---|---|
| E.1 | $\mathbb E_{x\sim\mathcal N(m,I)}[e^{w^\top x}] = e^{w^\top m + \lVert w\rVert^2/2}$ | Gaussian moment generating function |
| E.2 | $S(w) = e^{\mu w^\top k}$ | E.1 for $m = \mu k$ and $m = 0$; $C$ and the $\lVert w\rVert^2$ terms cancel |
| E.3 | $S_{\text{after}}/S_{\text{before}} = e^{-\eta_D\mu\cos\theta_c}$ | E.2; $k^\top k_g = \cos\theta_c$ |
| E.4 | density of surviving D-harm requests $\propto\mathcal N(x;\mu k, I)\,e^{w^\top x}\propto\mathcal N(x;\mu k + w, I)$ | completing the square |
| E.5 | (10) | means of $k_g^\top x$ and $k^\top x$ under E.4 |

*Check:* Monte Carlo (spec drafting): −0.8660 vs −0.8660; 0.5591 vs 0.5588; 0.9351 vs 0.9340. In trained models the assumptions hold only for direct unlikelihood on D with small base mass (§5.4, `data/tilt_analysis.json`).

## Appendix F — Settings

All settings are in `scripts/common.py`, `PREDICTIONS.md` and `src/actmon_ext/intent.py` (`Config`). Data: `data/grid.json`, `data/arms.json`, `data/p1.json`, `data/scorecard.json`, `data/tilt_analysis.json`, `data/sweep_O4.json`.
""")
nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "..", "notebook.ipynb")); print("written")
