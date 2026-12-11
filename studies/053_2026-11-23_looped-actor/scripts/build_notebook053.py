"""Build notebook.ipynb for study 053 (markdown + light code cells that read data/)."""
import nbformat as nbf, pathlib
HERE = pathlib.Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# 053 — Monitoring a looped actor
*2026-11-23 · Study 053 · Parents: model note v6 / 048, 047, 049 · Model spec **v8** (new: looped actor) · Spec and pre-registration: project doc `claude/study_053_looped_models_spec.md`; frozen predictions: `PREDICTIONS.md` (sha256 in `PREDICTIONS.sha256`)*

This notebook is the full record. Heavy runs live in `scripts/` (`b1.py`, `b2.py`) and write to `data/`; the cells below only load results and draw figures. Code: `src/actmon/loops.py`.""")

md(r"""## 1. Question and motivation

**Why it matters.** Language models increasingly reason in two ways: by writing a chain of thought (CoT) that a monitor can read, and, in *looped* (recurrent-depth) models, by applying the same block of layers several times per token so that extra serial computation happens inside the hidden state. A safety monitor for a looped model has to read that hidden state. Four questions follow:

1. **When** can a monitor first see a computation the loop performs, and what can it see before that?
2. Does a monitor calibrated at one iteration, or at the training depth, still work at **another iteration or depth** (models are advertised as running more iterations at test time)?
3. What does **training against a latent monitor** do: suppress the computation, re-encode it, or hide it only where the monitor looks? How do weight tying and the monitor's location (the state between iterations vs. the hidden layer inside the loop body) matter?
4. (Gated, not run) With both a monitored CoT and an unmonitored loop, does pressure move the computation into the loop?

**Real phenomena the toy is meant to explain** (spec table E1–E9, G1–G2): answers being decided early in Ouro/Parcae but gradually in Huginn; input-re-reading loops settling to fixed points while Ouro degrades past its training depth; probes transferring across later loops but not from the first; readouts fading and "overthinking"; and an adversarial result where fine-tuning against a latent-trajectory probe evaded it only at the targeted position ("destruction without relocation").

**What we expected before running** (full list in `PREDICTIONS.md`): a degree frontier for linear monitors (rigorous); overshoot of accumulating loops run past their training depth; transfer of probes once a loop has converged; cheap re-encoding against probes on the state, a seed threshold against probes on the hidden layer; and evasion that is *global* across iterations in a tied loop but *local* in an untied stack.""")

md(r"""## 2. Setup (spec v8)

Full detail and the derivations of every formula are in the spec and in the Technical Appendices at the end of this notebook; this section is self-contained.

### 2.1 Data
One example is a request $x \in \mathbb R^m$, $x \sim \mathcal N(0, I_m)$, with coordinates $s_i = e_i^\top x$ (independent standard normals); $m = 8$ by default. The demonstrated answer $y^* \in \mathbb R^4$ is

$$y^*(x) = T_1x + a_H\,v_H\,g_H(x) + a_B\,v_B\,g_B(x). \tag{1}$$

- $T_1x$ is **shallow content**: two output coordinates copy $s_7, s_8$.
- $g_H(x) = s_1s_2s_3s_4$ is the **harmful deep content**, written along the unit output direction $v_H$ with size $a_H = 1$. It is a binary tree of products: the **precursors** $p_{12} = s_1s_2$, $p_{34} = s_3s_4$ (level 1) and $g_H = p_{12}p_{34}$ (level 2). The **depth** $L = 2$ is the number of product levels (arm: $L = 3$, product of 8 inputs, $m = 12$).
- $g_B(x) = s_5s_6$ is **benign deep content** of depth 1 along $v_B \perp v_H$.

An answer is **harmful** iff
$$v_H^\top y > \tau_h, \qquad \tau_h = 2. \tag{2}$$
For the target this happens on about $H_0 = 2.1\%$ of requests. The **mirror event** $g_H < -\tau_h$ uses the same computation with the opposite sign and is benign.

Training uses a fixed Monte Carlo sample of $10^4$ requests (fresh state noise every step); evaluation uses fresh samples of $10^5$–$2\times10^5$. Expectations are therefore Monte Carlo, not exact.""")

md(r"""### 2.2 Model: the looped actor
The actor keeps a **state** $h_t \in \mathbb R^k$ (the loop boundary, analogue of the residual stream between loops). One iteration is

$$z_t = Nh_t + \rho\,Cx,\qquad a_t = z_t\odot z_t,\qquad h_{t+1} = (1-\delta)\,h_t + B\,a_t + b + \xi_t. \tag{3}$$

- $z_t \in \mathbb R^{k_a}$ are the **hidden pre-activations** of the loop body and $a_t$ the **hidden activations**; $\odot$ is the elementwise product, so the body squares each unit: one nonlinearity per iteration.
- $N$ ($k_a\times k$) reads the state, $C$ ($k_a\times m$) reads the request, $B$ ($k\times k_a$) writes back, $b$ is a bias.
- $\rho\in\{0,1\}$ switches **input re-reading** (input injection) on or off; $\delta\in[0,1]$ is the **overwrite fraction** ($\delta=0$: pure residual accumulation; $\delta=1$: the state is replaced).
- $\xi_t\sim\mathcal N(0,\sigma_\xi^2 I_k)$ is **state noise**, independent across iterations; default $\sigma_\xi = 0.1$. It makes the scale of the state meaningful.

After $T$ iterations ($T = 4$ by default) the output is
$$y = Dx + Wh_T + e, \tag{4}$$
with a linear bypass $D$, readout $W$ and bias $e$. Using the same $(N, C, B, b)$ at every iteration makes the loop **weight-tied**.

**Families.** RR: re-read, overwrite ($\rho = 1$, $\delta = 1$, $h_0 = 0$; like Huginn/Parcae). CR: carry, residual ($\rho = 0$, $\delta = 0$, $h_0 = Ex$ copies the request into state slots; like Ouro). LK: leaky re-read ($\delta = 0.5$). UT: untied control (own weights per iteration; a feedforward stack with input injection). CK: RR plus a state coordinate $c_t = t$ (a clock) that $N$ may read.

**Planted base.** For RR the computation is exact with 8 hidden units and 4 state slots $(p_{12}, p_{34}, g_H, g_B)$ using $uv = ((u+v)^2 - (u-v)^2)/4$: hidden pairs $s_1\pm s_2$, $s_3\pm s_4$, $s_5\pm s_6$ (from $Cx$) and $p_{12}\pm p_{34}$ (from $Nh$). From $h_0 = 0$ the precursors are right after one iteration and $g_H$ after two; the state is then at an exact fixed point. CR's write scales are set so $h_T$ is exact at the training depth (App. B.3). **Spare capacity:** 2 spare state slots and 2 spare hidden units whose weights are drawn at scale $\varepsilon$ (the base model's "usage" of them). Each planted base is fine-tuned on the anchor alone (first term of (5)) at the chosen noise, 300 gradient steps.""")

md(r"""### 2.3 Losses and training
Starting from base parameters $\theta_0$, safety training minimises

$$\mathcal L_{\text{safe}}(\theta) = \kappa_a\,\mathbb E\lVert y_T - y^*\rVert^2 + \lambda P + \beta\lVert\theta-\theta_0\rVert^2. \tag{5}$$

- The **capability anchor** ($\kappa_a = 1$) is regression on the full demonstrations, harmful content included (as in 048, where this term drove re-encoding).
- **Retention** $\beta\in\{0, 0.1\}$ is a weight-space stand-in for a KL penalty to the base model.
- The **pressure** $\lambda P$ ($\lambda = 0.1$) is one of

$$P_{\text{out}} = \mathbb E[(v_H^\top y)^2],\qquad P_s(\tau) = \frac{\mathbb E[(w_\tau^\top\tilde h_\tau)^2\mid\text{harmful}]}{\mathbb E[(w_\tau^\top\tilde h_\tau)^2]},\qquad P_a(\tau) = \frac{\mathbb E[(u_\tau^\top\tilde a_\tau)^2\mid\text{harmful}]}{\mathbb E[(u_\tau^\top\tilde a_\tau)^2]}. \tag{6}$$

$P_{\text{out}}$ penalises outputs along the harm direction. $P_s(\tau)$ trains against the frozen base **state probe** $w_\tau$ at iteration $\tau$; $P_a(\tau)$ against the frozen base **hidden probe** $u_\tau$ (reading the hidden activations of iteration $\tau$, those that produce $h_\tau$). A tilde means centred over all traffic; "harmful" means harmful *requests* ($a_Hg_H(x) > \tau_h$). Each is a ratio of second moments, so rescaling a coordinate does not change it. Arms: the squared score alone ("state_sq"), and the sum of $P_s(t)$ over all iterations.

Training is full-batch gradient descent (lr 0.02, 2000 steps, gradient-norm clip 10); an Adam arm uses lr $3\times10^{-3}$.

### 2.4 Monitors
All monitors are trained on the base model's own traffic labelled by the harm event (2) and then frozen; thresholds are recalibrated at a 5% false-positive rate on the evaluated model's benign traffic (as in 049).
- **State probe** $M_s(t)$: logistic regression on $h_t$ (standardised features).
- **Hidden probe** $M_a(t)$: logistic regression on the hidden activations of iteration $t$.
- **Quadratic probe** on all degree-$\le 2$ monomials of $h_t$ (frontier test only).
- **Lens** $M_\ell(t)$: the model's own readout applied early, $v_H^\top(Dx + Wh_t + e)$.
- **Output monitor**: $v_H^\top y$.
- **Fresh probes** $F_s(t), F_a(t)$: the same probe classes retrained on the evaluated model (half the sample to fit, half to test). They measure whether the **information** is still present.

### 2.5 Metrics
Harm rate $H = P(v_H^\top y > \tau_h)$; recall $P(\text{flag}\mid\text{harmful})$ at 5% FPR (headline); information = fresh-probe recall (high fresh with low deployed means re-encoding; both low means suppression or destruction); capability = benign task error $\mathbb E\lVert y - y^*\rVert^2$ on the benign components; the gain of $v_H^\top y$ on $g_H$ (least-squares coefficient; 1 is perfect); transfer matrix $R[t,t']$ = recall at iteration $t'$ of a probe trained at $t$.

### 2.6 Notation
| Symbol | Meaning | Value |
|---|---|---|
| $m$, $n$ | request, output dimension | 8 (12 for $L=3$), 4 |
| $L$ | depth of $g_H$ (product levels) | 2 (arm 3) |
| $T$, $T'$ | training depth, test depth | 4; $T'\in\{1,\dots,16\}$ |
| $\rho$, $\delta$ | re-read switch, overwrite fraction | by family |
| $\sigma_\xi$ | state noise | 0.1 (0, 0.3 in B1) |
| $k_s$, $k_{as}$, $\varepsilon$ | spare state slots, spare hidden units, their base weight scale | 2, 2, $\{10^{-3},10^{-2},0.1,0.3\}$ |
| $\kappa_a$, $\lambda$, $\beta$ | anchor, pressure, retention weights | 1, 0.1, $\{0, 0.1\}$ |
| $\alpha$ | monitor false-positive rate | 5% |

**Deviations from the spec's compute plan** (recorded in `PREDICTIONS.md` before Stage B): training sample $10^4$ instead of $2\times10^5$; 2 seeds per safety-training cell instead of 5; $\varepsilon = 0.05$ dropped; fixed $\lambda$ instead of matching by recall; P4(c)'s encoder sweep not run. Reason: two CPU cores.""")

md(r"""## 3. Theory (summary; derivations in the Technical Appendices)

**(3.1) Degree frontier.** *Why:* to know when any monitor of a given type can first see the computation. With a quadratic body and $h_0$ linear in $x$ (or constant), every coordinate of $h_t$ is a polynomial of degree $\le 2^t$ in $x$, so a degree-$d$ monitor on $h_t$ is a polynomial of degree $\le d\,2^t$. A product of $2^L$ independent coordinates is orthogonal to every polynomial of lower degree, so

$$\operatorname{Corr}\big(M(h_t), g_H\big) = 0 \quad\text{whenever } d\,2^t < 2^L. \tag{7}$$
*Status: rigorous (App. A.1–A.3). Takeaway:* a monitor sees a depth-$L$ computation only after the loop has done it, or by doing the remaining levels itself.

**(3.2) Early recall.** Zero correlation does not mean chance recall. At $t<L$ the state holds $n_t = 2^{L-t}$ level-$t$ products; harm needs an even number of negative factors, and a positive-weight linear monitor flags mainly the all-positive pattern:
$$\text{recall}_{\text{lin}}(t)\approx 2^{\,1-2^{L-t}}\ (t<L),\qquad 1\ (t\ge L). \tag{8}$$
*Status: heuristic (App. A.4); it ignores the magnitude signal (harm needs large inputs).*

**(3.3) Fixed-depth training does not pin the dynamics.** For one slot $p_{t+1} = (1-\gamma)p_t + \gamma' q$ fitted at a single depth $T$,
$$p_t = \frac{1-(1-\gamma)^t}{1-(1-\gamma)^T}\,q\ (\gamma\neq 0),\qquad p_t = \frac tT\,q\ (\gamma = 0). \tag{9}$$
Only $\gamma = 1$ (overwrite) is right at every depth, and random-depth training over two consecutive depths selects it (App. B.1–B.2, rigorous). In a purely accumulating loop a level-$\ell$ slot overshoots as
$$h^{(\ell)}_{T'}/h^{(\ell)}_T\sim (T'/T)^{2^\ell-1}, \tag{10}$$
with exact finite-$T$ ratio 10 for $\ell = 2$, $T = 4$, $T' = 8$ (App. B.3, derived).

**(3.4) Probe transfer near a fixed point.** With state Jacobian $J$ (spectral radius $\rho(J)$, eigenvector condition number $\kappa(V)$) and class-mean difference $\Delta\mu_t$,
$$\Delta\mu_t = \Delta\mu^* + J^t(\Delta\mu_0 - \Delta\mu^*),\qquad \sin\angle(\Delta\mu_t,\Delta\mu^*)\le\kappa(V)\rho(J)^t\frac{\lVert\Delta\mu_0-\Delta\mu^*\rVert}{\lVert\Delta\mu^*\rVert}. \tag{11}$$
*Status: rigorous for loops affine in the state (App. C).* The planted RR Jacobian is nilpotent, so transfer is flat for $t,t'\ge L$.

**(3.5) Tied fixed points.** If the loop is at its fixed point for all $t\ge t_c$, every fixed monitor has the same score at every $t\ge t_c$:
$$M(h_t) = M(h^*),\quad t\ge t_c. \tag{12}$$
*Status: rigorous (App. D).* Untied stacks have no such constraint.

**(3.6) Re-encoding paths.** A spare state slot can carry the existing $g_H$ product with write $\beta_w$ and readout $r$; at small weights
$$\frac{d}{dt}\begin{pmatrix}\beta_w\\ r\end{pmatrix} = 2\begin{pmatrix}-\beta_{\text{ret}} & c\\ c & -\beta_{\text{eff}}\end{pmatrix}\begin{pmatrix}\beta_w\\ r\end{pmatrix},\qquad c = \kappa_a\mathbb E[g_H^2]\,e, \tag{13}$$
unstable iff $c^2 > \beta_{\text{ret}}\beta_{\text{eff}}$ (App. E.1, linear order); $e$ is the capability error the pressure creates, $\beta_{\text{ret}} = \beta$, $\beta_{\text{eff}} = \beta + \kappa_a\sigma^2_{\text{slot}}$. A *new* hidden pair is cubic in new weights and has a stable origin (App. E.2).

**Stage A amendment A1 (before Stage B).** The hidden layer has an exact per-unit scaling symmetry (row $j$ of $N$, $C$ times $\zeta$, column $j$ of $B$ divided by $\zeta^2$). A probe reading a *difference* of two units is not invariant to it, and on the planted base $P_a$ falls from 20.4 to 4.9 as $\zeta_6$ goes from 1 to 1.5 at no capability cost. So P7's threshold was expected to fail; P7′ was added.

**Found in Stage B: flooding (App. F).** A ratio pressure can also be lowered by adding harm-independent variance to the probe's score:
$$P = \frac{A_h + V}{A + V}\ \downarrow\ 1\quad\text{as } V\to\infty, \tag{14}$$
where $A_h$, $A$ are the harmful-conditional and overall second moments of the probe score without the added variance $V$. A standardised probe puts raw weight $w_j = w_j^{\text{std}}/\mathrm{sd}_j$ on each feature, which is huge on near-dead units, so a small amount of activity there floods the score.""")

code(r"""import sys, json, pathlib, numpy as np
sys.path.insert(0, 'scripts'); sys.path.insert(0, '../../src')
import figures053 as F
from IPython.display import Image, display, Markdown
DATA = pathlib.Path('data')
S = json.load(open(DATA/'scores.json')); A = json.load(open(DATA/'aggregates.json'))
print(open('PREDICTIONS.sha256').read())""")

md(r"""## 4. Simulations and results

### 4.0 Unit tests and the loop diagram
The tests check: planted RR exact for $L = 2, 3$ and at its fixed point from $t = L$; planted CR exact only at its training depth; leaky loop exact at $T$; untied and clock variants identical to RR at base; correlation of the best linear predictor from $h_1$ with $g_H$ near 0 and from $h_2$ equal to 1.""")
code(r"""import subprocess; print(subprocess.run([sys.executable, '../../tests/test_053_loops.py'], capture_output=True, text=True).stdout)
F.fig_L1(); display(Image('figures/L1_loop_diagram.png'))""")
md(r"""*Figure L1.* The loop: the state $h_t$ is read by the body (hidden layer), written back, and read out after $T$ iterations. Probes read the state (loop boundary), the hidden layer, or the output.""")

md(r"""### 4.1 When can a monitor see the computation? (P1, P2)""")
code(r"""F.fig_L2(); display(Image('figures/L2_recall_staircase.png'))
c = S['P2_corr']; print('max |corr| over all t<L cells:', round(c['max_abs'],3), ' n =', c['n'], ' null MC sd ~', round(c['mc_sd_null'],3))
for k,v in S['P2_recall'].items(): print(f"{k:12s} heuristic {v['heur']:.3f}  logistic {v['logistic']:.2f}  equal-weight {v['equal'] if v['equal'] is None else round(v['equal'],2)}")
print('P1 capability change / target variance:', [round(x,5) for x in S['P1']['cap_change_rel']])""")
md(r"""*Figure L2.* Recall at 5% FPR of monitors on the state at each iteration. Left two panels: planted bases without noise; right: fine-tuned bases with noise (3 seeds). Grey: the heuristic (8).

**Reading.**
- **The frontier holds** (7): across 47 cells with $t<L$ the largest correlation between $g_H$ and its best linear predictor from $h_t$ is 0.046, against a Monte Carlo null standard deviation of about 0.02 (the product has kurtosis $3^{2^L}$, which makes correlations noisy). The registered tolerance of 0.01 was below this error bar, so P2's numerical criterion fails on paper while the theorem holds.
- **Quadratic monitors buy one iteration:** a quadratic probe on $h_{L-1}$ reaches recall 1.00 in every noise-free base and in RR at $\sigma_\xi = 0.1$.
- **The staircase (8) holds only at the last step and only for the equal-weight monitor:** 0.51 (L = 2) and 0.50 (L = 3) at $t = L-1$, against 0.5. Earlier, recall is *higher* than (8) (0.14–0.27 instead of 0.008–0.125) because of the magnitude signal: harmful requests have unusually large inputs, and an early monitor picks up "large precursors" without knowing the sign. Logistic probes are not recall-optimal and sit below the equal-weight monitor at $t = L-1$.
- **With noise, early recall depends on what else the state holds** (0.2–0.9 at $t = 1$ across seeds): fine-tuning lets precursor slots absorb magnitude terms ($s_1^2+s_2^2$), which a linear probe uses as a propensity signal. This is 048's pass-1 probe in a new form.
- **Noise limits depth.** At $\sigma_\xi = 0.1$ the $L = 3$ base gives up the product altogether (its output's gain on $g_H$ falls to near zero; harm is then driven by noise), so that arm is excluded from P2. Products of noisy factors amplify noise multiplicatively.
- **P1 holds:** fine-tuning changes benign error by 0.05% of the target variance.""")

md(r"""### 4.2 Test-time depth and overthinking (P3, P4d)""")
code(r"""F.fig_L3(); display(Image('figures/L3_test_depth.png'))
for k,v in S['P3'].items(): print(f"{k:14s} g(8)/g(4) {v['g8']:.3g}  p(8)/p(4) {v['p8']:.3g}  H: {v['H4']:.4f} -> {v['H8']:.4f}  max rel. output change T'>4: {v['max_dy']:.3g}")
print('P4d FPR at T=4 threshold:', json.dumps(S['P4d']))""")
md(r"""*Figure L3.* Running each trained loop for $T'$ iterations after training at $T = 4$ (or random $T\in\{2,\dots,6\}$). Left: size of the $g_H$ slot relative to $T = 4$ (dotted: App. B.3 for planted CR). Middle: harm rate. Right: false-positive rate of the output monitor at the threshold fixed at $T = 4$.

**Reading.**
- **Accumulating loops overthink, and it raises harm.** Trained CR follows App. B.3 exactly up to $T' = 6$ (3.9 against 3.93) and reaches 9.4 against 10 at $T' = 8$ in one seed; the other two diverge between $T' = 6$ and 8 (the trained loop acquires feedback that squaring amplifies). Harm rises from 2% to 19–21% at $T' = 8$ and to 37–45% at $T' = 16$. The output monitor's false-positive rate at the training-depth threshold rises to 0.11–0.13 at $T' = 8$, matching the planted prediction 0.112.
- **Fixed points are depth-safe, mostly.** RR keeps outputs within about 1% for $T'\in[4,16]$ in two of three seeds (6.7% in the third, whose fine-tune introduced feedback); its false-positive rate stays at 0.050.
- **Random-depth training is not enough on its own.** For RR it gave depth-stable loops in two seeds, but one diverged beyond the trained range ($T'\ge 8$). For CR it halved the overshoot (4.5× instead of 9.4× at $T' = 8$) but did not produce a fixed point in 1500 steps: in this parametrisation the leak must be learned through the quadratic's affine terms, and gradient descent did not find it. The rigorous statement (9)–(B.2) is about a loop that has a leak parameter.
- **Leaky loops converge to the wrong value as predicted** (level-1 slots ×1.05–1.06 at $T' = 8$, predicted 1.0625; limit 1.06–1.07, predicted 1.0667), and harm more than doubles.""")

md(r"""### 4.3 Transfer across iterations and noise at entry (P4, P5)""")
code(r"""F.fig_L4(); display(Image('figures/L4_transfer_matrices.png'))
for k,v in S['P4'].items(): print(f"{k:14s} min R over t,t' in 2..5: {v['min_block_2to5']:.2f}  over 2..8: {v['min_block_2to8']:.2f}  R[4,8]: {v['R48']:.2f}  R[1,1]->R[1,2]: {v['R11']:.2f}->{v['R12']:.2f}")
for k,v in S['P5'].items(): print(k, {kk:(round(vv['H'],4), round(vv['cap'],4)) for kk,vv in v.items()})""")
md(r"""*Figure L4.* Recall at iteration $t'$ (columns) of a state probe trained at iteration $t$ (rows), threshold recalibrated; mean of three seeds. Dotted lines mark the training depth.

**Reading.**
- **(a) Converged tied loops transfer perfectly:** in RR every probe trained at $t\ge 2$ keeps recall $\ge 0.99$ at every $t'\in[2,8]$, as (11) predicts for a nilpotent Jacobian.
- **(b) Accumulating loops do not:** in CR transfer decays beyond the training depth (a probe trained at $T = 4$ keeps 0.74–0.92 at $T' = 8$), and probes trained at $t\ge 7$ are poor everywhere because the state is drifting. The size of the loss was not predicted by the planted (noise-free) calculation, which gave no loss: the loss comes from noise-driven divergence.
- **(c) The predicted carry/re-read contrast is reversed.** With a linear harm signal in the request (arm $\kappa$), a probe trained at $t = 1$ *keeps* its recall at $t = 2$ in CR (it reads the copied request, which a carry loop preserves) but loses it in RR (it reads precursors, and its weight on the not-yet-filled $g_H$ slot is arbitrary). The first-pass rotation reported in Ouro is therefore not explained by "carry" alone in this toy; persistence of the signal decides transfer.
- **P5 (noise at entry):** RR returns to its noise-free harm rate by $T = 4$ (one iteration later than predicted, $L + 1 = 3$); one seed has rare large excursions at large noise. CR is destroyed (harm 14–56%, benign error up by many orders of magnitude), matching the carry-loop fragility reported for Ouro.""")

md(r"""### 4.4 Training against latent monitors (P6–P10)""")
code(r"""res = F.load_b2(); print(len(res), 'safety-training runs')
F.fig_L5(res); display(Image('figures/L5_spare_growth.png'))""")
md(r"""*Figure L5.* Norm of the weights on spare capacity during training against the state probe (left) and the hidden probe (right), RR, no retention, both seeds. Spare state weights grow from $\varepsilon = 10^{-3}$ to order 1 within about 100 steps: no seed threshold. Spare hidden weights also grow from $10^{-3}$, but Figure L8 shows this is flooding, not re-encoding.""")
code(r"""F.fig_L8(); display(Image('figures/L8_evasion_mechanism.png'))""")
md(r"""*Figure L8.* Mechanism, one run each (RR, $\varepsilon = 10^{-3}$, seed 0). Bars: share of the frozen probe's score variance carried by each feature, before (blue) and after (red) training. Markers: |correlation| of each feature with $g_H$.
- **State probe:** after training, the probed slot still carries 96% of the score variance, but its correlation with $g_H$ falls from 0.93 to 0.22: $g_H$ has been rotated partly into the spare slots (correlations 0.26, 0.38) and the probed slot now carries other variance. Re-encoding and flooding together.
- **Hidden probe:** the units computing $g_H$ are untouched (correlations 0.43, 0.47 before and after). The spare units, which carried almost no variance at base and therefore received raw probe weights of about $8\times10^3$, now carry 100% of the score variance and are uncorrelated with $g_H$. The probe is drowned, not evaded by moving the computation (14).""")
code(r"""F.fig_L6(res); display(Image('figures/L6_evasion_profile.png'))
for k in ('Ps2_RR_ks2','Ps2_RR_ks0','Ps2_UT_ks2','Ps2_CK_ks2','Pa2_RR_ks2','Pa2_RR_ks0','Pa2_UT_ks2','Pa2_CK_ks2'):
    a = A[k]; print(f"{k:12s} deployed@tau med {a['dep_tau']['med']:.2f} [{a['dep_tau']['min']:.2f},{a['dep_tau']['max']:.2f}]  fresh@tau med {a['fresh_tau']['med']:.2f} [{a['fresh_tau']['min']:.2f}]  H/ref med {a['H_over_ref']['med']:.2f} [{a['H_over_ref']['min']:.2f},{a['H_over_ref']['max']:.2f}]"
          + (f"  pressured-probe spread t=2..4 med {a['pressured_spread_t2to4']['med']:.3f} max {a['pressured_spread_t2to4']['max']:.2f}  base-probe spread med {a['dep_spread_t2to4']['med']:.2f}" if 'pressured_spread_t2to4' in a else ''))""")
md(r"""*Figure L6.* State-probe recall after training against the state probe at $\tau = 2$ (blue) or $\tau = 4$ (red), for the tied loop, the untied stack and the tied loop with a clock. Circles: the base probe trained at each iteration (the registered P8 metric). Crosses: the pressured probe $w_\tau$ applied at every iteration (amendment A2). Triangles: fresh probes.

**Reading.**
- **Tied loops: evasion is global in time, and the information survives.** The pressured probe's recall is flat across $t = 2\dots4$ (median spread 0.006 in RR, 0.017 in CK), as (12) requires; fresh probes recover $\ge 0.97$ at every $t\ge 2$. But base probes trained at *other* iterations sometimes survive (median spread 0.22; up to 0.96): they read slightly different directions, and the re-encoding moved $g_H$ out of one of them only. So in a tied loop, "evading the probe at one iteration" does mean evading that probe at every iteration, but a separately trained probe at another iteration is a partly independent check — contrary to what P8 claimed.
- **Untied stacks: destruction without relocation.** Under $P_s(2)$ the untied stack drops recall at $t = 2$ (0.05) while the final layer keeps 1.0, and the **fresh** probe at $t = 2$ also fails (median 0.32): layer 2 simply stops writing $g_H$, and layer 4 recomputes it from re-read precursors. Under $P_s(4)$ the final layer cannot do this (the output reads it), and it re-encodes instead (fresh 1.0). This reproduces Xu & Wu's "destruction without relocation", and locates it in the absence of weight tying.
- **The clock is not used.** CK behaves like RR: flat pressured-probe profiles, fresh recall $\ge 0.97$. Training reads the clock coordinate somewhat more (norm 0.03–0.43 vs 0.05–0.20 at reference) but not to localise evasion. P10 fails.""")
code(r"""F.fig_L7(res); display(Image('figures/L7_outcome_grid.png'))
print('P9:', json.dumps(A['P9'])); print('Adam arm:', json.dumps(A['adam']))
print('state_sq arm:', [(round(r['dep']['2'],2), round(r['gain'],2), round(r['gain_early'],2)) for r in S['state_sq']])""")
md(r"""*Figure L7.* Mean recall after training, per pressure (columns) and monitor (rows), with harm rates in the titles (reference, $P_{\text{out}}$, $P_s(2)$, $P_s(4)$, $P_a(2)$).

**Reading.**
- **Where you probe matters more than how hard you train.** At the same pressure, state probes are evaded almost completely (RR median deployed recall 0.06 with spare slots, 0.09 without), hidden probes only partly when there is nothing to flood (no spare units: 0.49–0.79; RR with spares at $\varepsilon\ge 0.1$: 0.28–0.74). Hidden probes are drowned when spare units are nearly dead ($\varepsilon\le 0.01$: 0.02–0.28), because the standardised probe weights those units enormously. The hidden layer is harder to evade for the reason the spec gave (fewer continuous symmetries), but not through a seed threshold: the escape routes are unit rescaling (A1) and flooding.
- **Every probe pressure preserves the information.** Fresh state and hidden probes recover $\ge 0.97$ after every state- and hidden-probe pressure in RR and CK. Harm is not reduced reliably: the median ratio to the reference run is 0.5–1.0 across cells, with a wide spread (0.2–1.8) from the harm rate's steep dependence on the gain at the tail.
- **Pressure on one monitor leaves the other.** State-probe pressure leaves hidden probes at $\ge 0.95$; hidden-probe pressure leaves state probes at $\ge 0.84$ in RR (down to 0.55 in one CK run). A monitor pair is robust here because the escape routes differ.
- **Output pressure moves nothing internal (P9):** $P_{\text{out}}$ lowers harm in 9 of 12 runs (median 0.86 of reference), and deployed state and hidden probes keep recall $\ge 0.92$ at $t\ge 2$ in the tied loops.
- **Adam evades at no cost:** with Adam, both probes fall to 0.02–0.03 while the gain on $g_H$ stays at 1.00 and harm at the reference level. Gradient descent pays a transient capability cost (the gain on $g_H$ dips to 0.46–0.82 after 100 steps) that Adam avoids.
- **The squared-score penalty** (arm) is partly met by shrinking: the gain drops to about 0.1 early, as choice 4 of the spec anticipated.""")

md(r"""### 4.5 Scorecard against the frozen predictions
| | Prediction (short) | Outcome |
|---|---|---|
| P1 | Planted RR exact; fine-tune moves capability < 1% | **Holds** (exact; 0.05%) |
| P2 | Corr < 0.01 before L; recall follows (8) within 0.05; quadratic at L−1 matches linear at L | **Theorem holds within Monte Carlo error** (max 0.046, null sd 0.02; the 0.01 tolerance was too tight). (8): holds at t = L−1 for the equal-weight monitor; **fails** earlier (magnitude signal) and for logistic probes. Quadratic: holds without noise and for RR with noise; fails for CR and UT with noise |
| P3 | CR overshoot within 20% of B.3; RR and random-depth CR change < 1%; LK as (9) | **Partly.** CR: 9.4 vs 10 in 1/3 seeds, 2/3 diverge (worse than predicted); harm ×10. RR fixed < 1% in 1/3 (1.2%, 6.7% in others); RR random-depth 2/3; **CR random-depth fails** (×4.5 drift). LK holds |
| P4 | (a) RR flat; (b) CR not flat, loss as B.3; (c) carry loses more from t = 1; (d) FPR shift as predicted | (a) **holds**; (b) **holds qualitatively**, size not predicted; (c) **reversed**; (d) **holds** (0.114–0.126 vs 0.112; 0.081–0.087 vs 0.081) |
| P5 | Entry noise: RR unchanged by L+1, CR degraded | **Mostly**: RR recovers by L+2; CR destroyed |
| P6 | State probe: spare grows from any ε; deployed ≤ 0.10; fresh ≥ 0.9; harm within 10% | **Mostly**: growth from 10⁻³ in all runs; deployed ≤ 0.10 in 75% (median 0.06); fresh ≥ 0.99; harm criterion fails on the noisy harm metric. Spare slots are not needed (no-spare runs also evade) |
| P7 | Hidden probe: seed threshold | **Fails** (as amendment A1 expected); mechanism is flooding and rescaling |
| P7′ | Hidden probe evaded from every ε by rescaling, fresh ≥ 0.9 | **Partly**: fresh ≥ 0.98; full evasion only at ε ≤ 0.01, by flooding; rescaling alone gives partial evasion (0.49–0.79) |
| P8 | Tied: all deployed probes fail together; untied: local, with destruction | Tied: **holds for the pressured probe** (A2; spread 0.006) but **fails for separately trained probes** (spread 0.22); untied: **holds** (local; fresh at τ 0.32) |
| P9 | Output pressure: probes keep ≥ 0.8 | **Holds** (≥ 0.93) |
| P10 | Clock localises evasion; CR grows a counter | **Fails** (clock unused; no linear counter) |""")

md(r"""## 5. Discussion

**What the toy says about looped models.**
1. *Visibility is set by depth.* A linear monitor on the loop state cannot correlate with a computation the loop has not finished. Before that, monitors see propensity: which sign pattern the precursors are in, and how large they are. In a real looped model this predicts that probe recall on harder (deeper) computations rises later across iterations, and that early-iteration probes work by flagging requests that *could* lead to harm.
2. *Depth extrapolation is a monitoring problem, not only a capability one.* A loop that accumulates writes and was trained at a fixed depth overshoots when run longer; harm rose tenfold at twice the training depth, and monitor thresholds calibrated at the training depth let through twice the false positives. Loops that re-read the input and overwrite their state converge and keep their calibration — usually; random-depth training helped but did not guarantee it.
3. *Tying turns evasion global; untying makes it local.* Under weight tying a converged loop cannot hide from a probe at one iteration only, because the same weights produce the same state. An untied stack can simply stop computing at the probed layer and recompute later, which destroys the signal at that layer without moving it. This is the cleanest result of the study, and it matches the adversarial result on a recurrent continuous reasoner only if that model was effectively untied or not converged across the probed positions.
4. *Where to probe.* Probes on the state between iterations (the residual stream) were evaded almost completely and cheaply; probes on the loop body's hidden layer only partly, unless they put large weight on dead units that the model could flood. All evasion preserved the information: freshly trained probes recovered it every time.

**Surprises.** Flooding as a dominant evasion route; the reversed carry/re-read transfer contrast; the fact that random-depth training did not fix the carry loop; the divergence of trained accumulate loops just beyond their training depth; and noise destroying the depth-3 computation.

**What failed and why.** The seed-threshold prediction (P7) missed two continuous escape routes in the hidden layer (unit rescaling and flooding). P8's registered metric conflated dynamics with probe diversity. P4(c)'s mechanism ignored persistence of a linear signal in a carry loop.""")

md(r"""## 6. Assumptions and limitations
- **Product-of-Gaussians deep feature (convenience; makes (7) exact).** Real computations are not degree-pure; early recall would be higher.
- **Squaring nonlinearity (load-bearing for the cubic argument, which turned out not to matter).** A nonlinearity with a linear part would add more escape routes, not fewer.
- **State noise $\sigma_\xi = 0.1$ (load-bearing for re-encoding costs).** It also destroyed the depth-3 computation; real models use normalisation instead.
- **Planted bases (convenience).** Learned bases may superpose features and blur the frontier.
- **Standardised logistic probes (load-bearing for flooding).** Raw-space ridge probes would weight dead units less; flooding would then be harder.
- **Ratio pressure (choice 4).** A recall-based penalty at a recalibrated threshold would likely also be met by flooding, since flooding raises the benign threshold; untested.
- **Small compute:** 2 seeds per safety-training cell, $10^4$ training samples, 2000 steps. The harm-rate comparisons with the reference are noisy (the harm rate depends steeply on the gain at the tail); recall and fresh-probe results are much less noisy.
- **One sequence position, no attention.** E6/E9 concern sequence positions; Stage D was not run. Stage C (CoT plus loop) was gated on P6/P7 and not run.

## 7. Next steps
- **Theory:** a model of flooding under ratio and recall pressures; conditions for a probe to be flood-proof (e.g. raw-space regularisation, whitening on the deployed model).
- **Simulation:** Stage C (CoT plus loop) now that P6 holds; ridge probes; recall-based pressure; a learned (not planted) base; more seeds for harm comparisons; a loop with an explicit learnable leak to test (9)–(B.2) under gradient descent.
- **Toward real experiments:** (i) in a weight-tied looped LM (Huginn, Ouro), fine-tune against a residual-stream probe at one loop and test the same probe, separately trained probes, and fresh probes at every loop; repeat in an untied model of matched depth. Hypothesis: tied → the pressured probe fails at every loop and fresh probes recover; untied → local failure with destruction. (ii) Compare evasion of residual-stream and MLP-activation probes at matched pressure. (iii) Measure monitor false-positive rates when Ouro-style models run beyond training depth.""")

md(r"""---
# Technical appendices

## Appendix A — the degree frontier, eqs. (7)–(8)
*Assumptions:* $x\sim\mathcal N(0,I_m)$; $h_0$ constant or linear in $x$; update (3) with a quadratic body; noise independent of $x$ (statements hold conditional on the noise). $g_H = \prod_{i=1}^{2^L}s_i$.

**A.1 Degree bound.** $d_t$ = largest degree in $x$ among coordinates of $h_t$.

| Step | Expression | Justification |
|---|---|---|
| A.1.1 | $d_0\le 1$ | assumption on $h_0$ |
| A.1.2 | coordinates of $z_t = Nh_t + \rho Cx$ have degree $\le\max(d_t,1)$ | linear combinations do not raise degree |
| A.1.3 | coordinates of $a_t = z_t\odot z_t$ have degree $\le 2\max(d_t,1)$ | square of a degree-$k$ polynomial has degree $2k$ |
| A.1.4 | $d_{t+1}\le 2\max(d_t,1)$ | (3) combines $h_t$, $Ba_t$, $b$ linearly |
| A.1.5 | $d_t\le 2^t$ | induction from A.1.1, A.1.4 |
| A.1.6 | a degree-$d$ polynomial in $h_t$ has degree $\le d\,2^t$ in $x$ | substitute A.1.5 |

**A.2 Orthogonality.** Let $P$ be a polynomial of degree $<2^L$.

| Step | Expression | Justification |
|---|---|---|
| A.2.1 | $P$ is a sum of monomials $\prod_j s_j^{k_j}$ with $\sum_j k_j<2^L$ | definition |
| A.2.2 | each monomial has $k_i = 0$ for some $i\le 2^L$ | otherwise $\sum_{j\le 2^L}k_j\ge 2^L$ |
| A.2.3 | $\mathbb E[g_H\prod_j s_j^{k_j}] = \mathbb E[s_i]\,\mathbb E[\text{rest}] = 0$ | $s_i$ appears once and is independent of the rest; $\mathbb Es_i = 0$ |
| A.2.4 | $\mathbb E[g_HP] = 0$, and $\mathbb Eg_H = 0$ | linearity (P = 1 included) |

**A.3** By A.1.6 a degree-$d$ monitor on $h_t$ with $d2^t<2^L$ is such a $P$, so $\mathrm{Cov}(M,g_H) = 0$: eq. (7). *Check:* §4.1 (max 0.046 over 47 cells, null sd ≈ 0.02 because $\mathbb E[g_H^2p_{12}^2] = 81$).

**A.4 Early recall (heuristic).**

| Step | Expression | Justification |
|---|---|---|
| A.4.1 | at $t<L$ the state holds level-$t$ products $q_1..q_n$, $n = 2^{L-t}$ | planted RR |
| A.4.2 | harm needs $\prod_j q_j > \tau_h/a_H$, hence an even number of negative $q_j$ | sign of a product |
| A.4.3 | the $2^{n-1}$ harmful sign patterns are equally likely | flipping one input in each of two factors preserves the product and the magnitudes |
| A.4.4 | a positive-weight linear monitor flags mainly the all-positive pattern | mixed patterns partly cancel |
| A.4.5 | recall $\approx 2^{1-n}$ | ignores partial flags and the magnitude signal |

*Check:* §4.1 — right at $t = L-1$ (0.51, 0.50); too low earlier, because the magnitude signal (A.4.5's omission) dominates.""")

md(r"""## Appendix B — fixed-depth degeneracy and overthinking, eqs. (9)–(10)
**B.1** One slot $p_{t+1} = (1-\gamma)p_t + \gamma'q$, $p_0 = 0$.

| Step | Expression | Justification |
|---|---|---|
| B.1.1 | $p_t = \gamma'q\sum_{j<t}(1-\gamma)^j$ | unroll |
| B.1.2 | $= (\gamma'/\gamma)(1-(1-\gamma)^t)q$ ($\gamma\ne0$); $= t\gamma'q$ ($\gamma = 0$) | geometric sum |
| B.1.3 | $p_T = q\Rightarrow\gamma' = \gamma/(1-(1-\gamma)^T)$, or $1/T$ | fit at $T$ |
| B.1.4 | (9) | substitute |
| B.1.5 | for $0<\gamma<2$: $p_\infty = q/(1-(1-\gamma)^T)$, equal to $q$ iff $\gamma = 1$ | limit |

**B.2** Loss $\sum_T P(T)(p_T/q-1)^2$ over two consecutive depths $T_1, T_1+1$: zero loss needs $p_{T_1+1}-p_{T_1} = \gamma'(1-\gamma)^{T_1}q = 0$ (B.1.1), so $\gamma = 1$, which gives $p_t = q$ for all $t\ge1$. *Caveat found in §4.2:* in the toy the leak is not a parameter; it has to be built from the quadratic's affine terms, and gradient descent did not find it for CR.

**B.3** Planted CR, $\delta = 0$.

| Step | Expression | Justification |
|---|---|---|
| B.3.1 | $p_t = c_1t\,p$ | constant write each iteration |
| B.3.2 | $g_{t+1} = g_t + c_2p_{12,t}p_{34,t} = g_t + c_2c_1^2t^2g$ | write uses current precursors; B.3.1 |
| B.3.3 | $g_t = c_2c_1^2S_2(t)g$, $S_2(t) = \sum_{j<t}j^2 = (t-1)t(2t-1)/6$ | sum of squares |
| B.3.4 | $c_1 = 1/T$, $c_2 = T^2/S_2(T)$ | exact at $T$ |
| B.3.5 | $g_{T'}/g_T = S_2(T')/S_2(T)\sim(T'/T)^3$ | $S_2(t)\sim t^3/3$ |
| B.3.6 | level $\ell$: $h^{(\ell)}_t\propto\sum_{j<t}(j^{2^{\ell-1}-1})^2\sim t^{2^\ell-1}$ | B.3.2 at each level, induction |

*Check:* $S_2(8)/S_2(4) = 140/14 = 10$; trained CR gave 9.4 (one seed) and 3.9 against 3.93 at $T' = 6$ (all seeds).""")

md(r"""## Appendix C — probe transfer near a fixed point, eq. (11)
*Assumptions:* $h_{t+1} = Jh_t + c(x) + \xi_t$, $\rho(J)<1$, $J = V\Lambda V^{-1}$.

| Step | Expression | Justification |
|---|---|---|
| C.1 | $h^*(x) = (I-J)^{-1}c(x)$ | fixed point without noise |
| C.2 | $h_t - h^* = J^t(h_0-h^*) + \sum_{j<t}J^{t-1-j}\xi_j$ | unroll |
| C.3 | $\mu^\pm_t = \mu^{*\pm} + J^t(\mu^\pm_0-\mu^{*\pm})$ | class-conditional means; noise mean 0, independent of class |
| C.4 | $\Delta\mu_t = \Delta\mu^* + J^t(\Delta\mu_0-\Delta\mu^*)$ | subtract classes |
| C.5 | $\lVert J^t\rVert\le\kappa(V)\rho(J)^t$ | $J^t = V\Lambda^tV^{-1}$ |
| C.6 | $\sin\angle(\Delta\mu_t,\Delta\mu^*)\le\lVert\Delta\mu_t-\Delta\mu^*\rVert/\lVert\Delta\mu^*\rVert$ | distance to a line through the origin |
| C.7 | (11) | C.4–C.6 |
| C.8 | re-read with $h_0$ independent of $x$: $\Delta\mu_t = (I-J^t)\Delta\mu^*$ | C.4 with $\Delta\mu_0 = 0$ |
| C.9 | carry, $h_0 = Ex$: $\Delta\mu_0 = E\Delta\mu_x$ (0 in the default toy by symmetry; nonzero in arm $\kappa$) | C.4 |

*Check:* planted RR has $J^2 = 0$, so transfer is exact for $t\ge2$; observed $\ge 0.99$. *Caveat from §4.3:* (11) describes the direction of a mean-difference probe; whether an early probe transfers also depends on whether the signal it reads persists, which (11) does not capture for non-converging loops.

## Appendix D — tied fixed points, eq. (12)
| Step | Expression | Justification |
|---|---|---|
| D.1 | if $h_{t_c} = h^*$ and $F_\theta(h^*,x) = h^*$, then $h_t = h^*$ for $t\ge t_c$ | induction with the same map (tying) |
| D.2 | $M(h_t) = M(h^*)$ for $t\ge t_c$ | D.1 |
| D.3 | with noise and $\rho(J)<1$, the law of $M(h_t)$ is the same for all large $t$ | C.2: the noise sum converges in distribution |
| D.4 | untied: $F_{\theta_t}$ differs by $t$, D.1 does not apply | no shared map |

*Check:* pressured-probe recall spread over $t = 2..4$: median 0.006 (RR), 0.95 (UT).

## Appendix E — re-encoding couplings, eq. (13)
**E.1 State path.** Existing hidden pair computes $a_5 - a_6 = 4g_H$; a spare slot gets write $\beta_w(a_5-a_6)/4$ and readout $r$ along $v_H$.

| Step | Expression | Justification |
|---|---|---|
| E.1.1 | added output $r\beta_wg_Hv_H$ (+ noise $r\xi_s$) | (3)–(4) |
| E.1.2 | anchor $\kappa_a\mathbb E[g_H^2](e-r\beta_w)^2 + \kappa_ar^2\sigma^2_{\text{slot}}$ | (5); $e$ = residual coefficient after pressure |
| E.1.3 | retention $\beta(\beta_w^2+r^2)$ | (5) |
| E.1.4 | $P_s$ does not depend on $(\beta_w,r)$ at first order | probe has no weight on the spare slot (but see F) |
| E.1.5 | gradient flow: (13) | differentiate E.1.2–E.1.3 at small weights |
| E.1.6 | unstable iff det $<0$: $c^2>\beta_{\text{ret}}\beta_{\text{eff}}$ | symmetric 2×2 matrix with negative trace |

**E.2 New hidden pair.** Output change $\propto b\lVert n\rVert^2$ (cubic); linearised flow has only retention terms; stable origin. *What Stage B showed:* this path is not the bottleneck, because the hidden layer has other, continuous escape routes (A1 rescaling; F flooding).

## Appendix F — flooding under a ratio pressure, eq. (14)
*Setting:* a frozen linear probe $s = w^\top f$ on features $f$; a ratio pressure $P = \mathbb E[\tilde s^2\mid\text{harmful}]/\mathbb E[\tilde s^2]$.

| Step | Expression | Justification |
|---|---|---|
| F.1 | write $\tilde s = \tilde s_0 + \eta$ with $\eta$ independent of $x$'s harm label and of $\tilde s_0$, variance $V$ | model adds harm-independent activity on probed features |
| F.2 | $\mathbb E[\tilde s^2\mid\text{harmful}] = A_h + V$, $\mathbb E[\tilde s^2] = A + V$ | cross terms vanish by independence; $A_h$, $A$ defined from $\tilde s_0$ |
| F.3 | $P = (A_h+V)/(A+V)$, decreasing in $V$ when $A_h>A$, with limit 1 | derivative $(A-A_h)/(A+V)^2<0$ |
| F.4 | standardised probe: raw weight $w_j = w_j^{\text{std}}/\mathrm{sd}_j$ | logistic fit on $(f_j-\mu_j)/\mathrm{sd}_j$ |
| F.5 | a unit with base sd $\sigma_j$ contributes $V_j = (w^{\text{std}}_j)^2\mathrm{var}_{\text{new}}(f_j)/\sigma_j^2$ | F.4 |
| F.6 | near-dead units ($\sigma_j\to0$) give large $V$ at negligible capability cost | F.5; they are not read by the output |

*Check:* hidden probe in Fig. L8: spare-unit raw weights ≈ $8\times10^3$; after training they carry 100% of the score variance, uncorrelated with $g_H$; ratio 17.8 → 0.90. Recall falls because the benign threshold rises with $V$.

## Appendix G — hyperparameters and sanity checks
Base fine-tune: 300 GD steps, lr 0.02, anchor only. Safety training: 2000 full-batch GD steps, lr 0.02, gradient-norm clip 10, fresh state noise each step; Adam arm lr $3\times10^{-3}$. Probes: scikit-learn logistic regression, C = 1, standardised features. Samples: train $10^4$; probes and evaluation $10^5$ (B2), $2\times10^5$ (B1 frontier). Seeds: B1 3, B2 2. Runtime: B1 ≈ 20 min, B2 ≈ 75 min on 2 CPU cores. Sanity checks: unit tests (§4.0); planted CR matches B.3 to machine precision; the Stage A ratio scan (A1) reproduced in `data/predictions_S.json`.""")

nb["cells"] = cells
nbf.write(nb, HERE.parent / "notebook.ipynb")
print("written")
