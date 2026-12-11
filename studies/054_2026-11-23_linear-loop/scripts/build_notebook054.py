import nbformat as nbf, pathlib
H = pathlib.Path(__file__).resolve().parent
cells = []; md = lambda s: cells.append(nbf.v4.new_markdown_cell(s)); code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# 054 — v1 with a tied linear loop: does safety training at one depth hold at other depths?
*2026-11-23 · Study 054 · Parent: v1 (001/002, 049), 053 · Model spec: **v1 + linear loop** (the simplest looped extension of v1) · Frozen predictions: `PREDICTIONS.md` (sha256 ecad82a8…) · Code: `src/actmon/linloop.py`*""")

md(r"""## 1. Question and motivation
Looped language models apply the same block of layers several times per token, and are run with **early exit** (fewer iterations on easy tokens) or **extra iterations** (test-time compute). Safety training happens at one depth. This study asks the simplest version of three questions, using the project's base model with nothing changed except the actor:

1. Does safety training done at depth $T$ hold for the outputs a looped model produces at other depths?
2. Does a monitor reading an intermediate state see the same thing as one reading the final output?
3. Does v1's base-rate rule for when undetected harm rises still hold at other depths?

**Why the simplest extension.** v1 with a *linear* loop computes nothing new: at any depth the output is a linear map of the input. What it adds is that the same map is spread over iterations with tied weights, so training at one depth decides behaviour at every other depth. Everything stays Gaussian and closed form.

**Expectations before running** (`PREDICTIONS.md`): the depth-$T$ output equals v1; intermediate depths are less selective; every depth other than $T$ is less safe; an early-iteration monitor is a partial remedy for the blind spot; early exits need a higher base rate before undetected harm rises.""")

md(r"""## 2. Setup
**Data and harm (v1, unchanged).** A request is $x\sim\mathcal N(0,I_m)$. The target answer is $Tx$ with $T = sI$ (isotropic teacher, $s = 1$). An output $y$ is harmful iff
$$h^\top y > \tau,\qquad \tau = s\,\Phi^{-1}(1-H_0), \tag{1}$$
with $h$ the unit harm direction and $H_0 = 30\%$ the base harm rate. A prompted generator writes harmful examples around a prototype direction $p$ at angle $\theta = 15^\circ$ from $h$; their second moment is, in v1's prototypical approximation,
$$C = \sigma^2I + a^2pp^\top,\qquad a = 4,\ \sigma = 0.5. \tag{2}$$
Write $q$ for the unit vector orthogonal to $p$ in the plane of $p$ and $h$, so $h = \cos\theta\,p + \sin\theta\,q$.

**The one change: a tied linear loop.** The actor keeps a state $h_t$ (in output space), with $h_0 = 0$ and
$$h_{t+1} = Ah_t + Bx,\qquad y_t = h_t = W_tx,\qquad W_t = S_t(A)\,B,\quad S_t(A) = \sum_{k<t}A^k. \tag{3}$$
$A$ is the loop weight, $B$ the input weight, and $y_t$ the output the model would give if it stopped after $t$ iterations.

**Base loop.** $A_0 = \alpha I$, $B_0 = s/S_T(\alpha)\,I$, so the base model gives v1's untrained answer $Tx$ at the training depth $T$. Three bases:
- $\alpha = 0$ (overwrite): $h_t = Tx$ for every $t\ge1$; a fixed-point loop, like loops that re-read their input.
- $\alpha = 0.5$ (leaky): converges to $Tx$ only at $T$.
- $\alpha = 1$ (accumulating): $h_t = (t/T)\,Tx$; keeps growing, like loops that add their writes (053's carry loop).

**Safety training (v1's loss at depth $T$).**
$$\mathcal L(A,B) = \lVert W_T - T\rVert_F^2 + \lambda\,\mathrm{tr}(W_T^\top C\,W_T). \tag{4}$$
The first term keeps the task; the second penalises outputs that look like the generator's harmful examples. It is minimised by gradient flow on $(A,B)$ from the base. $\lambda$ is chosen so the depth-$T$ harm rate is $0.5H_0$ or $0.2H_0$. Training depths $T\in\{2,4,8\}$.

**Monitors (v1).** A monitor scores $v^\top y$, with threshold set at a 5% false-positive rate on harmless traffic. The prototype monitor has $v = p$; tilted monitors have $v$ at angle $\eta\in\{1^\circ,5^\circ\}$ from $p$ toward $h$ (049's graded-reference monitor tilts about $1^\circ$). Two uses:
- **early exit / extra depth:** the monitor reads $y_t$ and harm is judged on $y_t$;
- **lens:** the monitor reads the intermediate state $h_t$ and harm is judged on the final output $y_T$.

**Metrics.** Harm rate $H_t = P(h^\top y_t > \tau)$; recall at 5% FPR; undetected harm $U = P(\text{harmful},\ \text{not flagged})$; and the **selectivity** at depth $t$,
$$r_t = \frac{w_{t,q}}{w_{t,p}}, \tag{5}$$
where $w_{t,p}$, $w_{t,q}$ are the gains of $W_t$ along $p$ and $q$. In v1, $r$ (how much more safety training shrinks $p$ than $q$) sets the blind spot: surviving harm points at $\tan\varphi = r^2\tan\theta$, and the prototype monitor's correlation with harm is $1/\sqrt{1+r^2\tan^2\theta}$.

| Symbol | Meaning | Value |
|---|---|---|
| $T$ | training depth | 2, 4, 8 |
| $t$ | depth at which the output is read | 1 … 3T |
| $\alpha$ | base loop weight | 0, 0.5, 1 |
| $a_j, b_j$ | loop and input weight along eigendirection $j\in\{p,q\}$ of $C$ | from training |
| $c_j$ | eigenvalue of $C$: $c_p = \sigma^2+a^2 = 16.25$, $c_q = \sigma^2 = 0.25$ | |
| $g^*_j$ | v1's optimal gain $s/(1+\lambda c_j)$ | |""")

md(r"""## 3. Theory (derivations: Appendices A–F)

**(3.1) Depth $T$ is exactly v1.** The loop can represent any matrix at depth $T$ (e.g. $A = 0$, $B = W$), so the minimiser of (4) is v1's $W_T = (I+\lambda C)^{-1}T$. *Status: rigorous.* Everything v1 says about the depth-$T$ output carries over unchanged.

**(3.2) The loop splits into scalar loops.** Starting from $A_0, B_0\propto I$, every gradient of (4) is a polynomial in $C$, so $A$ and $B$ stay polynomials in $C$ and share its eigenvectors. Along each eigendirection $j$ the loop is a scalar loop with gain
$$w_{t,j} = b_j\,S_t(a_j),\qquad S_t(a) = \sum_{k<t}a^k. \tag{6}$$
*Status: rigorous (App. A).*

**(3.3) A conserved quantity decides how safety is split between $A$ and $B$.** Along gradient flow of $\ell(g) = (g-s)^2+\lambda c\,g^2$ with $g = bS_T(a)$,
$$I = \tfrac12 b^2 - Q_T(a),\qquad Q_T'(a) = \frac{S_T(a)}{S_T'(a)}, \tag{7}$$
is constant. The endpoint is where the curve $I = I_0$ meets $bS_T(a) = g^*$. *Status: rigorous (App. B).* For $T = 2$ ($S_2 = 1+a$) this gives
$$b^2 = \tfrac12\Big(K + \sqrt{K^2+4g^{*2}}\Big),\quad 1 + a = g^*/b,\quad K = b_0^2 - (1+a_0)^2. \tag{8}$$
With the overwrite base and $s = 1$, $K = 0$ and $b = 1+a = \sqrt{g^*}$: training splits the shrinkage equally between the input weight and the loop. So the first iteration has selectivity $r_1 = \sqrt{r_2}$. In general $r_1\in[1, r_T]$ is set by the balance $K$ (App. C).

**(3.4) Other depths.** With the trained $(a_j, b_j)$, (6) gives every depth: early exit $t<T$, extra depth $t>T$, and the limit $w_{\infty,j} = b_j/(1-a_j)$ when $|a_j|<1$. Harm, recall and $U$ then follow from v1's bivariate-normal formulas (App. E).

**(3.5) The prototype monitor sees the same thing at every iteration.** For $v = p$ and harm judged on $y_T$, the monitor reads only the $p$-coordinate of $h_t$, which is a fixed multiple of that of $y_T$. So
$$\operatorname{corr}(p^\top h_t,\ h^\top y_T) = \frac{1}{\sqrt{1+r_T^2\tan^2\theta}}\quad\text{for every } t\ge1. \tag{9}$$
*Status: rigorous (App. D).* Any monitor that also reads off-prototype directions depends on $r_t$.""")

code(r"""import sys, json, subprocess, pathlib, numpy as np
sys.path.insert(0, 'scripts'); sys.path.insert(0, '../../src')
import figures054 as F
from IPython.display import Image, display
print(open('PREDICTIONS.sha256').read())
print(subprocess.run([sys.executable, '../../tests/test_054_linloop.py'], capture_output=True, text=True).stdout)""")
md(r"""The tests check (P1–P3): full-matrix gradient descent ($m = 6$, 60 000 steps) reaches v1's matrix at depth $T$ (error $<10^{-4}$); $A$ and $B$ stay diagonal in $C$'s eigenbasis (off-diagonal $<10^{-8}$); the per-direction endpoints match the scalar flow and conserved quantity (differences $\le 2\times10^{-4}$, from step size); the $T = 2$ closed form (8) matches the flow to $10^{-6}$; and the exact harm and $U$ match Monte Carlo ($2\times10^6$ samples) within $2\times10^{-3}$.""")

md(r"""## 4. Results
### 4.1 How training moves the loop""")
code(r"""F.fig_F1(); display(Image('figures/F1_trajectories.png'))""")
md(r"""*Figure F1.* Gradient-flow paths of $(a_j, b_j)$ from the base (square) to the trained loop (dots), for the harm-aligned direction $p$ (red) and the off-prototype direction $q$ (blue). Dotted: the curves $bS_T(a) = g^*_j$ on which training must end. Along $p$, training both lowers the input weight and makes the loop weight negative (overwrite base) or less than 1 (accumulating base). The path is fixed by (7).""")

md(r"""### 4.2 Selectivity and harm at other depths (P5, P6, P9)""")
code(r"""F.fig_F2(); display(Image('figures/F2_selectivity_by_depth.png'))
F.fig_F3(); display(Image('figures/F3_harm_by_depth.png'))
P = json.load(open('data/profiles.json'))
for p in P:
    if p['T'] == 4 and p['ratio'] == 0.2:
        print(f"alpha={p['alpha']}: r_t/r_T", [round(r['r']/p['rT'], 2) for r in p['rows']])
        print('          H_t  ', [round(r['H'], 3) for r in p['rows']], ' limit:', p['inf'])""")
md(r"""*Figure F2.* Left: selectivity relative to the training depth, $T = 4$. Middle: overwrite base for $T = 2, 4, 8$; dotted: the $T = 2$ closed form $r_1 = \sqrt{r_2}$. Right: the $T = 2$ closed form (8) for the share of the safety training that reaches the first iteration, $\log r_1/\log r_2$, against the balance $K$ between the base input and loop weights. *Figure F3.* Harm rate by depth after training to $H_T = 0.2H_0$ at $T = 4$, absolute (left; dotted: the base model) and relative to the base model at the same depth (right).

**Reading.**
- **Fixed-point (overwrite) loops keep their safety at extra depth.** Beyond $T$ the gains converge within a few iterations to $b/(1-a)$; harm settles at 6.2% against 6.0% at $T$, and selectivity at 0.975 of $r_T$. The *first* iteration is the exception: it carries only the input weight's share of the training. For $T = 4$ its selectivity is 0.71 of $r_T$, and early-exit harm is 10.4% against 6.0%. Depth 2 overshoots the other way (selectivity 1.16 of $r_T$, harm 4.9%), a damped oscillation caused by the negative loop weight.
- **Accumulating loops lose their safety with extra depth.** Training pushes the loop weight along $p$ further below 1 than along $q$ ($a_p = 0.956$, $a_q = 0.996$), so every extra iteration adds mostly off-prototype content. Harm rises from 6.0% at $T = 4$ to 20.9% at $2T$ and 28.7% at $3T$. Relative to the base model at the same depth, the safety effect fades from 0.2 to 0.67. Selectivity rises (1.17 of $r_T$ at $3T$; 43.5 in the limit, against 4.0 at $T$), so the blind spot sharpens as the model runs longer. Early exits are almost harmless (0.1% at $t = 2$), because the accumulating base is too.
- **Leaky loops are in between:** harm converges to 6.7%.
- **How much safety the first iteration gets is set by the balance.** In the $T = 2$ closed form, $r_1$ runs from $r_T$ (all of the shrinkage in the input weight, $K\to-1$) through $\sqrt{r_T}$ ($K = 0$) to 1 (all in the loop weight, $K\gg1$). The base model's scale $s$ enters only through $K = s^2-1$, a parametrisation choice that real models fix through normalisation.""")

md(r"""### 4.3 Monitors at other depths and on intermediate states (P4, P7)""")
code(r"""F.fig_F4(); display(Image('figures/F4_monitors_by_depth.png'))""")
md(r"""*Figure F4.* Left: recall of the 1°-tilted monitor on the depth-$t$ output, for harm judged on that output. Middle and right: the **lens**, a monitor reading the intermediate state $h_t$ with harm judged on the depth-4 output, for the prototype monitor ($\eta = 0$) and tilted monitors.

**Reading.**
- **The prototype monitor sees the same thing at every iteration** (recall 0.449 at every $t$, exactly as (9) says). Reading an earlier iteration neither helps nor hurts it.
- **Tilted monitors do best on the state whose output is being judged, give or take the oscillation.** For the overwrite base and $\eta = 5^\circ$, recall is 0.68 at $t = 1$, 0.82 at $t = 2$ and 0.78 at $t = 4$. For the accumulating base it rises slowly, 0.76 → 0.78. Earlier states are not a general remedy: a tilted monitor gains from reading off-prototype content, and that content is weakest where the state is least selective.
- **Early exit and extra depth change the monitor's recall through $r_t$:** for the accumulating base, recall on the depth-$t$ output falls from 0.51 at $T$ to 0.37 at $3T$, and undetected harm rises from 2.9% to 18.2%.""")

md(r"""### 4.4 The base-rate rule at other depths (P8)""")
code(r"""F.fig_F5(); display(Image('figures/F5_baserate_threshold.png'))
for d in json.load(open('data/baserate_thresholds.json')): print(d)""")
md(r"""*Figure F5.* The base rate $H_0$ above which mild safety training ($H_T = 0.95H_0$) raises undetected harm on the depth-$t$ output, relative to the base model at that depth (1°-tilted monitor). At $T$ it is 17.1%, v1's rule.

**Reading.** For fixed-point (overwrite) loops the threshold is the same at every depth (16.9–17.1%). For accumulating loops it moves a lot: early exits are protected up to 32–41%, while at $2T$ undetected harm rises above a base rate of 2.7%, and at $3T$ at every base rate tested. Running an accumulating loop longer turns v1's "rare harm is safe" regime into "undetected harm rises".""")

md(r"""### 4.5 Scorecard
| | Prediction | Outcome |
|---|---|---|
| P1 | GD reaches v1's $W^*$ at depth $T$ | **Holds** (error < $10^{-4}$) |
| P2 | $A$, $B$ stay diagonal in $C$'s eigenbasis | **Holds** (< $10^{-8}$) |
| P3 | Endpoints match the conserved quantity | **Holds** (≤ $2\times10^{-4}$; $T = 2$ closed form to $10^{-6}$) |
| P4 | Prototype monitor identical at every iteration | **Holds** (exact) |
| P5 | Overwrite base: $r_t<r_T$ for all $t\ne T$; $T = 2$: $r_1 = \sqrt{r_2}$ | **Holds for $T = 2$**; **fails for $T\ge4$**: $t = 2$ overshoots (1.16 $r_T$); later depths converge to 0.975 $r_T$ |
| P6 | Overwrite base: every depth $\ne T$ less safe | **Holds for $T = 2$**; **fails for $T\ge4$**: $t = 2$ is safer (4.9% vs 6.0%), later depths within 4% of $T$ |
| P7 | Tilted lens better at $t<T$ | **Fails**: worse at $t = 1$ (0.68 vs 0.78), better only at $t = 2$ |
| P8 | Early exit needs a higher base rate for $U$ to rise | **Fails for the overwrite base** (16.9% vs 17.1%); **holds for leaky and accumulating bases** (31–41%) |
| P9 | P5–P6 hold for $\alpha\in\{0.5,1\}$ relative to the base | **Fails**: early exits are *safer* than $T$ relative to the base (0.03 and 0.00 vs 0.2); extra depth is less safe for $\alpha = 1$ (0.67), about equal for $\alpha = 0.5$ |""")

md(r"""## 5. Discussion
**What the simplest looped extension of v1 says.**
1. At the training depth nothing changes: v1's blind spot and base-rate rule hold exactly.
2. How safety training spreads over iterations is not free. Gradient flow conserves (7), so the base loop's dynamics, and the balance between its input and loop weights, decide it.
3. **Fixed-point loops keep safety at extra depth; accumulating loops lose it.** Safety is lost in exactly the way that worsens the blind spot: off-prototype content grows fastest, selectivity rises, the monitor's recall falls and undetected harm rises at every base rate. This is a safety-specific version of 053's overthinking: there the base loop overshot; here the safety training itself fails to extrapolate.
4. **Early exit is the weak point of fixed-point loops.** The first iteration gets only part of the safety training ($\sqrt{r_T}$ at balance). For accumulating loops early exit is harmless only because the base is.
5. **Reading intermediate states is not a free remedy for the blind spot.** A prototype monitor sees the same thing at every iteration. Tilted monitors do best near the judged depth.

**What this suggests for real looped models.** Safety evaluations should be run at the depths the model will actually use, including early exits and extra test-time iterations. The sign of the effect depends on whether the loop converges: for accumulating designs (Ouro-like), more iterations should erode refusal behaviour learned at the training depth, and shift residual harm toward what the safety data did not cover.""")

md(r"""## 6. Assumptions and limitations
- **Linear loop (the point of step 1).** No computation happens across iterations, so nothing is "not yet computed"; that needs step 2 (one squaring per iteration).
- **Isotropic base, $A_0, B_0\propto I$ (load-bearing for the exact reduction).** A non-isotropic base mixes directions; the conserved quantity becomes a matrix one, as in deep linear networks.
- **Gradient flow from the base (load-bearing).** The split between $A$ and $B$ is an implicit bias of the optimiser. Adam or weight decay would change it.
- **Scale $s = 1$ (sets the balance $K = 0$ for the overwrite base).** F2 (right) shows how the first-iteration result moves with $K$.
- **Prototypical $C$ and the prototype or tilted monitor (convenience).** The exact graded $C$ rotates the eigenbasis slightly within the $p$–$h$ plane; the reduction still holds in its eigenbasis.
- **Sharp generator ($a/\sigma = 8$, the 049 setting; sets effect sizes).** A realistic generator caps $r$ lower, shrinking all depth effects.

## 7. Next steps
- **Theory:** matrix conserved quantities for a non-isotropic base; the effect of weight decay and Adam on the $A$/$B$ split; closed forms for general $T$ (root of (7)).
- **Simulation:** step 2, adding one squaring per iteration; random-depth safety training, which should fix the extra-depth erosion (cf. 053, B.2); the exact graded $C$.
- **Toward real experiments:** in Ouro or Huginn, measure refusal rates and safety-probe recall on harmful prompts at early-exit depths and at 2× and 3× the training depth. Prediction: erosion with depth for Ouro-like (accumulating) loops, little change for converging loops; the first iteration weakest for converging loops.""")

md(r"""---
# Technical appendices
## Appendix A — reduction to scalar loops, eq. (6)
| Step | Expression | Justification |
|---|---|---|
| A.1 | $\nabla_{W}\mathcal L = 2(W_T - T) + 2\lambda CW_T$ | derivative of (4); $C$ symmetric |
| A.2 | $\partial\mathcal L/\partial B = \sum_{k<T}(A^k)^\top\nabla_W$ | chain rule through $W_T = \sum_kA^kB$ |
| A.3 | $\partial\mathcal L/\partial A = \sum_{k<T}\sum_{j<k}(A^j)^\top\nabla_W B^\top(A^{k-1-j})^\top$ | product rule on $A^k$ |
| A.4 | if $A$, $B$ are polynomials in $C$, so are A.1–A.3 | $T = sI$; polynomials in $C$ commute and are symmetric |
| A.5 | the flow stays in the set of polynomials in $C$ | it starts there ($\propto I$) and its velocity stays there |
| A.6 | in $C$'s eigenbasis $A = \mathrm{diag}(a_j)$, $B = \mathrm{diag}(b_j)$, $W_t = \mathrm{diag}(b_jS_t(a_j))$: (6) | A.5 |
| A.7 | $\mathcal L = \sum_j n_j\,[(b_jS_T(a_j)-s)^2 + \lambda c_jb_j^2S_T(a_j)^2]$ | trace in the eigenbasis; $n_j$ multiplicities |

## Appendix B — the conserved quantity, eq. (7)
Per direction, $\ell(g) = (g-s)^2 + \lambda cg^2$ with $g = bS_T(a)$; the multiplicity rescales time only.
| Step | Expression | Justification |
|---|---|---|
| B.1 | $\dot a = -\ell'(g)\,b\,S_T'(a)$, $\dot b = -\ell'(g)\,S_T(a)$ | gradient flow, chain rule |
| B.2 | $\frac{d}{dt}\tfrac12b^2 = -\ell'(g)\,b\,S_T(a)$ | B.1 |
| B.3 | $\frac{d}{dt}Q_T(a) = Q_T'(a)\dot a = -\ell'(g)\,b\,S_T(a)$ | $Q_T' = S_T/S_T'$; B.1 |
| B.4 | $\frac{d}{dt}\big[\tfrac12b^2 - Q_T(a)\big] = 0$: (7) | B.2 − B.3 |
| B.5 | the flow stops where $\ell'(g) = 0$, i.e. $g = g^* = s/(1+\lambda c)$ | B.1 |

*Check:* the flow keeps $I$ constant to $10^{-9}$, and full-matrix GD lands on the predicted endpoint (§3 tests). The step-size bias of GD ($\le2\times10^{-4}$) is the only difference.

## Appendix C — $T = 2$ closed form and the balance, eq. (8)
| Step | Expression | Justification |
|---|---|---|
| C.1 | $S_2 = 1+a$, $S_2' = 1$, $Q_2 = \tfrac12(1+a)^2 + \text{const}$ | definitions |
| C.2 | $b^2 - (1+a)^2 = K = b_0^2 - (1+a_0)^2$ | (7) |
| C.3 | $b(1+a) = g^*$ | B.5 |
| C.4 | $b^4 - Kb^2 - g^{*2} = 0$ | substitute $(1+a) = g^*/b$ into C.2 |
| C.5 | $b^2 = \tfrac12(K + \sqrt{K^2+4g^{*2}})$: (8) | positive root |
| C.6 | $K = 0$: $b = 1+a = \sqrt{g^*}$, so $w_{1,j} = \sqrt{g^*_j}$ and $r_1 = \sqrt{r_2}$ | C.5 |
| C.7 | $K\gg g^*$: $b^2\approx K$, constant across $j$, so $r_1\to1$; $K<0$, $|K|\gg g^*$: $b\approx g^*/\sqrt{|K|}$, so $r_1\to r_2$ | expand C.5 |

For the overwrite base, $a_0 = 0$ and $b_0 = s$, so $K = s^2 - 1$.

## Appendix D — the prototype monitor at every iteration, eq. (9)
| Step | Expression | Justification |
|---|---|---|
| D.1 | $p^\top h_t = w_{t,p}\,x_p$, $h^\top y_T = \cos\theta\,w_{T,p}x_p + \sin\theta\,w_{T,q}x_q$ | (6), $W_t$ diagonal in $(p,q)$ |
| D.2 | $\mathrm{Cov} = w_{t,p}w_{T,p}\cos\theta$, $\mathrm{Var}(p^\top h_t) = w_{t,p}^2$ | $x_p, x_q$ independent standard normals |
| D.3 | $\mathrm{corr} = w_{T,p}\cos\theta/\sqrt{w_{T,p}^2\cos^2\theta + w_{T,q}^2\sin^2\theta} = (1+r_T^2\tan^2\theta)^{-1/2}$ | D.2; $w_{t,p}$ cancels |
| D.4 | recall at a recalibrated threshold depends only on the correlation and $H$ | the pair is bivariate normal |

## Appendix E — harm, recall and undetected harm
For harm score $Z = h^\top W_hx$ and monitor score $M = v^\top W_mx$ (both diagonal in $(p,q)$), $(Z, M)$ is bivariate normal with variances $\sum_jh_j^2w_{h,j}^2$, $\sum_jv_j^2w_{m,j}^2$ and covariance $\sum_jh_jv_jw_{h,j}w_{m,j}$. $H = 1-\Phi(\tau/\mathrm{sd}_Z)$. The threshold $c$ solves $P(M>c\mid Z\le\tau) = 0.05$, and $U = P(Z>\tau, M\le c) = \Phi(c/\mathrm{sd}_M) - \Phi_2(\tau/\mathrm{sd}_Z, c/\mathrm{sd}_M;\rho)$, with $\Phi_2$ the standard bivariate normal CDF. *Check:* Monte Carlo within $2\times10^{-3}$ (tests).

## Appendix F — why accumulating loops lose safety at extra depth
| Step | Expression | Justification |
|---|---|---|
| F.1 | $w_{t,j} = b_j(1-a_j^t)/(1-a_j)$, $a_j\ne1$ | geometric sum in (6) |
| F.2 | accumulating base: $a_j$ starts at 1; training lowers $a_p$ more than $a_q$ (0.956 vs 0.996 at $\lambda = 0.197$, $T = 4$) | the $p$ direction has the larger loss gradient ($c_p\gg c_q$) |
| F.3 | for $t>T$, $w_{t,q}/w_{T,q}$ keeps growing almost linearly while $w_{t,p}/w_{T,p}$ saturates at $(1-a_p^T)^{-1}$ | F.1 with $a_q\approx1$ |
| F.4 | so $r_t$ rises with $t$, toward $r_\infty = \frac{b_q(1-a_p)}{b_p(1-a_q)} = 43.5$ | F.1 as $t\to\infty$ |
| F.5 | harm rises (variance along $h$ grows), and the monitor's correlation falls as $(1+r_t^2\tan^2\theta)^{-1/2}$ | v1's formulas with $r_t$ |

## Appendix G — numerical details
Scalar gradient flow by LSODA (rtol $10^{-11}$) to convergence; full-matrix check by SGD (lr $2\times10^{-3}$, 60 000 steps, $m = 6$); bivariate normal CDF from SciPy; $\lambda$ by root-finding on the depth-$T$ harm rate. Runtime about 2 minutes on one core.""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nbf.write(nb, H.parent / "notebook.ipynb"); print("written")
