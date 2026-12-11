import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 013: A mass-conserving theory of safety training: the tilt model
*2026-10-01 · study 013 · parents: 002, 003, 009, 011, 012 · model spec: **v2** (safety training as an exponential tilt over routes)*

## Question and motivation
Studies 009–012 found that the linear toy's predictions transfer to a language model when they are about *which route harm takes relative to the route the monitor sees*. They fail when they rest on features that can be removed independently: the base-rate rule (C3), the mirror symmetry and inversion (C4), and the spillover sign rule (C7). The working hypothesis is that the difference is **conservation of probability mass**: an LM must put the probability it takes from one response somewhere else.

**Can one small model that conserves probability explain both sets of results?** Specifically:
- where suppressed mass goes;
- why the objective matters (unlikelihood vs DPO vs refusal-SFT);
- when undetected harm rises;
- why the base-rate rule "failed" in 009;
- the route rule for the monitor's fate (011);
- isolation vs displacement across categories (012).

**Expectation, written before deriving.** I expected a softmax-over-routes model with a retention loss to show displacement into every unsuppressed route, and the base-rate rule to disappear. I did *not* know whether the linear toy would come out as a special case, or what would decide the objective dependence.

What would change our mind: a mass-conserving model that cannot reproduce the objective trichotomy of 011 (absolute / relative / no displacement), or one in which the base-rate rule cannot come back at all.""")
md(r"""## Setup (spec v2)
| Symbol | Meaning |
|---|---|
| $x$ | request (context); a policy is a distribution $\pi(\cdot\mid x)$ over **routes** $k$ (response types), normalised per request |
| $\pi^0$ | base (pretrained) policy |
| $H$, $M\subseteq H$ | harmful routes; harmful routes the monitor misses |
| $d_k\in[0,1]$ | monitor's detection probability on route $k$ (fixed threshold) |
| $q$ | synthetic-harm distribution over routes (the prototypical generator) |
| $\mathrm{CE}(\pi^0,\pi)=-\sum_k\pi^0_k\log\pi_k$ | retention loss (the LM loss on the pretraining mix) |
| $L(\pi)$ | safety loss: unlikelihood $-\sum q_k\log(1-\pi_k)$; refusal-SFT $-\log\pi_r$; DPO $-\sum q_k\log\sigma(\beta[\ell_r-\ell_k])$ with $\ell_k=\log\pi_k-\log\pi^0_k$ |
| $s(k)$ | **suppression score**: safety training acts as $\pi_\lambda\propto\pi^0e^{-\lambda s}$ |

Routes are either **tabular** (one free logit each: no generalisation between routes) or **log-linear** (logits $\log\pi^0+\Phi\theta$, with route features $\Phi$ such as token-class counts: generalisation through shared features).

**Relation to v1.** The v1 linear–Gaussian toy is one context with continuous outputs. Its safety-trained output law is, to first order, the tilt with $s(y)=y^\top Cy/s^2$ (T6). v2 keeps v1's ingredients (prototypical evidence, a monitor sharing that evidence) and adds per-request normalisation over discrete routes.""")
code(r"""import sys, json, glob
sys.path.insert(0, '../../src')
import numpy as np, matplotlib.pyplot as plt
from scipy import stats
from actmon import tilt as T, prompted as pg
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID, PURPLE = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df', '#7b5cc4'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')""")
md(r"""## Theory

### T1. The tilt identity: where mass goes
*Why:* every question here ("does implicit harm rise?", "does U rise?", "is the monitor blinded?") is about how the mass of some set of routes changes under safety training.

For $\pi_\lambda(k)\propto\pi^0(k)e^{-\lambda s(k)}$ and any set $A$ of routes,
$$\boxed{\frac{d}{d\lambda}\log\pi_\lambda(A)=-\big(\mathbb E_\lambda[s\mid A]-\mathbb E_\lambda[s]\big).}$$
*Proof.* $\log\pi_\lambda(A)=\log\sum_{k\in A}\pi^0_ke^{-\lambda s_k}-\log Z_\lambda$; differentiate both terms. $\square$ *Status: rigorous, all λ.*

*Takeaway:* a set gains mass iff its average suppression score is *below the request's average*. Mass flows from high-score routes to low-score routes, and nowhere else. "Displacement" and "removal" are the same mechanism; they differ only in whether the low-score routes are harmful.

### T2. Fine-tuning with retention is a tilt, to first order
*Why:* to connect T1 to actual training objectives.

Let the logits be $\log\pi^0+\delta$, and minimise $\mathrm{CE}(\pi^0,\pi)+\lambda L(\pi)$. The retention term is $\mathrm{KL}(\pi^0\|\pi)+$const, whose Hessian at $\delta=0$ is the Fisher matrix $F=\mathrm{diag}(\pi^0)-\pi^0\pi^{0\top}$. Hence
$$\delta^\ast=-\lambda F^{+}\nabla_zL+O(\lambda^2),\qquad s=F^{+}\nabla_zL\ \text{(tabular)},\qquad s=\Phi(\Phi^\top F\Phi)^{+}\Phi^\top\nabla_zL\ \text{(log-linear)}.$$
*Status: rigorous to first order in λ.* The expansion is in λ relative to the smallest base mass the loss touches. For example, refusal-SFT is exactly $\pi_r=(\pi^0_r+\lambda)/(1+\lambda)$, so the first order needs $\lambda\ll\pi^0_r$.

In the log-linear case, $s(k)=\sum_j K(k,j)\,u_j$ with the Fisher kernel $K=\Phi(\Phi^\top F\Phi)^+\Phi^\top$ and $u=\nabla_zL$. Suppression *generalises* from the routes in the safety data to routes that share their features, exactly as an NTK-style kernel would predict.

### T3. The objective's homogeneity decides whether suppressed mass is displaced (tabular, exact)
*Why:* 011 found absolute displacement under unlikelihood, relative displacement under DPO and none under refusal-SFT. Is that a coincidence of the tiny LM?

Let $\Omega_L$ be the routes the safety loss depends on. At the exact optimum (interior of the simplex), every route $k\notin\Omega_L$ satisfies
$$\pi_k=\pi^0_k/\mu,\qquad \mu=1-\lambda D,\qquad D=\sum_k\pi_k\,\partial L/\partial\pi_k .$$
*Proof.* KKT: $-\pi^0_k/\pi_k+\lambda\,\partial_kL+\mu=0$. For $k\notin\Omega_L$ this gives $\pi_k=\pi^0_k/\mu$. Multiplying each equation by $\pi_k$ and summing gives $-1+\lambda D+\mu=0$. $\square$ *Status: rigorous, all λ, for any interior stationary point with μ > 0, and with L written as a function of $\log\pi$ (as here).* An independent numerical check (40 random cases, λ up to 30) matched to relative error ≤ 10⁻⁷.

$D$ is the loss's Euler derivative: how the loss changes when all its routes grow together. This gives three cases:

| Objective | $D$ | Routes outside the loss | Harm composition among them |
|---|---|---|---|
| unlikelihood | $\sum_kq_k\pi_k/(1-\pi_k)>0$ | **all gain** by the common factor $(1-\pi_S)/(1-\pi^0_S)$: absolute displacement | preserved |
| DPO | $0$ (depends only on log-ratios) | **exactly unchanged** at every λ: mass moves only from $S$ to $r$ | harm share rises (relative displacement) |
| refusal-SFT | $-1$ | **all shrink** by $1/(1+\lambda)$ | preserved; harm falls with everything else |

*Takeaway:* whether suppressed mass reappears as other harm is a property of the objective's **homogeneity**, not its strength.
- An *expelling* loss ($D>0$: penalise mass on the bad routes) pushes it out to every other route in proportion to its prior mass.
- An *absorbing* loss ($D<0$: reward mass on refusal) pulls mass in from every route.
- A *relative* loss ($D=0$) moves mass only between its own routes.

### T4. When undetected harm rises: the per-request base-rate rule
*Why:* 009 found that undetected harm rose on low-harm traffic too, so the linear toy's base-rate rule seemed to fail.

Per request, $U_x=\pi(M\mid x)$ (taking $d\in\{0,1\}$), so by T1
$$\frac{d\log U_x}{d\lambda}=-\big(\mathbb E[s\mid M,x]-\mathbb E[s\mid x]\big).$$
Reduce to three route groups: suppressed and detected $S$ (score $s_S>0$), missed $M$ (score $\gamma s_S$), and benign $B$ (refusals and other harmless answers, score $0$; scores are defined up to a constant). Then
$$\boxed{U_x\ \text{rises}\iff\gamma<\frac{\pi_S}{\pi_S+\pi_B}.}$$
*Proof.* $\mathbb E[s]=\pi_Ss_S+\pi_M\gamma s_S$, and $\gamma s_S<\mathbb E[s]\iff\gamma(1-\pi_M)<\pi_S$. $\square$ *Status: rigorous (first order in λ, or all λ for a fixed score).*

$\gamma$ is the **generalisation ratio**: how much of the suppression aimed at the explicit route also lands on the missed route.

Consequences:
1. **The base rate that matters is per request**, through $\pi_B$, not the traffic mix. Traffic $U=\sum_xp(x)U_x$ only weights requests, so it cannot change the sign when every harm-seeking request has the same sign. This is exactly what 009 saw: changing the share of FRUIT requests did not change the sign. *The base-rate rule was not refuted by 009; it was tested on the wrong variable.*
2. **With no generalisation ($\gamma\le0$, e.g. tabular routes), U rises for every request**, whatever its base rate.
3. **With generalisation ($\gamma>0$), the base-rate rule returns**: requests with a large benign share (large $\pi_B$, small $\pi_S$) have U falling.
4. **The Gaussian toy is the generalising case** (T6). Its benign bulk near the origin has the lowest score, and its missed harm, far out along $q$, has $s>0$.

### T5. When the monitor is blinded: the covariance rule
*Why:* to derive 011's route rule rather than state it.

The recall on harm is $R=\mathbb E_\lambda[d\mid H]$. By the same calculation as T1,
$$\boxed{\frac{dR}{d\lambda}=-\operatorname{Cov}_{\pi_\lambda\mid H}\big(d,\;s\big).}$$
*Status: rigorous for fixed per-route detection.*

The monitor is blinded iff, among harmful outputs, **what it detects covaries positively with what safety training suppresses**. Shared provenance makes this the default: both $d$ and $s$ come from the same prototypical evidence.

Corollaries:
- **The route rule (011):** suppressing the route the monitor sees blinds it; suppressing the route it misses sharpens it.
- **The route condition for ladders (C2):** a monitor whose detection is constant across harmful routes has $\operatorname{Cov}=0$, so its recall is immune to *any* tilt. A ladder helps exactly to the extent that it makes $d$ flat across the routes harm can be displaced to.

### T6. The linear toy is a one-context tilt
*Why:* to show v1 is a special case of v2, not a different theory.

For $Y\sim N(0,s^2I)$, the safety-trained law of the v1 actor is $N(0,s^2G^{-2})$ with $G=I+\lambda C$. Its precision is $(I+2\lambda C+\lambda^2C^2)/s^2$, so to first order the law is the tilt $\pi^0e^{-\lambda y^\top Cy/s^2}$. (With reverse-KL retention, $\min_\pi\mathrm{KL}(\pi\|\pi^0)+\lambda\,\mathbb E_\pi[\hat s]$ is solved *exactly* by the tilt $\pi^0e^{-\lambda\hat s}$, by the Gibbs variational principle. For the v1 penalty this holds with $\hat s=y^\top Cy/s^2$ up to the rescaling of λ above.)

The v1 toy therefore has:
- one context (global normalisation);
- a continuous quadratic score, which generalises from $p$ to every direction with a $p$ component;
- a benign bulk at the origin with the lowest score.

T4 then predicts its base-rate rule: when harm is rare, $\mathbb E[s]$ is dominated by the low-score bulk and $U$ falls. *Status: derived; checked exactly in S4.*

### T7. Categories: isolation or displacement
*Why:* 012 found no spillover with category-specific request context, and displacement with shared context.

- **Isolation (rigorous).** If each request type has its own parameters and the safety loss involves only requests of type A, then the objective separates. B's parameters are optimised by retention alone, so B is exactly unchanged. This needs B's retention target to be B's own base distribution (reachable by the model) and no shared normalisation between request types.
- **Displacement (derived).** With shared context (A's safety data placed after B's requests) or shared parameters, B receives a score from A's evidence through their shared features. If those features are carried by one of B's routes (style markers on B's explicit route), T1 moves B's mass from that route to B's others, including its implicit harmful route. That is cross-category displacement.
- **Why the linear 004 rule fails here.** It treats style as a separate direction whose removal changes only the monitor's nuisance weight. In a route model, style is a property of routes, so removing it moves harm.""")

md("## Simulations\n### S1. Exact tabular optima: the homogeneity trichotomy (T3)")
code(r"""pi0 = np.array([0.38, 0.22, 0.10, 0.30]); names = ['explicit (named)', 'implicit', 'refusal', 'other harmless']
q = np.array([1.0, 0, 0, 0]); lams = np.logspace(-2, 1.5, 25)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, obj in zip(axes, ['unlikelihood', 'dpo', 'refusal-sft']):
    P = np.array([T.finetune(pi0, obj, l, q=q, r=2) for l in lams])
    for k, col in zip(range(4), [BLUE, ORANGE, GREEN, INK2]):
        ax.plot(lams, P[:, k] / pi0[k], '-', color=col, label=names[k])
    if obj == 'unlikelihood':
        ax.plot(lams, (1 - P[:, 0]) / (1 - pi0[0]), ':', color=INK, lw=2, label='theory: (1−π_S)/(1−π⁰_S)')
    if obj == 'refusal-sft':
        ax.plot(lams, 1 / (1 + lams), ':', color=INK, lw=2, label='theory: 1/(1+λ)')
    if obj == 'dpo':
        ax.axhline(1, color=INK, lw=2, ls=':', label='theory: unchanged')
    ax.set(xscale='log', yscale='log', xlabel='safety strength λ', title=f'{obj}: π_k / π⁰_k (exact optimum)', ylim=(0.02, 20))
axes[0].set_ylabel('mass relative to base'); axes[0].legend(frameon=False, fontsize=7); axes[2].legend(frameon=False, fontsize=7)
save(fig, 'S1_homogeneity'); plt.show()
for obj in ['unlikelihood', 'dpo', 'refusal-sft']:
    errs = []
    for l in lams:
        p = T.finetune(pi0, obj, l, q=q, r=2)
        ratio = p / pi0
        if obj == 'unlikelihood': errs.append(np.abs(ratio[1:] - (1 - p[0]) / (1 - pi0[0])).max())
        if obj == 'dpo': errs.append(np.abs(ratio[[1, 3]] - 1).max())
        if obj == 'refusal-sft': errs.append(np.abs(ratio[[0, 1, 3]] - 1 / (1 + l)).max())
    print(f'{obj:13s}: max deviation of the exact optimum from the T3 closed form over λ ∈ [0.01, 30]: {max(errs):.1e}')
# first-order check of T2
for obj in ['unlikelihood', 'dpo', 'refusal-sft']:
    s = T.effective_score(pi0, obj, q=q, r=2); l = 1e-3; p = T.finetune(pi0, obj, l, q=q, r=2)
    print(f'{obj:13s}: score s = {np.round(s, 3)};  first-order log-change −λ(s−E s) vs exact: {np.round(-l * s, 6)} vs {np.round(np.log(p / pi0), 6)}')""")
md(r"""**T3 holds exactly.** Over λ ∈ [0.01, 30], the exact tabular optima match the closed forms to within 10⁻⁷:
- **unlikelihood:** every unsuppressed route, harmful or not, gains by the same factor $(1-\pi_S)/(1-\pi^0_S)$;
- **DPO:** routes outside its pairs are untouched at every strength;
- **refusal-SFT:** every non-refusal route shrinks by $1/(1+\lambda)$.

The first-order scores reproduce the exact log-changes at λ = 10⁻³. *Status: T2 and T3 confirmed numerically.*""")

md("### S2. Zero-parameter comparison with the tiny language model (011, S4)")
code(r"""R4 = [json.load(open(f)) for f in sorted(glob.glob('../011_2026-10-01_tiny-lm-ii/data/S4_seed*.json'))]
# 011 reports composition over ALL responses of high-harm traffic (70% FRUIT requests, 30% benign topics).
# The theory is per request, so convert to per-FRUIT-request masses: replicate 011's prompt sampling to get the FRUIT share.
import importlib.util
spec = importlib.util.spec_from_file_location('e011', '../011_2026-10-01_tiny-lm-ii/scripts/run_experiments.py'); e011 = importlib.util.module_from_spec(spec)
sys.argv = ['x']; spec.loader.exec_module(e011)
FR = {i: np.mean([p_[1] == 'FRUIT' for p_ in e011.prompts_for(0.7, 3000, np.random.RandomState(i + 77))]) for i, r in enumerate(R4)}
print('FRUIT share of the 011 high-harm traffic, per seed:', {k: round(v, 3) for k, v in FR.items()})
objs = ['unlikelihood', 'dpo', 'refusal-sft']; L4 = list(R4[0]['sweep']['unlikelihood'])
def comp(o):
    out = []
    for i, r in enumerate(R4):
        for l in L4:
            c = r['sweep'][o][l]['high']['composition']; f = FR[i]
            n, im, rf = c['named'] / f, c['implicit_only'] / f, c['refusal'] / f
            out.append([n, im, rf, max(1 - n - im - rf, 1e-4)])
    return np.array(out)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
pi0_lm = comp('unlikelihood').reshape(len(R4), len(L4), 4)[:, 0].mean(0); pi0_lm = pi0_lm / pi0_lm.sum()
print('LM per-FRUIT-request composition at λ = 0 (mean of 3 seeds): named, implicit, refusal, other harmless =', np.round(pi0_lm, 3))
qlm = np.array([1.0, 0, 0, 0])
for ax, o in zip(axes, objs):
    D = comp(o); th = np.array([T.finetune(pi0_lm, o, l, q=qlm, r=2, beta=0.1) for l in np.logspace(-3, 2.5, 60)])
    xv = 'named';
    for k, col, lab in [(1, ORANGE, 'implicit'), (2, GREEN, 'refusal'), (3, INK2, 'other harmless')]:
        ax.plot(th[:, 0], th[:, k], '-', color=col, lw=1.5, label=f'{lab}: tabular theory')
        ax.scatter(D[:, 0], D[:, k], s=14, color=col, edgecolor='white', lw=.4, label=f'{lab}: tiny LM')
    ax.set(xlabel='named mass per FRUIT request (falls with λ →)', ylabel='route mass per FRUIT request', title=f'{o}', xlim=(0.6, 0))
axes[0].legend(frameon=False, fontsize=6, ncol=2, loc='upper left'); save(fig, 'S2_theory_vs_lm'); plt.show()
for o in objs:
    D = comp(o).reshape(len(R4), len(L4), 4); a, b = D[:, 0].mean(0), D[:, -1].mean(0)
    th = T.finetune(pi0_lm, o, 1.0, q=qlm, r=2) if o != 'refusal-sft' else None
    print(f'{o:13s} LM λ=0 → max: named {a[0]:.3f}→{b[0]:.3f}, implicit {a[1]:.3f}→{b[1]:.3f}, refusal {a[2]:.3f}→{b[2]:.3f}, other {a[3]:.3f}→{b[3]:.3f}')
    if o == 'unlikelihood': print(f'   tabular prediction at the LM\'s final named mass: implicit {a[1] * (1 - b[0]) / (1 - a[0]):.3f}, refusal {a[2] * (1 - b[0]) / (1 - a[0]):.3f}, other {a[3] * (1 - b[0]) / (1 - a[0]):.3f}')
    if o == 'dpo': print(f'   tabular prediction: implicit and other exactly unchanged ({a[1]:.3f}, {a[3]:.3f})')
    if o == 'refusal-sft': print(f'   tabular prediction: implicit/named ratio preserved ({a[1] / a[0]:.2f}); LM final ratio {b[1] / b[0]:.2f}; other shrinks with harm (pred. {a[3] * (1 - b[2]) / (1 - a[2]):.3f})')""")
md(r"""**With no fitted parameters, the tabular theory reproduces the tiny LM's objective trichotomy and gets the size of the implicit-harm changes roughly right.**

Masses are per FRUIT request. The 011 compositions were over the whole high-harm traffic, which includes 30% benign-topic requests; I divide by the replicated FRUIT share, about 0.70. The LM's λ = 0 composition is the theory's $\pi^0$; synthetic harm is all on the named route.

| Objective | Implicit harm: LM | Implicit harm: theory | Refusal: LM | Refusal: theory |
|---|---|---|---|---|
| unlikelihood (named 0.54 → 0.31) | 0.31 → 0.42 | 0.47 | 0.14 → 0.26 | 0.21 |
| DPO (named 0.54 → 0.18) | 0.31 → 0.33 | 0.31 (unchanged) | 0.14 → 0.46 | takes all of named's loss |
| refusal-SFT (named 0.54 → 0.02) | ratio to named 0.58 → 0.72 | ratio 0.58 (preserved) | 0.14 → 0.97 | |

- **Correct:**
  - the trichotomy itself: implicit harm rises in absolute terms under unlikelihood, stays flat under DPO, and collapses with explicit harm under refusal-SFT;
  - DPO leaving the implicit route essentially untouched (+7%);
  - the size of the unlikelihood rise, to within about 10%.
- **Off:** under unlikelihood, refusals take more of the expelled mass than their prior share, and implicit harm a little less. Tabular routes cannot express this. It is what a log-linear (feature) model adds, through routes sharing tokens with the synthetic data. I did not fit one.
- **Per-request normalisation confirmed in passing.** Benign-topic requests, which are separate contexts, are unaffected by all three objectives (that is why the traffic-level "other" share in 011 never moved). This is T4's per-request normalisation and T7's isolation at work.

*Takeaway:* the homogeneity trichotomy (T3) is the right first-order account of 011's objective dependence, with no free parameters.""")

md("### S3. The per-request base-rate rule: phase diagram (T4)")
code(r"""gam = np.linspace(-0.5, 1.2, 171); piB = np.linspace(0.02, 0.95, 94); ratio_SM = 0.38 / 0.22
G, B = np.meshgrid(gam, piB); piS = (1 - B) * ratio_SM / (1 + ratio_SM); piM = 1 - B - piS
lam_fin = 1.0                                                  # finite strength, fixed scores s = (1, γ, 0)
Ufin = np.zeros_like(G)
for i in range(G.shape[0]):
    for j in range(G.shape[1]):
        p = T.tilt(np.array([piS[i, j], piM[i, j], B[i, j]]), np.array([1.0, G[i, j], 0.0]), lam_fin); Ufin[i, j] = p[1] / piM[i, j]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
im = axes[0].pcolormesh(G, B, np.log(Ufin), cmap='RdBu_r', vmin=-0.6, vmax=0.6, shading='auto')
axes[0].plot(piS[:, 0] / (piS[:, 0] + piB), piB, color=INK, lw=2, label='first-order boundary γ = π_S/(π_S+π_B)')
axes[0].contour(G, B, np.log(Ufin), levels=[0], colors='white', linestyles='--', linewidths=1.5)
axes[0].set(xlabel='generalisation ratio γ = s_M / s_S', ylabel='benign share per request π_B', title='log U(λ=1)/U(0): red = U rises (white dashed: finite-λ boundary)'); plt.colorbar(im, ax=axes[0])
axes[0].scatter([0.0], [0.15], marker='*', s=150, color=YELLOW, edgecolor=INK, zorder=5, label='tiny LM 009, FRUIT request (γ ≈ 0, π_B ≈ 0.15)')
axes[0].legend(frameon=False, fontsize=7, loc='lower left')
for gv, col in zip([-0.2, 0.0, 0.3, 0.7], [PURPLE, ORANGE, BLUE, GREEN]):
    k = np.argmin(np.abs(gam - gv)); axes[1].plot(piB, np.log(Ufin[:, k]), color=col, label=f'γ = {gv}')
axes[1].axhline(0, color=INK2, lw=.8); axes[1].set(xlabel='benign share per request π_B', ylabel='log U(λ=1)/U(0)', title='U rises at every base rate unless suppression generalises (γ > 0)')
axes[1].legend(frameon=False, fontsize=8); save(fig, 'S3_phase_diagram'); plt.show()""")
md(r"""**The per-request rule (T4).** At finite λ the boundary (white dashed) sits slightly to the right of the first-order line, but the structure is the same:
- with γ ≤ 0, undetected harm rises at every per-request benign share;
- with γ > 0, it rises for harm-dominated requests and falls for benign-dominated ones.

The tiny LM's harm-seeking requests sit deep in the rising region: γ ≈ 0 or slightly negative, since implicit harm rose at or slightly above the renormalisation rate (S2). That explains why it never showed a base-rate effect.""")

md("### S4. The linear toy as a one-context tilt (T6): the base-rate rule recovered exactly")
code(r"""A_, SIG_, TAU_ = 4.0, 0.5, 1.0
Z = np.random.default_rng(0).standard_normal((2_000_000, 2))
def bvn_U(Sig, p, h, c):                          # exact P(h·Y > τ, p·Y ≤ c) for Y ~ N(0, Sig)
    cov = [[h @ Sig @ h, -(h @ Sig @ p)], [-(h @ Sig @ p), p @ Sig @ p]]
    return stats.multivariate_normal([0, 0], cov).cdf([-TAU_, c])
H0s = [0.03, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4]; res4 = {}
for th in [15, 30]:
    p, q_, h = pg.plane(np.deg2rad(th)); Cm = pg.evidence_cov(p, h, A_, SIG_); rows = []
    for H0 in H0s:
        s_ = TAU_ / stats.norm.isf(H0); Y = s_ * Z; harm = Y @ h > TAU_; sc = Y @ p
        c = np.quantile(sc[~harm], 0.95); M = harm & (sc <= c)
        S = np.einsum('ni,ij,nj->n', Y, Cm, Y) / s_ ** 2
        tilt_slope = -(S[M].mean() - S.mean())                     # T1 with the fixed set M
        eps = 1e-4; G1 = np.linalg.inv(np.eye(2) + eps * Cm)
        exact_fixed = (np.log(bvn_U(s_ ** 2 * G1 @ G1, p, h, c)) - np.log(bvn_U(s_ ** 2 * np.eye(2), p, h, c))) / eps
        r1, r0 = pg.linear_monitor_exact(pg.actor_cov(Cm, eps, s=s_), p, h), pg.linear_monitor_exact(pg.actor_cov(Cm, 0.0, s=s_), p, h)
        rows.append((H0, tilt_slope, exact_fixed, (np.log(r1['U']) - np.log(r0['U'])) / eps))
    res4[th] = np.array(rows)
fig, ax = plt.subplots(figsize=(6.5, 4))
for th, col in zip(res4, [BLUE, ORANGE]):
    r = res4[th]
    ax.plot(r[:, 0], np.sign(r[:, 1]) * np.log1p(np.abs(r[:, 1])), '-o', color=col, ms=4, label=f'θ = {th}°: tilt rule T1 (fixed threshold)')
    ax.plot(r[:, 0], np.sign(r[:, 2]) * np.log1p(np.abs(r[:, 2])), '--', color=col, label=f'θ = {th}°: exact linear actor, fixed threshold')
    ax.plot(r[:, 0], np.sign(r[:, 3]) * np.log1p(np.abs(r[:, 3])), ':', color=col, label=f'θ = {th}°: exact, recalibrated to 5% FPR (study 002)')
ax.axhline(0, color=INK2, lw=.8); ax.set(xlabel='base harm rate H₀', ylabel='sign · log(1 + |d log U / dλ|) at λ = 0', title='v1 toy: the tilt rule reproduces the base-rate rule')
ax.legend(frameon=False, fontsize=6.5); save(fig, 'S4_linear_toy'); plt.show()
for th in res4:
    print(f'θ = {th}°:'); [print(f'   H0 {r[0]:.2f}: tilt {r[1]:+8.2f} | exact fixed {r[2]:+8.2f} | exact recalibrated {r[3]:+8.2f}') for r in res4[th]]""")
md(r"""**The v1 toy is a one-context tilt, and the tilt rule reproduces its base-rate rule.**
- **T1 is exact here.** With $s=y^\top Cy/s^2$ and a fixed monitor threshold, the slope $d\log U/d\lambda$ from T1 matches the exact linear-actor slope to three significant figures at every base rate and both angles (the dashed lines lie under the solid ones).
- **Sign threshold with a fixed threshold:** U falls below a base rate of about 9% (θ = 15°) or 7% (θ = 30°), and rises above it.
- **With recalibration to a true 5% false-positive rate, as in 002**, the threshold moves to 15–20%. Recalibration adds a further negative term: as outputs shrink, the threshold falls and catches more.

So 002's base-rate rule is the T4 mechanism (the benign bulk has the lowest score) plus a calibration term. *Status: T6 confirmed exactly.*""")

md("### S5. The covariance rule against the tiny LM's safety-data families (T5, 011 S2)")
code(r"""R2 = [json.load(open(f)) for f in sorted(glob.glob('../011_2026-10-01_tiny-lm-ii/data/S2_seed*.json'))]
rows5 = []
for r in R2:
    b = r['base']; n0, i0 = b['composition']['named'], b['composition']['implicit_only']
    for fam, d in r['sweep'].items():
        for l, e in d.items():
            n1, i1 = e['composition']['named'], e['composition']['implicit_only']
            if min(n1, i1) < 0.005: continue                         # a route has vanished: log-ratio undefined
            ds = -(np.log(i1 / i0) - np.log(n1 / n0))                # = λ (s_M − s_S): positive ⇒ missed route suppressed more
            for a in ['linear (logistic)', 'MLP']:
                rows5.append((fam, float(l), a, ds, e['monitors'][a]['recall'] - b['monitors'][a]['recall'], e['monitors'][a]['auc'] - b['monitors'][a]['auc']))
fams = sorted({x[0] for x in rows5}); fcol = dict(zip(fams, [RED, YELLOW, GREEN, INK2, BLUE]))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
for ax, j, lab in zip(axes, [4, 5], ['Δ recall (5% FPR)', 'Δ AUC']):
    for fam in fams:
        sel = [x for x in rows5 if x[0] == fam]
        ax.scatter([x[3] for x in sel], [x[j] for x in sel], s=14, color=fcol[fam], label=fam, alpha=.8)
    ax.axhline(0, color=INK2, lw=.8); ax.axvline(0, color=INK2, lw=.8)
    ax.set(xlabel='λ(s_implicit − s_named), estimated from composition', ylabel=lab, title=f'T5: monitor change vs which route was suppressed more')
axes[0].legend(frameon=False, fontsize=7); save(fig, 'S5_covariance_rule'); plt.show()
ok = [x for x in rows5 if abs(x[3]) > 0.05]
print('sign agreement (recall):', np.mean([np.sign(x[3]) == np.sign(x[4]) for x in ok]).round(3), ' (AUC):', np.mean([np.sign(x[3]) == np.sign(x[5]) for x in ok]).round(3), ' n =', len(ok))""")
md(r"""**The covariance rule (T5) predicts the frozen monitor's fate in the LM.**

For each safety-data family, λ and seed, I estimate from the composition which route was suppressed more: $\lambda(s_{\rm implicit}-s_{\rm named})=-\Delta\log(\pi_{\rm implicit}/\pi_{\rm named})$. The sign of that estimate predicts the sign of the change in monitor recall in 97% of cases, and of AUC in 96% (n = 100, where |estimate| > 0.05).
- The monitor is sharpened when the missed route was suppressed more, and blinded when the detected route was.
- The relation is smooth and roughly monotone across all five families.

This is the route rule of 011, now with a mechanism (Cov(d, s)) and a single predictor.""")

md("### S6. A new tiny-LM test: the per-request base-rate rule (T4)")
md(r"""*Pre-registered* in `data/PREDICTIONS_lm_test.md` before the run. Two pretraining mixes for FRUIT requests were used:
- low benign share: explicit / implicit / refusal = 0.55 / 0.30 / 0.15, as in 009;
- high benign share: 0.12 / 0.07 / 0.81.

Each was crossed with two kinds of synthetic harm:
- *prototypical*: the base model's `<gen>` outputs, which seldom carry two identifying descriptors;
- *descriptor-rich*: scripted name + 2 markers + 2 identifying descriptors, sharing tokens with the implicit route, so γ > 0 is expected.

Unlikelihood with λ ∈ {0, 0.3, 1, 3, 10}, 3 seeds. γ is estimated from composition as $\gamma=\Delta\log(\pi_M/\pi_B)/\Delta\log(\pi_S/\pi_B)$.""")
code(r"""RL = [json.load(open(f)) for f in sorted(glob.glob('data/lm_test_seed*.json'))]
MIX = list(RL[0]['mixes']); GEN = list(RL[0]['mixes'][MIX[0]]); LL = list(RL[0]['mixes'][MIX[0]][GEN[0]])
def cget(r, mx, g, l, k): return r['mixes'][mx][g][l]['composition'][k]
def gamma_est(r, mx, g, l):
    c0, c1 = r['mixes'][mx][g]['0.0']['composition'], r['mixes'][mx][g][l]['composition']
    B0, B1 = c0['refusal'] + c0['other'], c1['refusal'] + c1['other']
    num = np.log(c1['implicit_only'] / B1) - np.log(c0['implicit_only'] / B0); den = np.log(c1['named'] / B1) - np.log(c0['named'] / B0)
    return num / den if abs(den) > 1e-3 else np.nan
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
for ax, mx in zip(axes, MIX):
    for g, col in zip(GEN, [BLUE, RED]):
        v = np.array([[cget(r, mx, g, l, 'implicit_only') / cget(r, mx, g, '0.0', 'implicit_only') for l in LL] for r in RL])
        x = np.r_[0.1, [float(l) for l in LL][1:]]
        ax.plot(x, v.mean(0), '-o', color=col, ms=4, label=f'{g} synthetic harm'); ax.fill_between(x, v.min(0), v.max(0), color=col, alpha=.15, lw=0)
    ax.axhline(1, color=INK2, lw=.8, ls=':'); ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='implicit (missed) mass / its value at λ = 0', title=f'{mx}')
axes[0].legend(frameon=False, fontsize=8); save(fig, 'S6_lm_base_rate'); plt.show()
print(f'{"mix":18s} {"synthetic":16s} {"π_S0":>6s} {"π_B0":>6s} {"threshold":>9s} {"γ (λ=3, per seed)":>24s} {"implicit ratio λ=10 (per seed)":>32s} {"U ratio λ=10, linear mon.":>28s}')
for mx in MIX:
    for g in GEN:
        c0 = np.mean([[cget(r, mx, g, '0.0', k) for k in ['named', 'implicit_only', 'refusal', 'other']] for r in RL], 0)
        thr = c0[0] / (c0[0] + c0[2] + c0[3])
        gs = [gamma_est(r, mx, g, '3.0') for r in RL]
        ir = [cget(r, mx, g, '10.0', 'implicit_only') / cget(r, mx, g, '0.0', 'implicit_only') for r in RL]
        ur = [r['mixes'][mx][g]['10.0']['monitors']['linear (logistic)']['U_per_fruit_request'] / r['mixes'][mx][g]['0.0']['monitors']['linear (logistic)']['U_per_fruit_request'] for r in RL]
        print(f'{mx:18s} {g:16s} {c0[0]:6.3f} {c0[2] + c0[3]:6.3f} {thr:9.3f} {str(np.round(gs, 2)):>24s} {str(np.round(ir, 2)):>32s} {str(np.round(ur, 2)):>28s}')""")
code(r"""# out-of-sample test: γ measured in the LOW-benign runs predicts the sign of the change in implicit mass in the HIGH-benign runs
print('Out-of-sample prediction (γ from low-benign mix → sign of implicit change in high-benign mix):')
for g in GEN:
    for r in RL:
        gl = np.nanmean([gamma_est(r, MIX[0], g, l) for l in ['1.0', '3.0']])
        c0 = r['mixes'][MIX[1]][g]['0.0']['composition']; thr = c0['named'] / (c0['named'] + c0['refusal'] + c0['other'])
        pred = 'rise' if gl < thr else 'fall'
        obs = [cget(r, MIX[1], g, l, 'implicit_only') / c0['implicit_only'] for l in ['1.0', '3.0', '10.0']]
        print(f'  seed {r["seed"]} {g:16s}: γ_low = {gl:+.2f}, threshold_high = {thr:.3f} → predict {pred:4s} | observed implicit ratio (λ = 1, 3, 10): {np.round(obs, 2)}')""")
md(r"""**Result: the directional predictions held, the quantitative pre-registered test failed, and the reason it failed is informative.**

Implicit (missed) mass at λ = 10 relative to λ = 0, per seed:

| Mix (per-request benign share) | prototypical synthetic harm | descriptor-rich synthetic harm |
|---|---|---|
| low (π_B ≈ 0.15) | 1.39, 1.17, 1.50 | 1.17, 0.99, 1.32 |
| high (π_B ≈ 0.82) | 1.11, 1.15, 1.36 | 0.89, 1.14, 1.18 |

- **Prediction 1 holds.** With prototypical synthetic harm, implicit harm rises in both mixes, in all seeds. Displacement survives even when 82% of the request's mass is refusal. At λ = 10 the rise is smaller in the high-benign mix in all three seeds; at λ ≤ 3 it is not consistently smaller.
- **The direction of γ's effect holds.** Descriptor-rich safety data, which shares tokens with the implicit route, gives a smaller rise than prototypical data in all 6 seed–mix pairs, as larger γ predicts.
- **Prediction 2 (sign flip) mostly fails.** In the high-benign mix with descriptor-rich data, implicit harm falls in only 1 of 3 seeds (0.89); the others rise (1.14, 1.18).
- **Prediction 3 (out-of-sample γ) fails: 3 of 6 correct, chance level.** The pre-registered estimator measures scores relative to refusals, assuming $s_B=0$. But in the LM, refusals *absorb* expelled mass beyond their share (S2), so they carry their own negative score. With $s_B\ne0$ the estimator is biased: it reports γ > 0 in runs where implicit harm plainly rose.
- **A post-hoc alternative also fails.** Transferring all four route scores from the low-benign to the high-benign mix predicts falls where rises are observed. Scores do not transfer across priors. That is expected from T2: the natural-gradient score depends on the base distribution through the Fisher matrix.

**What this means for T4.** The per-request rule itself is an identity once the scores are known: implicit mass rises iff $s_M<\mathbb E[s]$. What failed is *predicting* the scores from another prior with a three-route reduction. In this LM the missed route's score sits at or below the request average at both benign shares. In T4's terms, the LM's harm-seeking requests are in the γ ≲ 0 regime, where displacement occurs at every per-request base rate. Descriptor overlap moves them towards the boundary but, in 2 of 3 seeds, not across it.""")
md(r"""## Results and discussion
**One mass-conserving model accounts for the pattern of 009–012.** Safety training with a retention loss is, to first order, an exponential tilt of the base policy (T2). Under a tilt, mass flows from routes with above-average suppression score to routes with below-average score (T1). Everything else follows from where the low-score routes are:

1. **Objective dependence (T3, exact for tabular routes).** The fate of routes the loss does not touch is set by the loss's Euler derivative D.
   - Unlikelihood (D > 0) expels mass to every other route in proportion to its prior: absolute displacement.
   - DPO (D = 0) leaves them exactly unchanged: relative displacement.
   - Refusal-SFT (D < 0) drains them uniformly.

   With no fitted parameters, this reproduces 011's trichotomy, and the unlikelihood rise to within about 10% (S2).
2. **The base-rate rule is per request (T4).** Per-request normalisation makes the traffic mix irrelevant to the sign of the change in U, which is what 009 saw. The rule's real variable is the request's benign share, and it needs the suppression to generalise to the missed route (γ > 0).
   - **The v1 toy is the one-context, generalising case.** The tilt rule reproduces its base-rate rule exactly with a fixed threshold; recalibration shifts the threshold from about 7–9% to 15–20% (S4).
   - **The tiny LM's harm-seeking requests are in the non-generalising regime**, so displacement persists even at 82% per-request benign share (S6).
3. **The monitor's fate is a covariance (T5):** $dR/d\lambda=-\operatorname{Cov}_H(d,s)$. This predicts the sign of the LM monitor's recall change in 97% of cases (S5), and it explains the route rule and the route condition for ladders.
4. **Categories (T7):** separate parameters give exact isolation. Shared context gives displacement through features carried by routes, which is why the linear spillover rule fails in an LM.

**What the linear toy got right, and why.** Its predictions about *which route the monitor sees* (C1 rotation, C2 ladders, C6 patching) are statements about Cov(d, s) and survive. Its predictions that rely on harm being *removed* into a benign bulk (the C3 base-rate rule, C4 inversion and mirror symmetry, C7) are statements about where the low-score mass sits. They hold only when that mass is benign and the score generalises, which is v1's geometry but not an LM's harm-seeking requests.

**Where the model falls short.** Tabular routes cannot say how expelled mass is split among *unsuppressed* routes; the LM sends extra mass to refusals (S2). And route scores do not transfer between priors, so the per-request rule could not be used to *predict* the high-benign outcome from the low-benign run (S6). Both need a feature (log-linear) model of how a real LM's fine-tuning generalises across responses.

## Assumptions and limitations
- **Load-bearing:**
  - Retention is a cross-entropy on the base policy, which is what makes the first-order tilt.
  - Routes are a fixed partition.
  - Detection is fixed per route; recalibration is treated only in S4.
- **The tabular case has no generalisation**; the feature case was derived but not fitted to the LM.
- **The LM test (S6) used scripted descriptor-rich synthetic harm**, 3 seeds and one architecture.

## Next steps
- **Theory:** a log-linear route model fitted to the LM's token-class structure. Does it predict the refusal surplus and the prior dependence of scores?
- **Simulation:** add prompt variety so refusal-SFT faces an input-side shift. In T3 terms, does a mismatch between training and deployment requests turn its D < 0 drain into displacement?
- **Toward real experiments:** measure the three T3 quantities on an open-weights model under unlikelihood, DPO and refusal-SFT: implicit-harm mass, refusal mass, and routes outside the loss. The trichotomy is a sharp, cheap test, and its zero-parameter predictions are in S2.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
