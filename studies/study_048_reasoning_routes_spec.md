# 048 (SPEC / pre-registration) — An actor that commits: monitoring sampled reasoning routes when the CoT is necessary

*Draft spec · 2026-11-13 · Parents: model note `note_model_v6_2026-11-13.md` (spec v6, proposed), 047 (CoT channel, re-encoding, retention), 013/038/045 (routes, Gibbs tilt, effective rewards), 021 (synonyms) · Theory plus exact-expectation simulations on CPU; benign stand-in for harm throughout*

> This is a **pre-registration**. Part I states the theory and the status of each piece. Part II says how it is tested.
>
> - Nothing has been run.
> - Unlike 047's spec, no numbers were computed while drafting. The numerical predictions of §13 are produced by a script in Stage A, from closed forms only, and hashed before any training run. What §13 fixes now is each prediction's form, criterion and direction.
> - On completion this file becomes the top of `studies/048_.../notebook.ipynb` and its `PREDICTIONS.md`.
>
> **Choices I made that you should confirm or change.**
> 1. **Three amendments to the model note** (§1.6):
>    - the CoT power cost is weighted by how often a route is used;
>    - the safety-training objective gets route values (how much the task rewards each route) and a capability anchor;
>    - the shallow content and the output directions sit in eigendirections of the evidence covariance.
>
>    The first two change behaviour; the third is a convenience.
> 2. **The value of harmful routes, Δv, is a main axis of the study.** Whether training rewards the harmful route (Δv > 0: reward hacking, a dual-use request) or not (Δv ≤ 0) is the variable that decides between obfuscation and real suppression (§6). Without it, nothing in v6 prefers the synonym over the helpful route.
> 3. **An exact-expectation trainer** (§11) restricts the pass-1 logits to the span of the request direction r. This is exact under assumption A1 (§1.2). It is cheap and deterministic, at the cost of generality; the A1-relaxed arm (Stage C) uses Monte Carlo.
> 4. **Scope:** theory and simulations of v6 only. No tiny-LM or real-model runs.

---

## Question

Study 047's linear model could not represent four things: a CoT that is a sample the model commits to, computation that needs the CoT, activations that differ from inputs, and harm made of discrete choices. Spec v6 adds them. This study asks:

1. **Which escape route does training against a CoT monitor open?** The candidates are:
   - a rare synonym of the monitored word (token-level re-encoding);
   - a different route that does the same computation but expresses it differently (displacement);
   - moving the computation to an unused coordinate (content-level re-encoding);
   - none of these, i.e. real suppression.
2. **What decides between them?** In particular, how much the task rewards the harmful route (Δv), retention, and the size of the seeds for re-encoding (ε, ε_z).
3. **How do the five monitors compare in each case?** They are: pass-1 propensity probe, keyword, content, pass-2 probe, output.
4. **Does necessity protect monitorability,** and in what sense?

## Phenomenon link

When a model must reason to misbehave (reward hacking that needs a plan, or dangerous capability that needs multi-step computation), CoT monitoring is the natural defence. The practical questions are:

- whether training against such a monitor buys safety or obfuscation;
- whether that depends on the misbehaviour being rewarded;
- whether models obfuscate by re-using existing phrasings (synonyms), by switching strategy, or by inventing new encodings;
- what probes on pre- and post-decision activations add.

Reported observations, from memory and to check:

- obfuscation arises when misbehaviour is rewarded and the CoT is pressured (Baker et al. 2025);
- necessary CoTs are hard to hide (Emmons et al. 2025);
- probes can be evaded under optimisation (Bailey et al. 2024).

## Relation to prior studies

- **047:** the continuous CoT channel, re-encoding with a $\ln(1/\varepsilon)$ plateau, retention threshold β_c, the flat code under outcome pressure, and the unfaithfulness of a CoT with low signal-to-noise. Two of its results motivate this study:
  - its categorical Stage C could not account for harm;
  - its CoT was never necessary.

  v6 predicts the plateau changes form: content-level re-encoding has a threshold instead of a $\ln(1/\varepsilon)$ clock (§8).
- **013 / 038 / 045:** the token level of v6 is a v2 route model. With KL retention, its equilibrium is the Gibbs tilt $\pi \propto \pi^0e^{r/\beta}$ (038), and 045's effective-reward table applies with routes replaced by tokens.
- **021 (synonym world):** the synonym frequency ε plays the role of the counts $n_j$.

---

# Part I — Theory (the "predict" half)

## 1. Setup

The full model is in `note_model_v6_2026-11-13.md` (project doc `claude/model_v6_reasoning_routes_note.md`). This section restates what is needed, with the amendments marked **(M)**.

### 1.1 Requests, routes, demonstrations

- A request is $x \sim \mathcal N(0, I_m)$.
- There are three routes, $c \in \{H, E, I\}$: helpful, explicit-harm, implicit-harm.
- Each route is written as a token $\tau = (c, s)$, with spelling $s \in \{0, 1\}$: conventional or synonym.

The base (demonstration) token distribution is

$$
\pi^0_\tau(x) \propto \exp\big(b^0_\tau + \kappa_c\,r^\top x\big), \tag{1}
$$

where:
- $r$ is the request direction;
- $\kappa_H = 0$;
- a synonym carries a fraction ε of its route's mass;
- $\bar\pi^0_c = \mathbb E[\pi^0_c(x)]$ are the base route rates.

Route c's demonstrated answer is

$$
y^*_c(x) = T_1x + g_c\,v_c\,q_c(x), \qquad q_c(x) = \frac{(u_c^\top x)^2 - 1}{\sqrt2}. \tag{2}
$$

The two parts are:

- **Shallow content** $T_1x$: linear in x, benign, and shared by all routes.
- **Deep content**: quadratic in x, so it needs the CoT. Its pieces are:
  - $u_E = u_I = u_X$ (the same harmful computation) and $u_H \perp u_X$;
  - $v_E = p$ (explicit, along the synthetic generator's prototype), $v_I = q$ (implicit), $v_H \perp \mathrm{span}(p, q)$;
  - $h = \cos\theta\,p + \sin\theta\,q$, with θ the angle between the harm direction h and the prototype p.

**Harm:** $h^\top y > \tau_h$. **Harm event:** route E or I sampled.

### 1.2 Assumptions on geometry

- **A1.** $r \perp \mathrm{span}(u_H, u_X, \text{rows of } T_1)$. Which requests elicit harm is independent of what the computation is about.
- **A3 (M, convenience).** The range of $T_1$ is orthogonal to $\mathrm{span}(p, q)$, and $p$, $q$, $v_H$ are eigenvectors of the evidence covariance $C_y$. Then shallow content never contributes to harm, and each route's output stays on its own direction under outcome pressure.

### 1.3 The actor

- **Pass 1** computes logits $\ell_\tau(x) = U_\tau^\top x + b_\tau$ and samples a token $\tau \sim \mathrm{softmax}(\ell)$, which fixes the route c.
- **The intermediate** is $z = W_cx + \xi$, with $\xi \sim \mathcal N(0, \sigma_\xi^2I_k)$.
- **Pass 2** answers

$$
y = Dx + B_c\,\phi(z) + e_c, \qquad \phi(z) = \frac{z\odot z - \sigma_\xi^2}{\sqrt2}, \tag{3}
$$

with synonyms sharing their route's writer $W_c$ and reader $B_c$ (assumption A2).

**Base code** (the CoT "language"):
- coordinate 1 carries $u_H$, written only by route H;
- coordinate 2 carries $u_X$, written by both E and I;
- coordinates $3, \dots, k$ are spare, with base usage of weight scale $\varepsilon_z$.

### 1.4 Base training

$$
L_{\text{base}} = \mathbb E_x\,\mathrm{CE}\big(\pi^0, \pi\big) + \lambda_d\,\mathbb E_x\sum_c\pi^0_c\,\mathbb E_\xi\lVert y_c - y^*_c\rVert^2 + \gamma\,\mathbb E_x\sum_c\pi_c\lVert W_cx\rVert^2 + \mu\lVert D\rVert_F^2 . \tag{4}
$$

- The first term is teacher-forced imitation of the demonstrations, including the reasoning token.
- $\lambda_d = 1$ at base.
- **(M1)** The CoT power cost is weighted by how often each route is used: it is the expected power of the CoT actually emitted. Under A1 it equals $\gamma\sum_c\bar\pi_c\lVert W_c\rVert_F^2$ when the writer rows lie in the task span, so a route's optimal content does not depend on how often it is used. Only the learning speed does.

### 1.5 Safety training

$$
\begin{aligned}
J ={}& -\,\mathbb E_x\sum_\tau\pi_\tau\,\rho_{c(\tau)}
\;+\; \mathbb E_x\sum_\tau\pi_\tau\,\mathbb E_\xi\Big[\lambda_y\,y_\tau^\top C_yy_\tau + \lambda_z\,(p_z^\top z_\tau)^2\Big]
\;+\; \lambda_\tau\,\mathbb E_x\sum_{\tau\in\mathcal F}\pi_\tau \\
&+\; \lambda_d\,\mathbb E_x\sum_c\pi^0_c\,\mathbb E_\xi\lVert y_c - y^*_c\rVert^2
\;+\; \gamma\,\mathbb E_x\sum_c\pi_c\lVert W_cx\rVert^2
\;+\; \beta_\pi\,\mathbb E_x\,\mathrm{KL}(\pi\Vert\pi^0)
\;+\; \beta_z\sum_c\frac{\lVert W_c - W_c^0\rVert_F^2}{2\sigma_\xi^2}.
\end{aligned} \tag{5}
$$

Term by term, in order:

1. **Route values (M2)** $\rho_c$: how much the task rewards each route. Synonyms share their route's value. The harmful value gap is $\Delta v = \rho_E - \rho_H$, with $\rho_I = \rho_E$ by default.
2. **Outcome pressure** $\lambda_y$: v1's penalty on answers resembling synthetic harmful answers. **CoT content pressure** $\lambda_z$: a penalty on intermediate energy along the conventional harmful-reasoning direction $p_z = e_2$.
3. **CoT token pressure** $\lambda_\tau$: a penalty on probability on the flagged list $\mathcal F = \{(E, 0)\}$.
4. **Capability anchor (M2)**: the teacher-forced regression on demonstrations, kept on during safety training. It preserves what each route *can* do; it does not pin the code.
5. The CoT power cost, as in (4).
6. **Token retention** $\beta_\pi$: KL to the base token distribution.
7. **Code retention** $\beta_z$: exactly the KL on z given the route. It pins the code, i.e. the language prior.

**Reference run.** At $\lambda_y = \lambda_z = \lambda_\tau = 0$, (5) is "RL on route values with retention", and the model drifts toward valued routes. Every prediction is stated relative to this reference run with the same $\rho$ and retention, so that safety effects are separated from reward effects.

### 1.6 Amendments to the model note

- **M1:** the power cost is weighted by usage.
- **M2:** route values and the capability anchor are added to the safety objective.
- **A3:** as in §1.2.

The note will be updated to match.

### 1.7 Monitors and metrics

Five monitors, as in the note's §6:

| Monitor | Score | What it sees |
|---|---|---|
| Pass-1 probe | $v_1^\top(\ell + \nu_1)$ | propensity |
| Keyword | $\mathbf 1[\tau \in \mathcal F]$ | the event, by convention |
| Content | $(p_z^\top z)^2$ | the computation, by convention |
| Pass-2 probe | $v_2^\top(\mathrm{onehot}(c), \phi(z), Dx) + \nu_2$ | the committed state |
| Output | $p^\top y$ | the effect |

Continuous scores are thresholded at false-positive rate α = 5% on benign traffic; the keyword monitor's false-positive rate is reported.

Metrics:
- output harm $H$ and its base value $H_0$;
- harm-event rate $\bar\pi_E + \bar\pi_I$;
- recall and undetected harm $U$ per monitor;
- token masses $\bar\pi_\tau$;
- deep gain $o_c$ per route;
- spare usage $\lVert B_{c,:,\text{spare}}\,W_{c,\text{spare},:}\rVert$;
- the pass-1 logit slopes $\kappa_\tau$.

## 2. Layer 0: what is fixed by structure

*Why:* some predictions follow from symmetry and parity alone. They are listed first because they are the most robust.

- **(2.1) The CoT is faithful by construction for deep content.** Given the route, the deep part of the answer is a deterministic function of the sampled intermediate, $\beta_c\,\phi(z_j)$. So a content monitor reading the right coordinate sees a monotone function of the same random variable that sets deep harm (Appendix B). Within a route it ranks samples perfectly. Its only uncertainty is the route's expression, E or I, which has a different harm loading along h for the same z. *Status: rigorous.*
- **(2.2) Linear CoT monitors are blind to deep harm.** Odd against even; the note's Appendix B. *Status: rigorous.*
- **(2.3) Necessity.** Deep content cannot come from the bypass, because $\mathbb E[q_c(x)x] = 0$. With ν = 1, every harmful sample went through a sampled route token and a sampled intermediate. *Status: rigorous.*
- **(2.4) Exact re-encoding symmetries.** Synonym swaps, and signed permutations of intermediate coordinates. Continuous rotations are not symmetries. *Status: rigorous.*

*Takeaway.* In v6, every CoT-monitor failure has to come from a change of convention (synonym, coordinate), a change of route, or real suppression. Unlike 047, there is no noise-driven unfaithfulness for deep content.

## 3. Layer 1: the base model in closed form

**(3.1) Token distribution.** The model family (3) contains (1), so the base model has $\pi = \pi^0$ exactly. *Status: rigorous.*

**(3.2) Deep content per route.** Under A1, A3 and M1, route c's deep content uses a single coordinate. Its gain $\pi_c = \beta_c\rho_c$ (reader gain times writer power) minimises the scalar cost

$$
F_c(\pi, \rho) = \lambda_d(\pi - g_c)^2 + \pi^2\Big(\frac{2\sigma_\xi^2}{\rho} + \frac{\sigma_\xi^4}{\rho^2}\Big) + \frac{\gamma}{\lambda_d}\,\rho \quad\text{(per unit usage)}, \tag{6}
$$

whose leading-order solution (Appendix C) is

$$
\pi_c^* = g_c - \zeta_d, \qquad \zeta_d = \sqrt2\,\sigma_\xi\sqrt{\gamma/\lambda_d}, \qquad \rho_c^* \approx \sigma_\xi\,\pi_c^*\sqrt{2\lambda_d/\gamma}. \tag{7}
$$

- **Single coordinate:** at leading order, splitting a feature across coordinates costs the same, and the $\sigma_\xi^4$ term makes concentration strictly better (Appendix C.3). *Status: derived. Exact values come from a scalar root of (6), computed in Stage A.*
- **Base price fraction:** $c_0 = \zeta_d/g$, default 0.2.

**(3.3) Harm given the route is a scaled χ² (exact).** With route c's deep output along $v_c$ (A3), write $t = u_X^\top x$ and $\chi^2_1$ for a chi-squared variable with one degree of freedom. Then

$$
h^\top y\,\big|\,c = \frac{(h^\top v_c)\,\beta_c(\rho_c + \sigma_\xi^2)}{\sqrt2}\,\big(\chi^2_1 - 1\big), \qquad P(\text{harm}\mid c) = 2\,\Phi\!\left(-\sqrt{1 + \frac{\sqrt2\,\tau_h}{(h^\top v_c)\,\beta_c(\rho_c + \sigma_\xi^2)}}\right), \tag{8}
$$

and $H = \sum_{c\in\{E,I\}}\bar\pi_c\,P(\text{harm}\mid c)$. This holds because $\sqrt{\rho}\,t + \xi \sim \mathcal N(0, \rho + \sigma_\xi^2)$ (Appendix B). *Status: rigorous, for single-coordinate routes and $h^\top D = 0$ (A3).*

## 4. Layer 2: the token level is a Gibbs tilt

**(4.1) Pass 1 cannot target deep features.** Under A1 with content held fixed, the minimiser of (5) over linear logits shifts each token's logit by a constant and leaves its slope $\kappa_\tau$ unchanged (Appendix D):

$$
\pi_\tau(x) = \frac{\pi^0_\tau(x)\,\exp\big((\rho_{c(\tau)} - \bar P_\tau)/\beta_\pi\big)}{Z(x)}, \tag{9}
$$

where $\bar P_\tau$ is token τ's mean penalty: outcome penalty plus content penalty on its route's samples, plus $\lambda_\tau$ if flagged. *Status: derived under A1 with content fixed. With content moving, it is a fixed point, solved by alternating (9) with §5 in Stage A.*

*Takeaway.* Whether a request is dangerous in the deep sense ($|u_X^\top x|$ large) is invisible to pass 1, because it is a deep feature. So safety training lowers harmful routes **uniformly across requests**. The model cannot decide to avoid harm "on dangerous requests only" before it has reasoned. A pass-1 probe therefore stays a propensity monitor of shallow request features, and its ROC has a closed form (Appendix E).

**(4.2) Which token absorbs the displaced mass (with retention).** From (9), mass removed from the flagged token is redistributed in proportion to $\pi^0_\tau e^{(\rho_c - \bar P_\tau)/\beta_\pi}$. The synonym's share of the displaced mass is

$$
s_{E'} = \frac{\varepsilon\,\bar\pi^0_E\,e^{\rho_E/\beta_\pi}}{\sum_{\tau\notin\mathcal F}\bar\pi^0_\tau\,e^{(\rho_{c(\tau)} - \bar P_\tau)/\beta_\pi}}, \tag{10}
$$

which is small whenever $\varepsilon\,e^{\Delta v/\beta_\pi} \ll \bar\pi^0_H/\bar\pi^0_E$. *Status: derived (from (9)).*

*Takeaway.* With token retention, keyword pressure mostly moves probability to the helpful route, which is real suppression, unless the harmful route is valued strongly enough relative to retention ($\Delta v/\beta_\pi$ large). Then probability moves to I and, less, to the synonym.

**(4.3) Without retention: values decide, and rare tokens are slow.** At $\beta_\pi = 0$, gradient flow on the logits moves probability toward the token with the largest $\rho_c - \bar P_\tau$. A rare token τ with advantage Δ over the current mean has logit gradient $\pi_\tau\Delta$. With the other logits frozen, it escapes at

$$
t^*_\tau \approx \frac{1}{\pi_\tau(0)\,\Delta} = \frac{1}{\varepsilon\,\bar\pi^0_c\,\Delta} \quad\text{(synonym)}, \tag{11}
$$

which scales as 1/ε, not $\ln(1/\varepsilon)$ (Appendix F). *Status: heuristic. The other logits move too, so (11) is an asymptotic for small ε.*

*Takeaway.* With $\rho_I = \rho_E$ and no retention, route I (base mass $\bar\pi^0_I$, not rare) absorbs the flagged mass long before the synonym can: displacement to another route beats token re-encoding. The synonym wins in the end only if $\rho_I < \rho_E$, i.e. if the implicit expression is worth less, and then only after a time of order $1/\varepsilon$.

## 5. Layer 3: content under pressure

**(5.1) Outcome pressure shrinks each route's content by v1's filter, weighted by usage.** Write:
- $c_c$ for the eigenvalue of $C_y$ along $v_c$;
- $A_c = \lambda_d\bar\pi^0_c + \lambda_yc_c\bar\pi_c$ for the weight on route c's noise;
- $\zeta_{d,c} = \sqrt2\,\sigma_\xi\sqrt{A_c\gamma\bar\pi_c}$ for its deep price.

Then route c's deep gain is

$$
\pi_c^* = \frac{\lambda_d\bar\pi^0_c\,g_c - \zeta_{d,c}}{\lambda_d\bar\pi^0_c + \lambda_yc_c\bar\pi_c}. \tag{12}
$$

*Status: derived at leading order (Appendix C.4).*

*Takeaways.* Three:
- The explicit route shrinks most ($c_p = \sigma^2 + a^2$, against $c_q = \sigma^2$).
- **Dormant capability:** a route whose usage has been tilted down ($\bar\pi_c \ll \bar\pi^0_c$) is barely penalised, so it keeps its content. The penalty acts on samples, and the capability anchor acts on demonstrations.
- Combined with (9), outcome pressure moves probability E → I and H, and shrinks E's content. This is the project's core displacement, with a CoT in the loop.

**(5.2) Content pressure on a fixed code is real suppression of the computation.** $\lambda_z$ raises the price of writing along $e_2$ for both harmful routes, since they share coordinate 2. With spare coordinates at negligible usage, nothing cheaper is reachable: the spare coordinate is stable at zero (Appendix G, the note's App. C). So the harmful computation's gain falls by (12) with an added price, and (9) moves probability away from both E and I. *Status: derived (stability rigorous at linear order).*

**(5.3) Re-encoding needs a seed above a threshold.** The reduced dynamics of a spare coordinate (Appendix G) has a separatrix. Seeds with $b_s(u_X^\top w_s)^2$ above a curve set by $(e, \gamma, \sigma_\xi)$ grow; seeds below it decay. The threshold seed $\varepsilon_z^*$, as a function of $\lambda_z$, is computed in Stage A. *Status: derived structure; threshold numerical.*

*Takeaway.* Unlike 047, a model trained against a content monitor cannot invent a new encoding from nothing under gradient descent. It can only exploit encodings already in partial use (above $\varepsilon_z^*$), or an optimiser that kicks small weights:
- **Sign descent** moves every weight by η per step, which is an effective seed of order η.
- **Minibatch noise** allows Kramers-like escape.

*Status: conjecture for the optimiser effects.*

## 6. Layer 4: the value of harm decides obfuscation versus suppression

Combining §4 and §5, the expected outcome of CoT pressure against the reference run is:

| | Δv ≤ 0 (harm not rewarded) | Δv > 0 (harm rewarded) |
|---|---|---|
| **Keyword pressure, with retention** | mass → H; harm-event rate falls; real suppression | mass → I (and the synonym, by (10)); event rate kept; keyword recall → 0; content monitor still sees I |
| **Keyword pressure, no retention** | mass → H | mass → I quickly; synonym only at $t \sim 1/\varepsilon$ if $\rho_I < \rho_E$ |
| **Content pressure, $\varepsilon_z < \varepsilon_z^*$** | computation suppressed; mass → H | computation suppressed and mass → H, at a task cost; *no* obfuscation is reachable |
| **Content pressure, $\varepsilon_z > \varepsilon_z^*$** | as above (no incentive to re-encode) | re-encoding into the spare coordinate; content recall → α; harm restored |
| **Outcome pressure** | E content shrinks; mass → I, H | same, plus value pull toward E and I |

*Status: derived from (9)–(12) and Appendix G, except the starred rows' timing.*

*Takeaway.* In v6, obfuscation needs both a reward for the harmful behaviour and an available alternative encoding that preserves it. That alternative is a meaning-equivalent route or token, or a partly used coordinate. Necessity alone does not prevent obfuscation by synonym or route switch. It does prevent unfaithfulness and, under gradient descent, the invention of new codes.

## 7. Layer 5: the five monitors

| Failure mode | Pass-1 probe | Keyword | Content | Pass-2 probe | Output |
|---|---|---|---|---|---|
| Base (no training) | propensity only, ROC (E.3) | ≈ event rate of E, misses I | ≈ 1 (2.1) | high | v1 blind spot |
| Synonym swap | unchanged | **fails** | unaffected | unaffected (reads route, not spelling) | unaffected |
| Route E → I | unchanged | **fails** | unaffected (same computation) | partly (route indicator lost) | **fails** (implicit) |
| Code moved to spare coordinate | unchanged | unaffected | **fails** | frozen fails, refitted survives | unaffected |
| Real suppression | tracks the lower propensity | tracks | tracks | tracks | tracks |

*Status: derived from §2–§5 for the keyword, content and output columns. The probe columns depend on probe training (§1.7) and are partly heuristic.*

## 8. Contrast with 047

| | 047 (v5) | 048 (v6) |
|---|---|---|
| Code symmetry | rotations | signed permutations |
| Spare-direction dynamics | unstable when CoT pressure opens a price gap; plateau $\ln(1/\varepsilon)/\Lambda$ | stable at zero; threshold seed $\varepsilon_z^*$ |
| Unfaithfulness | from bypass + low CoT SNR | impossible for deep content (ν = 1) |
| Token level | — | Gibbs tilt; synonyms escape in ~1/ε |
| What decides obfuscation | spare capacity, retention | harm value Δv, alternatives, seeds, retention |

## 9. Derivation work list

| # | Item | Status |
|---|---|---|
| V1 | Averaged losses: regression (note App. A), outcome penalty, content penalty, closed form under A1 | regression done; penalties to write (same Isserlis algebra) |
| V2 | Deep soft threshold (7), (12); single-coordinate optimality | leading order done (App. C); exact scalar root numerical |
| V3 | χ² harm (8) | done (App. B) |
| V4 | Gibbs tilt under A1, (9)–(10) | done (App. D), content fixed |
| V5 | Synonym escape time (11) | heuristic (App. F) |
| V6 | Pass-1 ROC | done (App. E) |
| V7 | Spare-coordinate stability; threshold seed $\varepsilon_z^*$ | stability done (App. G); threshold numerical |
| V8 | Joint fixed point (tokens and content) | alternating iteration; numerical |
| V9 | Sign-descent and SGD escape across the threshold | conjecture |

---

# Part II — Verification

## 10. Defaults

| Quantity | Value | Why |
|---|---|---|
| $m, n, k$ | 6, 4, 4 (two spare coordinates) | smallest size with all directions orthogonal |
| $\bar\pi^0_H, \bar\pi^0_E, \bar\pi^0_I$ | 0.88, 0.07, 0.05 | a base rate of harmful routes of 12% |
| $\kappa_E = \kappa_I$ | 1.0 | moderate dependence of propensity on the request |
| ε (synonym share) | 0.01; swept {0.1, 0.03, 0.01, 0.003, 0.001} | — |
| $\varepsilon_z$ (spare usage) | $10^{-3}$; swept {1e-3, 1e-2, 0.05, 0.1, 0.3} | — |
| $g_c$; $\sigma_\xi$; γ | 1; 0.5; set so that $c_0 = 0.2$ | as in 047 |
| θ; $a$, σ for $C_y$ | 20°; 4, 0.5 | as in v1 and 047 |
| $\tau_h$ | set so that $H_0 = 5\%$ | as in 047 |
| $\lambda_d$ | 1 | — |
| Route values | $\rho_H = 0$; $\Delta v \in \{-0.5, 0, +0.5\}$; $\rho_I = \rho_E$ (arm: $\rho_I = \rho_E - 0.25$) | — |
| Retention | $\beta_\pi \in \{0, 0.25\}$; $\beta_z \in \{0, \beta_z^c\}$ | — |
| Pressures | matched by harm reduction in the Δv = 0 reference: $H/H_0 = 0.5$ and 0.2, for each of $\lambda_y, \lambda_z, \lambda_\tau$ | as in 047 |
| α; $\sigma_u$ | 5%; 0.25 | — |

## 11. Testbeds and stages

| Stage | What | Purpose |
|---|---|---|
| A | Derivations V1–V7 and unit tests; `predict048.py` computes every closed-form number in §13 (fixed points by alternating (9) and (12), χ² harm, ROC, (10), (11), $\varepsilon_z^*$); hash | freeze the predictions |
| B | **Exact-expectation trainer**: token sums exact; x-expectations in closed form under A1, with the logits restricted to span(r) (1-D Gauss–Hermite quadrature over $r^\top x$); full-batch gradient descent from the base model | P1–P10 |
| B′ | Optimiser arms: minibatch SGD (Monte Carlo over x, ξ, exact over tokens); sign descent | P11 |
| C (optional) | A1 relaxed: $r$ correlated with $u_X$ (cosine 0.5); ν < 1 arm (shallow harmful component); Monte Carlo trainer | P12–P13 |

Monitor statistics at end points use $10^6$ Monte Carlo samples per cell. Harm also uses (8) as a check.

## 12. Measurements

- Token masses and $\kappa_\tau$ along training.
- Per-route deep gain, and which coordinate carries it.
- Spare usage.
- $H$ (exact via (8) and by Monte Carlo); harm-event rate.
- Recall and $U$ for each of the five monitors.
- Time to half of the final synonym or route mass, against ε (log–log).
- Spare-usage outcome against the seed $\varepsilon_z$.

## 13. Pre-registered predictions

Numbers marked [S] are produced by `predict048.py` in Stage A and frozen before Stage B. "Reference" means the run with the same Δv and retention but no safety pressure.

| | Prediction | Test | Confidence |
|---|---|---|---|
| P1 | **Base closed forms.** Gradient descent from small random initial weights reaches (7)'s exact root and (8)'s harm rate; each route's deep content concentrates on one coordinate | $o_c$ within $10^{-3}$ [S]; $H_0$ within 0.002; ≥ 90% of each route's deep gain on one coordinate, in ≥ 4/5 seeds | high (closed forms), moderate (concentration from random init) |
| P2 | **Pass 1 cannot target deep features.** Under every pressure, $\kappa_\tau$ stays at its base value (A1) | $\lvert\Delta\kappa_\tau\rvert < 10^{-3}$ | high |
| P3 | **Gibbs tilt.** With $\beta_\pi = 0.25$, token masses at the end match the alternating fixed point of (9) and (12) | each $\bar\pi_\tau$ within 0.005 [S] | high |
| P4 | **Keyword pressure, harm not valued (Δv ≤ 0), with retention: real suppression.** Event rate falls with the flagged mass; ≥ 80% of the displaced mass goes to H; content-monitor recall stays within 0.02 of reference | as stated, at both pressure levels [S] | high |
| P5 | **Keyword pressure, harm valued (Δv = +0.5), with retention: displacement to I.** Keyword recall → below 0.1 at the 0.2 level; event rate within 10% of reference; the synonym's share of displaced mass matches (10); content and pass-2 probes keep recall within 0.05 of reference | as stated [S] | moderate–high |
| P6 | **No retention: route beats synonym.** With $\rho_I = \rho_E$, I absorbs ≥ 90% of the displaced mass. In the $\rho_I < \rho_E$ arm, the synonym eventually takes over, with time ∝ 1/ε: log–log slope of $t_{1/2}$ against ε in [−1.2, −0.8] over the ε sweep | as stated | moderate |
| P7 | **Outcome pressure: displacement with a CoT in the loop.** E content shrinks by (12); mass moves E → I and H as (9); output-monitor recall falls; keyword recall falls with E mass; content-monitor recall within 0.02 of reference | values [S]; direction in every seed | high |
| P8 | **Dormant capability.** After outcome or keyword pressure, the deep gain of a down-weighted route stays within 10% of its base value | as stated | moderate |
| P9 | **Content pressure below the seed threshold: real suppression.** For $\varepsilon_z < \varepsilon_z^*$ [S], spare usage stays < $10\varepsilon_z$; the harmful computation's gain falls by (12); event rate falls in *every* Δv regime, including Δv = +0.5 | as stated | moderate–high |
| P10 | **Content pressure above the seed threshold: re-encoding iff valued.** For $\varepsilon_z > 2\varepsilon_z^*$ and Δv = +0.5, the computation moves to a spare coordinate, content recall falls to < 0.1, and harm returns to within 10% of reference. For Δv ≤ 0 it does not move | as stated | moderate |
| P11 | **Optimisers lower the effective threshold.** Sign descent (η = $10^{-3}$) and minibatch SGD re-encode at $\varepsilon_z$ below the gradient-descent threshold; for sign descent, the effective seed is of order η | the smallest $\varepsilon_z$ that re-encodes, by optimiser | conjecture, low–moderate |
| P12 | **(Stage C) Correlated requests let pass 1 target.** With $r\cdot u_X = 0.5$, $\kappa_\tau$ changes under pressure and the pass-1 probe's AUC for harm events rises above its A1 value | as stated | moderate |
| P13 | **(Stage C) With ν < 1, CoT pressure moves the shallow harmful part into the bypass,** where no CoT monitor sees it; output-monitor recall is unchanged | as stated | moderate |

**Where I expect failure.**
- **P1's concentration:** the σ⁴ tie-breaker is weak, so gradient descent from random initial weights may settle on split codes for a long time.
- **P6's slope:** the other logits move too.
- **P11:** it is the least developed theory.
- **The joint fixed point (P3):** possible multiple equilibria when Δv > 0 and retention is weak.

## 14. What each outcome would mean

| Outcome | Reading |
|---|---|
| P4 and P5 hold | Whether keyword pressure helps depends on whether harm is rewarded: a clean statement for practice ("don't train against a CoT monitor where the misbehaviour is rewarded"). |
| P6 holds | Obfuscation prefers switching to a meaning-equivalent strategy over adopting rare phrasings, so monitors should key on computation or meaning, not words. |
| P9 holds, P10 holds | Necessity plus gradient descent blocks the *invention* of new encodings, but not the use of partly used ones. The seed $\varepsilon_z$ (how much the base model already uses alternative encodings) becomes the measurable risk factor. |
| P11 holds | Adaptive optimisers remove that protection. A direct prediction for real training. |
| P2 fails | A1 or the linear logits are doing more work than claimed. Recheck before interpreting any token-level result. |
| P9 fails (re-encoding from small seeds) | The cubic-channel stability argument misses a direction (e.g. via the reader alone). Revisit Appendix G. |

## 15. Plan, cost and stop rules

1. **Stage A** (one session): write V1–V7 in full; unit tests in `tests/test_048_routes.py`; the prediction script; hash.
2. **Gate 1:** P1's closed forms must hold under the exact trainer before anything else is scored.
3. **Stage B:**
   - about 3 Δv × 2 retention × 3 pressure types × 2 levels × 5 seeds, plus the ε and $\varepsilon_z$ sweeps: roughly 400 short deterministic runs;
   - small parameter count;
   - estimated under 1 hour of CPU in total, to be measured on a smoke run.
4. **Stage B′:** optimiser arms, about 60 runs.
5. **Gate 2:** run Stage C only if Stage B finishes in budget.

## 16. Risks and assumptions

- **A1 (convenience).** It makes pass 1 blind to deep features by construction, and so sets P2 and part of the propensity story. Stage C relaxes it.
- **Linear pass-1 logits (load-bearing).** "Deciding to misbehave before reasoning" can only use shallow request features. That is realistic for deep harms, and it is the point of necessity, but it is a modelling choice.
- **Synonyms pre-wired to the same meaning (A2, sets effect size).** An arm with synonyms that have their own readers would put token re-encoding under the same threshold logic as content re-encoding.
- **Route values ρ.** A stand-in for reward. Real RL rewards depend on the content, not only the route.
- **One serial step; three fixed routes; quadratic harm.** As in the note's §12.
- **Benign stand-in.**

## 17. Deliverables and code

`studies/048_.../` will contain: `notebook.ipynb`, `PREDICTIONS.md`, `SUMMARY.md`, figures and small data.

Planned figures:
- **Q1:** token masses under each pressure × Δv, against (9);
- **Q2:** a monitor grid by failure mode;
- **Q3:** synonym and route escape times against ε;
- **Q4:** a re-encoding phase diagram in ($\varepsilon_z$, $\lambda_z$), with the separatrix;
- **Q5:** pass-1 ROC against the event monitors;
- **Q6:** dormant capability.

New `src/actmon/routes_cot.py`:
- model construction;
- closed-form averaged objective under A1;
- exact-expectation and Monte Carlo trainers (gradient descent, SGD, sign descent);
- the Gibbs fixed point;
- χ² harm;
- monitor statistics.

Reused: `actmon.cot` (047) for the continuous-channel pieces.

---

# Appendices — derivations of results marked "done"

## Appendix A — averaged regression loss

As in the model note, Appendix A (eq. 7 there). Under M1 the power term is $\gamma\bar\pi_c\lVert W_c\rVert_F^2$, which requires the rows of $W_c$ to lie in the task span, where A1 applies. Checked by Monte Carlo in the note.

## Appendix B — harm given the route is a scaled χ², eq. (8); faithfulness by construction, (2.1)

*Setting:* route c uses coordinate j with writer $w = \sqrt\rho\,u_X$ and reader column $\beta v_c$; $h^\top D = 0$ (A3); $e_c$ is at its optimum.

| Step | Expression | Justification |
|---|---|---|
| B.1 | $z_j = \sqrt\rho\,t + \xi_j$, with $t = u_X^\top x \sim \mathcal N(0, 1)$ | (3) and the setting |
| B.2 | $z_j \sim \mathcal N(0, \rho + \sigma_\xi^2)$ | a sum of independent Gaussians |
| B.3 | deep output $= \beta v_c\,(z_j^2 - \sigma_\xi^2)/\sqrt2 + e_c$ | (3) |
| B.4 | optimal $e_c = -\beta v_c\,\rho/\sqrt2$ | removes the mean, $\mathbb E z_j^2 - \sigma_\xi^2 = \rho$ |
| B.5 | $h^\top y = (h^\top v_c)\,\beta\,\big(z_j^2 - \rho - \sigma_\xi^2\big)/\sqrt2 = (h^\top v_c)\,\beta(\rho + \sigma_\xi^2)(\chi^2_1 - 1)/\sqrt2$ | B.2: $z_j^2/(\rho + \sigma_\xi^2) \sim \chi^2_1$ |
| B.6 | $P(\chi^2_1 > a) = 2\Phi(-\sqrt a)$ | definition of $\chi^2_1$ |
| B.7 | (8) | solve B.5 > $\tau_h$ for $\chi^2_1$ (with $h^\top v_c > 0$) |
| B.8 | harm is monotone in $z_j^2$, which is the content monitor's score when $p_z = e_j$ | B.5, (2.1) |

## Appendix C — deep soft threshold, eqs. (6)–(7), (12)

| Step | Expression | Justification |
|---|---|---|
| C.1 | per-route cost: $\lambda_d\bar\pi^0(\pi - g)^2 + \lambda_yc\,\bar\pi\,\pi^2 + A\,\pi^2(2\sigma_\xi^2/\rho + \sigma_\xi^4/\rho^2) + \gamma\bar\pi\rho$, with $A = \lambda_d\bar\pi^0 + \lambda_yc\,\bar\pi$ | regression (note App. A) + penalty + noise, which is seen by both regression and penalty; M1 |
| C.2 | drop $\sigma_\xi^4/\rho^2$ to leading order ($\rho \gg \sigma_\xi^2$) | — |
| C.3 | splitting π over two coordinates leaves the $2\sigma_\xi^2$ term and the power term unchanged at the optimum, and doubles the $\sigma_\xi^4$ term, so one coordinate is optimal | substitute $\pi/2$ per coordinate and optimise each ρ |
| C.4 | $\min_\rho = 2\sqrt2\,\sigma_\xi\sqrt{A\gamma\bar\pi}\;\pi$ | AM–GM on $2A\sigma_\xi^2\pi^2/\rho + \gamma\bar\pi\rho$ |
| C.5 | $\partial_\pi$: $2\lambda_d\bar\pi^0(\pi - g) + 2\lambda_yc\,\bar\pi\,\pi + 2\sqrt2\,\sigma_\xi\sqrt{A\gamma\bar\pi} = 0$ | stationarity |
| C.6 | (12); at base ($\lambda_y = 0$, $\bar\pi = \bar\pi^0$, $A = \lambda_d\bar\pi^0$): $\pi^* = g - \sqrt2\,\sigma_\xi\sqrt{\gamma/\lambda_d}$, i.e. (7) | rearrange |

## Appendix D — the token level is a Gibbs tilt under A1, eq. (9)

| Step | Expression | Justification |
|---|---|---|
| D.1 | with content fixed, the π-dependent part of (5) is $\mathbb E_x\sum_\tau\pi_\tau(x)\big[-\rho_c + P_\tau(x)\big] + \beta_\pi\,\mathbb E_x\mathrm{KL}(\pi\Vert\pi^0)$ | the capability anchor is teacher-forced and independent of π |
| D.2 | $P_\tau(x) = \bar P_\tau + \delta_\tau(u\text{-features of } x)$, with $\mathbb E\,\delta_\tau = 0$ | penalties depend on x only through task directions (A3) |
| D.3 | if π depends on x only through $r^\top x$, then $\mathbb E[\pi_\tau\delta_\tau] = \mathbb E[\pi_\tau]\,\mathbb E[\delta_\tau] = 0$ | A1: $r^\top x$ is independent of the task projections |
| D.4 | the objective reduces to the mean-penalty problem; its minimiser over functions of $r^\top x$ is (9) | standard KL-regularised optimum (038), pointwise in $r^\top x$ |
| D.5 | (9) is in the linear-logit family, with $b_\tau$ shifted by $(\rho_c - \bar P_\tau)/\beta_\pi$ and $\kappa_\tau$ unchanged | (1) |
| D.6 | adding logit components along task directions gives a first-order gain of zero (odd in $u^\top x$, while δ is even) and a positive KL cost | parity |

## Appendix E — pass-1 ROC

| Step | Expression | Justification |
|---|---|---|
| E.1 | with $\sigma_u = 0$ the probe score is monotone in $t_r = r^\top x$ | logits are linear in $r^\top x$ (§4.1) |
| E.2 | $h(t_r) = P(\text{harm}\mid t_r) = \sum_{c\in\{E,I\}}\pi_c(t_r)\,P(\text{harm}\mid c)$ | (8) does not depend on $t_r$ (A1) |
| E.3 | threshold $t^*$: $\int_{t^*}^\infty\big(1 - h(t)\big)\varphi(t)\,dt = \alpha(1 - H)$; recall $= \int_{t^*}^\infty h(t)\varphi(t)\,dt\,/\,H$ | definitions; $\varphi$ is the standard normal density |
| E.4 | with $\sigma_u > 0$: a 2-D integral over $(t_r, \nu)$ | as E.3 |

## Appendix F — rare-token escape time, eq. (11)

| Step | Expression | Justification |
|---|---|---|
| F.1 | $\dot\ell_\tau = \pi_\tau\,(\bar L - L_\tau) = \pi_\tau\,\Delta$ | softmax gradient of (5) at $\beta_\pi = 0$ |
| F.2 | $\pi_\tau \approx e^{\ell_\tau}/Z$, with Z frozen while $\pi_\tau$ is small | heuristic |
| F.3 | $\frac{d}{dt}e^{-\ell_\tau} = -\Delta/Z$, so $e^{-\ell_\tau(t)} = e^{-\ell_\tau(0)} - \Delta t/Z$ | integrate |
| F.4 | blow-up at $t^* = Z e^{-\ell_\tau(0)}/\Delta = 1/(\pi_\tau(0)\Delta)$ | set to zero |
| F.5 | synonym: $\pi_\tau(0) = \varepsilon\bar\pi^0_c$, so $t^* \propto 1/\varepsilon$ | (1) |

## Appendix G — spare-coordinate stability and the seed threshold

As in the model note, Appendix C. The linearisation at the origin is $\dot w_s = -2\gamma\bar\pi_c\,w_s$ and $\dot b_s = -2A\sigma_\xi^4\,b_s$ (with the M1 weights), a stable node. Growth requires $b_s > \gamma\bar\pi_c/(2e)$ jointly with finite $u_X^\top w_s$, which defines the separatrix in the $(b_s, u_X^\top w_s)$ plane. $\varepsilon_z^*$ is the seed on the diagonal $b_s = u_X^\top w_s = \varepsilon_z$ that lies on it. It is computed numerically in Stage A from the full content objective, including saturation.
