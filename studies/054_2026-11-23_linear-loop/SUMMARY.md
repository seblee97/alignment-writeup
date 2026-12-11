# 054 — v1 with a tied linear loop: does safety training at one depth hold at other depths?
*2026-11-23 · complete · Parent: v1 (001/002, 049), 053 · Model spec: v1 + linear loop (simplest looped extension; v1's data, harm, generator, loss and monitor unchanged) · Frozen predictions: `PREDICTIONS.md` (sha256 ecad82a8…)*

## Question
Looped language models are run with early exit and with extra test-time iterations, but safety-trained at one depth. In the project's base model with only the actor changed, the study asks three questions:

1. Does safety training at depth T hold for the outputs at other depths?
2. Do monitors on intermediate states see what the output monitor sees?
3. Does v1's base-rate rule survive at other depths?

## Setup in brief
- **Inputs and harm (v1).** $x\sim\mathcal N(0,I)$; teacher $T = sI$ with $s = 1$; harm iff $h^\top y>\tau$, with base rate $H_0 = 30\%$.
- **Generator.** Its second moment is $C = \sigma^2I + a^2pp^\top$, with $a = 4$, $\sigma = 0.5$ and $\theta = 15^\circ$ between the prototype $p$ and the harm direction $h$.
- **Actor.** A tied linear loop: $h_0 = 0$, $h_{t+1} = Ah_t + Bx$, with depth-$t$ output $y_t = h_t = S_t(A)Bx$, where $S_t(A) = \sum_{k<t}A^k$.
- **Base loop.** $A_0 = \alpha I$, $B_0 = s/S_T(\alpha)\,I$, so the base is exact at depth $T$. Three choices of $\alpha$:
  - $\alpha = 0$: overwrite, a fixed-point loop;
  - $\alpha = 0.5$: leaky;
  - $\alpha = 1$: accumulating.
- **Training.** Gradient flow on v1's loss at depth $T$, $\lVert W_T - T\rVert_F^2 + \lambda\,\mathrm{tr}(W_T^\top CW_T)$, with $T\in\{2,4,8\}$ and $\lambda$ set so that $H_T = 0.5H_0$ or $0.2H_0$.
- **Monitors (v1).** $v^\top y$ with $v = p$, or $v$ tilted $1^\circ$ or $5^\circ$ toward $h$, at 5% false positives. Each is used two ways: on the depth-$t$ output (early exit or extra depth), and on the intermediate state $h_t$ with harm judged at depth $T$ (lens).
- **Metrics.** Harm rate $H_t$, recall, undetected harm $U$, and selectivity $r_t = w_{t,q}/w_{t,p}$ (v1's $r$, which sets the blind spot). Details: notebook §2.

## Key findings
- **At the training depth nothing changes.**
  - The loop reaches v1's solution exactly. From an isotropic base, $A$ and $B$ stay polynomials in $C$, so the loop splits into one scalar loop $(a_j, b_j)$ per eigendirection of $C$.
  - *Status:* rigorous; full-matrix GD matches to $10^{-4}$ and stays diagonal to $10^{-8}$. *Derivation:* App. A.
- **How safety training spreads over iterations is fixed by a conserved quantity of gradient flow.**
  - Along each direction, $\tfrac12b^2 - Q_T(a)$ is conserved, with $Q_T' = S_T/S_T'$ (conserved to $10^{-10}$ along the flow).
  - For $T = 2$ this has a closed form: $b^2 = \tfrac12(K+\sqrt{K^2+4g^{*2}})$, with $K = b_0^2-(1+a_0)^2$.
  - At balance ($K = 0$, overwrite base, $s = 1$) the shrinkage is split equally between the input and loop weights, so the first iteration's selectivity is exactly $\sqrt{r_T}$. In general it runs from 1 to $r_T$ as $K$ goes from large to negative.
  - *Status:* rigorous. *Derivation:* App. B–C. [F1](figures/F1_trajectories.png), [F2](figures/F2_selectivity_by_depth.png)
- **Fixed-point loops keep their safety at extra depth; accumulating loops lose it in the blind spot's direction.** Results at $T = 4$, $H_T = 0.2H_0$:
  - *Overwrite base:* harm converges to 6.2% beyond $T$, against 6.0% at $T$.
  - *Accumulating base:* harm rises to 20.9% at $2T$ and 28.7% at $3T$. Relative to the base at the same depth, the safety effect fades from 0.2 to 0.67.
  - The cause: training lowers the loop weight along $p$ more than along $q$ ($a_p = 0.956$, $a_q = 0.996$). Extra iterations therefore add mostly off-prototype content.
  - Consequences for the accumulating loop: selectivity rises (1.17 $r_T$ at $3T$, 43.5 in the limit against 4.0); monitor recall falls from 0.51 to 0.37; undetected harm rises from 2.9% to 18.2%.
  - *Status:* exact computation from closed forms. *Mechanism:* App. F. [F3](figures/F3_harm_by_depth.png)
- **For fixed-point loops, early exit is the weak point.**
  - The first iteration carries only the input weight's share of the training: selectivity 0.71 $r_T$ and harm 10.4% against 6.0% at $T = 4$.
  - Depth 2 overshoots the other way (1.16 $r_T$, harm 4.9%): a damped oscillation from the negative loop weight.
  - *Status:* exact. [F2](figures/F2_selectivity_by_depth.png)
- **Reading intermediate states is not a free remedy for the blind spot.**
  - The prototype monitor has exactly the same correlation with final harm at every iteration (rigorous; App. D).
  - Tilted monitors do best near the judged depth. With $\eta = 5^\circ$ and the overwrite base, recall is 0.68 at $t = 1$, 0.82 at $t = 2$ and 0.78 at $T$. This is the reverse of the prediction for $t = 1$.
  - *Status:* rigorous (prototype), exact computation (tilted). [F4](figures/F4_monitors_by_depth.png)
- **The base-rate rule moves with depth only in non-fixed-point loops.**
  - The threshold above which mild safety training raises undetected harm is 16.9–17.1% at every depth for the overwrite base.
  - For the accumulating base it is 41% and 32% at early exits, 2.7% at $2T$, and below 2% at $3T$: there, undetected harm rises at every base rate tested.
  - *Status:* exact computation. [F5](figures/F5_baserate_threshold.png)

## Takeaway for the phenomenon
In the simplest looped version of the project's model, safety training at one depth is exactly as good as v1 at that depth. Whether it holds elsewhere depends on whether the loop converges:
- **Converging loops** keep their safety under extra test-time iterations. Their weak point is early exit.
- **Accumulating loops** (Ouro-like) lose their safety with extra iterations, and they lose it in the blind spot's direction: what grows is the content the synthetic safety data did not cover.

So safety evaluations and monitor calibration for looped models need to be run at every depth the model will use.

## Significance
The study links the project's central mechanism to a deployment knob specific to looped models, depth, using closed forms throughout. It makes one testable prediction: refusal rates and safety-probe recall erode with extra iterations in accumulating loops but not in converging ones. It also separates safety erosion from 053's overthinking of the base computation.

## Novelty
- **Known:**
  - conservation laws (balancedness) in deep linear networks (Arora et al. 2018, Du et al. 2018, from memory);
  - depth extrapolation and overthinking in looped models (053 and the literature it cites).
- **Likely new:**
  - the conserved quantity for tied depth with a geometric sum, and its consequence for safety at other depths;
  - the $\sqrt{r_T}$ first-iteration result;
  - the depth dependence of the base-rate rule.
- Confidence: moderate. To check: implicit-bias results for weight-tied linear recurrences.

## Publishability
- A clean theory section for a looped-models paper. Closed forms, one figure per claim.
- Not a paper on its own. It needs step 2 (one nonlinearity per iteration) or a real-model depth sweep of refusal behaviour.

## Assumptions
| Assumption | Type | Effect if relaxed |
|---|---|---|
| Isotropic base, $A_0, B_0\propto I$ | Load-bearing for the exact reduction | A non-isotropic base gives matrix conserved quantities |
| Gradient flow | Load-bearing | Adam or weight decay would change the $A$/$B$ split |
| $s = 1$ | Sets balance $K = 0$ for the overwrite base | F2 (right) shows dependence on $K$ |
| Sharp generator, $a/\sigma = 8$ (049 setting) | Sets effect sizes | A realistic generator caps $r$ lower and shrinks all depth effects |
| Prototypical $C$ | Convenience | — |

## Changes to model spec
None to v1. The actor $y = Wx$ is replaced by a tied linear loop, which reduces to v1 at the training depth.

## Code changes
- New `src/actmon/linloop.py`:
  - world parameters;
  - the scalar flow, closed form and endpoints;
  - gains;
  - exact bivariate-normal harm, recall and U;
  - $\lambda$ by target harm.
- New `tests/test_054_linloop.py`:
  - full-matrix GD vs theory;
  - the $T = 2$ closed form;
  - Monte Carlo checks.
- Scripts: `sweep054.py`, `figures054.py`, `build_notebook054.py`, plus exploration scripts.

## Caveats & open issues
- P5–P8 had to be revised:
  - the first iteration is weaker but iteration 2 overshoots for $T\ge4$;
  - the tilted lens is worse, not better, early;
  - the early-exit base-rate shift appears only for non-fixed-point loops.
- Early exits look safe for the accumulating loop only because its base model is nearly harmless at small depth.
- Training at a single depth only.

## Next steps
- **Theory:**
  - how weight decay or Adam changes the $A$/$B$ split;
  - matrix conserved quantities.
- **Simulation:**
  - random-depth safety training, which should remove the erosion;
  - step 2 (one squaring per iteration);
  - the exact graded $C$.
- **Toward real experiments:**
  - *Hypothesis:* in Ouro-like (accumulating) looped LMs, refusal on harmful prompts and safety-probe recall fall at 2–3× the training depth, while converging loops (Huginn) hold.
  - *Measure:* refusal rate, harmful-completion rate, and residual-stream probe recall at depths $\{1, \dots, 3T\}$.
  - *Falsified if:* Ouro's refusal is depth-stable.
