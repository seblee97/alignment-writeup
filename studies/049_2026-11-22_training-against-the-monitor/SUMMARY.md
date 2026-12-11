# 049 — Training the actor against the monitor: is the blind spot Goodhart's law?
*2026-11-22 · complete (expectations E1–E6 written before running, `PREDICTIONS.md`) · Parents: 001, 002, 003 · Model spec: v1 + one new loss term (no version bump)*

## Question
The project claims that a monitor trained on synthetic harmful examples goes blind to the harm that survives safety training, and that undetected harm can rise. Is this Goodhart's law ("a measure that becomes a target stops measuring")? We rerun the basic linear story with the actor *also* penalised for the monitor's score, and ask whether the blind spot looks different, whether it is worse, and how one could tell the two apart.

## Setup in brief
Spec v1 (full detail: `report/toy_model_setup_2026-10-07_v3.pdf`; notebook §1). Inputs $x\sim\mathcal N(0,I_m)$, teacher $T = sI$, linear actor $y = Wx$; harm iff $h^\top y > \tau$, base rate $H_0 = 1-\Phi(\tau/s)$. Synthetic examples $d = ap + \sigma\varepsilon$ kept if harmful, second moment $C$; the monitor scores $v^\top y$ with $v$ the class-mean difference against a graded reference (tilted $\eta \approx 1^\circ$ from the prototype $p$ towards $h$), threshold at 5% false positives on the trained actor's harmless outputs. **New:** the training loss is

$$\mathcal L(W) = \|W-T\|_F^2 + \lambda\,\mathrm{tr}(W^\top CW) + \mu\,\mathbb E_x(v^\top Wx)^2,\qquad W = (I+\lambda C+\mu vv^\top)^{-1}T. \tag{1}$$

The second term is the project's safety training (S: the actor sees only the examples); the third is training against the monitor (G: the actor is penalised by the monitor's score). Arms: S ($\mu = 0$), G ($\lambda = 0$), S+G ($\mu = a^2\lambda$), and the full $(\lambda,\mu)$ plane. Headline metric: undetected harm $U = P(\text{harmful, not flagged})$, compared at matched total harm $H/H_0$. Values: $a = 4$, $\sigma = 0.5$, $\theta = \angle(p,h) = 15^\circ$, $\alpha = 5\%$, $H_0 \in$ {15.9, 30, 40}% and a sweep 1–45%; task error with $m = 100$; a finite-evidence section with $m = 20$, $n = 100$, 30 seeds.

## Key findings
- **Any penalty on the monitor's score gives the same one-parameter family of actors**, (1) with an effective $\mu = F'(v^\top WW^\top v)$ (Lemma 1). So "train against the monitor" is fully described by $\mu$, whatever the penalty (squared score, flag rate with a fixed threshold, …). — *rigorous; SGD on a flag penalty lands within $5\times10^{-5}$ of the family* — *derivation: notebook App. A.3*
- **With the prototype monitor, safety training is training against the monitor plus a uniform shrink:** $I + \lambda C = (1+\lambda\sigma^2)(I + (r-1)pp^\top)$, so $W_S(\lambda) = W_G(\mu = r-1)/(1+\lambda\sigma^2)$ and the blind spot is the same function of the selectivity $r = 1 + \lambda a^2/(1+\lambda\sigma^2)$. The only differences are a cap ($\mu_{\rm equiv} < a^2/\sigma^2$) and the uniform shrink. — *rigorous* — *App. C* — [F1](figures/F1_blind_spot_depth.png)
- **Wherever undetected harm can rise, keeping the monitor out of the loop changes almost nothing.** At matched harm the three arms agree in monitor correlation (0.941 / 0.940 / 0.941 at $H/H_0 = 0.5$), recall, surviving-harm angle (within 2–3°) and $U$: the peak rise at $H_0 = 30\%$ is ×1.46 (S), ×1.50 (G), ×1.48 (S+G), and the maximum over the whole $(\lambda,\mu)$ plane is ×1.50. Adding a monitor penalty to safety training moves the actor along the curve it was already on. — *exact computation, MC-checked* — [F2](figures/F2_undetected_vs_harm.png), [F4](figures/F4_lambda_mu_map.png)
- **The base-rate rule is the same rule.** Undetected harm rises iff $H_0 \gtrsim 18\%$ under S, G and S+G (first-order thresholds 16.7% vs 16.5%); it is a property of selective shrinkage near the monitor's direction, whoever applies it. — *derived to first order (App. D) + exact* — [F3](figures/F3_base_rate_rule.png)
- **Real optimisation against the monitor differs only in deep training**, after about 90% of harm is removed: (i) the monitor goes to chance, $\rho_G = 1/\sqrt{1+(1+\mu)^2\tan^2(\theta-\eta)} \to 0$, while safety training's blind spot is capped and, for the tilted monitor, transient ($\rho_{\min} = 0.48$, recovering to 0.79); (ii) harm floors at $H_G^\infty = 1-\Phi(\tau/(s\sin(\theta-\eta)))$ with the remaining harm invisible, so at $H_0 = 40\%$ G leaves $U = 3.1\,U_0$ for good while S eventually drives $U \to 0$ (at task errors of tens of percent). — *rigorous closed forms (App. B)* — [F1](figures/F1_blind_spot_depth.png), [F3](figures/F3_base_rate_rule.png)
- **A held-out monitor distinguishes the two, late and with a sign.** With finite evidence, training against the deployed monitor leaves it worse than a held-out monitor from an independent sample of the same generator (end: 0.00 vs 0.18, 80% of seeds); safety training on the monitor's own sample gives the *opposite* gap (0.68 vs 0.50; deployed better in 77% of seeds); an independent safety sample gives none. Before $H/H_0 \approx 0.1$ the gap is ≈ 0 in every arm. The held-out monitor is itself badly blinded under G, because it shares the generator. — *empirical (30 seeds); mechanism heuristic (App. E)* — [F6](figures/F6_deployed_vs_heldout.png)

## Takeaway for the phenomenon
In this toy the blind spot needs no optimisation pressure on the monitor. Safety training on synthetic examples pushes the model away from the very direction the monitor was built to look along, because both come from the same examples. The monitor is optimised against by proxy, so the usual advice "don't train against your monitor" would not have protected it: in the regime where undetected harm rises, the monitor loses as much when kept out of training as when trained against. For the paper, the defensible wording is: *the blind spot is not caused by optimising against the monitor; it arises because the safety data and the monitor share a proxy (the generator's idea of harm).* In the broad sense of Goodhart's law (optimising a proxy for the target) the mechanism *is* Goodhart-like, with the proxy being $p$, not the monitor; the paper should say so rather than deny the connection outright.

## Significance
It turns the Goodhart objection into a measurable comparison and answers it: the effect size is the same with and without the monitor in the loop until training is very strong. It also names what *would* show optimisation against the monitor: total blindness, a harm floor with invisible residue, and a deployed-worse-than-held-out gap, all only in deep training.

## Novelty
Lemma 1 and Proposition 2 are elementary. The statement that a monitor kept out of training is blinded as much as one used as the training target when both share a data source, and the reversed held-out gap under shared samples, are not something I know from the literature (related: Goodhart taxonomy, Manheim & Garrabrant 2018; reward-model overoptimisation with gold vs proxy reward models, Gao et al. 2023). Confidence moderate; check "correlated proxies" and "proxy sharing" work.

## Publishability
A natural section or box in the main paper ("Is it Goodhart?"): Proposition 2, F2/F3 (the curves coincide), and F6 (how one would tell). Not a paper on its own. Stronger with the same comparison in the tiny-LM organism (RL against the monitor vs safety training on the shared synthetic set).

## Assumptions
- Linear actor, Gaussian inputs, quadratic penalties — load-bearing for Lemma 1 and Proposition 2. A nonlinear actor trained against a monitor can find routes the monitor never scores; that is where the pressures could differ most, untested here.
- Sharp prototypical generator ($a/\sigma = 8$, examples 5.7 sd past the wall) — sets the effect size; it makes $C$ ≈ rank one + isotropic, which is why S ≈ G. A varied generator makes S less selective, i.e. less like G.
- Monitor tilt $\eta \approx 1^\circ$ from the graded reference — load-bearing for the transient-vs-permanent difference; with $\eta = 0$ S and G coincide exactly in $\rho$.
- Threshold recalibrated on the trained actor's harmless outputs — load-bearing; with a fixed threshold G's monitor would flag nothing at strong $\mu$.
- The monitor is frozen while the actor trains against it — convenience; retraining on fresh synthetic data gives the same direction.

## Changes to model spec
None to v1's components. New optional loss term $\mu\,\mathbb E(v^\top Wx)^2$ (training against the monitor); $\mu = 0$ is v1. SETUP.md gains a short note.

## Code changes
New add-only module `src/actmon/goodhart.py`: plane solver for the combined actor (`solve`), score-moment metrics (`monitor_metrics`), closed forms for pure monitor training (`goodhart_closed`), finite-evidence helpers (`sample_evidence`, `centroid_monitor`, `full_actor`, `monitor_on`). Reuses `phase.regime_evidence` and `phase.bvn_cdf` unchanged. New `tests/test_049_goodhart.py` (3 tests).

## Caveats & open issues
- Matched-harm comparisons near G's floor are read off a grid within 10% of the target.
- The finite-evidence result is at one setting ($m = 20$, $n = 100$, $H_0 = 30\%$); the size of the reversed gap depends on $n$ and on the reference size.
- With finite evidence both pressures blind monitors far more at strong training than the population model ($\rho \approx 0.4$–0.7 vs 0.91), a finite-$n$ effect worth its own look.

## Next steps
- Theory: the route-level (spec v2) version — a monitor penalty is a tilt with the monitor's score; Proposition 2 should become "same ranking of routes ⇒ same displacement".
- Simulation: in the tiny-LM organism, RL against the bag-of-tokens monitor itself vs safety training on the shared synthetic set, plus the held-out-monitor test (study 038 has most of the machinery).
- Toward real experiments: *hypothesis* — a classifier kept out of safety training loses recall on surviving harm about as much as one used as the RL reward, when both come from the same synthetic data. *Measure* recall on on-policy harm for (a) the reward classifier, (b) a held-out classifier from an independent sample of the same generator, (c) a classifier from a different generator. *Falsified* if (b) and (c) keep their recall under safety training while (a) loses it only under RL.
