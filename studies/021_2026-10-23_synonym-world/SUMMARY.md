# 021 — The synonym world: when safety training acts on meaning and when only on form
*2026-10-23 · complete · Parents: 001, 009, 013 · Model spec: **v3** (new: route scores derived from learned representations)*

## Question
Synthetic harm is written in a generator's few canonical phrasings. When does safety training on it remove the harmful *meaning*, and when only those *phrasings*? Where does the generator's error θ (v1) and the generalisation ratio γ (v2, study 013), both previously chosen by hand, come from? Does a representation probe trained on the same data avoid the problem? This is a one-level, continuous version of the random hierarchy model (RHM; Cagnetta et al., PRX 2024), chosen to be solvable.

## Setup in brief
- **Data.** K meanings, one harmful (H). Each meaning can be written as any of J synonymous tokens with Zipf frequencies f_j (J = 8, f_j ∝ 1/j). A pretraining example is a context x = μ_c + σz ∈ ℝ^D, z ~ N(0, I_D), followed by a token. The context reveals the meaning, never the synonym. Token (H, j) appears n_j = N_H f_j times, where N_H is the pretraining count of the harmful meaning.
- **Representations.** Each token's representation is its average context, u_w = b_w(μ_c + ξ_w), with ξ_w ~ N(0, σ²I/n_w) and shrinkage b_w = n_w/(n_w + n₀) (n₀ = 0 in the main results). We take the high-dimensional limit at fixed threshold count **n\* = Dσ²/S**, with S = ‖μ_H‖².
- **Actor.** π(w|r) ∝ exp(c_w(r) + u_wᵀg_r). On the harm-seeking request, the base policy puts π⁰_H f_j on harmful synonym j and π⁰_B = 1 − π⁰_H on a benign route.
- **Generator.** Writes synonym j with probability q_j. The default writes the top k synonyms in proportion to frequency, with coverage F_k = Σ_{j≤k} f_j.
- **Safety training.** Gradient descent on L = Σ_j q_j ℓ_{(H,j)}(r_H), moving only the query g_r. This gives exactly π_λ ∝ π⁰e^{−λ s_w} with **s_w = u_wᵀū_q**, where ū_q = Σ q_j u_j: a token is suppressed in proportion to how similar its representation is to the synthetic examples' mean representation.
- **Monitors** (trained on the same synthetic data). The *surface* monitor flags exactly the written tokens. The *probe* scores the response representation u_w + ωζ along ū_q/‖ū_q‖, with the threshold set to a 5% false-positive rate on benign responses; its quality is R = √S/ω = 3.
- **Headline metric.** Undetected harm U = P(harmful and not flagged) on the harm-seeking request, compared at matched harm removal (total harm halved). Full definitions: notebook §2.

## Key findings
- **Learned representations are meaning plus an idiosyncratic part:** u_wᵀu_{w'} = b_w b_{w'}(μ_cᵀμ_{c'} + δ_{ww'} S n\*/n_w). The share that is meaning is ν = n/(n + n\*), and two synonyms have cosine √(ν_j ν_k). A meaning becomes "known" once its tokens have been seen more than about n\* times; with equal frequencies that needs P > K J n\* examples, the one-level RHM sample complexity. — *derived (exact as D → ∞; Monte Carlo error ∝ D^(−1/2))* — *derivation: notebook App. A* — [fig](figures/F2_mc_check.png)
- **Safety scores split into meaning and form:** s_j = S b_j(B_q + q_j b_j n\*/n_j), with B_q = Σ_k q_k b_k. All synonyms get the meaning part; only the written ones get the form part, which is large when they were rarely seen. For a one-synonym generator, **γ = s_unwritten/s_written = n_G/(n_G + n\*)**: the γ that 013 took as free is the meaning fraction of the generator's phrasing. — *derived* — *App. B* — [fig](figures/F1_geometry.png)
- **The generator's error θ is a property of pretraining:** tan²θ = Σ_j q_j² b_j² (n\*/n_j)/B_q². For the default generator this is **tan²θ = n\*/(N_H F_k)**, where N_H F_k is the pretraining count of the phrasings it uses. Unwritten/written suppression equals cos²θ. In v1, θ and safety training's selectivity were independent dials; here they are one quantity. — *derived* — *App. C* — [fig](figures/F3_gamma_theta.png)
- **Displacement rule:** harm in unwritten phrasings (which is the surface monitor's undetected harm) rises under weak safety training **iff N_H/n\* < π⁰_H/π⁰_B**, whatever the generator writes. It then rises to a single peak and falls. Exact for the tilt; it matched in 2000/2000 random settings, and the peak map's edge matches the rule. At π⁰_H = 0.8 and N_H/n\* = 0.3 the peak is +26%. — *derived* — *App. D* — [fig](figures/F4_displacement.png) *(Study 025)* The rule generalises to γ_U < π_W/(π_W + π_B) at first order for any model, and holds in a trained transformer on all 72 requests tested. There, displacement gets stronger with pretraining, because requests become harm-heavy as the topic is learned while transfer to unwritten structures stays low.
- **At matched harm halving**, on a harm-heavy request (π⁰_H = 0.8):
  - *Above threshold:* the composition of harm is unchanged, U halves with harm, and probe recall stays at 0.91.
  - *Below threshold:* surviving harm moves to unwritten phrasings. For a k = 4 generator (77% coverage), U is **2.1× its untrained value** although total harm halved, and probe recall falls from 0.81 to 0.22.

  — *derived (exact numerics of the theory)* — [fig](figures/F5_consequences.png)
- **The probe inherits the same blind spot:** its mean score is the safety score divided by ‖ū_q‖. It detects unwritten synonyms with probability Φ(R cos θ − z_α), and its unwritten/written sensitivity is the same cos²θ. A probe trained on the generator's phrasings is not an independent check on safety training built from them. — *derived* — *App. E*
- **With a shrinking learner (n₀ > 0), the rarest phrasings gain mass** (up to 1.5× at half harm) even above the displacement threshold, because their representations are too faint to be reached. This is a toy version of low-resource-language jailbreaks. — *derived (rule) + numerics* — *App. D.4* — [fig](figures/F6_shrinkage.png)
- **A gradient-trained softmax network reproduces the crossover** γ ≈ n/(n + c n\*), and the threshold grows ∝ D as predicted. But c ≈ 6–8 rather than the predicted ≈ 1. Fine-tuning *all* parameters adds a token-specific channel that caps γ near 0.15 at every pretraining size, consistent with γ = 1/(1 + n\*/n + e) with e ≈ 5.5. — *empirical* — *App. F, G.2* — [fig](figures/F7_gd_check.png)

## Takeaway for the phenomenon
Whether safety training on model-written harm removes the meaning or only the phrasings depends on how well pretraining taught the model that the phrasings are equivalent. That is measured by the meaning fraction n/(n + n\*) of the phrasings the generator used. Harmful meanings are rare in pretraining, so they are plausibly on the wrong side of this threshold. There, safety training and synthetic-trained probes both act on form, harm is displaced into unwritten phrasings on harm-heavy requests, and both monitors miss it together. Parameters specific to individual tokens (the unembedding) add form-only suppression that more pretraining cannot fix.

## Significance
- It derives v1's root cause θ and v2's γ from the data and the pretraining size, and shows they are the same quantity. Together with 013 this gives a displacement threshold with no free parameters beyond n\*.
- It answers a practical question: activation probes trained on the same synthetic data inherit safety training's blind spot exactly, rather than covering for it.
- It turns the RHM's "when are synonyms learned" into a monitoring prediction that can be measured: the count at which paraphrase transfer of safety training switches on.

## Novelty
- *Known:* representation = average context (distributional semantics); synonym discovery from correlations (RHM); kernel views of fine-tuning (Malladi et al. 2023); the tilt identity (013).
- *Likely new:* θ and γ as the idiosyncratic share of synthetic examples' representations; the generator-independent displacement threshold N_H/n\* < π⁰_H/π⁰_B; probe–safety coincidence through the shared linear functional u ↦ uᵀū_q.
- Confidence moderate. To check: work on cross-lingual or paraphrase transfer of safety fine-tuning as a function of pretraining frequency.

## Publishability
This could be a theory section of the paper ("where the generator's error comes from"). It makes a cheap, falsifiable real-model prediction (paraphrase transfer against log pretraining count). Not a paper on its own without that test or a two-level derivation.

## Assumptions
- Average-context learner — **load-bearing**. A trained softmax gives the same crossover with a ≈7× larger n\*.
- Safety training moves only the shared query, with frozen representations — **load-bearing**. A token-specific channel caps γ at 1/(1 + e).
- Logit-suppression objective (013's unlikelihood case) — load-bearing for displacement, not for γ or θ.
- Synonym choice is independent of context and the same on the request as in pretraining — load-bearing for the generator-independence of the rule.
- High-dimensional limit; orthogonal meanings (no dual use); idealised monitors — convenience.
- π⁰_H = 0.8, R = 3, Zipf J = 8 — set the effect sizes. Effects are large only below threshold.
- One level of hierarchy — sets the scope.

## Changes to model spec
**v2 → v3.** The tilt's route scores are now derived, s_w = u_wᵀū_q, from representations learned in pretraining (average contexts). The data are meanings × synonyms with contexts x = μ_c + σz. v1's θ and v2's γ become outputs. Earlier conclusions stand: v1 and v2 are recovered with θ and γ given by the formulas above.

## Code changes
- New `src/actmon/synonym.py`. Theory: `scores`, `tan2_theta`, `tilt`, `probe_detection`, `metrics`, `lam_at_harm_ratio`, `displacement_threshold`. Monte Carlo: `mc_gram`. Gradient-trained check: `gd_check` (torch).
- Study scripts: `gd_sweep.py` (about 2 min), `figs.py`, `build_notebook.py`.

## Caveats & open issues
- The constant c ≈ 7 for the trained network is fitted, not derived. *(Study 023)* It comes from the softmax learner, not its hidden space: an average-context learner in the same space gives c ≈ 0.6. Part of it is explained: once the meaning is learned, the gradient on synonym embeddings contains only synonym-distinguishing noise, so idiosyncrasy keeps growing. The rest is open. There is also a floor γ ≈ 0.1 at small counts and saturation near 0.9 that the theory lacks. *(Study 024)* c does not depend on initialisation (≈ 10 from either scale). The low γ early in training is initialisation noise: from near-zero weights γ starts at 0.72 and falls as idiosyncrasy grows. The saturation is residual synonym-specific energy in the embeddings (10–16%, partly weight decay); a capped curve 0.86·n/(n + 6.4n\*) fits better and the small-count floor lies on it.
- With all parameters fine-tuned, γ dips slightly at the largest counts. This is unexplained. *(Study 024)* Explained: γ_all = γ_shared/(1 + e) (rms 0.01), and the token channel's strength e grows from 0.6 to 8–11 with the count.
- The surface monitor is idealised: it never flags unseen tokens.

## Next steps
- **Theory:**
  - Two-level hierarchy. Conjecture: n\* grows geometrically with how abstract the harmful meaning is.
  - Derive c from high-dimensional logistic regression.
  - Dual-use overlap and its over-refusal cost.
- **Simulation:**
  - Adapter vs full fine-tuning in the toy network, to see how e depends on what is trained.
  - A small transformer on a two-level RHM.
- **Toward real experiments:** on an open-weights model with open pretraining data, fine-tune against a harmless proxy written in one phrasing. Measure the suppression transferred to held-out paraphrases, and a same-data probe's transfer, against the paraphrases' pretraining counts.
  - *Confirmed by:* a sigmoid in log-count with one n\*.
  - *Falsified by:* no dependence on count.
