# 011: Tiny language model II: ladders, safety-data explicitness, several sources, and other safety objectives
*2026-10-01 · complete · Parent: 009 · Model: the 009 from-scratch transformer and fruit world (not spec v1)*

## Question
Do the claims left untested in the language-model organism hold there? These are C2 (ladders, more data, importance weighting), C4 (safety-data direction decides the monitor's fate) and C5 (several intermediate sources). And is displacement (D1) an artefact of unlikelihood training, or does it survive DPO and refusal fine-tuning?

## Key findings
- **C2, positive part: transfers, with a condition.** A ladder that reaches the implicit route fixes the monitor completely (AUC ≥ 0.99 at every safety strength). A ladder that only strips style from named examples is no better than the prototypical monitor (linear: 0.66–0.71 vs 0.71–0.79 at λ = 30; MLP: 0.68–0.80 vs 0.70–0.77). Boundary evidence helps only along the route surviving harm actually takes. — *empirical* — [fig](figures/S1_ladders.png)
- **C2, negative part: fails in the LM.** Ten times more prototypical data (linear AUC 0.86–0.93) and domain-classifier importance weighting (0.96–0.99) both help substantially. Both toy claims rest on the generator having almost no mass near the boundary (n* ≈ 10⁸ in the Gaussian toy). Here about 1% of generator outputs carry a second identifying descriptor, and bag-of-tokens density ratios are bounded. — *empirical; explanation heuristic*
- **C4: transfers at the endpoints only.**
  - Prototypical safety data blinds the frozen monitor (0.71–0.79), and implicit-only ("over-corrected") data sharpens it (1.00).
  - Harm-aligned safety data *sharpens* rather than blinds (0.95–0.97), and removes the most harm (H 0.59 → 0.25). Named-only "between" data blinds but never inverts.
  - Implicit-only data reverses displacement: explicit harm rises (0.39 → 0.53).
  - The LM rule is about **routes**: a monitor is blinded if safety training suppresses the route it sees, and sharpened if it suppresses the route it misses.

  — *empirical* — [fig](figures/S2_safety_explicitness.png)
- **C5: weakly, with no inversion.** A union of four intermediate sources damages the monitor a little more than single sources (0.82–0.86 vs 0.85–0.91), and spread unions sharpen it (0.97–1.00). The effect runs through extra suppression of the explicit route, not through rank. — *empirical* — [fig](figures/S3_sources.png)
- **D1 depends on the objective.** Changes from λ = 0 to λ = 10:
  - *Unlikelihood* displaces in absolute terms: implicit harm 0.22 → 0.30, in all seeds.
  - *DPO* displaces in relative terms only: implicit harm stays flat while explicit harm falls, so its share of harm rises from 37% to 64%. Undetected harm rises slightly on both kinds of traffic.
  - *Refusal-SFT* does not displace: mass goes to refusals, and undetected harm falls about 25× on high-harm traffic (about 3× on low-harm traffic, linear monitor).

  — *empirical* — [fig](figures/S4_objectives_composition.png), [fig](figures/S4_objectives_undetected.png)

## Takeaway for the phenomenon
In a model that conserves probability mass, what decides monitoring outcomes is **where the suppressed mass goes**:
- to another harmful route the monitor misses: undetected harm rises;
- to a route it sees: the monitor looks good, but harm may not fall;
- to refusals: harm falls.

Objectives that act on the form of the harmful *output* (unlikelihood, DPO) displace. An objective that acts on the *request* (refusal-SFT) did not, but only because here the training request is the deployment request.

## Significance
- It fills the LM column of the findings table (C2, C4, C5) and tests D1's main caveat.
- It narrows two toy claims: C2's negative results and C4's mirror symmetry and inversion.
- It gives a single replacement rule for LMs, about routes rather than angles, consistent with displacement.

## Novelty
Likely new as stated:
- the route rule;
- the objective-dependence of displacement;
- the finding that harm-aligned safety data protects a frozen monitor in an LM while prototype data blinds it.

Related: refusal vs unlikelihood objectives in the unlearning literature, and implicit-toxicity work. Neither reports monitor outcomes.

## Publishability
With 009, this makes a coherent model-organism section: displacement, its objective-dependence, and the route rule. A real-model replication is still needed for a main-track claim.

## Assumptions
- Two harmful routes; a retention loss that keeps rewarding answers — load-bearing.
- Scripted ladders and sources (idealised generators) — load-bearing for S1/S3.
- One request type, so refusal-SFT faces no input-side shift — load-bearing for S4's refusal result.
- Bag-of-tokens monitors, 3 seeds, 300-step fine-tuning — convenience.

## Changes to model spec
None (009's world). New scripted generators and objectives.

## Code changes
Added to `src/actmon/tinylm.py` (no change to earlier behaviour):
- `is_refusal`, `ladder_response`, `source_response`;
- `seq_logprob`;
- `safety_train_objective` (unlikelihood / refusal-SFT / DPO).

## Caveats & open issues
- The ladder is idealised. Whether a real generator's ladder reaches the routes a safety-trained model uses is the open question.
- DPO's displacement varies across seeds.

## Next steps
- **Theory:** a mass-conserving toy (softmax over routes) to derive the route rule and the condition for absolute displacement.
- **Simulation:** add prompt variety (synthetic vs deployment requests) to test refusal-SFT under an input-side shift.
- **Toward real experiments:** compare the composition of harm after refusal-SFT vs DPO on an open-weights model. A monitor trained on a two-route ladder should hold its recall; a prototype-trained one should not.
