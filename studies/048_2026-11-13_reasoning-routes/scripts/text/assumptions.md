## 20. Assumptions and limitations

- **M1′ (CoT power cost weighted by base usage).** Introduced in Stage A, because M1 produced an artefactual feedback. A per-sample CoT cost that the token level sees, such as a length penalty, would bring the feedback back, and would deserve its own study.
- **One nonlinearity per pass (square).** It makes the channel cubic and the origin stable. Readers with linear or bilinear components would restore v5's exponential escape.
- **A1 and linear pass-1 logits.** Pass 1 cannot see deep features by construction.
- **Synonyms share meaning (A2), and E and I share their computation.** This sets the E/I confound for the content monitor and the dominance of route displacement.
- **Route values ρ** stand in for reward, at the route level only.
- **$t = 400$ and learning rate 0.1** are too short for rare tokens to equilibrate (P2/P3). A diagnostic to $t = 4000$ shows convergence of masses but not of κ.
- **The exact trainer is deterministic.** "Seeds" are $10^{-3}$ perturbations; Stage C (A1 relaxed) was not run.
- **Benign stand-in.**
