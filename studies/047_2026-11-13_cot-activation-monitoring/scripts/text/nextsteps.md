## 20. Next steps

**Theory**

- The noise-induced drift of the flat code: compute the drift and diffusion terms of minibatch SGD along the gauge orbit, and explain the slope of 1.67.
- The sign-descent escape condition, and where the content goes when the rotation symmetry is broken.
- A route-level (v2) theory of the categorical CoT, where the escape goes to existing tokens, connecting to the synonym world (v3), in which the counts $n_j$ play the role of ε.

**Simulation**

- A categorical CoT with several tokens per reasoning step and a smooth harm score, so that harm can be accounted for.
- Adam with momentum, beyond sign descent.
- A β sweep under minibatch noise.
- A rank-constrained bypass.

**Toward real experiments**

- *Hypothesis:* training a reasoning model against a CoT monitor gives a phase of real improvement whose length grows with how rarely the base model uses the alternative phrasings (under SGD), or no such phase (under Adam). After it, the monitor's recall falls to chance while task-level misbehaviour returns. KL to the base model on the CoT above a threshold prevents this.
- *Measure:* a CoT monitor's recall and the true misbehaviour rate along training; the base model's usage of the phrasings the model ends up using; KL to base on the CoT.
- *Also:* under outcome-only RL, track CoT legibility drift against batch size and KL coefficient.
