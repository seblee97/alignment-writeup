# 028 predictions (written 2026-10-26 before any 028 run)

Question: θ is an angle between two centroids in somebody's representation. Whose representation decides whether a monitor fails? Separate the actor (whose safety training selects among routes) from the monitor (whose representation defines its θ_M), and vary the monitor: which layer it reads, how long it was trained, its width, its random seed, and whether it reads the actor's own (drifting) activations.

1. **θ_M depends on the reader.** For a fixed written set, θ_M is larger in earlier blocks and in earlier checkpoints. A second seed of equal capability gives θ within ±2°. A 2× wider reader at equal steps gives θ no larger.
2. **The monitor sets the floor, the actor sets the speed.** Across the actor × monitor grid, recall at harm-halving is explained mostly by the monitor (its θ_M, through its recall on unwritten structures). The actor's identity explains little, because output-side selectivity is high for every actor (γ_U < 0.4). Quantitatively, monitor identity explains > 80% of the variance of recall at halving.
3. **A weak monitor watching a strong actor is worse than a strong monitor watching a weak actor.** At equal total θ budget, the monitor's θ matters more.
4. **Route mixture with θ_M.** Recall at halving ≈ w_W d_W(θ_M) + (1 − w_W) d_U(θ_M), with the actor's route shares w and the monitor's route recalls d. Error < 0.05.
5. **A probe on the actor's own activations degrades more.** A probe trained on the actor's activations before safety training and applied to them after loses more recall than the same probe reading through a frozen copy, because safety training also moves the representation of the written structure. With the threshold recalibrated on current benign traffic the loss is smaller than with a frozen threshold.
6. **How the monitor looks matters too.** In the metric a logistic probe effectively uses (whitened by the benign covariance), θ is smaller than the Euclidean θ, and this smaller θ predicts its better recall.

## Refinement (2026-10-26, written after seeing 027's same-model runs and before any cross-monitor analysis)
027 found that surviving harm collapses onto a single unwritten structure r*, and that r* is the same-model monitor's least explicit unwritten structure in 14 of 25 runs (chance ≈ 8). Added prediction:

7. **Coupling.** The actor's surviving structure is the monitor's least explicit unwritten structure more often when the monitor reads through the actor's own pretrained checkpoint than when it reads through a different seed or checkpoint (where it should be near chance, 1/3). Consequently, at equal θ_M, a same-model monitor's explicitness of surviving harm falls below its unwritten-route average more than a different-model monitor's does.
