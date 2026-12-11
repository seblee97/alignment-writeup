## 21. Next steps

**Theory**

- **The learning threshold.** Compute the separatrix in closed form, for both learning (P1) and re-encoding, as one object.
- **Shared-threshold monitors.** Compute the content monitor's recall for a mixture of routes with the same computation and different harm loadings. This predicts P7's drop.
- **Synonym escape when a competitor dominates.** Work out the logit dynamics behind P6's stall.

**Simulation**

- A reader with a linear component (or ReLU), to see whether the stable origin survives.
- Per-sample CoT costs (length), i.e. M1's feedback as a phenomenon.
- Larger SGD noise and Adam with momentum near the threshold.
- Stage C (A1 relaxed). Parity predicts it cannot help pass 1 target even-in-x harm.

**Toward real experiments**

- **Hypothesis:** training against a CoT monitor in a reasoning model obfuscates mainly by (a) shifting to strategies that do the same computation under other descriptions, and (b) re-using phrasings already in partial use. It rarely invents new codes.
- **Measure:**
  - the base model's usage of the phrasings and strategies the trained model ends up using;
  - CoT-monitor recall split by strategy;
  - KL to base on the CoT.
