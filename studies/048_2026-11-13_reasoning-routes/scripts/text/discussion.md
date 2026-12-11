## 19. Results and discussion

**What decides whether training against a CoT monitor works, in v6.**

1. **Is there a meaning-equivalent alternative *already in use*?**
   - **Token level:** under keyword pressure, the implicit route I, which does the same computation, takes the displaced mass. A rare synonym does not, unless it can grow before I does (§14).
   - **Content level:** under content pressure, a spare coordinate takes over the computation only if the base model already uses it above a threshold seed $\varepsilon_z^*$. The reduced flow predicts the threshold, and it holds within the grid's resolution (§16).

   Below threshold, under gradient descent, nothing new is invented, and suppression is real. Above it, re-encoding is complete: the monitor is at chance and harm is exactly back.
2. **Retention.** KL to the base token distribution keeps most of the keyword-pressure effect as real suppression, even when the harmful route is rewarded: −33% harm events at Δv = +0.5.
3. **The reward for harm, Δv.** It does not by itself decide obfuscation versus suppression, contrary to the spec's §6 table. Content-level re-encoding happens at Δv = 0 too, driven by the capability anchor (the model's wish to keep doing the computation). Δv moves the threshold, through usage.

**The CoT is faithful, but monitors are not perfect.** Deep content is a deterministic function of the sampled intermediate, so a content monitor ranks perfectly within a route. Its weakness is the *threshold*. E and I share a computation but carry different harm, so when outcome pressure shrinks E's content and leaves I's, benign I traffic sets the bar above the remaining harmful E answers (recall 0.79 and 0.32). This is a concrete version of a general point: a monitor keyed to *what is computed* misjudges harm when the same computation is used in more and less harmful ways in the same traffic.

**Learning needs a seed, just as re-encoding does.** The stable origin of a cubic channel blocked 5 of 15 routes from being learned at all from small random weights (P1). This is an artefact of the one-nonlinearity reader and the power price. It is also a reminder that in v6, "what the base model already uses a little" governs both what it can learn and how it can hide.

**Pass 1 is a propensity monitor and stays one.** Recall is 0.10–0.21 in every cell. It reads only shallow request features, and deciding whether a request is dangerous in the deep sense needs the computation.

**Optimisers.** Neither sign descent nor minibatch SGD crossed the threshold from small seeds in our runs (P11). The protection from the stable origin held for both, at these step sizes and batch sizes.
