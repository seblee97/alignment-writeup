## 18. Results and discussion

**What a CoT monitor is, in this model.** Feeding the CoT back as input gives it two properties. It has a price: reading noisy reasoning passes sampling noise into the answer. And it has a free code: the loss does not care which CoT directions carry which content. Everything else follows from these two:

- **Outcome-based training** leaves the code where it is. A CoT monitor then behaves exactly like an output monitor with its own prototype. It fails only through v1's prototype blind spot, amplified by the channel factor χ, or through unfaithfulness.
- **Training against the CoT monitor** breaks the code's freedom. Where spare directions exist, the optimum moves the penalised content into them. Harm returns to its base rate and the monitor is at chance.

**When the obfuscation appears.** Under gradient descent there is first a phase of real suppression, then a plateau of length $\ln(1/\varepsilon)/\Lambda$ set by how much the base model already uses the alternative directions, then re-encoding. Both the clock and the endpoints are predicted from base-model quantities to within 1–3% (P5, P10). This gives a mechanism for "first better, then obfuscated" (Baker et al. 2025, from memory).

The plateau is fragile in two ways:

- **Optimiser.** Under sign descent, a stand-in for Adam, the plateau disappears: the content leaves the monitored direction almost immediately, whatever ε is (P12, under A1).
- **Token structure.** In a categorical CoT, rare synonyms are *slow*: a softmax grows a rare token only in proportion to its probability (P14). The escape then goes through tokens that are already in use.

So the clock is specific to a continuous channel under gradient descent. The endpoint is not.

**What prevents it.** A language prior, KL retention on the CoT distribution, above $\beta_c$ stops re-encoding completely. Below it, re-encoding is partial (P6). $\beta_c$ is computable from base quantities and is at most $\lambda_za_e^2$, the strength of the CoT penalty's prototype. This is a quantitative form of "keep the CoT close to the base language".

**Drift without pressure.** Under outcome-only training the code is flat. Full-batch training leaves it still; minibatch noise moves it, faster than diffusion; retention caps the motion (P7, P7b). Even without CoT pressure, CoT legibility can erode through gradient noise, which argues for retention on the CoT in any long training run.

**Unfaithfulness is about the CoT's signal-to-noise ratio, not its share** (P3, corrected). A CoT that carries most of the content is a good monitor even if the forward pass also computes part of it. One that carries a minority of it is weak well before it carries none.

**Which monitor survives what** (figure R5, recall at 5% false-positive rate):

| | Output | CoT | Activation, frozen | Activation, refitted |
|---|---|---|---|---|
| Re-encoding (S) | 0.91 | 0.05 | 0.05 | 0.65 |
| Base | 0.91 | 0.91 | 0.66 | 0.66 |

- Refitted activation probes survive re-encoding because their direction is defined through the actor's own map.
- Frozen probes do not.
- No monitor escapes the prototype blind spot.

In the linear-Gaussian model a pre-sampling probe is never better than the output monitor with the same prototype: harm that comes from sampling the reasoning is invisible to it. Its levels depend on the nuisance-noise dial $\sigma_u$.

**Surprises.** Three:

- the gradual loss of faithfulness (P3);
- sign descent sending content into directions used by other contents, not only into spare ones (P12);
- the categorical channel's algebraic rather than exponential escape (P14).
