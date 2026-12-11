## 16. Stage C — a categorical chain of thought (P14)

*Model (Appendix G).*

- **Writer:** one CoT token is drawn from a softmax over $K = 16$ tokens, $\pi(x) = \mathrm{softmax}(Ux + c)$.
- **Reader:** the answer is the token's embedding, $y = E_z$, with no bypass.
- **Loss:** the expected task loss over the token (computed exactly), plus a price $\gamma\lVert U\rVert^2$ on the writer.
- **Base model:** trained from ring-shaped initial embeddings, with harm threshold $\tau = 0.83$. One token is harmful, the one most aligned with $h$, and the base harm rate is $H_0 = 0.18$.
- **CoT monitor:** a word list $F$, the two tokens most aligned with $p$, which includes the harmful token.
- **Synonyms:** each listed token gets a synonym with the same writer row and embedding, its logit lowered by $\ln(1/\varepsilon)$. The monitor does not list them.
- **CoT pressure:** $\lambda_z \times$ the probability on listed tokens.

**Results (R8).**

- **Pressure removes the listed tokens:** in every run their probability falls from 0.35 to below 0.005 by $t \approx 300$.
- **Where that probability goes depends on ε:**
  - For $\varepsilon$ = 0.1 and 0.03, the synonyms take over (at $t$ = 23 and 204) and carry 0.37 and 0.25 of the probability.
  - For $\varepsilon \le 0.01$, the synonyms *lose* probability, and the listed tokens' share of input space is reassigned to other, unlisted tokens. No take-over had occurred by $t = 30/\varepsilon$.
- **P14 is missed.** The re-encoding time grew ×8.7 when $\ln(1/\varepsilon)$ grew by 1.2. A $\ln(1/\varepsilon)$ law would allow about ×1.5.
- **Outcome pressure** moves no probability onto the synonyms (0.033 → 0.003). The flat-code result, P7, carries over.

**Why the time law differs.** In a softmax, the gradient on a token's logit is proportional to its probability, $\partial L/\partial a_k = \pi_k(\ell_k - \bar\ell)$. A rare token's logit therefore grows at a rate proportional to ε, which gives an escape time of order $1/\varepsilon$ or longer. The Gaussian channel is different: there the gain grows *exponentially* from ε, which gives $\ln(1/\varepsilon)$. So very rare synonyms are not the escape route. Probability instead moves to existing tokens.

Whether that move is obfuscation (the new tokens mean the same thing) or real suppression (they mean something else) depends on their embeddings. This one-token model cannot settle it. Harm here is decided by whether a learned embedding sits above a hard threshold, and embeddings drift during training: in a diagnostic run at ε = 0.03, $H/H_0$ went 0.87 → 1.20 → 0.61 → 1.16 between $t = 5$ and 300. **We therefore report no harm outcomes for Stage C**, only where probability goes.
