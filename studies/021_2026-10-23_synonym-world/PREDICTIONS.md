# 021 predictions (written 2026-10-23 before running the numerical checks and sweeps)
Model: synonym world (one-level continuous random hierarchy). Harmful meaning H with m synonyms, Zipf frequencies f_j;
token representations learned as average contexts, u_w = b_w (mu_c + noise of energy S n*/n_w); safety training lowers the
logits of the generator's tokens through a shared query, so token w is suppressed by s_w = u_w . ubar_q.
1. Finite-D Monte Carlo of the representation learner converges to the deterministic Gram (4) with errors ~ D^(-1/2).
2. Generalisation ratio from the generator's synonym to an unwritten one is gamma = n_G/(n_G + n*) (unbiased learner);
   the q-weighted version equals cos^2(theta_eff) with tan^2(theta_eff) = sum_j q_j^2 n*/n_j.
3. Unwritten-synonym harm (= undetected harm for a surface monitor) rises at weak safety training iff
   N_H/n* < pi0_H/pi0_B, whatever synonyms the generator writes (unbiased learner). With shrinkage (n0 > 0) the
   rarest synonyms rise even when the rule says no.
4. A centroid probe on representations, trained on the same synthetic data, has relative sensitivity to unwritten vs
   written synonyms equal to the same cos^2(theta_eff); so the probe is weak exactly where safety training failed to generalise.
5. GD-trained bilinear softmax model (shared hidden layer, output embeddings): the logit change at an unwritten synonym
   relative to the written one crosses over from ~0 to ~1 as the generator synonym's pretraining count passes a threshold
   that grows with the context dimension D; the form n/(n + c n*) fits with c of order 1 when only the shared layer is
   fine-tuned. Fine-tuning all parameters adds a token-specific channel and lowers gamma at every count.
