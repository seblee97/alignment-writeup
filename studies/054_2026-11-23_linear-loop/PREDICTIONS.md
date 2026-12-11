# 054 — PREDICTIONS (frozen before any numerics)

Model: v1 with the actor replaced by a tied linear loop, h_0 = 0, h_{t+1} = A h_t + B x,
output y_t = h_t (depth-t output); training at depth T on v1's loss
||W_T - T||_F^2 + lambda tr(W_T^T C W_T), W_t = S_t(A) B, S_t(A) = sum_{k<t} A^k.
Base loop: A_0 = alpha I, B_0 = s/S_T(alpha) I (exact at depth T). Defaults: s = 1, theta = 15 deg,
a = 4, sigma = 0.5 (prototypical C = sigma^2 I + a^2 p p^T), H0 = 30%, prototype monitor v = p,
tilted monitor v at angle eta in {1, 5} deg from p toward h, alpha = 5%.

Theory done before writing this file (notebook appendices A–D):
- reduction: A, B stay polynomials in C, so the loop splits into one scalar loop (a_j, b_j)
  per eigendirection of C (p, and the rest);
- conserved quantity of gradient flow per direction: I = b^2/2 - Q_T(a), Q_T' = S_T/S_T';
- T = 2: endpoint b^2 = (K + sqrt(K^2 + 4 g*^2))/2, 1 + a = g*/b, K = b0^2 - (1+alpha)^2;
  with s = 1, alpha = 0: b = 1 + a = sqrt(g*), g* = s/(1 + lambda c_j).

| | Prediction | Confidence |
|---|---|---|
| P1 | Full-matrix gradient descent (m = 6) converges to v1's W* at depth T: max entry error < 1e-4 | high |
| P2 | A and B stay diagonal in C's eigenbasis (off-diagonal < 1e-8) | high |
| P3 | Per-direction endpoints match the conserved-quantity prediction within 1e-3 (T = 2 closed form; T = 4, 8 by root-finding) | high |
| P4 | Prototype monitor (v = p) reading h_t: its correlation with the depth-T harm score is the same at every t >= 1 (exact), so its recall is too | high (rigorous) |
| P5 | alpha = 0: the selectivity r_t = w_{t,q}/w_{t,p} is below r_T at every t != T; T = 2: r_1 = sqrt(r_2) exactly | high (T = 2), moderate (T = 4, 8) |
| P6 | alpha = 0: harm of the depth-t output exceeds harm at depth T for every t != T (early exit and extra iterations are both less safe); gains approach b/(1-a) as t -> infinity | moderate-high |
| P7 | Tilted monitor reading h_t, eta > 0: correlation with depth-T harm is higher at t < T than at T (reading an earlier iteration partly undoes the blind spot) | moderate |
| P8 | Early-exit outputs (depth t < T): undetected harm U_t rises with lambda only above a base-rate threshold higher than v1's (~18%), because r_t < r_T | low-moderate |
| P9 | alpha in {0.5, 1}: P5–P6 hold relative to the base model at the same depth | low |
