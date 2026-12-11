# 023 hypotheses (stated 2026-10-24 before running the diagnostics)
1. Small-P failure of 022's closed form: neglected cross terms; a corrected form should close it.
2. Small-P plateau cos2 ~ 0.14 > 1/16: wordings share tokens, so their representations are not independent.
3. P = 3000 anomaly (gamma_L2 > gamma_L1): noise or cross terms at small |h|^2.
4. Whole network transfers less than readout: internal layers learn the written requests specifically.
5. Over-refusal flat at ~0.13: shared parts in the structure idiosyncrasy; should be predictable from the parts.
6. Logistic probe beats centroid: it down-weights directions benign sentences occupy (dual-use parts); a whitened
   centroid and/or training with dual-use negatives should account for it.
7. P = 300 overfitting: coarse early stopping; retraining should not change conclusions.
8. Study 021's c ~ 7: the softmax overfits the unpredictable synonym choice; c should grow with training length and
   shrink with weight decay.
