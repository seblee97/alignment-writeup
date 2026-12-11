# 026 predictions (written 2026-10-26 before any 026 run)
Study 025 found that, with one written harmful sentence, Adam fine-tuning of the whole network memorises it (no transfer)
while SGD and readout-only training generalise. Question: does this survive many, diverse written examples, low-rank
adapters, and several harmful topics trained together?
1. Diversity. Under Adam (whole network), transfer to new wordings rises with the number of written wordings per part
   (k1) and exceeds 0.8 by k1 = 3; transfer to new structures stays below 0.3 for every k2 <= 3. Under SGD transfer to new
   structures exceeds 0.6 for every generator.
2. Adapters. Rank-4 LoRA on every block's MLP, trained with Adam, transfers more than full Adam fine-tuning (the low rank
   limits memorisation of individual sentences) but less than readout-only training.
3. Mechanism. The share of the parameter update falling in blocks 1-2 (plus embeddings) is > 0.8 under Adam and < 0.5
   under SGD, and across all conditions it predicts low structural transfer (rank correlation < -0.6).
4. Several harmful topics together (4 topics jointly) change per-topic transfer little (< 0.1) under SGD; under Adam they
   raise it (shared refusal features are cheaper than four memorised sets).
5. Over-refusal (B-share transfer, p(REFUSE | unrelated)) grows with written diversity under SGD/readout and stays ~0
   under Adam.
