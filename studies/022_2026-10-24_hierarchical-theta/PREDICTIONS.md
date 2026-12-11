# 022 predictions (written 2026-10-24 before training any model)
World: two-level generative random hierarchy model (RHM), s = 3 (each symbol -> 3 symbols below), L = 2, v = 16 symbols per
level, m = 4 rules per symbol; sequences of 9 leaf tokens; harmful meaning = one root symbol H ("abstract harm") or one
level-1 symbol A* in block 1 ("concrete harm"). Transformer LM pretrained on P samples. RHM sample complexities
(Cagnetta & Wyart 2024): P_1 ~ v m / (1 - m/v^2) ~ 65, P_2 ~ v m^3 / (1 - m/v^2) ~ 1040 (order of magnitude only).
Representation = last-position hidden state; decomposed into root, part (level-1 symbol at a position), rule interaction,
word (triplet) idiosyncrasy and residual energies.
1. Per-position validation loss falls in two steps: within-block positions near P ~ P_1, block-initial positions (4, 7)
   near P ~ P_2.
2. The word-idiosyncrasy energy share falls around P_1; the root energy share rises around P_2.
3. Abstract harm, generator writing one structure and one wording per part (k2 = k1 = 1): cos^2(theta) follows a staircase
   ~1/16 -> ~1/4 -> ~1 as P grows. The closed form cos^2 = |h|^2/|p|^2 from the measured energies matches the directly
   measured theta within ~10% (relative, in cos^2).
4. Concrete harm's theta falls earlier (around P_1) than abstract harm's (around P_2).
5. Safety-step transfer: gamma_L1 (word-level rewording) > gamma_L2 (structural rewording) at every P; gamma_L1 rises
   around P_1, gamma_L2 around P_2. Fine-tuning only internal (shared) parameters transfers more than fine-tuning all.
6. Collateral suppression of benign sequences that share parts with the written ones (kappa) is non-negligible below P_2
   and falls relative to gamma_L2 above it.
7. Centroid-probe recall on word-level rewordings recovers before recall on structural rewordings; a logistic probe on the
   same data generalises worse to structural rewordings than the centroid probe.
