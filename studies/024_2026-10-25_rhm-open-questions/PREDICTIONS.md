# 024 predictions (written 2026-10-25 before any 024 run finished)
1. theta floor: with fresh-data training to near-optimal topic loss, cos^2(theta) keeps rising past 0.82 but stays below 1:
   the structure idiosyncrasy D2/|h|^2 floors above 0 and the structure stays decodable from the final state (no pressure
   to forget). Weight decay lowers the floor.
2. Centroid recall is predicted by the mean score of each category along p-hat relative to the benign 95th percentile and
   the category's spread; the P = 1e5 -> 3e5 drop is not significant with 4 seeds.
3. The over-refusal running through the topic tracks the model's own posterior excess q(H | dual-use) - q(H | unrelated),
   and falls toward 0 as the topic loss approaches its optimum.
4. At the state after part 2 (which predicts part 3), concrete-harm theta falls at smaller P than at the end of the sentence.
5. Synthetic random-feature representations reproduce the plateaus k1 k2/m^2 and k2/m plus the 1/d_eff floor; the
   after-part-2 state shows a plateau near k2/m for abstract harm at intermediate P.
6. D1/|h|^2 falls roughly as 1/(data seen) in the mid range; D2/|h|^2 falls more slowly and floors.
7. A 4x wider model learns structures at smaller P (lower position-7 loss at P = 1000 and 3000).
8. d_eff matches the participation ratio of the idiosyncrasy covariance within ~30%.
9. Each parameter group's share of the refusal step equals its share of the squared gradient norm (exact to first order).
10. Near-zero initialisation removes 021's early deficit and small-count floor and lowers c; contrasting the written
    example against its nearest benign sentences recovers the logistic probe's residual advantage at P = 3e4.
11. Multi-step Adam refusal fine-tuning with retention: refusal rate on word-level rewordings > structural; readout-only >
    late-layers-only > whole network in transfer; same ordering as first order, different values.
12. Key 022 numbers are stable within about +-0.05 across 4 seeds and a second grammar draw.
