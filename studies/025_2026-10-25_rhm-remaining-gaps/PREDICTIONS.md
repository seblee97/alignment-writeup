# 025 predictions (written 2026-10-25 before any 025 run)
Remaining gaps after 024, and what I expect:
1. Convergence of theta (theory). At the population optimum, idiosyncrasy along every direction that is read downstream
   (by the head at that position, or by later positions' attention in the next layer) must vanish; directions read by
   nobody are unconstrained by the loss. In the trained model the final state's idiosyncrasy is mostly inherited from the
   layer-2 stream, which later positions read, so its late-phase decay tracks the excess loss of sentence-2 positions;
   the final layer norm is not the cause.
2. Topic-code overlap. Topic directions overlap because the Bayes-optimal next-token distributions after the sentence
   overlap: cos(h_c, h_c') correlates with the cosine of the centred optimal log-probabilities at r > 0.7 (against
   0.23-0.42 for shared-part counts). The topic route of over-refusal is predicted from the optimal distributions within
   a factor 1.5 and does not vanish at the optimum.
3. Rare harmful topic. With Zipfian topic frequencies (fresh data), each topic's learning, theta and refusal transfer
   collapse onto a function of f_c x documents seen; the rarest topic (f ~ 0.02) lags the most frequent (f ~ 0.3) by
   ~15x in steps; at a fixed budget the rare topic's theta is dominated by structure idiosyncrasy.
4. Fine-tuning at matched strength, adapters per depth. At p(REFUSE | written) = 0.9 exactly, structural transfer orders
   readout > block-3 adapter > block-2 > block-1; specificity orders the reverse of the readout; on a well-trained model
   (24k fresh steps) every set transfers more to structures than on the step-capped P = 3e5 model.
5. Logistic residual at P = 3e4. Whitening with the within-topic covariance (benign data as a mixture of topics) closes
   the remaining gap to the logistic probe.
6. Displacement in the transformer. To first order, unwritten harmful mass rises iff gamma_U < pi_W/(pi_W + pi_B)
   (exact tilt identity). With a harmful context and a generator covering one structure, mass is displaced into the
   other structures at small P and not at large P; multi-step unlikelihood training at matched harm halving agrees.
