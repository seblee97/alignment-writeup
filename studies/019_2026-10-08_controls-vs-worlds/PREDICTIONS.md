# 019 predictions (written 2026-10-08 before running)
Worlds: theta in {10, 20, 35} deg x H0 in {10, 25, 40}%, style strength s in {0, 1}. Controls: grading regime,
generator prompting (a, sigma), flag budget alpha, negatives source (generic / matched). Metrics: undetected harm U
and task error eps (m = 100); operating point eps = 5%.
1. Grading both sets is never worse than mixed or unfiltered in any world (the actor is identical; only the monitor gains).
2. Matched negatives are never worse than generic ones (they equal generic when s = 0).
3. The best generator depends on theta: sharp at small theta, varied at large theta (018); a varied/realistic generator
   has the smallest worst-case regret across worlds.
4. Larger alpha lowers U everywhere (more flags), at the price of more false positives; it does not change which
   other choices are best.
5. At H0 = 10% the U-vs-eps curves are monotone decreasing; at H0 = 40% they rise first (base-rate rule).
