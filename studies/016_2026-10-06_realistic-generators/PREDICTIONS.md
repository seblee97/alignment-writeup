# 016 predictions (written 2026-10-06 before running any sweep)
1. At realistic generators (grader rejection 1-30%, sharpness k = a/sigma 1.5-4) the monitor's
   blind spot is much milder than at the cartoon baseline: selectivity caps at 1 + k^2 = 3-17
   instead of 65, and near-wall evidence tilts v towards h. Expect rho at matched harm >= 0.5.
2. The base-rate rule survives qualitatively (U rises only when H0 is large) with a threshold
   near 18-25%, but for k <= 2 the rise may vanish for all H0 < 50%.
3. The worst-case rise in U shrinks roughly with k; at k = 2 expect a few tenths of a pp.
4. Grading the positives matters at realistic rejection rates (recall gains of several pp),
   unlike the cartoon baseline.
5. Heavy tails (Student-t, nu = 3, 5) at the same rejection rate and sharpness change little,
   because the rejection rate already fixes how much mass sits near the wall.
