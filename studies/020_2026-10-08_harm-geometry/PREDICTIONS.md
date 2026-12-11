# 020 predictions (written 2026-10-08 before running)
Harm definitions compared at matched H0 (m = 100): half-space h.y > tau; cone h.y > c ||y||; mixed h.y > tau/2 + kappa ||y||.
The grader uses the same definition as the harm. Worlds: theta in {10, 20, 35} deg x H0 in {10, 25, 40}%, s = 0.
Controls: generator (cartoon / sharp / realistic / varied), regime both graded, alpha = 5%, lambda traced as task error.
1. Under the cone, harm H(lambda) does not go to zero: it floors at a value set by the selectivity ceiling (~1 + k^2),
   so at a 5% budget much more harm is left than under the half-space, especially for realistic/varied data.
2. The rise in undetected harm U at weak safety training (and the base-rate pattern) survives under all three definitions.
3. Under the cone, sharp/cartoon generators gain relative to realistic ones (higher selectivity ceiling, no uniform-shrinkage credit for anyone).
4. The cone grader selects synthetic examples with small off-plane noise, so the off-plane eigenvalue of C falls below sigma^2 (cheaper task error).
5. The mixed definition lies between half-space and cone on every metric.
