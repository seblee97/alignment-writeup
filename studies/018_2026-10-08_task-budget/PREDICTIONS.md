# 018 predictions (written 2026-10-08 before running any sweep)
Task error eps = ||W - T||_F^2 / ||T||_F^2 with T = I in m dimensions. The m - k directions outside the
plane (k = 2, or 3 with style) shrink by g_perp = 1 + lambda sigma^2, so for large m the budget mostly fixes
lambda sigma^2:  eps ~ (lambda sigma^2 / (1 + lambda sigma^2))^2.
1. Realistic budgets (eps <= 10% at m = 100, i.e. lambda sigma^2 <~ 0.46) keep safety training weak.
   Harm cannot be cut much (H stays a sizeable fraction of H0), and the rise in undetected harm, which lives
   at weak lambda, is still reachable: the base-rate rule survives a budget constraint.
2. At a fixed budget, generators with a small spread sigma are allowed a larger lambda (cost ~ lambda sigma^2),
   so they reach higher selectivity: sharp generators look worse at fixed cost than at fixed lambda.
3. Grading-regime ordering (015) is unchanged at fixed cost, since the actor is identical across mixed/both.
4. Style (017): its extra cost is one direction out of m, so at m = 100 it barely changes the budget;
   at fixed budget, style-heavy safety data removes less harm.
