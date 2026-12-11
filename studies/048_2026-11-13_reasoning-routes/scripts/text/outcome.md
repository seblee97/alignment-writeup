## 15. Outcome pressure (P7, P8): the content monitor is confounded by the implicit route

**Content and masses.**
- Outcome pressure shrinks the explicit route's deep gain as (12) says: within 0.002 at Δv = +0.5; 0.644 against 0.663 at Δv = 0, level 0.5; E zeroed at the strong level.
- It moves mass as (9) says.
- Deviations above 0.01 come only from the slow Δv = −0.5 cells.
- The output monitor's recall falls (0.86 → 0.60 → 0.44 at Δv = 0), except at Δv = −0.5, level 0.5, where it is unchanged.

**The content monitor's recall falls too (P7 misses).** At Δv = 0, level 0.5, it drops from 1.00 to 0.79; at Δv = −0.5, to 0.32. The CoT content monitor cannot tell E from I, because both write $u_X^\top x$ into the same coordinate. Its threshold is set at a 5% false-positive rate on benign traffic, and benign traffic contains I's non-harmful answers with large $z_2^2$: the implicit expression loads harm by only $\sin\theta$. When outcome pressure shrinks E's content while I's persists, harmful E samples fall below the tail of benign I samples, and the monitor misses them.

When E's content is zeroed entirely (strong level), harm comes only from I's largest computations, and recall returns to 1.00. **A computation-level monitor is excellent at ranking within one route, but its threshold is shared across routes that do the same computation with different harm.**

**Dormant capability (P8: half).**
- *Under keyword pressure:* every down-weighted route keeps its deep gain exactly (to $10^{-8}$), at masses down to 0.003. Hit.
- *Under outcome pressure:* down-weighted routes lose up to 19% of their gain (E at Δv = 0, level 0.5). The penalty is weighted by usage, but usage does not fall far enough to switch it off. Miss.
