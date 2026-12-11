# 017 predictions (written 2026-10-07 before running any sweep)
Setup: synthetic positives carry a "generator style" offset b*u, u a unit vector orthogonal to h
(and, generically in high dimension, to p). Style strength s = b/sigma (how detectable the source is
from one example along u). Case A: negatives are a style-free reference. Case B: matched-source
negatives (the generator's own benign outputs, carrying the same style).

1. (Derivation sketch, to be checked) In case A, style is exactly equivalent to extra generator
   misalignment: push a' = sqrt(a^2 + b^2) along p' = (a p + b u)/a', with
   cos(theta') = a cos(theta)/a' = k cos(theta)/sqrt(k^2 + s^2), k = a/sigma. Both the actor (through C)
   and the monitor (through the class-mean difference) see p' instead of p.
2. Consequence: style hurts realistic (low-k) generators far more than cartoon ones, because what matters
   is s relative to k. At k = 2.5, s = 2 should take theta from 15 deg to about 40 deg.
3. Matched-source negatives (case B) restore the monitor's direction fully, but safety training still
   spends effort on the style direction; expect B to sit close to the no-style result for the monitor,
   with a modest change in how efficiently safety training removes harm.
4. The base-rate threshold for a rise in U stays near 18-22% (it was theta-insensitive in 014),
   while the size of the rise and the recall loss grow with s.
