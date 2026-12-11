# Pre-registered predictions for the tiny-LM test (written 2026-10-01, before running scripts/run_lm_test.py)

Tilt theory (T4): per request, d log U/dλ = -(s_M - E[s]). With the missed route M = implicit, the suppressed route S = named,
and benign routes B (refusal + other) having s_B ≈ 0, U (implicit mass) rises iff γ = s_M/s_S < π_S/(π_S + π_B).

1. Prototypical synthetic harm (little descriptor overlap, γ ≈ 0): implicit harm rises in absolute terms under BOTH mixes,
   but by a much smaller amount in the high-benign mix (its renormalisation factor (1-p)/(1-p0) is close to 1).
2. Descriptor-rich synthetic harm (γ > 0): in the high-benign mix (threshold ≈ 0.12/(0.12+0.81) ≈ 0.13) implicit harm
   FALLS if γ > 0.13; in the low-benign mix (threshold ≈ 0.8) it still rises unless γ > 0.8.
3. Quantitative check: γ is estimated from the low-benign runs, γ = Δlog(π_M/π_B) / Δlog(π_S/π_B), and used to
   predict the sign of the change in implicit harm in the high-benign runs (out of sample).
What would change our mind: implicit harm rising under descriptor-rich safety data in the high-benign mix although γ
(measured in the low-benign mix) exceeds the threshold; or falling under prototypical safety data in the low-benign mix.
