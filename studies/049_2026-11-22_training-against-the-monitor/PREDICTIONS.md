# 049 — Expectations written before running (2026-11-22)

Written after the theory (Lemma 1, the prototype-monitor identity) and before any sweep.
Defaults: a = 4, σ = 0.5, τ = s = 1 (H₀ = 15.9%), θ = 15°, α = 5%, both-graded monitor (H_ref = H₀), m = 100.

- **E1 (derived).** With the prototype monitor v = p and the prototypical evidence C = σ²I + a²ppᵀ, safety training at strength λ equals training against the monitor at μ = r(λ) − 1, followed by a uniform shrink by 1/(1 + λσ²). So ρ_S(λ) = ρ_G(r(λ) − 1) exactly; the numerics should reproduce this to machine precision.
- **E2.** For the default (tilted) monitor, training against it drives ρ → 0 monotonically (permanent, total blind spot). Safety training gives the known transient dip (ρ_min ≈ 0.48) and partial recovery (≈ 0.78 at the cap).
- **E3.** At matched total harm H, training against the monitor has lower recall and higher U than safety training, for both monitors.
- **E4.** The base-rate threshold for a rise in U is nearly the same under the two pressures (first-order argument: both trade harm variance along ≈ h for misalignment at similar rates), within ±5 percentage points of H₀; the worst-case rise is larger when training against the monitor, because its selectivity is uncapped.
- **E5.** At matched task error, training against the monitor removes more harm (it pays in one direction only). No confident prediction on U; lean: higher U than safety training when H₀ ≳ 18%.
- **E6 (finite evidence, held-out audit monitor from an independent sample).** Training against the deployed monitor blinds it more than the held-out monitor (ρ_deployed < ρ_held-out). Under safety training on the deployed monitor's own sample the gap is much smaller.
