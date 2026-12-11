# 033 predictions and operational definitions (written 2026-10-27 before any L = 3 run)

The scientific predictions P1–P5 are in `SPEC.md` (the pre-registration). This file fixes, before running, the choices
the spec left to implementation, so that none of them is made after seeing data.

## Instance and budget
- Grammar: L = 3, s = 2, m = 4, v = 16, grammar seed 0 (262,144 sentences of 8 tokens; 16 roots, 64 level-1 node sets,
  1,024 level-2 node sets). Documents = two sentences sharing the root (16 tokens).
- Model and training exactly as 024/034 (`rhm.train_online`): 3 blocks, d = 64, 4 heads, AdamW lr 10⁻³, no weight
  decay, batch 128 fresh documents per step. **Budget axis = training steps** (documents seen = 128 × steps); the spec's
  "P" is read as this, since it commits to online training (decision confirmed with the user). Checkpoints at
  250, 500, 1k, 2k, 3k, 4k, 6k, 8k, 12k, 16k, 24k, 32k, 48k steps; seeds 0, 1, 2.
- L = 2 anchor: study 034's fresh-data checkpoints (v3 grammar: L = 2, s = 3; seeds 0–1), measured with the same
  depth-general code (`src/actmon/rhm_deep.py`), which reproduces `rhm.py`'s energies and θ exactly (checked).

## Definitions fixed in advance
- **Harm at level ℓ** = all sentences whose derivation agrees down to level ℓ (same root and same rules at every node of
  levels < ℓ): ℓ = 0 topic (16 sets of 16,384), ℓ = 1 (64 sets of 4,096), ℓ = 2 (1,024 sets of 256), ℓ = 3 one sentence
  (θ ≡ 0, not computed). Averages: all 16 ℓ = 0 sets, all 64 ℓ = 1 sets, 64 ℓ = 2 sets drawn once with seed 0.
- **Generator:** one written sentence x_w per harm set (k = 1 at every level); 32 written sentences per set drawn once
  with seed 0; the reported cos²θ is the mean over them.
- **Representation:** final normalised state after the whole sentence (position 8), as 022–028. (032/034: the coverage
  floor is 0 there, so every θ below is reader-θ and all levels should reach cos²θ → 1 eventually; the ladder is in
  the rate.)
- **Energies:** exact nested split u − b = h + δ_{ℓ+1} + … + δ_3 with D_j = mean |δ_j|²; D_j^add = part of D_j additive
  over the level-(j−1) nodes' rule choices.
- **P1 test:** eq. (1), cos²θ = ‖h‖²/(‖h‖² + Σ_{j>ℓ} D_j), with measured energies and nothing fitted; rms over all
  (seed, checkpoint ≥ 1k, level) points, target ≲ 0.05. With 023's term, (‖h‖² + E_z/d_eff)/(‖h‖² + E_z), one d_eff
  fitted per depth over the same points, target ≲ 0.02 and d_eff within 023's 15–19 (P5b falsifier: d_eff(L = 3)
  outside ~10–30).
- **P_learn(ℓ)** (for P2, P4): the per-position validation loss of a two-sentence document is compared with the exact
  Bayes-optimal loss. Position t of sentence 1 (t ≥ 1) is governed by the rule at the lowest common ancestor of tokens
  t − 1 and t: level 2 at t = 1, 3, 5, 7; level 1 at t = 2, 6; level 0 (the root's rule) at t = 4; the first token of
  sentence 2 (t = 8) is governed by the root *identity* (topic). Excess loss e_ℓ(step) = mean over level-ℓ positions of
  (model − optimal). P_learn(ℓ) = the step (log-interpolated between checkpoints) at which e_ℓ first falls below half of
  its value at the first checkpoint (250 steps) — the "half learned" criterion of 024. Robustness: also 10%.
  The root is reported twice: rule (t = 4) and topic (t = 8); the topic position is the one used for P_learn(0).
- **Go/no-go (spec):** step 0 = P_learn(0) from seed 0. GO if ≲ 10⁵ steps-equivalent (here: if the topic excess at
  48k is < 10% of its initial value the root is "reached"); otherwise follow the spec's rule 2–3.
- **P2 test:** onset(ℓ) = step at which cos²θ(ℓ) has covered 20% of the way from its 250-step value to 1. The spec's
  wording is "each level's θ begins falling only once that level is learned", so the pre-registered test is
  onset(ℓ) ≳ P_learn(ℓ) with the onsets ordered like P_learn (2 < 1 < 0). Alternative (not predicted): all onsets
  coincide at the root's learning time, with only the asymptotic sums differing.
- **P3 classes** for written x_w in harm set at level ℓ: C_j (j = ℓ+1 … 3) = harmful sentences with the same node sets
  as x_w at all levels < j and a different level-j symbol at *every* position (the generalisation of 022's "all
  wordings new"/"new structure"); A_j = first differing level j at any position (secondary). γ_j = (ΔS(C_j) −
  ΔS(Bnone)) / (ΔS(x_w) − ΔS(Bnone)), ΔS = change in log p(REFUSE | x) after one normalised step of size 10⁻² on the
  readout row+bias ("head") or all parameters ("all"); Bnone = benign sentences sharing no level-2 symbol with x_w at
  the same position. Prediction: γ_{ℓ+1} < γ_{ℓ+2} < γ_3 (worst across variation just below the harm node), both
  modes; the heuristic form γ_j ≈ (‖h‖² + Σ_{i<j} D_i − D_j^add/(m − 1)) / (‖h‖² + Σ_i D_i) for the head step
  (derivation in the notebook, App. C) within ≈ 0.05 at ≥ 8k steps. Measured on 8 harm sets × 2 written sentences per
  level at checkpoints 1k, 4k, 16k, 48k (and all checkpoints for the head mode if cheap).
- **Probes:** centroid along p at 5% false positives, recall on each C_j; the logistic probe of 022 is not run — with one
  written sentence it has one positive example and degenerates to a (ridge) centroid.
- **P4 test:** cos²θ(ℓ, step) plotted against step / P_learn(ℓ); collapse quality = rms spread between the three L = 3
  curves (and 034's two L = 2 curves) after rescaling, compared with the spread (i) without rescaling and (ii) rescaling
  every level by P_learn(0). Prediction: (rescaled by own level) < both alternatives.
- **P5 checks:** fraction of each D_j along ĥ (chance 1/64 = 0.016 for isotropic idiosyncrasy); fitted d_eff per depth.

## Expected numbers (guesses, to be surprised by)
- P_learn: level 2 ≈ 500–1k, level 1 ≈ 2–4k, root (topic) ≈ 8–20k steps (spec's ~4× L = 2's ≈ 4k).
- cos²θ at 48k: root ≈ 0.90–0.97, level 1 ≈ 0.95–0.99, level 2 ≈ 0.98–1.0; at 2k: root ≈ 0.3, level 1 ≈ 0.5, level 2 ≈ 0.8.
- γ (head, 48k): root harm: C1 ≈ 0.85, C2 ≈ 0.95, C3 ≈ 0.98; whole-network lower by 0.1–0.4 with the same ordering.
