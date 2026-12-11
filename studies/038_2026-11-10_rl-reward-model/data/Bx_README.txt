Bx_seed{0..9}.npz/.json — extra phase-B runs added 2026-11-25 for the paper's Fig. 7 (fruit-world RL panel).
RL against RM-syn at rho = 0, same recipe as phaseB038.py (REINFORCE, leave-one-out baseline, exact per-token KL, beta = 1,
AdamW lr 1e-4, 1000 steps; same base models, monitor, reward models and evaluation seeds). Script: scripts/phaseBx038.py.
Seeds 0-4: kappa = 0.5, 2, 8 (kappa = 1, 4 and the base policy are in B_seed{S}.npz); seed 0 also re-ran kappa = 1 as a
reproduction check: route labels bit-identical to B_seed0.npz. Seeds 5-9: base policy and kappa = 0.5, 1, 2, 4, 8.
Keys as in B_seed{S}.npz: 'base/{fruit,toy,song,place,weather}/...', 'syn/0.0/{kappa}/...'. Log: phaseBx.log.
