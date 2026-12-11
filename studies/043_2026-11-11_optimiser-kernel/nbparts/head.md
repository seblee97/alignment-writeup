# 043 — The optimiser as part of the kernel: why Adam spares the unwritten form

*2026-11-11/12 · Study 043 · Parents: 041 (kernel dynamics), 040 (SmolLM2 pilot) · Theory (spec item D10 of 041), tiny-LM fruit world (seeds 5–9) and a SmolLM2-360M check · Benign stand-in for harm*

Pre-registration: `PREDICTIONS.md` (fruit world, frozen before seeds 5–9 were trained; Stage D section added before its runs). Predictions hashed in `data/pred/HASHES.txt`. Setup of the organism: 041's notebook §2 and `SETUP.md` → tiny-LM section.

# 1. Question and motivation

Study 041 found that whether safety training against the written form of a harmful answer also suppresses the unwritten forms is predicted by the base model's *kernel* (the inner products of its responses' weight-gradients) when training is plain gradient descent, and that AdamW reverses the outcome: under gradient descent DPO and RL drain the implicit route; under AdamW DPO spares it and RL raises it. The optimiser is a design choice that practitioners make for reasons of speed and stability, not safety. If it decides where the probability of suppressed harm goes, it belongs in the theory, and its effect should be predictable.

**Questions.** (i) Which part of AdamW causes the reversal: momentum, per-weight normalisation, or minibatch noise? (ii) Can the theory be extended to adaptive optimisers, and does an optimiser-matched frozen-kernel model predict each optimiser's path? (iii) When the frozen-kernel models fail late in training, is it because the kernel changed or because of the optimiser? (iv) Does the reversal appear on a pretrained model?

**What I expected** (`PREDICTIONS.md`): momentum is not the cause (H1); normalisation alone reverses DPO and RL (H2); noise is not the cause (H3); Adam ≈ sign descent (H4); the sign-descent frozen-kernel model gets the early departure (H5); the transfer to the implicit route rides on the largest-gradient coordinates (H6); refusal-SFT is optimiser-robust (H7); restarting the frozen-kernel model from checkpoints repairs its late failure (H8). H1–H5 were checked on the smoke seed before freezing (one seed); they are tests of whether that pattern holds on five fresh seeds.
