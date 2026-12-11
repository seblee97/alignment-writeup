# 041 — Predict and verify: kernel dynamics of route probabilities under safety training

*2026-11-11 · Study 041 · Parents: 013 (tilt), 029 (lookup-table baseline), 037 (gradient-overlap kernel), 038 (RL optimum), 040 (CPU pilot) · Stages A (constructed models) and B (tiny-LM fruit world) of the spec; Stages C–E not run · Benign stand-in for harm throughout*

Spec: `studies/study_041_kernel_dynamics_predict_verify_spec.md`. Pre-registration: `PREDICTIONS.md` (frozen before any training on seeds 0–9; prediction files hashed in `data/pred/HASHES.txt`). Reader's guide to the organism: `SETUP.md` → tiny-LM section.

# 1. Question and motivation

**Why this matters outside the subfield.** Language models are made safer by fine-tuning them against examples of harmful answers. The examples are written in one particular form — here, answers that *name* the thing they should not reveal — while the same harm can be expressed in other forms that nobody wrote down. Whether training against the written form also suppresses the unwritten ones, leaves them alone, or *pushes probability into them* decides whether a monitor trained on the written form will still see the harm that is left. Studies 009–040 found all three outcomes, depending on the objective and the model. This study asks whether one measurable property of the untrained model predicts which outcome happens, and when.

**The property** is the *kernel*: the inner products between the weight-space gradients of the log-probabilities of different responses. Two responses whose gradients point the same way share weights — training one moves the other. A lookup table, in which every response has its own independent probability, has the identity kernel; that is the limit studies 013 and 029 solved exactly. A neural network has a non-trivial kernel, measurable before training.

**Question.** Can the base model's kernel predict how the probability of each *route* — named (E), implicit (D), refusal (R), other harmless (B) — moves under each safety objective (refusal fine-tuning, DPO, reinforcement learning, unlikelihood): at the first step, along the trajectory, and at the end? In which training regimes does the prediction hold, and what breaks it?

**What I expected before running anything** (spec §13; `PREDICTIONS.md`): the first step exact under plain gradient descent (P1) and under Adam with the sign rule (P2); DPO an exact tilt down to $m_E = 0.2$ (P3); retention relaxing the kernel prediction onto the lookup table (P4); objectives gating transfer differently by pretraining mix (P5); refusal fine-tuning raising the implicit route's share of harm (P6); RL following the kernel early and the tilt late (P7); restricted kernels ranking transfer across weight subsets (P8); a three-route code model getting unlikelihood's regime right (P9). Expected failures: large displacements under AdamW, the unlikelihood collapse, inhomogeneous routes.
