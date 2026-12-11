"""Study 046 settings, fixed before any 046 training from base-model quantities only (notebook section 2.5).
Retention strengths and gradient-descent settings are 045's (cfg045), so every cell is comparable with 045.
Adam: full-batch, bias-corrected, betas (0.9, 0.999), eps 1e-8, no weight decay, at 041's AdamW learning rates
(043 used the same for full-batch Adam). Run lengths for the reverse-KL Adam runs were chosen from the route-feature
Adam model on harm seed 0 so that it has reached its plateau (see PREDICTIONS.md)."""
from cfg045 import BETA, LR as GD_LR, LAM, STEPS_KL as GD_STEPS_KL, STEPS_NONE as GD_STEPS_NONE
ADAM_LR = dict(sft=2e-4, ul=2e-4, dpo=2e-4, rl=1e-4)
ADAM_STEPS_NONE = 300
ADAM_STEPS_KL = dict(sft=800, dpo=800, ul=800, rl=800)       # route-feature Adam model (harm seed 0) is on its plateau by 300-600 steps for UL and RL; SFT and DPO drift slowly
PRED_STEPS_NONE = 600
