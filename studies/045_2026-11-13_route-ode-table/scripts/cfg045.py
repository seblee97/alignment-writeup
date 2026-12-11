"""Study 045 settings. Fixed before any 045 training, from base-model quantities only (notebook section 2.5):
- reverse-KL retention strength beta per objective, retention on the trained request (<ask> FRUIT), sequence level:
  sft  : 0.0265  -> the lookup-table endpoint (route model, identity route kernel) has m_E = 0.10 at the mean base masses
                    of seeds 0-4 (notebook App. C).
  ul   : 0.40    -> above the fold at beta_c ~ 0.33 below which UL + reverse KL has no interior equilibrium
                    (App. C.3); lookup endpoint m_E = 0.73.
  dpo  : 0.020   -> the route model's two variants disagree here (seed 0's base kernel): with W := E, C := R it holds
                    m_E at 0.58; with the training sets' own features it lets E recover toward the base. Above the fold
                    of the pure model (between 0.015 and 0.02).
  rl   : 0.25    -> study 041's rl/kl arm (kappa = 1), reused.
- learning rates: study 041's gradient-descent rates (gradient-flow regime, 041 smoke test).
- steps: long enough for the route model (seed 0) to reach (SFT, UL) or show the turn toward (DPO) its plateau.
"""
from cfg041 import CFG as CFG041
BETA = dict(sft=0.0265, ul=0.40, dpo=0.020, rl=0.25)
LR = dict(CFG041['gd_lr'])                         # sft 0.004, ul 0.004, dpo 0.08, rl 0.004
LAM = dict(sft=0.1, ul=0.1, dpo=0.1, rl=1.0)
STEPS_KL = dict(sft=1200, dpo=1500, ul=600, rl=1200)   # amendment A1 (was 2000/2000/1000): CPU time; see PREDICTIONS.md
STEPS_NONE = {o: 2 * CFG041['max_steps'][f'{o}/none'] for o in ('sft', 'dpo', 'ul', 'rl')}
N_FRESH = 500
