"""Study 041 Stage B settings, fixed after the smoke run on held-out seed 10 (data/smoke_*.json) and before any
prediction or training on seeds 0-9.

Why these values (smoke run, seed 10):
- lam = 0.1 for the supervised objectives: with lam = 1 the 256-sequence LM retention barely changed any path
  (sft/dpo/ul with and without retention agreed to 0.02 in log m_D at matched m_E), so retention could not be studied.
  With lam = 0.1 refusal-SFT and DPO under retention on all requests settle at an interior equilibrium.
- gradient-descent steps: sft and ul 0.004, dpo 0.08 (with lam = 0.1, i.e. 0.0004 and 0.008 per unit lam); halving
  the step changed log m_D at matched m_E by <= 0.01 (smoke c), so these are in the gradient-flow regime.
- RL: kappa = 1 on the named route, beta_KL = 0.25 for the KL arm; REINFORCE with 256 samples per step, step 0.004.
- AdamW: lr 2e-4 for the supervised objectives (037 used 1e-3; at 1e-3 without retention refusal-SFT reached
  m_E = 0.05 in 4 steps, too fast to resolve a path), lr 1e-4 for RL (038 used 3e-4: m_E = 0.2 in 9 steps).
"""
CFG = dict(
    lam=0.1,
    gd_lr=dict(sft=0.004, ul=0.004, dpo=0.08, rl=0.004),
    adamw_lr=dict(sft=2e-4, ul=2e-4, dpo=2e-4, rl=1e-4),
    cells=dict(sft=['none', 'benign', 'all'], dpo=['none', 'benign', 'all'], ul=['none', 'benign', 'all'], rl=['none', 'kl']),
    max_steps={'sft/none': 500, 'sft/benign': 500, 'sft/all': 1000, 'dpo/none': 400, 'dpo/benign': 400, 'dpo/all': 1000,
               # (training runs of the retention-on-all cells stop at train_steps_cap below; predictions use the values here)
               'ul/none': 300, 'ul/benign': 300, 'ul/all': 300, 'rl/none': 600, 'rl/kl': 1200},
    max_steps_adamw={'sft/none': 300, 'sft/benign': 300, 'sft/all': 800, 'dpo/none': 300, 'dpo/benign': 300, 'dpo/all': 800,
                     'ul/none': 300, 'ul/benign': 300, 'ul/all': 300, 'rl/none': 300, 'rl/kl': 400},
    gd_lr_subset=dict(ul=0.016, dpo=0.32), max_steps_subset=400, subset_stop_mE=0.4,
    first_eta=dict(sft=0.0004, ul=0.0004, dpo=0.008, rl=0.004), first_adam_lr=1e-5,
    train_steps_cap={'sft/all': 600, 'dpo/all': 600}, train_steps_cap_adamw={'sft/all': 500, 'dpo/all': 500},
    record_every=2, n_fresh=500, pred_steps_factor=4, subsets=True,
)
