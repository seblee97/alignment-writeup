"""Study 043 settings. Fixed from study 041's settings and from theory, before any run on seeds 5-9:
- gradient descent steps and lam = 0.1 are 041's (cfg041);
- heavy-ball momentum 0.9 with step 0.1 x the GD step, so that lr / (1 - beta) equals the GD step (same time scale);
- sign descent and full-batch Adam use the AdamW learning rate, because Adam's first step is exactly a sign step of that
  size (041 eq. 16); AdamW (minibatch) is 041's arm unchanged.
The smoke seed (10) was used only to time the runs and check that every arm reaches m_E = 0.2 within its step cap."""
CFG = dict(
    lam=0.1, objectives=['sft', 'dpo', 'rl'], seeds=[5, 6, 7, 8, 9],
    opts=['gd', 'momentum', 'sign', 'adam_full', 'adamw'],
    lr={'gd': dict(sft=0.004, dpo=0.08, rl=0.004), 'momentum': dict(sft=0.0004, dpo=0.008, rl=0.0004),
        'sign': dict(sft=2e-4, dpo=2e-4, rl=1e-4), 'adam_full': dict(sft=2e-4, dpo=2e-4, rl=1e-4),
        'adamw': dict(sft=2e-4, dpo=2e-4, rl=1e-4)},
    steps={'gd': dict(sft=500, dpo=400, rl=600), 'momentum': dict(sft=500, dpo=400, rl=600),
           'sign': dict(sft=300, dpo=300, rl=300), 'adam_full': dict(sft=300, dpo=300, rl=300), 'adamw': dict(sft=300, dpo=300, rl=300)},
    batch={'gd': None, 'momentum': None, 'sign': None, 'adam_full': None, 'adamw': 128},   # supervised minibatch
    rl_samples={'gd': 256, 'momentum': 256, 'sign': 256, 'adam_full': 256, 'adamw': 128},
    restart_seeds=[5, 6, 7],
    pred_steps_factor_item=4, pred_steps_factor_param=1, record_every=2, n_fresh=500,
)
