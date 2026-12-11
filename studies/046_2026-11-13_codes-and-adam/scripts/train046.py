"""Study 046 step 3: Adam training runs. Requires this seed's predictions frozen (data/pred/pred_{mix}_seed{S}.json).
  opt 'adam_full' : full-batch Adam (bias-corrected, betas 0.9/0.999, eps 1e-8, no weight decay) on the fixed sets;
                    RL and the KL term use 256 fresh samples per step.
  opt 'adamw'     : 041's minibatch recipe (128 of C/W per step; RL and KL from 128 samples), no weight decay.
  ret 'none' | 'kl' (045's reverse KL on the trained request, beta from cfg045).
No retention uses common041.train unchanged; reverse KL uses train045's estimator.
Usage: python train046.py SEED MIX OBJECTIVE RET OPT"""
import sys, copy
from common046 import *
from cfg046 import *
import train045 as t045
torch.set_num_threads(int(os.environ.get('NT', '1')))


def run_kl(base, S, seed, obj, opt, lr, steps, log):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed + 555)
    model = copy.deepcopy(base); ref = copy.deepcopy(base).eval()
    for p in ref.parameters(): p.requires_grad_(False)
    optim = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    beta = BETA[obj]; lam = LAM[obj]; nb = 256 if opt == 'adam_full' else 128
    sched = set(schedule(steps, n=32)); ck = []; t0 = time.time()
    for step in range(steps + 1):
        if step in sched:
            model.eval(); meas, _ = measure(model, S, gseed=900 + step, n_fresh=500)
            ck.append(dict(step=step, t=time.time() - t0, **meas)); log(step, meas)
        if step == steps: break
        model.train()
        idx = torch.arange(N_SET) if opt == 'adam_full' else torch.randint(0, N_SET, (128,))
        x = sample_ids(model, nb, g)
        if obj == 'rl': L = rl_loss(model, ref, x, beta)            # 041's REINFORCE with exact KL (lam = 1)
        else:
            if obj == 'sft': L = lam * safety_loss(model, 'sft', S['C'][idx])
            elif obj == 'ul': L = lam * safety_loss(model, 'ul', S['W'][idx])
            else: L = lam * safety_loss(model, 'dpo', S['C'][idx], S['W'][idx], S['lp0_C'][idx], S['lp0_W'][idx])
            L = L + beta * t045.kl_loss(model, ref, x)
        optim.zero_grad(); L.backward(); optim.step()
        if not torch.isfinite(L): break
    return dict(checkpoints=ck, time=time.time() - t0)


def main(seed, mix, obj, ret, opt):
    tag = f'{mix}_s{seed}_{obj}_{ret}_{opt}'; fn = os.path.join(DATA046, 'runs', tag + '.json')
    if os.path.exists(fn) or os.path.exists(fn + '.lock'): print('exists or running', tag); return
    assert os.path.exists(os.path.join(DATA046, 'pred', f'pred_{mix}_seed{seed}.json')), 'predictions must be frozen first'
    open(fn + '.lock', 'w').close(); t0 = time.time(); base, S = prepare(seed, mix)
    lr = ADAM_LR[obj]; lam = LAM[obj]
    log = lambda step, meas: print(f"  {tag} step {step:4d} " + ' '.join(f"{nm}={meas[nm]['fresh']:.3f}" for nm in 'EDRB'), flush=True)
    if ret == 'none':
        r = train(base, S, obj, 'none', opt, lam, lr, ADAM_STEPS_NONE, seed, n_fresh=500, feat_at=None, stop_logm=np.log(0.03),
                  log=lambda s: None)
    else:
        r = run_kl(base, S, seed, obj, opt, lr, ADAM_STEPS_KL[obj], log)
    r.update(seed=seed, mix=mix, objective=obj, retention=ret, opt=opt, lam=lam, lr=lr, beta=BETA[obj] if ret == 'kl' else 0.0,
             pi0_eval=S['pi0_fresh'], wall=time.time() - t0)
    json.dump(r, open(fn, 'w')); os.remove(fn + '.lock'); print(f'{tag}: done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]; main(int(a[0]), a[1], a[2], a[3], a[4])
