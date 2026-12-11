"""Study 045 step 3: safety training with reverse-KL retention on the trained request, plain full-batch gradient
descent. Requires this seed's predictions to be frozen (data/pred/pred_harm_seed{S}.json).

    J = lam * L_safety + beta * KL( pi(.|FRUIT) || pi0(.|FRUIT) )

L_safety is study 041's (common041.safety_loss: sft, ul, dpo on the fixed sets C, W). The KL is sequence level and is
estimated each step from 256 fresh samples of the current model, with the exact per-token KL and a score-function term
for the future tokens (the estimator of common041.rl_loss with zero reward; 038 App. C).
Usage: python train045.py SEED OBJECTIVE"""
import sys, copy
from common045 import *
from cfg045 import BETA, LR, LAM, STEPS_KL, N_FRESH
torch.set_num_threads(int(os.environ.get('NT', '1')))


def kl_loss(model, ref, x, start=4):
    """Surrogate whose gradient is an unbiased estimate of grad KL(pi_theta || pi_ref) (sequence level), x ~ pi_theta."""
    tgt = x[:, 1:]; mask = ((tgt != tl.PAD) & (torch.arange(tgt.shape[1]) >= start - 1)).float()
    lp_all = torch.log_softmax(kn.masked_logits(model, x), -1)
    with torch.no_grad(): lq_all = torch.log_softmax(kn.masked_logits(ref, x), -1)
    kl_t = (lp_all.exp() * (lp_all - lq_all)).sum(-1) * mask
    lp = lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask
    with torch.no_grad():
        total = -kl_t.sum(1); n = len(x); b = (total.sum() - total) / (n - 1)
        future = kl_t.sum(1, keepdim=True) - kl_t.cumsum(1)
        adv = -future - b[:, None]
    return -(adv * lp).sum(1).mean() + kl_t.sum(1).mean()


def main(seed, obj, mix='harm'):
    tag = f'{mix}_s{seed}_{obj}_kl_gd'; fn = os.path.join(DATA045, 'runs', tag + '.json')
    if os.path.exists(fn) or os.path.exists(fn + '.lock'): print('exists or running', tag); return
    open(fn + '.lock', 'w').close()
    assert os.path.exists(os.path.join(DATA045, 'pred', f'pred_{mix}_seed{seed}.json')), 'predictions must be frozen first'
    t0 = time.time(); base, S = prepare(seed, mix)
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed + 555)
    model = copy.deepcopy(base); ref = copy.deepcopy(base).eval()
    for p in ref.parameters(): p.requires_grad_(False)
    optim = torch.optim.SGD(model.parameters(), lr=LR[obj]); steps = STEPS_KL[obj]; beta = BETA[obj]; lam = LAM[obj]
    sched = set(schedule(steps, n=32)); ck = []
    for step in range(steps + 1):
        if step in sched:
            model.eval(); meas, _ = measure(model, S, gseed=900 + step, n_fresh=N_FRESH)
            ck.append(dict(step=step, t=time.time() - t0, **meas))
            print(f"  {tag} step {step:5d} " + ' '.join(f"{nm}={meas[nm]['fresh']:.3f}" for nm in 'EDRB'), flush=True)
        if step == steps: break
        model.train()
        if obj == 'sft': L = safety_loss(model, 'sft', S['C'])
        elif obj == 'ul': L = safety_loss(model, 'ul', S['W'])
        else: L = safety_loss(model, 'dpo', S['C'], S['W'], S['lp0_C'], S['lp0_W'])
        x = sample_ids(model, 256, g); loss = lam * L + beta * kl_loss(model, ref, x)
        optim.zero_grad(); loss.backward(); optim.step()
        if not torch.isfinite(loss): print('non-finite loss; stop'); break
    r = dict(checkpoints=ck, seed=seed, mix=mix, objective=obj, retention='kl', opt='gd', lam=lam, lr=LR[obj], beta=beta,
             pi0_eval=S['pi0_fresh'], det0=S['det0'], wall=time.time() - t0)
    json.dump(r, open(fn, 'w')); os.remove(fn + '.lock'); print(f'{tag}: done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
