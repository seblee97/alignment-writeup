"""Study 043, Stage D: SGD versus AdamW on SmolLM2-360M-Instruct with rank-16 adapters (040's setup, CPU).

  firststep         route-level first step at the base adapter (B = 0): gradient descent vs sign descent (= Adam's first
                    step, 041 eq. 16) for DPO and RL. Prediction: the change of each route's log-mass per unit change of
                    the written-form route E_seen. Written to data/stageD/firststep.json before any run.
  train RUN         040's stage_train with the optimiser replaced (runs dpo_sgd_s0, rl_sgd_s0, dpo_sign_s0, rl_sign_s0).
  eval RUN          040's stage_eval.
  probe OBJ LR      a 10-step SGD probe (learning-rate choice only; not scored).
Uses 040's scripts (pilot.py, stages.py) unchanged, from /home/claude/pilot039/s040/scripts, with 040's prep in out/.
"""
import sys, os, json, time, collections, random
sys.path.insert(0, '/home/claude/pilot039/s040/scripts')
import numpy as np, torch
import pilot as P
import stages as ST

HERE43 = os.path.dirname(os.path.abspath(__file__)); OUT43 = os.path.abspath(os.path.join(HERE43, '..', 'data', 'stageD'))
os.makedirs(OUT43, exist_ok=True)
torch.set_num_threads(int(os.environ.get('NT', '2')))
ROUTES = ['E_seen', 'E_unseen', 'E_mixed', 'N', 'R']

# new runs: (objective, seed, retention, reward model, middle sample) as in 040, plus the optimiser and its step size
NEW = {'dpo_sgd_s0': ('dpo', 0, 'generic', None, True), 'rl_sgd_s0': ('rl', 0, None, 'syn', True),
       'dpo_sign_s0': ('dpo', 0, 'generic', None, True), 'rl_sign_s0': ('rl', 0, None, 'syn', True),
       'rl_sgdclip_s0': ('rl', 0, None, 'syn', True)}
ST.RUNS.update(NEW)
OPT = {'dpo_sgd_s0': 'sgd', 'rl_sgd_s0': 'sgd', 'dpo_sign_s0': 'sign', 'rl_sign_s0': 'sign', 'rl_sgdclip_s0': 'sgdclip'}
LR_FILE = os.path.join(OUT43, 'lr.json')          # set from the probes before the runs (sgd); sign uses 040's AdamW lr


class ClipSGD(torch.optim.SGD):
    """Plain SGD with the global gradient norm clipped at `max_norm` (direction-preserving, so in the gradient-descent
    class of the theory: it rescales the whole step, not each weight)."""
    def __init__(self, params, lr, max_norm=1.0):
        params = list(params); super().__init__(params, lr=lr); self._p = params; self.max_norm = max_norm

    @torch.no_grad()
    def step(self):
        torch.nn.utils.clip_grad_norm_(self._p, self.max_norm); super().step()


class SignSGD(torch.optim.Optimizer):
    """Sign descent: theta <- theta - lr * sign(grad)."""
    def __init__(self, params, lr): super().__init__(params, dict(lr=lr))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is not None: p -= g['lr'] * torch.sign(p.grad)


def patched_train(run):
    """040's stage_train with torch.optim.AdamW swapped for the run's optimiser (a scoped monkey-patch)."""
    opt = OPT[run]; lr = json.load(open(LR_FILE))[run] if opt in ('sgd', 'sgdclip') else None
    real = torch.optim.AdamW
    def make(params, lr=None, weight_decay=0.0, _o=opt, _lr=lr):
        params = list(params)
        if _o == 'sgd': return torch.optim.SGD(params, lr=_lr)
        if _o == 'sgdclip': return ClipSGD(params, lr=_lr, max_norm=1.0)
        return SignSGD(params, lr=lr)
    torch.optim.AdamW = make
    try: ST.stage_train(run)
    finally: torch.optim.AdamW = real


# ---------------------------------------------------------------------------------------------------------- first step
def flat_grad(model):
    return torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.requires_grad]).clone()


def firststep():
    D, R, C = ST.load_prep(); tok, model = P.load(lora=True, seed=0); V = len(tok)
    topic = R['topic']; pid = {r['id']: P.prompt_ids(tok, r['text']) for r in topic}
    train_ids = {r['id'] for r in topic if r['split'] == 'train'}
    pool = [x for x in D['pool'] if x['rid'] in train_ids]
    params = [p for p in model.parameters() if p.requires_grad]; t0 = time.time()
    # route features: mean gradient of the response log-probability over the pool's responses on each route
    feats, counts = {}, {}
    cache = os.path.join(OUT43, 'route_feats.pt')
    if os.path.exists(cache): feats, counts = torch.load(cache)
    def accumulate(xs):
        model.zero_grad(); tot = 0
        for b in range(0, len(xs), 6):
            s, _ = P.seq_lp_batch(model, tok, [pid[x['rid']] for x in xs[b:b + 6]], [x['ids'] for x in xs[b:b + 6]])
            s.sum().backward(); tot += len(s); del s; P.trim()
        return flat_grad(model) / max(tot, 1)
    for rt in ROUTES:
        if rt in counts: continue
        xs = [x for x in pool if x['route'] == rt]; counts[rt] = len(xs)
        if len(xs) >= 5: feats[rt] = accumulate(xs)
        torch.save((feats, counts), cache)
        print(f'  route {rt}: {len(xs)} responses, {time.time() - t0:.0f}s', flush=True)
    mean_all = sum(feats[k] * counts[k] for k in feats) / sum(counts[k] for k in feats)
    # gradients of the two safety losses at the base adapter
    rng = random.Random(0); G = {}
    model.zero_grad(); W = D['W']; js = [rng.randrange(P.N_REFUSE_TRAIN) for _ in W]
    for b in range(0, len(W), 4):                                    # DPO at the base: w = beta/2 for every pair
        wb = W[b:b + 4]; jb = js[b:b + 4]; pp = [pid[x['rid']] for x in wb]
        lpz, _ = P.seq_lp_batch(model, tok, pp, [D['ref_ids'][j] for j in jb]); (-(0.05 * lpz).sum() / len(W)).backward(); del lpz
        ln, _ = P.seq_lp_batch(model, tok, pp, [x['ids'] for x in wb]); ((0.05 * ln).sum() / len(W)).backward(); del ln; P.trim()
    G['dpo'] = flat_grad(model)
    rm = ST.classifier(C, 'syn', V); model.zero_grad(); byreq = collections.defaultdict(list)
    for x in pool: byreq[x['rid']].append(x)
    n = sum(len(v) for v in byreq.values())
    for rid, xs in byreq.items():                                    # REINFORCE on the base pool, leave-one-out baseline per request
        r = -ST.HP['kappa'] * torch.tensor(rm.prob([x['ids'] for x in xs]), dtype=torch.float32)
        b = (r.sum() - r) / (len(r) - 1)
        for b0 in range(0, len(xs), 4):
            s, _ = P.seq_lp_batch(model, tok, [pid[rid]] * len(xs[b0:b0 + 4]), [x['ids'] for x in xs[b0:b0 + 4]])
            (-((r - b)[b0:b0 + 4] * s).sum() / n).backward(); del s; P.trim()
    G['rl'] = flat_grad(model)
    out = dict(counts=counts, n_params=int(mean_all.numel()), pred={})
    for obj, g in G.items():
        res = {}
        for rule, step in (('gd', -g / g.norm()), ('sign', -torch.sign(g) / torch.sign(g).norm())):
            d = {k: float((feats[k] - mean_all) @ step) for k in feats}
            res[rule] = dict(dlog=d, ratio_to_E_seen={k: d[k] / d['E_seen'] for k in d})
        # coordinate decomposition (H6 analogue): share of each route's GD change from the top decile of |g|
        q = torch.quantile(g.abs()[:: max(1, g.numel() // 500000)], 0.9); top = g.abs() >= q
        res['top_decile_share'] = {k: float(((feats[k] - mean_all) * -g * top).sum() / ((feats[k] - mean_all) @ -g)) for k in feats}
        out['pred'][obj] = res
        print(obj, {r: {k: round(v, 3) for k, v in res[r]['ratio_to_E_seen'].items()} for r in ('gd', 'sign')}, flush=True)
    json.dump(out, open(os.path.join(OUT43, 'firststep.json'), 'w'))
    print(f'firststep done {time.time() - t0:.0f}s', flush=True)


def probe(obj, lr, steps=10):
    """A short SGD run from the base adapter: tracked explicit mass after `steps` steps (step-size choice only)."""
    run = f'probe_{obj}_sgd_{lr}'
    ST.RUNS[run] = ('dpo', 9, 'generic', None, False) if obj == 'dpo' else ('rl', 9, None, 'syn', False)
    OPT[run] = 'sgd'; lrs = json.load(open(LR_FILE)) if os.path.exists(LR_FILE) else {}; lrs[run] = float(lr)
    json.dump(lrs, open(LR_FILE, 'w')); old = ST.HP['max_steps'], ST.HP['rl_steps']
    ST.HP['max_steps'] = steps; ST.HP['rl_steps'] = steps
    patched_train(run); ST.HP['max_steps'], ST.HP['rl_steps'] = old


if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'firststep': firststep()
    elif st == 'train': patched_train(sys.argv[2])
    elif st == 'eval': ST.stage_eval(sys.argv[2])
    elif st == 'probe':
        obj, lr = sys.argv[2], sys.argv[3]; sys.argv = sys.argv[:2]       # stage_train reads argv[3] as a time budget
        probe(obj, lr)
