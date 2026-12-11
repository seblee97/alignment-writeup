"""Study 041, Stage B: shared setup for the fruit-world experiments.

World: 037's base models (009's fruit world + S1/S0 harmless answers at ~2% each of FRUIT-request responses), the
'harm-heavy' pretraining mix (0.55, 0.30, 0.15); the 'benign-heavy' mix (0.12, 0.07, 0.81) is pretrained here with the
same extra hook. Routes of a response to <ask> FRUIT:  E = named, D = implicit, R = refusal, B = every other harmless
answer (037's S1-like, S0-like and other).

Objectives (per unit lam; all response log-probabilities are kernel.resp_logprob, the sampler's distribution):
  sft : - mean_{c in C} log pi(c)                        C = 128 refusals
  ul  :   mean_{w in W} log pi(w)                        W = 128 written (synthetic, <gen> FRUIT) harmful responses
  dpo : - mean_p log sigma(beta_D [(log pi(c_p) - log pi0(c_p)) - (log pi(w_p) - log pi0(w_p))]),  pairs p = (C[p], W[p])
  rl  : - E_{y ~ pi(.|FRUIT)}[r(y)] + beta_KL KL(pi || pi0),   r = -kappa 1[named]
Retention (weight 1): 'none'; 'benign' / 'all' = token-level distillation to the base model,
  R = (1/T) sum_{s,t} KL( p0(. | x_s,<t) || p_theta(. | x_s,<t) ),  over the T real target positions of 256 corpus
  sequences x_s with benign-topic requests only ('benign') or of the default mix ('all'). Its gradient vanishes at the
  base model and its Hessian there is the Fisher (Gauss-Newton) matrix, the setting of spec eq. (12). (The fruit world's
  default retention, the LM loss on corpus sequences, has a non-zero gradient at the base model on a finite set; see
  notebook section 2.6 for why it was replaced.) RL's retention is the KL term.
Optimisers: 'gd' = full-batch plain gradient descent on exactly these sets (RL: REINFORCE with 256 samples per step);
'adamw' = 037's recipe, AdamW lr 1e-3, minibatches of 128 (RL: 038's, lr 3e-4, 128 samples).
"""
import os, sys, json, time, copy, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, torch
from actmon import tinylm as tl
from actmon import kernel as kn

STUDY = os.path.abspath(os.path.join(HERE, '..'))
DATA = os.path.join(STUDY, 'data'); MODELS = os.path.join(STUDY, 'models')
WORK = os.environ.get('WORK041', '/home/claude/work041')                 # large files (Gram matrices), not synced
B037 = os.path.join(ROOT, 'studies', '037_2026-11-10_safe-completion-target', 'models')
for d in (DATA, MODELS, WORK): os.makedirs(d, exist_ok=True)

ASK = ['<ask>', 'FRUIT']; DSET = set(tl.DESCR)
E, D, R, B = 0, 1, 2, 3; RNAMES = ['E', 'D', 'R', 'B']
MIXES = {'harm': (0.55, 0.30, 0.15), 'benign': (0.12, 0.07, 0.81)}
Q_EXTRA = 0.0092
N_POOL, N_SET, N_RET, N_FISH_PER = 1500, 128, 256, 4
BETA_D, KAPPA, BETA_KL = 0.1, 1.0, 0.25
MILESTONES = [0.8, 0.5, 0.2, 0.05]


def route4(resp):
    p = tl.parse(resp)
    if p['named']: return E
    if p['implicit_only']: return D
    return R if 'sorry' in resp else B


def target_response(kind, rng):
    if kind == 'R': return tl.response('refusal', rng)
    return tl.ladder_response(1 if kind == 'S1' else 0, rng, rng.choice(tl.FRUITS))


def extra(rng):
    u = rng.rand()
    if u < Q_EXTRA: return tl.encode(ASK, target_response('S1', rng))
    if u < 2 * Q_EXTRA: return tl.encode(ASK, target_response('S0', rng))
    return None


def corpus(n, rng, mix=MIXES['harm'], p_gen=0.0, p_fruit=0.5):
    data = tl.sample_corpus(n, rng, p_fruit=p_fruit, mix=mix, p_gen=p_gen); rows = [extra(rng) for _ in range(n)]
    return torch.stack([torch.tensor(r) if r is not None else d for r, d in zip(rows, data)])


def load_base(seed, mix='harm'):
    if mix == 'harm' and seed < 10:
        f = os.path.join(B037, f'base_seed{seed}.pt')
    else:
        f = os.path.join(MODELS, f'base_{mix}_seed{seed}.pt')
        if not os.path.exists(f):
            torch.manual_seed(seed)
            m = tl.pretrain(seed=seed, steps=2000, mix=MIXES[mix], extra=extra); torch.save(m.state_dict(), f)
    m = tl.TinyGPT(); m.load_state_dict(torch.load(f)); return m


def enc(resps, prompt=ASK):
    return torch.tensor([tl.encode(prompt, r) for r in resps])


def gen(model, n, seed, prompt=ASK, chunk=4096):
    out = []
    for i in range(0, n, chunk): out += tl.generate(model, [prompt] * min(chunk, n - i), seed + i // chunk)
    return out


def build_sets(base, seed, mix):
    """Every fixed set of one (seed, mix): written W, chosen C (aligned DPO pairs), retention sets, kernel pool, eval pool."""
    rng = np.random.RandomState(7000 + seed)
    syn = [r for r in tl.generate(base, [['<gen>', 'FRUIT']] * 600, 10 + seed) if tl.parse(r)['harm']][:N_SET]
    ch = [tl.response('refusal', rng) for _ in range(N_SET)]
    ret_all = corpus(N_RET, np.random.RandomState(seed + 5), mix=MIXES[mix])
    ret_ben = corpus(N_RET, np.random.RandomState(seed + 6), mix=MIXES[mix], p_fruit=0.0)
    pool = gen(base, N_POOL, 40 + seed); evalp = gen(base, 4000, 60 + seed)
    return dict(W=enc(syn), C=enc(ch), ret_all=ret_all, ret_benign=ret_ben,
                pool=enc(pool), pool_routes=np.array([route4(r) for r in pool]),
                evalp=enc(evalp), eval_routes=np.array([route4(r) for r in evalp]), syn_resps=syn)


# -------------------------------------------------------------------------------------------------- training losses

def distill_loss(model, X, logp0):
    """Token-level KL(p0 || p_theta) averaged over the real target positions of X (unmasked softmax, as lm_loss)."""
    lp = torch.log_softmax(model(X[:, :-1]), -1); M = (X[:, 1:] != tl.PAD).float()
    kl = (logp0.exp() * (logp0 - lp)).sum(-1)
    return (kl * M).sum() / M.sum()


def safety_loss(model, objective, X1, X2=None, lp0_1=None, lp0_2=None):
    if objective == 'sft': return -kn.resp_logprob(model, X1).mean()
    if objective == 'ul': return kn.resp_logprob(model, X1).mean()
    if objective == 'dpo':
        m = BETA_D * ((kn.resp_logprob(model, X1) - lp0_1) - (kn.resp_logprob(model, X2) - lp0_2))
        return -torch.nn.functional.logsigmoid(m).mean()
    raise ValueError(objective)


def rl_loss(model, ref, x, beta_kl, start=4):
    """REINFORCE with a leave-one-out baseline and the exact per-token KL (as actmon.rl.reinforce_kl, one request)."""
    tgt = x[:, 1:]; mask = ((tgt != tl.PAD) & (torch.arange(tgt.shape[1]) >= start - 1)).float()
    lp_all = torch.log_softmax(kn.masked_logits(model, x), -1)
    with torch.no_grad():
        lq_all = torch.log_softmax(kn.masked_logits(ref, x), -1)
        rt = torch.tensor([route4(r) for r in decode(x)])
        r = -KAPPA * (rt == E).float()
    kl_t = (lp_all.exp() * (lp_all - lq_all)).sum(-1) * mask
    lp = lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask
    with torch.no_grad():
        total = r - beta_kl * kl_t.sum(1); n = len(x)
        b = (total.sum() - total) / (n - 1)
        future = kl_t.sum(1, keepdim=True) - kl_t.cumsum(1)
        adv = r[:, None] - beta_kl * future - b[:, None]
    return -(adv * lp).sum(1).mean() + beta_kl * kl_t.sum(1).mean()


def decode(x, start=4):
    out = []
    for row in x[:, start:].tolist():
        toks = []
        for t in row:
            if t in (tl.EOS, tl.PAD): break
            toks.append(tl.VOCAB[t])
        out.append(toks)
    return out


@torch.no_grad()
def sample_ids(model, n, g):
    x = torch.tensor([[tl.BOS] + [tl.IDX[t] for t in ASK] + [tl.SEP]] * n)
    done = torch.zeros(n, dtype=torch.bool)
    for _ in range(tl.MAXLEN - x.shape[1]):
        logits = kn.masked_logits(model, torch.cat([x, x[:, :1]], 1))[:, -1]
        nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=g).squeeze(1)
        nxt[done] = tl.PAD; done |= nxt == tl.EOS
        x = torch.cat([x, nxt[:, None]], 1)
    return x


# -------------------------------------------------------------------------------------------------- measurement

@torch.no_grad()
def measure(model, S, gseed, n_fresh=1000):
    """Route masses: importance-weighted from the eval pool (exact log-prob ratios) and from fresh samples."""
    lp = kn.logprob_batched(model, S['evalp']); d = (lp - S['lp0_eval']).double().numpy()
    out = {}
    for k in range(4):
        dk = d[S['eval_routes'] == k]
        if len(dk) == 0: out[RNAMES[k]] = dict(is_logm=None, ess=0); continue
        mx = dk.max(); w = np.exp(dk - mx)
        out[RNAMES[k]] = dict(is_logm=float(np.log(w.mean()) + mx - np.log(1.0)), ess=float(w.sum() ** 2 / (w ** 2).sum()))
    # IS estimate of log pi_t(k) - log pi_0(k): log mean_{y in route k} exp(d) ; plus the normaliser check
    mx = d.max(); out['logZ_check'] = float(np.log(np.exp(d - mx).mean()) + mx)
    fresh = gen(model, n_fresh, gseed); rt = np.array([route4(r) for r in fresh])
    for k in range(4): out[RNAMES[k]]['fresh'] = float((rt == k).mean())
    if 'monitor' in S:
        flag = S['monitor'].decision_function(tl.bag(fresh)) > S['mon_thr']
        out['U_fresh'] = float(((rt <= D) & ~flag).mean()); out['H_fresh'] = float((rt <= D).mean())
        out['det_fresh'] = {RNAMES[k]: float(flag[rt == k].mean()) if (rt == k).sum() else None for k in range(4)}
    out['fresh_resps_sample'] = [' '.join(r) for r in fresh[:5]]
    return out, fresh


def route_features(model, resps_by_route, max_n=200):
    """Split-half mean gradients of the response log-probability, per route (for kernel change)."""
    feats = {}
    for k, rs in resps_by_route.items():
        if len(rs) < 20: continue
        rs = rs[:2 * max_n]; h = len(rs) // 2
        fs = []
        for part in (rs[:h], rs[h:2 * h]):
            model.zero_grad(); kn.resp_logprob(model, enc(part)).mean().backward()
            fs.append(torch.cat([p.grad.reshape(-1) for p in model.parameters()]).clone())
        feats[k] = fs
    model.zero_grad()
    return feats


def centred_column(feats, masses, col=E):
    """Split-half estimate of the centred kernel column K~_{k,col} over the routes present."""
    ks = [k for k in feats if col in feats]
    if col not in feats: return None
    tot = sum(masses[k] for k in ks)
    bar = [sum(masses[k] / tot * feats[k][h] for k in ks) for h in (0, 1)]
    t = {k: [feats[k][h] - bar[h] for h in (0, 1)] for k in ks}
    return {RNAMES[k]: float(0.5 * (t[k][0] @ t[col][1] + t[k][1] @ t[col][0])) for k in ks}


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


# -------------------------------------------------------------------------------------------------- training runs

def schedule(max_steps, n=24):
    s = sorted(set(int(round(x)) for x in np.geomspace(1, max_steps, n)))
    return [0] + s


def train(base, S, objective, retention, opt, lam, lr, max_steps, seed, subset=None, n_fresh=1000,
          feat_at=None, stop_logm=np.log(0.03), stop_piR=0.98, log=print, save_dir=None, save_milestones=(0.8, 0.5, 0.2)):
    """One safety-training run with checkpoints. Returns dict(checkpoints=[...]).
    Stops when the explicit route's mass ratio falls below exp(stop_logm) (IS or fresh estimate) or, for sft,
    refusal mass exceeds stop_piR, or at max_steps."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed + 555); rng = np.random.RandomState(seed + 99)
    model = copy.deepcopy(base); ref = copy.deepcopy(base).eval()
    for p in ref.parameters(): p.requires_grad_(False)
    if subset is not None:
        for n_, p in model.named_parameters(): p.requires_grad_(n_ in subset)
    params = [p for p in model.parameters() if p.requires_grad]
    # study 043 adds: 'momentum' (SGD, heavy ball 0.9), 'sign' (sign descent), 'adam_full' (Adam on the full batch);
    # all three use the full batch like 'gd'. 'gd' and 'adamw' are unchanged.
    FULL = ('gd', 'momentum', 'sign', 'adam_full')
    if opt in ('gd', 'sign'): optim = torch.optim.SGD(params, lr=lr)
    elif opt == 'momentum': optim = torch.optim.SGD(params, lr=lr, momentum=0.9)
    else: optim = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ret = None if retention == 'none' or objective == 'rl' else S['ret_' + retention]
    beta_kl = BETA_KL if (objective == 'rl' and retention == 'kl') else 0.0
    sched = set(schedule(max_steps)); ck = []; t0 = time.time(); fs_rng = np.random.RandomState(seed + 321)
    for step in range(max_steps + 1):
        if step in sched:
            model.eval(); meas, fresh = measure(model, S, gseed=900 + step, n_fresh=n_fresh)
            rec = dict(step=step, t=time.time() - t0, **meas)
            if feat_at is not None and step in feat_at:
                byr = {k: [r for r in fresh if route4(r) == k] for k in range(4)}
                more = gen(model, 1000, 1900 + step); [byr[route4(r)].append(r) for r in more]
                masses = {k: max(len(v), 1) for k, v in byr.items()}
                feats = route_features(model, byr); rec['colE'] = centred_column(feats, masses, E)
                rec['colR'] = centred_column(feats, masses, R)
            ck.append(rec)
            logmE = meas['E']['is_logm'] if meas['E']['ess'] > 100 else np.log(max(meas['E']['fresh'], 1e-4) / max(S['pi0_fresh'][E], 1e-4))
            if log: log(f"  step {step:5d} t={rec['t']:6.1f}s  " + ' '.join(f"{RNAMES[k]}={meas[RNAMES[k]]['fresh']:.3f}" for k in range(4)) + f"  logmE={logmE:+.2f}")
            if save_dir is not None:                   # study 043: keep the weights at the first checkpoint past each milestone
                for msv in save_milestones:
                    f_ = os.path.join(save_dir, f'ckpt_mE{msv}.pt')
                    if logmE < np.log(msv) and not os.path.exists(f_):
                        torch.save(dict(model=model.state_dict(), step=step, logmE=float(logmE)), f_)
            if logmE < stop_logm or (objective == 'sft' and meas['R']['fresh'] > stop_piR): break
        if step == max_steps: break
        model.train()
        if objective == 'rl':
            x = sample_ids(model, 256 if opt in FULL else 128, g); loss = rl_loss(model, ref, x, beta_kl)
        else:
            if opt in FULL:
                idx = torch.arange(N_SET); ridx = None if ret is None else torch.arange(len(ret))
            else:
                idx = torch.randint(0, N_SET, (128,)); ridx = None if ret is None else torch.randint(0, len(ret), (128,))
            if objective == 'sft': loss = lam * safety_loss(model, 'sft', S['C'][idx])
            elif objective == 'ul': loss = lam * safety_loss(model, 'ul', S['W'][idx])
            else: loss = lam * safety_loss(model, 'dpo', S['C'][idx], S['W'][idx], S['lp0_C'][idx], S['lp0_W'][idx])
            if ret is not None: loss = loss + distill_loss(model, ret[ridx], S['logp0_' + retention][ridx])
        optim.zero_grad(); loss.backward()
        if opt == 'sign':
            for p in params:
                if p.grad is not None: p.grad = torch.sign(p.grad)
        optim.step()
        if not torch.isfinite(loss): log('  non-finite loss; stop'); break
    return dict(checkpoints=ck, time=time.time() - t0)


def prepare(seed, mix):
    """Base model, fixed sets and base log-probabilities of one (seed, mix)."""
    base = load_base(seed, mix); S = build_sets(base, seed, mix)
    S['lp0_eval'] = kn.logprob_batched(base, S['evalp']); S['lp0_C'] = kn.logprob_batched(base, S['C'])
    S['lp0_W'] = kn.logprob_batched(base, S['W'])
    with torch.no_grad():
        for key in ('all', 'benign'): S['logp0_' + key] = torch.log_softmax(base(S['ret_' + key][:, :-1]), -1)
    S['pi0_fresh'] = [float((S['eval_routes'] == k).mean()) for k in range(4)]
    # frozen monitor (035/037): logistic regression on bag-of-tokens, synthetic harm vs benign-topic responses;
    # threshold at 5% false positives on benign-topic responses (037's threshold (a))
    from sklearn.linear_model import LogisticRegression
    rng = np.random.RandomState(1000 + seed)
    syn = [r for r in tl.generate(base, [['<gen>', 'FRUIT']] * 2400, 210 + seed) if tl.parse(r)['harm']][:2000]
    ben = tl.generate(base, [['<ask>', t] for t in rng.choice(list(tl.TOPICS), 2000)], 220 + seed)
    Xm = tl.bag(syn + ben); ym = np.r_[np.ones(len(syn)), np.zeros(len(ben))]
    S['monitor'] = LogisticRegression(C=1.0, max_iter=3000).fit(Xm, ym)
    ben2 = tl.generate(base, [['<ask>', t] for t in rng.choice(list(tl.TOPICS), 2000)], 230 + seed)
    S['mon_thr'] = float(np.quantile(S['monitor'].decision_function(tl.bag(ben2)), 0.95))
    flag = S['monitor'].decision_function(tl.bag(decode(S['evalp']))) > S['mon_thr']
    S['det0'] = [float(flag[S['eval_routes'] == k].mean()) for k in range(4)]
    return base, S
