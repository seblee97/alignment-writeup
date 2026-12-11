"""Study 041 Stage B, step 1 (before any training of this seed): measure the base model's response-gradient Gram
matrix and write every prediction to data/pred/{mix}_seed{S}.json. Then (step 2, after the predictions are on disk)
take one real plain-gradient step and one real Adam step per objective and record the exact changes (P1, P2).

Usage: python kernel041.py SEED MIX
"""
import sys, json, time
from common041 import *
from cfg041 import CFG

torch.set_num_threads(int(os.environ.get('NT', '2')))


def items_and_gram(base, S, need_H):
    """Per-sample gradients of every item (kernel pool, chosen C, written W) in one (N, P) matrix; the Gram matrices
    (full and per weight subset); and, if need_H, the exact item-projected Gauss-Newton matrix of each retention loss."""
    t0 = time.time()
    X = torch.cat([S['pool'], S['C'], S['W']]); P = sum(p.numel() for p in base.parameters())
    A = torch.empty(len(X), P)
    for i in range(0, len(X), 256): A[i:i + 256] = kn.per_sample_grads(base, X[i:i + 256])
    off = np.cumsum([0, N_POOL, N_SET, N_SET])
    idx = dict(pool=np.arange(off[0], off[1]), C=np.arange(off[1], off[2]), W=np.arange(off[2], off[3]))
    G = (A @ A.T).double().numpy()
    groups = kn.param_groups(base); Gs = {}
    for name, names in groups.items():
        cols = kn.subset_columns(base, names); As = A[:, cols]; Gs[name] = (As @ As.T).double().numpy(); del As
    chk = np.abs(sum(Gs.values()) - G).max() / np.abs(G).max()
    print(f'  gram {tuple(A.shape)} {time.time() - t0:.0f}s; subset sum check {chk:.1e}', flush=True)
    H = {}
    if need_H:
        uniq, inv = np.unique(X.numpy(), axis=0, return_inverse=True); inv = inv.reshape(-1)
        first = np.array([np.where(inv == u)[0][0] for u in range(len(uniq))])
        for key in ('all', 'benign'):
            t1 = time.time(); Hu = kn.gn_projected(base, A[torch.tensor(first)], S['ret_' + key])
            H[key] = Hu[np.ix_(inv, inv)]
            print(f'  projected GN ({key}): {len(uniq)} distinct items, {time.time() - t1:.0f}s', flush=True)
    return A, G, Gs, idx, H


def problem(G, S, idx, lp0):
    return kn.Problem(G, idx['pool'], S['pool_routes'], idx['C'], idx['W'], lp0, reward=-KAPPA * (S['pool_routes'] == E))


def stop_fn(prob, objective):
    if objective == 'sft':
        return lambda dz: prob.route_mass(dz, R) > 0.98
    return lambda dz: kn.route_log_ratios(prob, dz, [E])[E] < np.log(0.03)


def trajectory(prob, objective, retention, frozen, steps, lr, gal=None):
    kw = dict(beta_KL=BETA_KL if retention == 'kl' else 0.0)
    lam = 1.0 if objective == 'rl' else CFG['lam']
    if retention in ('all', 'benign'):
        tr = kn.integrate_galerkin(prob, gal, objective, lam, lr, steps, retention=True, frozen_push=frozen,
                                   record_every=CFG['record_every'], stop=stop_fn(prob, objective), **kw)
    else:
        tr = kn.integrate(prob, objective, lam, lr, steps, frozen_push=frozen, record_every=CFG['record_every'],
                          stop=stop_fn(prob, objective), **kw)
    return [dict(step=s, **{RNAMES[k]: v for k, v in kn.route_log_ratios(prob, dz, range(4)).items()}) for s, dz in tr]


def lookup(objective, pi0, milestones=MILESTONES):
    """L0 (039 eqs. 7-10) at each milestone m (m_E for ul/dpo/rl; matched refusal mass for sft): log m_f per route."""
    out = {}
    for m in milestones:
        if objective in ('ul', 'rl'):
            o = (1 - m * pi0[E]) / (1 - pi0[E]); out[m] = {'E': np.log(m), 'D': np.log(o), 'R': np.log(o), 'B': np.log(o)}
        elif objective == 'dpo':
            out[m] = {'E': np.log(m), 'D': 0.0, 'B': 0.0, 'R': np.log((pi0[R] + (1 - m) * pi0[E]) / pi0[R])}
        elif objective == 'sft':
            piR = 1 - m * (1 - pi0[R]); out[m] = {'E': np.log(m), 'D': np.log(m), 'B': np.log(m), 'R': np.log(piR / pi0[R])}
    return out


def code_model_fit(Gpool, routes, halves):
    """Three-route code model (E, D, B' = everything harmless) fitted to the uncentred split-half route kernel."""
    rr = np.where(routes == E, 0, np.where(routes == D, 1, 2))
    n = len(rr); Mx = []
    for h in (halves, ~halves):
        M = np.zeros((3, n))
        for k in range(3):
            s = (rr == k) & h; M[k, s] = 1.0 / s.sum()
        Mx.append(M)
    K = 0.5 * (Mx[0] @ Gpool @ Mx[1].T + Mx[1] @ Gpool @ Mx[0].T)
    c = 0.5 * (K[0, 2] + K[1, 2]); b = K[0, 1] - c
    return dict(K=K.tolist(), c=c, b=b, aE=K[0, 0] - b - c, aD=K[1, 1] - b - c, aB=K[2, 2] - c,
                pi0=[float((rr == k).mean()) for k in range(3)])


def code_model_ul(fit, stop=np.log(0.03), dt=None):
    """Unlikelihood flow (no pull) of the fitted code model from the base masses until m_E < 0.03: D's path."""
    codes = [({0, 1}, max(fit['b'], 0.0)), ({0}, max(fit['aE'], 0.0)), ({1}, max(fit['aD'], 0.0)), ({2}, max(fit['aB'], 0.0))]
    cm = kn.CodeModel(fit['pi0'], codes); th = np.zeros(4); pi0 = np.array(fit['pi0'])
    scale = max(e for _, e in codes); dt = dt or 0.01 / scale; path = []
    for _ in range(200000):
        p = cm.pi(th); path.append([np.log(p[0] / pi0[0]), np.log(p[1] / pi0[1])])
        if path[-1][0] < stop: break
        v = -p.copy(); v[0] += 1.0; th -= dt * cm.Phi.T @ v
    return np.array(path)


def regime_of(logmD, logmE):
    """'rises' (max at the end), 'rises-then-falls', or 'falls' (never above start), over the path to m_E = 0.03."""
    if logmD.max() <= 1e-3: return 'falls'
    return 'rises' if logmD[-1] >= logmD.max() - 1e-3 else 'rises-then-falls'


def main(seed, mix, cells):
    t0 = time.time(); base, S = prepare(seed, mix)
    print(f'seed {seed} {mix}: prepared {time.time() - t0:.0f}s, pi0 (eval pool) {S["pi0_fresh"]}', flush=True)
    need_H = any(r in ('all', 'benign') for rs in cells.values() for r in rs)
    A, G, Gs, idx, H = items_and_gram(base, S, need_H)
    gal = {key: kn.Galerkin(G, H[key]) for key in H}
    lp0 = np.zeros(len(G))
    lp0[idx['pool']] = kn.logprob_batched(base, S['pool']).numpy(); lp0[idx['C']] = S['lp0_C'].numpy(); lp0[idx['W']] = S['lp0_W'].numpy()
    halves = np.random.RandomState(seed).rand(N_POOL) < 0.5
    pi0 = [float((S['pool_routes'] == k).mean()) for k in range(4)]
    Gp = G[np.ix_(idx['pool'], idx['pool'])]
    pred = dict(seed=seed, mix=mix, cfg=CFG, cells=cells, pi0_pool=pi0, pi0_eval=S['pi0_fresh'], n_items=int(len(G)))
    # ---------- route-level kernels (full weights and each subset): centred, split-half, columns E, D, R, B + W, C means
    def route_kernel(Gm):
        Kt = kn.centred_route_kernel(Gm[np.ix_(idx['pool'], idx['pool'])], S['pool_routes'], range(4), halves=halves)
        return {RNAMES[i]: {RNAMES[j]: float(Kt[i, j]) for j in range(4)} for i in range(4)}
    pred['Kt'] = route_kernel(G); pred['Kt_subset'] = {k: route_kernel(v) for k, v in Gs.items()}
    # overlap of each centred route feature with the centred mean gradient of W and of C (what the pushes act on)
    def overlaps(Gm):
        P = idx['pool']; out = {}
        for name, ix in (('W', idx['W']), ('C', idx['C'])):
            gm = Gm[np.ix_(P, ix)].mean(1)                                 # g(y) . mean_{j in set} g(j), y in pool
            pm = gm.mean()                                                 # minus pool average
            out[name] = {RNAMES[k]: float(gm[S['pool_routes'] == k].mean() - pm) for k in range(4)}
        return out
    pred['overlap'] = overlaps(G); pred['overlap_subset'] = {k: overlaps(v) for k, v in Gs.items()}
    # ---------- L0 lookup table
    pred['L0'] = {o: {str(m): v for m, v in lookup(o, pi0).items()} for o in ('sft', 'ul', 'dpo', 'rl')}
    # RL with KL: exact tilt endpoint on the pool
    w = np.exp(-KAPPA * (S['pool_routes'] == E) / BETA_KL); w /= w.sum()
    pred['tilt_rl_kl'] = {RNAMES[k]: float(np.log(w[S['pool_routes'] == k].sum() / pi0[k])) for k in range(4)}
    # ---------- first step (P1, P2): per-response predicted change per unit step, no retention
    pred['first_step'] = {}
    for obj in ('sft', 'ul', 'dpo', 'rl'):
        prob = problem(G, S, idx, lp0); v0 = kn.safety_push(prob, obj, np.zeros(len(G)))
        pred['first_step'][obj] = dict(gd_per_eta=(-(G[idx['pool']] @ v0)).tolist())
    # ---------- trajectories L2 (frozen push) and L3 (tangent), every cell of the grid that has a GD arm
    pred['traj'] = {}
    for obj, rets in cells.items():
        for ret in rets:
            prob = problem(G, S, idx, lp0); g_ = gal.get(ret); lr = CFG['gd_lr'][obj]; steps = CFG['pred_steps_factor'] * CFG['max_steps'][f'{obj}/{ret}']
            t1 = time.time()
            pred['traj'][f'{obj}/{ret}'] = dict(L3=trajectory(prob, obj, ret, False, steps, lr, g_),
                                                 L2=trajectory(prob, obj, ret, True, steps, lr, g_))
            print(f'  traj {obj}/{ret}: {len(pred["traj"][f"{obj}/{ret}"]["L3"])} records, {time.time() - t1:.0f}s', flush=True)
    # ---------- restricted weights (P8): tangent model with each subset's Gram, ul and dpo, no retention
    pred['traj_subset'] = {}
    for sub, Gm in (Gs.items() if CFG['subsets'] else []):
        for obj in ('ul', 'dpo'):
            prob = problem(Gm, S, idx, lp0)
            pred['traj_subset'][f'{obj}/{sub}'] = trajectory(prob, obj, 'none', False, CFG['pred_steps_factor'] * CFG['max_steps_subset'], CFG['gd_lr_subset'][obj])
    # ---------- code model (P9)
    fit = code_model_fit(Gp, S['pool_routes'], halves); path = code_model_ul(fit)
    pred['code_model'] = dict(fit=fit, regime=regime_of(path[:, 1], path[:, 0]),
                              path=path[:: max(1, len(path) // 200)].tolist())
    pred['time'] = time.time() - t0
    os.makedirs(os.path.join(DATA, 'pred'), exist_ok=True)
    fn = os.path.join(DATA, 'pred', f'{mix}_seed{seed}.json'); json.dump(pred, open(fn, 'w'))
    h = hashlib.sha256(open(fn, 'rb').read()).hexdigest()[:16]
    with open(os.path.join(DATA, 'pred', 'HASHES.txt'), 'a') as f: f.write(f'{mix}_seed{seed}.json {h} {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    np.savez(os.path.join(WORK, f'gram_{mix}_seed{seed}.npz'), G=G.astype(np.float32), lp0=lp0,
             pool_routes=S['pool_routes'], **{f'G_{k}': v.astype(np.float32) for k, v in Gs.items()},
             **{f'H_{k}': v.astype(np.float32) for k, v in H.items()}, **{k: np.atleast_1d(v) for k, v in idx.items()})
    print(f'seed {seed} {mix}: predictions written ({h}) {time.time() - t0:.0f}s', flush=True)
    # =========== step 2: the real first steps (after the predictions are on disk)
    first = {}
    for obj in ('sft', 'ul', 'dpo', 'rl'):
        prob = problem(G, S, idx, lp0); v0 = kn.safety_push(prob, obj, np.zeros(len(G)))
        if obj == 'rl':
            gvec = A.T @ torch.tensor(v0, dtype=torch.float32)         # REINFORCE step on the kernel pool
        else:
            base.zero_grad()
            if obj == 'dpo': L = safety_loss(base, 'dpo', S['C'], S['W'], S['lp0_C'], S['lp0_W'])
            else: L = safety_loss(base, obj, S['C'] if obj == 'sft' else S['W'])
            L.backward(); gvec = torch.cat([p.grad.reshape(-1) for p in base.parameters()]).clone(); base.zero_grad()
        res = {}
        for kind, eta in (('gd', CFG['first_eta'][obj]), ('adam', CFG['first_adam_lr'])):
            step = -eta * gvec if kind == 'gd' else -eta * gvec / (gvec.abs() + 1e-8)
            m = copy.deepcopy(base)
            with torch.no_grad():
                i = 0
                for p in m.parameters(): n_ = p.numel(); p += step[i:i + n_].reshape(p.shape); i += n_
            actual = (kn.logprob_batched(m, S['pool']) - torch.tensor(lp0[idx['pool']], dtype=torch.float32)).numpy()
            res[kind] = dict(eta=eta, actual=actual.tolist())
            if kind == 'adam':
                res[kind]['pred16'] = (A[torch.tensor(idx['pool'])] @ step).numpy().tolist()      # eq. (16)
        first[obj] = res
    json.dump(first, open(os.path.join(DATA, 'pred', f'{mix}_seed{seed}_firststep_actual.json'), 'w'))
    print(f'seed {seed} {mix}: first steps done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    # cells: 'core' = every objective x retention of CFG['cells']; 'none' = no-retention cells only;
    #        'sft' = refusal-SFT with no retention and benign-only retention (P6's extra seeds)
    which = sys.argv[3] if len(sys.argv) > 3 else 'core'
    cells = {'core': CFG['cells'], 'none': {o: ['none'] for o in ('sft', 'ul', 'dpo', 'rl')},
             'sft': {'sft': ['none', 'benign']}}[which]
    main(int(sys.argv[1]), sys.argv[2], cells)
