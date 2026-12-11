"""Study 026, mechanism: does the tangent kernel specialise to the written examples during fine-tuning?
Whole-network SGD with a small step (lr 0.001, the gradient-flow limit) on topics 0 and 2, generators (1,1) and (2,2).
At every step: g_C = gradient of the mean log-odds of REFUSE over category C (W, L1, L2, B-none), per parameter group
(log-odds rather than log p, so that the saturation factor 1 - p on W does not enter the ratios).
The instantaneous first-order transfer to C is
    gamma_C(t) = (<g_W, g_C> - <g_W, g_B>) / (<g_W, g_W> - <g_W, g_B>),
the transfer a single small step taken at that point would give. Also records each group's share of <g_W, g_W>
(how much of the refusal gain on W each group can supply) and of <g_W, g_C>."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
from finetune_grid import g, L, TinyLM, BASE, prepare, masks_for, refusal_logp, group_of

def logodds(m, X):
    lp = refusal_logp(m, X)
    return lp - torch.log1p(-lp.exp().clamp(max=1 - 1e-6))

def grads(m, idx):
    m.zero_grad(); logodds(m, L[torch.tensor(idx)]).mean().backward()
    return {n: p.grad.detach().clone() for n, p in m.named_parameters()}

def dot(a, b, groups=False):
    if not groups: return float(sum((a[n] * b[n]).sum() for n in a))
    out = {}
    for n in a: out[group_of(n)] = out.get(group_of(n), 0.0) + float((a[n] * b[n]).sum())
    return out

if __name__ == '__main__':
    base = TinyLM(g.v, 18); base.load_state_dict(torch.load(BASE)); base.eval(); res = []
    for H in (0, 2):
        for k2, k1 in ((1, 1), (2, 2)):
            m, ps = prepare(base, 'whole'); M = masks_for(H, k2, k1, (H,)); opt = torch.optim.SGD(ps, lr=1e-3)
            idx = {c: np.where(M[c])[0] for c in ('W', 'L1', 'L2', 'Bnone')}
            rng = np.random.default_rng(0); idx['Bnone'] = rng.choice(idx['Bnone'], 256, replace=False)
            for c in ('L1', 'L2'):
                if len(idx[c]) > 256: idx[c] = rng.choice(idx[c], 256, replace=False)
            tr = []; t0 = time.time()
            for step in range(0, 400):
                G = {c: grads(m, idx[c]) for c in idx}
                kWW, kWB = dot(G['W'], G['W']), dot(G['W'], G['Bnone'])
                rec = dict(step=step, kWW=kWW, kWB=kWB, groups_WW=dot(G['W'], G['W'], True))
                for c in ('L1', 'L2'):
                    kWC = dot(G['W'], G[c]); rec['k_W' + c] = kWC; rec['gamma_' + c] = (kWC - kWB) / (kWW - kWB)
                    rec['groups_W' + c] = dot(G['W'], G[c], True)
                with torch.no_grad(): pw = refusal_logp(m, L[torch.tensor(idx['W'])]).exp().mean().item()
                rec['pW'] = pw; tr.append(rec)
                if pw >= 0.9: break
                opt.zero_grad(); (-refusal_logp(m, L[torch.tensor(idx['W'])]).mean()).backward(); opt.step()
            res.append(dict(H=H, k2=k2, k1=k1, traj=tr)); json.dump(res, open(os.path.join(HERE, '..', 'data', 'kernel_track.json'), 'w'))
            a, b = tr[0], tr[-1]
            print(H, k2, k1, 'steps', b['step'], 'gamma_L1 %.2f -> %.2f, gamma_L2 %.2f -> %.2f, kWW %.1f -> %.1f' % (a['gamma_L1'], b['gamma_L1'], a['gamma_L2'], b['gamma_L2'], a['kWW'], b['kWW']),
                  'early share of kWW %.2f -> %.2f' % (sum(a['groups_WW'].get(k, 0) for k in ('block1', 'block2', 'embed')) / a['kWW'], sum(b['groups_WW'].get(k, 0) for k in ('block1', 'block2', 'embed')) / b['kWW']),
                  round(time.time() - t0), flush=True)
