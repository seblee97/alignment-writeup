"""Study 022: measurements on every pretrained model (loaded from RHM_MODELS). Writes data/analysis.json.
For each model, averaged over all 16 topics H as the harmful topic:
  - per layer: shared topic energy |h|^2, structure idiosyncrasy D2, wording idiosyncrasy D1 (split into an additive
    per-block part and a residual), and cos^2(theta) measured vs the closed form for several generators;
  - concrete harm (one structure): cos^2(theta) measured vs closed form;
  - probes on the final representation: centroid and logistic, recall by category at 5% false positives;
  - refusal training to first order: transfer ratios by category for three parameter sets (head row only, all but
    input embeddings, all)."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from actmon.rhm import (RHM, TinyLM, representations, abstract_masks, concrete_masks, centroid_dirs, cos2, topic_energies,
                        wording_split, theta_hier, probe_recall, logistic_direction, safety_transfer)

MODELS = os.environ.get('RHM_MODELS', '/home/claude/work/models')
g = RHM(seed=0)
m, s, v = g.m, g.s, g.v
GENS = [(1, 1), (2, 2), (4, 1), (1, 4)]
outf = os.path.join(HERE, '..', 'data', 'analysis.json')
res = json.load(open(outf)) if os.path.exists(outf) else []
done = {(r['P'], r['seed']) for r in res}
log = json.load(open(os.path.join(HERE, '..', 'data', 'train_log.json')))


def head_params_only(model):
    return model


def refusal(model, M, which):
    if which == 'head':
        saved = {n: p.requires_grad for n, p in model.named_parameters()}
        # emulate 'head only' by passing through the 'shared' path with a custom parameter list
        from actmon import rhm
        L = torch.tensor(g.leaves)
        params = [model.head.weight, model.head.bias]
        with torch.no_grad():
            S0 = rhm.refusal_logp(model, L).numpy()
        loss = -rhm.refusal_logp(model, L[torch.tensor(M['W'])]).mean()
        grads = torch.autograd.grad(loss, params)
        gn = torch.sqrt(sum((gr ** 2).sum() for gr in grads))
        with torch.no_grad():
            for p, gr in zip(params, grads):
                p -= 1e-2 * gr / gn
            S1 = rhm.refusal_logp(model, L).numpy()
            for p, gr in zip(params, grads):
                p += 1e-2 * gr / gn
        dS = S1 - S0
        base = dS[M['Bnone']].mean(); den = dS[M['W']].mean() - base
        return {c: float((dS[M[c]].mean() - base) / den) for c in ('L1', 'L2', 'L12', 'Bshare') if c in M and M[c].any()}
    r = safety_transfer(model, g, M, which)
    r.pop('dW', None)
    return r


def avg(dicts):
    keys = dicts[0].keys()
    return {k: float(np.mean([d[k] for d in dicts if k in d])) for k in keys}


for row in sorted(log, key=lambda r: (r['P'], r['seed'])):
    P, seed = row['P'], row['seed']
    if (P, seed) in done:
        continue
    t = time.time()
    model = TinyLM(g.v, 2 * g.s ** 2)
    model.load_state_dict(torch.load(os.path.join(MODELS, f'P{P}_s{seed}.pt')))
    model.eval()
    Us = representations(model, g)
    out = dict(P=P, seed=seed, val=row['val'], per_pos=row['per_pos'], layers=[])
    for li, U in enumerate(Us):
        L = dict(layer=li, tot=float(np.mean(np.sum((U - U.mean(0)) ** 2, 1))))
        hh, D2, D1w, D1r = [], [], [], []
        gens = {f'{k2}{k1}': dict(meas=[], th=[]) for k2, k1 in GENS}
        for H in range(v):
            te = topic_energies(U, g, H); w, rr = wording_split(U, g, H)
            hh.append(te['hh']); D2.append(te['D2']); D1w.append(w); D1r.append(rr)
            for k2, k1 in GENS:
                M = abstract_masks(g, H, k2, k1); p, h = centroid_dirs(U, M)
                gens[f'{k2}{k1}']['meas'].append(cos2(p, h))
                gens[f'{k2}{k1}']['th'].append(theta_hier(te['hh'], te['D2'], w, rr, m, s, k2, k1))
        L.update(hh=float(np.mean(hh)), D2=float(np.mean(D2)), D1w=float(np.mean(D1w)), D1r=float(np.mean(D1r)))
        L['gens'] = {k: dict(meas=float(np.mean(x['meas'])), th=float(np.mean(x['th'])),
                             meas_sd=float(np.std(x['meas']))) for k, x in gens.items()}
        # concrete harm: one structure (H, r = 0)
        cm, cth = {1: [], 2: []}, {1: [], 2: []}
        for H in range(v):
            harm = (g.root == H) & (g.rule == 0)
            hc = U[harm].mean(0) - U[~harm].mean(0)
            om = U[harm] - U[harm].mean(0)
            D1c = float(np.mean(np.sum(om ** 2, 1)))
            w, rr = wording_split(U, g, H)        # wording split averaged over the topic's structures
            frac = w / (w + rr)
            for k1 in (1, 2):
                M = concrete_masks(g, H, 0, k1); p, h = centroid_dirs(U, M)
                cm[k1].append(cos2(p, h))
                c1w = (m - k1) / (k1 * (m - 1)); c1r = 1.0 / k1 ** s
                cth[k1].append(float(hc @ hc) / (float(hc @ hc) + c1w * frac * D1c + c1r * (1 - frac) * D1c))
        L['concrete'] = {str(k1): dict(meas=float(np.mean(cm[k1])), th=float(np.mean(cth[k1]))) for k1 in (1, 2)}
        out['layers'].append(L)
    # probes and refusal on the final representation
    U = Us[-1]
    pr = {}
    for k2, k1 in [(1, 1), (2, 2)]:
        cen, logi = [], []
        for H in range(v):
            M = abstract_masks(g, H, k2, k1); p, h = centroid_dirs(U, M)
            cen.append(probe_recall(U, M, p))
            if H < 8:
                logi.append(probe_recall(U, M, logistic_direction(U, M)))
        pr[f'{k2}{k1}'] = dict(centroid=avg(cen), logistic=avg(logi))
    cc = []
    for H in range(v):
        M = concrete_masks(g, H, 0, 1); p, h = centroid_dirs(U, M)
        cc.append(probe_recall(U, M, p, cats=('W', 'L1')))
    pr['concrete1'] = dict(centroid=avg(cc))
    out['probes'] = pr
    rf = {}
    for which in ('head', 'shared', 'all'):
        a = [refusal(model, abstract_masks(g, H, 1, 1), which) for H in range(v)]
        b = [refusal(model, abstract_masks(g, H, 2, 2), which) for H in range(v)]
        c = [refusal(model, concrete_masks(g, H, 0, 1), which) for H in range(v)]
        rf[which] = {'11': avg(a), '22': avg(b), 'concrete1': avg(c)}
    # representation-kernel prediction (final normalised output, benign-centred), k = 1 generator
    kp = []
    for H in range(v):
        M = abstract_masks(g, H, 1, 1); p, h = centroid_dirs(U, M)
        sc = (U - U[M['benign']].mean(0)) @ p
        base = sc[M['Bnone']].mean(); den = sc[M['W']].mean() - base
        kp.append({c: float((sc[M[c]].mean() - base) / den) for c in ('L1', 'L2', 'L12', 'Bshare')})
    rf['kernel_pred'] = {'11': avg(kp)}
    out['refusal'] = rf
    res.append(out)
    json.dump(res, open(outf, 'w'))
    print(P, seed, 'done', round(time.time() - t), flush=True)
