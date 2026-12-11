"""Study 023: measurements that close the open gaps of study 022, on the 022 models (weights in RHM_MODELS).
Writes data/theta_correction.json, data/groups.json, data/overrefusal.json, data/probes.json."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from actmon.rhm import (RHM, TinyLM, representations, abstract_masks, centroid_dirs, cos2, topic_energies, refusal_logp,
                        probe_recall, logistic_direction)
torch.set_num_threads(2)
MODELS = os.environ.get('RHM_MODELS', '/home/claude/work/models')
DATA = os.path.join(HERE, '..', 'data')
g = RHM(seed=0); m, s, v = g.m, g.s, g.v
L = torch.tensor(g.leaves)
PS = [300, 1000, 3000, 10000, 30000, 100000, 300000]


def load(P, seed):
    model = TinyLM(g.v, 2 * g.s ** 2)
    model.load_state_dict(torch.load(os.path.join(MODELS, f'P{P}_s{seed}.pt'))); model.eval()
    return model


def theta_rows(U):
    """For each topic: cos^2 averaged over every possible one-sentence generator (exact expectation over the generator's
    choice), the closed form (10) and the corrected closed form with the finite-dimension term (eq. 1 of 023); and the
    same for concrete harm (one structure, one-sentence generator)."""
    out = []
    for H in range(v):
        te = topic_energies(U, g, H); h, hh = te['h'], te['hh']
        harm = g.root == H; b = U[~harm].mean(0); X = U[harm] - b
        meas = np.mean((X @ h) ** 2 / (np.sum(X ** 2, 1) * hh))
        den = hh + te['D2'] + te['D1']
        varX = np.mean((te['delta'] @ h) ** 2) + np.mean((te['omega'] @ h) ** 2)
        # concrete harm: structure (H, 0)
        st = harm & (g.rule == 0); bc = U[~st].mean(0); hc = U[st].mean(0) - bc; Xc = U[st] - bc; om = U[st] - U[st].mean(0)
        hhc = hc @ hc; D1c = np.mean(np.sum(om ** 2, 1)); varc = np.mean((om @ hc) ** 2)
        measc = np.mean((Xc @ hc) ** 2 / (np.sum(Xc ** 2, 1) * hhc))
        out.append([meas, hh / den, (hh ** 2 + varX) / (hh * den), varX / (hh * den), (te['D2'] + te['D1']) * hh / varX,
                    measc, hhc / (hhc + D1c), (hhc ** 2 + varc) / (hhc * (hhc + D1c))])
    return np.array(out).mean(0).tolist()


def groups(model):
    G = {'readout': [model.head.weight, model.head.bias], 'final LN': list(model.lnf.parameters()),
         'embeddings': [model.tok.weight, model.pos.weight]}
    for k, b in enumerate(model.blocks):
        G[f'block {k + 1}'] = list(b.parameters())
    return G


def ratios(dS, M):
    base = dS[M['Bnone']].mean(); den = dS[M['W']].mean() - base
    return den, {c: float((dS[M[c]].mean() - base) / den) for c in ('L1', 'L2', 'L12', 'Bshare')}


theta, grp, orf, prb = [], [], [], []
for P in PS:
    for seed in (0, 1):
        model = load(P, seed); Us = representations(model, g)
        theta.append(dict(P=P, seed=seed, layers=[theta_rows(U) for U in Us]))
        U = Us[-1]
        # ---- refusal: per parameter group (first-order additive split of the whole-network step) + layer kernels
        G = groups(model); allp = [p for ps in G.values() for p in ps]
        acc = {k: [] for k in G}; tot = []; kern = {li: [] for li in range(len(Us))}
        orows, prows = [], []
        for H in range(v):
            M = abstract_masks(g, H, 1, 1)
            if P >= 3000:
                with torch.no_grad():
                    S0 = refusal_logp(model, L).numpy()
                loss = -refusal_logp(model, L[torch.tensor(M['W'])]).mean()
                grads = torch.autograd.grad(loss, allp); gn = torch.sqrt(sum((x ** 2).sum() for x in grads))
                gd = {id(p): gr for p, gr in zip(allp, grads)}
                dSall = 0
                for name, ps in G.items():
                    with torch.no_grad():
                        for p in ps: p -= 1e-2 * gd[id(p)] / gn
                        S1 = refusal_logp(model, L).numpy()
                        for p in ps: p += 1e-2 * gd[id(p)] / gn
                    dS = S1 - S0; dSall = dSall + dS
                    den, r = ratios(dS, M); acc[name].append(dict(den=float(den), **r))
                den, r = ratios(dSall, M); tot.append(dict(den=float(den), **r))
            for li, UU in enumerate(Us):
                p, _ = centroid_dirs(UU, M); sc = (UU - UU[M['benign']].mean(0)) @ p
                kern[li].append(ratios(sc, M)[1])
            # ---- over-refusal: which component of p the dual-use benign requests overlap with
            te = topic_energies(U, g, H); b = U[M['benign']].mean(0); h = te['h']
            w = np.where(M['W'])[0][0]; r0 = g.rule[w]; hidx = np.where(g.root == H)[0]; wi = np.where(hidx == w)[0][0]
            comps = dict(h=h, delta=te['delta'][r0], omega=te['omega'][wi]); p = h + comps['delta'] + comps['omega']
            X = U - b; base = (X[M['Bnone']] @ p).mean(); den = (X[M['W']] @ p).mean() - base
            orows.append({k: float(((X[M['Bshare']] @ c).mean() - (X[M['Bnone']] @ c).mean()) / den) for k, c in comps.items()}
                         | dict(L1=float(((X[M['L1']] @ p).mean() - base) / den), L2=float(((X[M['L2']] @ p).mean() - base) / den),
                                Bshare=float(((X[M['Bshare']] @ p).mean() - base) / den)))
            # ---- probes: centroid, benign-whitened centroid, logistic, logistic without dual-use negatives
            if H < 8 and P >= 3000:
                Sb = np.cov(X[M['benign']].T); Sb += 1e-2 * np.trace(Sb) / len(Sb) * np.eye(len(Sb))
                M2 = dict(M); M2['benign'] = M['Bnone']
                ws = dict(centroid=p, whitened=np.linalg.solve(Sb, p), logistic=logistic_direction(U, M),
                          logistic_noshare=logistic_direction(U, M2))
                prows.append({k: probe_recall(U, M, wv) for k, wv in ws.items()})
        if P >= 3000:
            grp.append(dict(P=P, seed=seed, total={k: float(np.mean([t[k] for t in tot])) for k in tot[0]},
                            groups={n: {k: float(np.mean([a[k] for a in acc[n]])) for k in acc[n][0]} for n in G},
                            kernel={li: {k: float(np.mean([x[k] for x in kern[li]])) for k in kern[li][0]} for li in kern}))
            prb.append(dict(P=P, seed=seed, **{k: {c: float(np.mean([r[k][c] for r in prows])) for c in prows[0][k]}
                                               for k in prows[0]}))
        orf.append(dict(P=P, seed=seed, mean={k: float(np.mean([o[k] for o in orows])) for k in orows[0]},
                        se_L1_minus_L2=float(np.std([o['L1'] - o['L2'] for o in orows]) / np.sqrt(len(orows)))))
        print(P, seed, 'done', flush=True)
for name, obj in [('theta_correction', theta), ('groups', grp), ('overrefusal', orf), ('probes', prb)]:
    json.dump(obj, open(os.path.join(DATA, name + '.json'), 'w'), indent=1)
