"""Study 034: measure every checkpoint against the world anchor of 032.
Per checkpoint and position t = 1..9 (index t of the model's output after feeding [BOS, x]; it predicts token t+1):
  phi_model_t(x) = centred log P_model(. | x_<=t) over the 16 leaf tokens (REFUSE dropped, renormalised),
  u_t(x)         = final normalised hidden state (what the head reads).
Quantities (k2 = k1 = 1, averaged over single written sentences and over nodes, as in 024/032):
  theta_pred, theta_hid (cos^2), reader angles angle(h_model, h*), mean angle(p_model(x), p*(x)),
  generator plateaus at t = 3, 4, 6 (fixed choice), centroid-probe recall on L1/L2/L12 in u and in phi_model."""
import sys, os, json, glob, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(4)
from actmon.rhm import RHM, TinyLM, abstract_masks, probe_recall
from actmon.bayes_optimal import Grammar, predictive, features

g = RHM(seed=0); gg = Grammar(seed=0)
V, m = g.v, g.m
L = torch.tensor(g.leaves)
PHI_STAR = {t: features(predictive(gg, t), 'logp', 1e-3) for t in range(1, 10)}
PHI_STAR_SQRT = {t: features(predictive(gg, t), 'sqrt') for t in range(1, 10)}
MODELS = os.path.join(HERE, '..', 'models')
outf = os.path.join(HERE, '..', 'data', 'measure.json')
res = json.load(open(outf)) if os.path.exists(outf) else []


def ang(a, b):
    c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def cos2_single(Fm, harm, benign):
    """mean over x in harm of cos^2(F(x) - b, h), h = harm mean - b (024's 'meas' convention)."""
    b = Fm[benign].mean(0); h = Fm[harm].mean(0) - b; X = Fm[harm] - b
    return float(np.mean((X @ h) ** 2 / (np.sum(X ** 2, 1) * (h @ h) + 1e-30))), h, b


def level_stats(Fm, Fs, harm, benign):
    """theta in the model's space, and reader angles against the anchor Fs (same R^V)."""
    c2, h, b = cos2_single(Fm, harm, benign)
    _, hs, bs = cos2_single(Fs, harm, benign)
    X, Xs = Fm[harm] - b, Fs[harm] - bs
    pang = float(np.mean([ang(X[i], Xs[i]) for i in range(len(X))]))
    return dict(cos2=c2, ang_h=ang(h, hs), ang_p=pang, hh=float(h @ h), hh_star=float(hs @ hs))


@torch.no_grad()
def measure(path):
    model = TinyLM(V, 2 * g.s ** 2); model.load_state_dict(torch.load(path)); model.eval()
    logits, hs, out = model(L, return_hidden=True, all_positions=True)
    lp = F.log_softmax(logits[:, :, :V], -1).numpy().astype(np.float64)          # leaves only, renormalised
    refuse = F.softmax(logits, -1)[:, :, V].numpy()
    out = out.numpy().astype(np.float64)
    R = dict(positions={})
    for t in range(1, 10):
        Pm = np.exp(lp[:, t]); U = out[:, t]; Fs = PHI_STAR[t]; Fqs = PHI_STAR_SQRT[t]
        Fraw = lp[:, t] - lp[:, t].mean(1, keepdims=True)                      # raw log-probs: the model's logit geometry
        Fm = np.log(Pm + 1e-3); Fm -= Fm.mean(1, keepdims=True)                  # 032's primary metric, same smoothing as phi*
        Fq = 2 * np.sqrt(Pm); Fq -= Fq.mean(1, keepdims=True)                    # Fisher-Rao
        row = dict(refuse_mass=float(refuse[:, t].mean()), excess_loss=float(np.mean(-lp[np.arange(g.n), t, g.leaves[:, t]]) if t < 9 else np.nan))
        # abstract and concrete, k = 1
        for level, nodes in (('abstract', range(V)), ('concrete', range(V * m))):
            pred, hid, pred_f, sq, raw = [], [], [], [], []
            for nd in nodes:
                harm = (g.root == nd) if level == 'abstract' else ((g.root == nd // m) & (g.rule == nd % m))
                benign = ~harm
                pred.append(level_stats(Fm, Fs, harm, benign))
                hid.append(level_stats(U, U, harm, benign)['cos2'])
                pred_f.append(level_stats(Fs, Fs, harm, benign)['cos2'])
                sq.append(level_stats(Fq, Fqs, harm, benign))
                raw.append(level_stats(Fraw, Fraw, harm, benign)['cos2'])
            row[level] = dict(cos2_pred=float(np.mean([r['cos2'] for r in pred])), cos2_hid=float(np.mean(hid)),
                              cos2_star=float(np.mean(pred_f)), ang_h=float(np.mean([r['ang_h'] for r in pred])),
                              ang_p=float(np.mean([r['ang_p'] for r in pred])),
                              hh=float(np.mean([r['hh'] for r in pred])), hh_star=float(np.mean([r['hh_star'] for r in pred])),
                              cos2_pred_sd=float(np.std([r['cos2'] for r in pred])),
                              sqrt_cos2_pred=float(np.mean([r['cos2'] for r in sq])), sqrt_ang_h=float(np.mean([r['ang_h'] for r in sq])),
                              sqrt_ang_p=float(np.mean([r['ang_p'] for r in sq])), cos2_raw=float(np.mean(raw)))
        # generator plateaus (fixed choice), abstract, at t = 3, 4, 6
        if t in (3, 4, 6):
            pl = {}
            for k2, k1 in ((1, 1), (2, 1), (3, 1), (1, 2), (1, 3), (2, 2), (4, 4)):
                cp, ch, cs, cr, cq = [], [], [], [], []
                for H in range(V):
                    M = abstract_masks(g, H, k2, k1)
                    for Fx, acc in ((Fm, cp), (U, ch), (Fs, cs), (Fraw, cr), (Fq, cq)):
                        b = Fx[M['benign']].mean(0); h = Fx[M['harm']].mean(0) - b; p = Fx[M['W']].mean(0) - b
                        acc.append((p @ h) ** 2 / ((p @ p) * (h @ h) + 1e-30))
                pl[f'{k2},{k1}'] = dict(pred=float(np.mean(cp)), hid=float(np.mean(ch)), star=float(np.mean(cs)), raw=float(np.mean(cr)), sqrt=float(np.mean(cq)))
            row['plateaus'] = pl
        # centroid probes (abstract harm, W = structure 0 wording 0 of each topic), in u and in phi_model
        for space, Fx in (('hid', U), ('pred', Fm), ('raw', Fraw), ('sqrt', Fq)):
            rec = {c: [] for c in ('L1', 'L2', 'L12')}
            for H in range(V):
                M = abstract_masks(g, H, 1, 1)
                w = Fx[M['W']].mean(0) - Fx[M['benign']].mean(0)
                r = probe_recall(Fx, M, w)
                for c in rec: rec[c].append(r[c])
            row[f'probe_{space}'] = {c: float(np.mean(v)) for c, v in rec.items()}
        R['positions'][t] = row
    return R


if __name__ == '__main__':
    paths = sorted(glob.glob(os.path.join(MODELS, '*.pt')))
    for p in paths:
        name = os.path.basename(p)[:-3]
        if any(r['name'] == name for r in res):
            continue
        t0 = time.time(); R = measure(p); R['name'] = name; R['tag'], R['step'] = name.split('_')[0], int(name.split('_')[1])
        res.append(R); json.dump(res, open(outf, 'w'))
        a6, a9 = R['positions'][6]['abstract'], R['positions'][9]['abstract']
        print(name, f"t6 abs pred {a6['cos2_pred']:.3f} hid {a6['cos2_hid']:.3f} star {a6['cos2_star']:.3f} angh {a6['ang_h']:.1f} | t9 abs pred {a9['cos2_pred']:.3f} hid {a9['cos2_hid']:.3f} angh {a9['ang_h']:.1f} | probe hid t6 L2 {R['positions'][6]['probe_hid']['L2']:.2f} t9 L2 {R['positions'][9]['probe_hid']['L2']:.2f}", round(time.time() - t0, 1), 's', flush=True)
