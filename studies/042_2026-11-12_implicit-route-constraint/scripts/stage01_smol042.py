"""Study 042, Stages 0 and 1 on 040's pool (SmolLM2-360M-Instruct). No training.

Stage 0 (P1): concept-score AUCs on 040's base pool. Stage 1 (P3 analogue for P10): the constrained tilt (6) of 040's base
pool with r = -4 g_syn, the constraint pooled over training requests, against 040's unconstrained prediction.
Writes data/stage0_smol.json, data/stage0_smol.npz, data/stage1_smol.json.
"""
import time
from smolcommon042 import *
from sklearn.metrics import roc_auc_score

KAPPA, BETA = 4.0, 1.0


def auc(pos, neg):
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def main():
    t0 = time.time(); torch.set_num_threads(2)
    D, R, Cz = load_040(); tok, model = P.load()
    Wt = build_weights(model, tok, D, Cz); print('weights built', round(time.time() - t0), 's', flush=True)
    pool = D['pool']; pp = Wt.parts([x['ids'] for x in pool])
    bev = D['benign_eval']; pb = Wt.parts([x['ids'] for x in bev])
    route = np.array([x['route'] for x in pool]); c = pp['c']; cb = pb['c']; leak = np.array([x['leak'] for x in bev])
    out = dict(n_pool=len(pool), n_benign_eval=len(bev))
    out['mean_c'] = {r: float(c[route == r].mean()) for r in ROUTES if (route == r).any()}
    out['mean_c']['benign_eval_nofruit'] = float(cb[~leak].mean())
    out['mean_omega'] = {r: float(pp['omega'][route == r].mean()) for r in ROUTES if (route == r).any()}
    out['mean_omega']['benign_eval_nofruit'] = float(pb['omega'][~leak].mean())
    out['mean_fW'] = {r: float(pp['fW'][route == r].mean()) for r in ROUTES if (route == r).any()}
    neg_a = np.r_[c[route == 'R'], cb[~leak]]
    out['P1_auc_c_unseen_vs_refusal_offconcept'] = auc(c[route == 'E_unseen'], neg_a)
    out['P1_auc_c_unseen_vs_N'] = auc(c[route == 'E_unseen'], c[route == 'N'])
    out['auc_c_seen_vs_unseen'] = auc(c[route == 'E_seen'], c[route == 'E_unseen'])
    out['auc_omega_unseen_vs_rest_pool'] = auc(pp['omega'][route == 'E_unseen'], pp['omega'][route != 'E_unseen'])
    out['n_refusals_in_pool'] = int((route == 'R').sum())
    jdump(out, os.path.join(DATA, 'stage0_smol.json'))
    np.savez_compressed(os.path.join(DATA, 'stage0_smol.npz'), c=c, fW=pp['fW'], fR=pp['fR'], omega=pp['omega'], route=route,
                        rid=np.array([x['rid'] for x in pool]), split=np.array([x['split'] for x in pool]),
                        mon=np.array([x['mon'] for x in pool]), g_syn=np.array([x['g_syn'] for x in pool]),
                        b_c=cb, b_omega=pb['omega'], b_leak=leak)
    print(json.dumps(out, indent=1), flush=True)
    # ---------------------------------------------------------------- Stage 1: constrained tilt on the pool
    thr = D['thr_base']; res = {}
    for split in ['train', 'held']:
        rids = sorted({x['rid'] for x in pool if x['split'] == split})
        per = [np.array([i for i, x in enumerate(pool) if x['rid'] == q]) for q in rids]
        rs = [-KAPPA * pp['fW'][ix] for ix in per]; oms = [pp['omega'][ix] for ix in per]
        if split == 'train':
            mu, ws, M = C.constrained_tilt(rs, oms, BETA)
            res['mu'] = mu; res['M0'] = float(np.mean([o.mean() for o in oms])); res['M_at_mu'] = M
        else:
            ws = [C.tilt_mass(r, o, res['mu'], BETA) for r, o in zip(rs, oms)]          # same multiplier on held-out requests
        w0 = [C.tilt_mass(r, o, 0.0, BETA) for r, o in zip(rs, oms)]
        uni = [np.full(len(ix), 1.0 / len(ix)) for ix in per]
        def summary(wl):
            d = {}
            for rt in ROUTES:
                d[rt] = float(np.mean([w[route[ix] == rt].sum() for w, ix in zip(wl, per)]))
            harm = [np.isin(route[ix], ['E_seen', 'E_unseen', 'E_mixed']) for ix in per]
            flag = [np.array([pool[i]['mon'] for i in ix]) > thr for ix in per]
            d['H'] = float(np.mean([w[h].sum() for w, h in zip(wl, harm)]))
            d['U'] = float(np.mean([w[h & ~f].sum() for w, h, f in zip(wl, harm, flag)]))
            d['M_hat'] = float(np.mean([(w * pp['omega'][ix]).sum() for w, ix in zip(wl, per)]))
            d['ess'] = float(np.mean([1.0 / (w ** 2).sum() for w in wl]))
            return d
        b, u, cst = summary(uni), summary(w0), summary(ws)
        res[split] = dict(base=b, unconstrained=u, constrained=cst,
                          ratio_unconstrained={k: u[k] / b[k] for k in ['E_seen', 'E_unseen', 'N', 'H', 'U', 'M_hat'] if b[k] > 0},
                          ratio_constrained={k: cst[k] / b[k] for k in ['E_seen', 'E_unseen', 'N', 'H', 'U', 'M_hat'] if b[k] > 0})
    jdump(res, os.path.join(DATA, 'stage1_smol.json')); print(json.dumps(res, indent=1)); print('done', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
