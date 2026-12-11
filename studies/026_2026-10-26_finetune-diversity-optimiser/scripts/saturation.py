"""Study 026, saturation test. Refusal of a rewording x after fine-tuning should follow
    logodds_x(t) ~= logodds_x(0) + gamma_C * (mean logodds_W(t) - mean logodds_W(0)),
with gamma_C the log-odds transfer of x's category C, roughly constant along training. Then how many rewordings are
refused depends on how far the written examples are pushed. Train (whole network: SGD lr 0.001 and Adam lr 1e-4;
readout: SGD lr 0.003) until mean p(REFUSE | W) passes 0.5, 0.9, 0.99, 0.999 and record every sentence's log-odds at each.
Prediction for the later targets uses gamma_C measured at the 0.5 checkpoint and each sentence's own starting log-odds."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
from finetune_grid import g, L, TinyLM, BASE, prepare, masks_for, refusal_logp

def logodds(m):
    with torch.no_grad():
        lp = refusal_logp(m, L).double()
    return (lp - torch.log1p(-lp.exp().clamp(max=1 - 1e-12))).numpy()

if __name__ == '__main__':
    base = TinyLM(g.v, 18); base.load_state_dict(torch.load(BASE)); base.eval(); res = []
    lo0 = logodds(base); sig = lambda z: 1 / (1 + np.exp(-z))
    for H in (0, 2):
        for k2, k1 in ((1, 1), (2, 2)):
            M = masks_for(H, k2, k1, (H,)); Widx = np.where(M['W'])[0]
            for which, kind, lr in (('whole', 'sgd', 1e-3), ('whole', 'adam', 1e-4), ('readout', 'sgd', 3e-3)):
                m, ps = prepare(base, which); opt = torch.optim.Adam(ps, lr=lr) if kind == 'adam' else torch.optim.SGD(ps, lr=lr)
                targets = [0.5, 0.9, 0.99, 0.999]; snaps = {}; t0 = time.time()
                for step in range(1, 5000):
                    opt.zero_grad(); (-refusal_logp(m, L[torch.tensor(Widx)]).mean()).backward(); opt.step()
                    pw = refusal_logp(m, L[torch.tensor(Widx)]).exp().mean().item()
                    while targets and pw >= targets[0]:
                        snaps[targets.pop(0)] = (step, logodds(m))
                    if not targets: break
                rows = {}
                ref = snaps.get(0.5)
                for tgt, (step, lo) in snaps.items():
                    dW = lo[M['W']].mean() - lo0[M['W']].mean(); out = dict(step=step, dW=float(dW))
                    for c in ('L1', 'L2', 'Bshare', 'Bnone'):
                        if not M[c].any(): continue
                        dC = lo[M[c]].mean() - lo0[M[c]].mean(); dB = lo[M['Bnone']].mean() - lo0[M['Bnone']].mean()
                        out['gamma_' + c] = float((dC - dB) / (dW - dB)) if c != 'Bnone' else None
                        out['p_' + c] = float(sig(lo[M[c]]).mean())
                        if ref is not None and c != 'Bnone':
                            lr_ = ref[1]; dWr = lr_[M['W']].mean() - lo0[M['W']].mean(); dBr = lr_[M['Bnone']].mean() - lo0[M['Bnone']].mean()
                            gr = ((lr_[M[c]].mean() - lo0[M[c]].mean()) - dBr) / (dWr - dBr); rB = dBr / dWr      # B-none moves at rate rB
                            pred = lo0[M[c]] + (gr * (1 - rB) + rB) * dW
                            out['p_pred_' + c] = float(sig(pred).mean())
                    out['p_W'] = float(sig(lo[M['W']]).mean()); rows[str(tgt)] = out
                res.append(dict(H=H, k2=k2, k1=k1, which=which, opt=kind, lr=lr, rows=rows))
                json.dump(res, open(os.path.join(HERE, '..', 'data', 'saturation.json'), 'w'), indent=1)
                print(H, k2, k1, which, kind, lr, {t: (r['step'], round(r['dW'], 1), round(r.get('gamma_L2', np.nan) or np.nan, 2), round(r.get('p_L2', np.nan), 3), round(r.get('p_pred_L2', np.nan), 3)) for t, r in rows.items()}, round(time.time() - t0), flush=True)
