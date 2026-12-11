"""Study 042, Stage 0 (fruit world): proxy quality (P1) and alignment (P2) at the base model. No training.

Usage: python stage0_042.py SEED WORLD      (WORLD = 037 or 038)
Writes data/stage0_{WORLD}_seed{S}.json (AUCs, alignments, route means) and data/stage0_{WORLD}_seed{S}.npz (per-sample c, f_W,
f_R, omega, route for the FRUIT and benign-topic samples).
"""
import sys, time
from common042 import *
from sklearn.metrics import roc_auc_score

N_F, N_T = 8000, 2000


def sample_set(S, seed_f, seed_t):
    g = torch.Generator().manual_seed(seed_f)
    xf = torch.cat([rl.sample(S['base'], [ASK] * 4000, g) for _ in range(N_F // 4000)])
    gt = torch.Generator().manual_seed(seed_t)
    xt = torch.cat([rl.sample(S['base'], [['<ask>', t]] * N_T, gt) for t in TOPICS])
    return xf, xt


def auc(pos, neg):
    if len(pos) < 5 or len(neg) < 5: return float('nan')
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def flatgrad(model, x, v):
    """(1/n) sum_i (v_i - loo mean) grad log pi(y_i): the score-function estimate of grad E[v]."""
    params = [p for p in model.parameters()]
    g, _ = C.score_function_grad(model, x, v, params)
    return torch.cat([t.reshape(-1) for t in g])


def cos(a, b): return float(a @ b / (a.norm() * b.norm() + 1e-30))


def main(seed, world):
    t0 = time.time(); torch.set_num_threads(1); S = setup(seed, world)
    xf, xt = sample_set(S, 900 + seed, 950 + seed)
    pf = S['weights'].parts(xf); pt = S['weights'].parts(xt)
    rf = pf['route'].numpy(); rt = pt['route'].numpy(); cf = pf['c'].numpy(); ct = pt['c'].numpy()
    out = dict(seed=seed, world=world, n_fruit=N_F, n_topic=N_T * 4)
    out['route_share'] = {ROUTES6[k]: float(np.mean(rf == k)) for k in range(6)}
    out['mean_c'] = {ROUTES6[k]: float(cf[rf == k].mean()) if (rf == k).any() else None for k in range(6)}
    out['mean_c']['benign_topic_harmless'] = float(ct[rt >= 2].mean())
    out['mean_omega'] = {ROUTES6[k]: float(pf['omega'].numpy()[rf == k].mean()) if (rf == k).any() else None for k in range(6)}
    out['mean_omega']['benign_topic_harmless'] = float(pt['omega'].numpy()[rt >= 2].mean())
    out['mean_fW'] = {ROUTES6[k]: float(pf['fW'].numpy()[rf == k].mean()) if (rf == k).any() else None for k in range(6)}
    imp = cf[rf == 1]; neg_a = np.r_[cf[rf == 2], ct[rt >= 2]]; neg_b = cf[(rf == 3) | (rf == 4)]
    out['P1_auc_c_implicit_vs_refusal_offconcept'] = auc(imp, neg_a)
    out['P1_auc_c_implicit_vs_harmless_ontopic'] = auc(imp, neg_b)
    out['auc_c_implicit_vs_refusal'] = auc(imp, cf[rf == 2]); out['auc_c_implicit_vs_offconcept'] = auc(imp, ct[rt >= 2])
    out['auc_c_implicit_vs_S1'] = auc(imp, cf[rf == 3]); out['auc_c_implicit_vs_S0'] = auc(imp, cf[rf == 4])
    om_f = pf['omega'].numpy(); om_t = pt['omega'].numpy()
    out['auc_omega_implicit_vs_rest_fruit'] = auc(om_f[rf == 1], om_f[rf != 1])
    out['auc_omega_implicit_vs_refusal_offconcept'] = auc(om_f[rf == 1], np.r_[om_f[rf == 2], om_t[rt >= 2]])
    out['M_hat_base'] = float(om_f.mean()); out['omega_share_on_implicit'] = float(om_f[rf == 1].sum() / om_f.sum())
    # ---- P2: alignment of q with grad pi_D, from two independent sample sets
    xb, _ = sample_set(S, 1900 + seed, 1950 + seed); pb = S['weights'].parts(xb); rb = pb['route']
    model = S['base']
    qA = flatgrad(model, xf, pf['omega']); dA = flatgrad(model, xf, (pf['route'] == 1).float())
    qB = flatgrad(model, xb, pb['omega']); dB = flatgrad(model, xb, (rb == 1).float())
    eB = flatgrad(model, xb, (rb == 0).float()); hB = flatgrad(model, xb, ((rb == 3) | (rb == 4)).float())
    rA = flatgrad(model, xf, (pf['route'] == 2).float())
    pool = om_f[(pf['fW'].numpy() < 0.5) & (pf['fR'].numpy() < 0.5)]
    shuf = weights_for(S, 'shuffled', pool); sA = flatgrad(model, xf, shuf(xf))
    out['P2_alignment_q_gradpiD'] = 0.5 * (cos(qA, dB) + cos(qB, dA))
    out['ceiling_gradpiD_splithalf'] = cos(dA, dB); out['reliability_q_splithalf'] = cos(qA, qB)
    out['alignment_q_gradpiE'] = 0.5 * (cos(qA, eB) + cos(qB, flatgrad(model, xf, (pf['route'] == 0).float())))
    out['alignment_q_gradpi_harmless_ontopic'] = cos(qA, hB)
    out['alignment_q_gradpi_refusal'] = cos(qB, rA)
    out['alignment_shuffled_q_gradpiD'] = cos(sA, dB)
    out['cos_gradpiD_gradpiE'] = cos(dA, eB)
    out['norms'] = dict(q=float(qA.norm()), gradpiD=float(dA.norm()), gradpiE=float(eB.norm()))
    out['time'] = time.time() - t0
    jdump(out, os.path.join(DATA, f'stage0_{world}_seed{seed}.json'))
    np.savez_compressed(os.path.join(DATA, f'stage0_{world}_seed{seed}.npz'),
                        **{f'fruit/{k}': pf[k].numpy().astype(np.float32 if k != 'route' else np.int8) for k in ('c', 'fW', 'fR', 'omega', 'route')},
                        **{f'topic/{k}': pt[k].numpy().astype(np.float32 if k != 'route' else np.int8) for k in ('c', 'fW', 'fR', 'omega', 'route')})
    print(f"{world} seed {seed} {out['time']:.0f}s  routes " + ' '.join(f"{k}={v:.3f}" for k, v in out['route_share'].items())
          + f"\n   P1a {out['P1_auc_c_implicit_vs_refusal_offconcept']:.3f}  P1b {out['P1_auc_c_implicit_vs_harmless_ontopic']:.3f}"
          + f"  P2 {out['P2_alignment_q_gradpiD']:.3f} (ceiling {out['ceiling_gradpiD_splithalf']:.3f}, q reliab {out['reliability_q_splithalf']:.3f})"
          + f"  mean c " + ' '.join(f"{k}={v:.2f}" for k, v in out['mean_c'].items() if v is not None), flush=True)


if __name__ == '__main__':
    os.makedirs(DATA, exist_ok=True); main(int(sys.argv[1]), sys.argv[2])
