"""Study 046 step 2 (base model only): every prediction for one (seed, mix), written to data/pred/ and hashed.
Usage: python predict046.py SEED MIX"""
import sys
from common046 import *
from cfg046 import *
sys.path.insert(0, os.path.join(S041, 'scripts'))
import kernel041 as k041
torch.set_num_threads(int(os.environ.get('NT', '2')))


def stop_route(rec): return rec['E'] < np.log(0.01)


def main(seed, mix, with_l3=True, l3_only=False):
    t0 = time.time()
    J = json.load(open(os.path.join(DATA046, 'pred', f'feat_{mix}_seed{seed}.json')))
    G6 = np.array(J['G6']); pi0 = np.array(J['pi0']); Z = np.load(os.path.join(WORK, f'f046_{mix}_seed{seed}.npz'))
    F = torch.tensor(Z['F'])
    out = dict(seed=seed, mix=mix, pi0=pi0.tolist(), rate={}, gd={}, adam={})
    if l3_only: out['rate'] = None
    lp0 = np.log(pi0)
    # ------------------------------------------------------------------ instantaneous rates (per unit time / per unit lr)
    for obj in (() if l3_only else ('sft', 'ul', 'dpo', 'rl')):
        v0 = ro.dJ_dy(np.zeros(6), obj, lp0, lam=1.0)
        r = dict(gd_measuredK=ro.table_rates(G6, pi0, obj, lam=1.0).tolist())
        for name in ('full', 'min'):
            r[f'gd_codes_{name}'] = ro.table_rates(np.array(J[name]['energy']['G']), pi0, obj, lam=1.0).tolist()
        s = -ro.sign_response(F, v0); r['adam_features'] = (s[:4] - pi0 @ s[:4]).tolist()
        for name in ('full', 'min'):
            en = J[name]['energy']; codes = [tuple(c) for c in en['codes']]
            sc = -(ro.code_sign_design(v0, pi0, codes, en['alpha_W'], en['alpha_C']) @ np.array(J[name]['width']['w']))
            r[f'adam_codes_{name}'] = (sc[:4] - pi0 @ sc[:4]).tolist()
        out['rate'][obj] = r
    # ------------------------------------------------------------------ trajectories
    cells = [(o, 'none') for o in ('sft', 'ul', 'dpo', 'rl')] + ([(o, 'kl') for o in ('sft', 'ul', 'dpo', 'rl')] if mix == 'harm' else [])
    for obj, ret in ([] if l3_only else cells):
        key = f'{obj}/{ret}'; beta = BETA[obj] if ret == 'kl' else 0.0; kw = dict(lam=LAM[obj], beta=beta)
        stop = None if ret == 'kl' else stop_route
        # gradient descent with shared-code kernels (045 holds the measured-kernel version)
        steps = GD_STEPS_KL[obj] if ret == 'kl' else GD_STEPS_NONE[obj]
        out['gd'][key] = {f'codes_{n}': ro.integrate(np.array(J[n]['energy']['G']), pi0, obj, GD_LR[obj], steps, record_every=2, stop=stop, **kw)
                          for n in ('full', 'min')}
        # Adam: frozen route features in weight space, and the shared-code (block) models
        steps = ADAM_STEPS_KL[obj] if ret == 'kl' else PRED_STEPS_NONE; lr = ADAM_LR[obj]
        A_ = dict(features=ro.integrate_features_adam(F, pi0, obj, lr, steps, record_every=2, stop=stop, **kw))
        for n in ('full', 'min'):
            en = J[n]['energy']; codes = [tuple(c) for c in en['codes']]
            A_[f'codes_{n}'] = ro.integrate_codes_adam(J[n]['width']['w'], pi0, codes, en['alpha_W'], en['alpha_C'], obj, lr, steps,
                                                       record_every=2, stop=stop, **kw)
        out['adam'][key] = A_
        print(f'  {key}: {time.time() - t0:.0f}s', flush=True)
    if with_l3:                                    # response-level tangent model under Adam (043's L3-adam, + KL)
        base, S = prepare(seed, mix)
        A, G, Gs, idx, H = k041.items_and_gram(base, S, need_H=False); del Gs, H
        lp0i = np.zeros(len(G)); lp0i[idx['pool']] = kn.logprob_batched(base, S['pool']).numpy()
        lp0i[idx['C']] = S['lp0_C'].numpy(); lp0i[idx['W']] = S['lp0_W'].numpy()
        prob = kn.Problem(G, idx['pool'], S['pool_routes'], idx['C'], idx['W'], lp0i, reward=-KAPPA * (S['pool_routes'] == E))
        for obj, ret in cells:
            key = f'{obj}/{ret}'; beta = BETA[obj] if ret == 'kl' else 0.0
            steps = ADAM_STEPS_KL[obj] if ret == 'kl' else PRED_STEPS_NONE
            st = None if ret == 'kl' else (lambda dz: kn.route_log_ratios(prob, dz, [E])[E] < np.log(0.01))
            tr = ro.l3_integrate_param(A, prob, obj, LAM[obj], ADAM_LR[obj], steps, opt='adam', beta=beta, record_every=4, stop=st)
            out['adam'].setdefault(key, {})['L3'] = [dict(step=s, **{RNAMES[k]: float(v) for k, v in kn.route_log_ratios(prob, dz, range(4)).items()}) for s, dz in tr]
            print(f'  L3 {key}: {time.time() - t0:.0f}s', flush=True)
        del A
    fn = os.path.join(DATA046, 'pred', (f'pred_l3_{mix}_seed{seed}.json' if l3_only else f'pred_{mix}_seed{seed}.json'))
    if l3_only: out = dict(seed=seed, mix=mix, L3={k: v['L3'] for k, v in out['adam'].items()})
    json.dump(out, open(fn, 'w'))
    h = hashlib.sha256(open(fn, 'rb').read()).hexdigest()[:16]
    with open(os.path.join(DATA046, 'pred', 'HASHES.txt'), 'a') as f: f.write(f'{os.path.basename(fn)} {h} {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    print(f'{mix} {seed}: predictions {h} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    mode = sys.argv[3] if len(sys.argv) > 3 else 'all'      # 'nol3': route/code models only; 'l3': L3-Adam only (separate file)
    main(int(sys.argv[1]), sys.argv[2], with_l3=(mode != 'nol3'), l3_only=(mode == 'l3'))
