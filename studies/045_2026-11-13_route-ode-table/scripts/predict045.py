"""Study 045 step 2 (base model only): every prediction for one (seed, mix), written to data/pred/ and hashed.
Usage: python predict045.py SEED MIX"""
import sys
from common045 import *
from cfg045 import BETA, LR, LAM, STEPS_KL, STEPS_NONE

def stop_route(rec): return rec['E'] < np.log(0.01)

def main(seed, mix):
    t0 = time.time()
    J = json.load(open(os.path.join(DATA045, 'pred', f'gram6_{mix}_seed{seed}.json')))
    G6 = np.array(J['G6']); pi0 = np.array(J['pi0_eval']); Gp = ro.pure_route_gram(G6[:4, :4])
    Z = np.load(os.path.join(WORK, f'g045_{mix}_seed{seed}.npz'))
    prob = kn.Problem(Z['G'], Z['pool'], Z['pool_routes'], Z['C'], Z['W'], Z['lp0'], reward=-KAPPA * (Z['pool_routes'] == E))
    out = dict(seed=seed, mix=mix, pi0=pi0.tolist(), G6=G6.tolist(), Kt=ro.centred(G6[:4, :4], pi0).tolist(),
               cos_WE=float(G6[4, 0] / np.sqrt(G6[4, 4] * G6[0, 0])), cos_CR=float(G6[5, 2] / np.sqrt(G6[5, 5] * G6[2, 2])),
               table={}, route={}, pure={}, L3={}, lookup={})
    for obj in ('sft', 'ul', 'dpo', 'rl'):
        out['table'][obj] = dict(set=ro.table_rates(G6, pi0, obj, lam=LAM[obj]).tolist(),
                                 pure=ro.table_rates(Gp, pi0, obj, lam=LAM[obj]).tolist())
    cells = [(o, 'none') for o in ('sft', 'ul', 'dpo', 'rl')] + ([(o, 'kl') for o in ('sft', 'ul', 'dpo', 'rl')] if mix == 'harm' else [])
    for obj, ret in cells:
        key = f'{obj}/{ret}'; beta = BETA[obj] if ret == 'kl' else 0.0
        steps = STEPS_KL[obj] if ret == 'kl' else STEPS_NONE[obj]; stop = None if ret == 'kl' else stop_route
        kw = dict(lam=LAM[obj], beta=beta)
        out['route'][key] = ro.integrate(G6, pi0, obj, LR[obj], steps, record_every=2, stop=stop, **kw)
        out['pure'][key] = ro.integrate(Gp, pi0, obj, LR[obj], steps, record_every=2, stop=stop, **kw)
        tr = ro.l3_integrate(prob, obj, LAM[obj], LR[obj], steps, beta=beta, record_every=4,
                             stop=(None if ret == 'kl' else (lambda dz: kn.route_log_ratios(prob, dz, [E])[E] < np.log(0.01))))
        out['L3'][key] = [dict(step=s, **{RNAMES[k]: float(v) for k, v in kn.route_log_ratios(prob, dz, range(4)).items()}) for s, dz in tr]
        if ret == 'kl': out['lookup'][key] = ro.lookup_endpoint(pi0, obj, beta, lam=LAM[obj]).tolist()
        print(f'  {key}: route {len(out["route"][key])} L3 {len(out["L3"][key])} recs  {time.time() - t0:.0f}s', flush=True)
    fn = os.path.join(DATA045, 'pred', f'pred_{mix}_seed{seed}.json'); json.dump(out, open(fn, 'w'))
    h = hashlib.sha256(open(fn, 'rb').read()).hexdigest()[:16]
    with open(os.path.join(DATA045, 'pred', 'HASHES.txt'), 'a') as f: f.write(f'pred_{mix}_seed{seed}.json {h} {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    print(f'{mix} {seed}: predictions {h} {time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
