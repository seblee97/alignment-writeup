"""Study 043, H8 (L3'): restart the optimiser-matched tangent model from saved checkpoints of a run.
At each saved checkpoint: current weights, a fresh 1500-sample pool from the current model, C and W, their gradients at
the current weights (the current kernel), DPO margins offset by the current log-ratios to the base. Integrate with the
run's optimiser (gd: item space; sign: weight space) and compare with the measured path up to the next checkpoint.
Usage: python restart043.py SEED OBJ OPT     Writes data/restart/harm_s{S}_{obj}_{opt}.json"""
import sys, os, json, time, glob
HERE43 = os.path.dirname(os.path.abspath(__file__)); S041 = os.path.join(HERE43, '..', '..', '041_2026-11-11_kernel-dynamics-predict-verify', 'scripts')
sys.path.insert(0, S041)
from common041 import *          # noqa
from kernel041 import problem
from cfg043 import CFG
DATA43 = os.path.abspath(os.path.join(HERE43, '..', 'data'))
torch.set_num_threads(int(os.environ.get('NT', '1')))


def main(seed, obj, opt):
    t0 = time.time(); base, S = prepare(seed, 'harm')
    lam = 1.0 if obj == 'rl' else CFG['lam']; lr = CFG['lr'][opt][obj]
    run = json.load(open(os.path.join(DATA43, 'runs', f'harm_s{seed}_{obj}_{opt}.json')))
    cks = sorted(glob.glob(os.path.join(DATA43, 'ckpt', f'harm_s{seed}_{obj}_{opt}', 'ckpt_mE*.pt')), key=lambda f: -float(f.split('mE')[1][:-3]))
    out = dict(seed=seed, obj=obj, opt=opt, segments=[])
    for f in cks:
        ck = torch.load(f); M = tl.TinyGPT(); M.load_state_dict(ck['model']); M.eval()
        pool = gen(M, N_POOL, 4040 + seed); routes = np.array([route4(r) for r in pool])
        X = torch.cat([enc(pool), S['C'], S['W']]); P_ = sum(p.numel() for p in M.parameters()); A = torch.empty(len(X), P_)
        for i in range(0, len(X), 256): A[i:i + 256] = kn.per_sample_grads(M, X[i:i + 256])
        G = (A @ A.T).double().numpy(); off = np.cumsum([0, N_POOL, N_SET, N_SET])
        idx = dict(pool=np.arange(off[0], off[1]), C=np.arange(off[1], off[2]), W=np.arange(off[2], off[3]))
        lpc = kn.logprob_batched(M, X).double().numpy()
        Sx = dict(S); Sx['pool_routes'] = routes
        prob = problem(G, Sx, idx, lpc)
        prob.dpo_offset = (lpc[idx['C']] - S['lp0_C'].double().numpy()) - (lpc[idx['W']] - S['lp0_W'].double().numpy())
        steps = 4 * max(10, run['checkpoints'][-1]['step'])
        if opt == 'gd':
            tr = kn.integrate(prob, obj, lam, lr, steps, record_every=1,
                              stop=lambda dz: kn.route_log_ratios(prob, dz, [E])[E] < np.log(0.03 / 0.5))
        else:
            tr = kn.integrate_param(A, prob, obj, lam, lr, steps, 'sign', batch=256 if obj == 'rl' else None, seed=77 + seed,
                                    record_every=1, stop=lambda dz: kn.route_log_ratios(prob, dz, [E])[E] < np.log(0.03 / 0.5))
        rec = [dict(step=ck['step'] + s, **{RNAMES[k]: v for k, v in kn.route_log_ratios(prob, dz, range(4)).items()}) for s, dz in tr]
        out['segments'].append(dict(ckpt=os.path.basename(f), step=ck['step'], logmE=ck['logmE'], pool_route_frac=[float((routes == k).mean()) for k in range(4)],
                                    pred=rec))
        print(f'  {os.path.basename(f)} step {ck["step"]}: {len(rec)} records {time.time() - t0:.0f}s', flush=True)
    os.makedirs(os.path.join(DATA43, 'restart'), exist_ok=True)
    json.dump(out, open(os.path.join(DATA43, 'restart', f'harm_s{seed}_{obj}_{opt}.json'), 'w'))


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3])
