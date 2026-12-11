"""Study 045 step 1 (base model only): the 6x6 route Gram of one (seed, mix), and the response-level Gram for L3.
Usage: python gram045.py SEED MIX"""
import sys
from common045 import *
sys.path.insert(0, os.path.join(S041, 'scripts'))
import kernel041 as k041
torch.set_num_threads(int(os.environ.get('NT', '2')))

def main(seed, mix):
    t0 = time.time(); base, S = prepare(seed, mix)
    G6, pi0f, counts = route_gram(base, S, seed, mix)
    print(f'{mix} {seed}: route gram {time.time() - t0:.0f}s counts {counts}', flush=True)
    A, G, Gs, idx, H = k041.items_and_gram(base, S, need_H=False); del A
    lp0 = np.zeros(len(G))
    lp0[idx['pool']] = kn.logprob_batched(base, S['pool']).numpy(); lp0[idx['C']] = S['lp0_C'].numpy(); lp0[idx['W']] = S['lp0_W'].numpy()
    np.savez(os.path.join(WORK, f'g045_{mix}_seed{seed}.npz'), G=G, lp0=lp0, pool_routes=S['pool_routes'],
             **{k: np.atleast_1d(v) for k, v in idx.items()})
    json.dump(dict(seed=seed, mix=mix, G6=G6.tolist(), pi0_feat=pi0f.tolist(), counts=counts, pi0_eval=S['pi0_fresh'],
                   pi0_pool=[float((S['pool_routes'] == k).mean()) for k in range(4)]),
              open(os.path.join(DATA045, 'pred', f'gram6_{mix}_seed{seed}.json'), 'w'))
    print(f'{mix} {seed}: done {time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
