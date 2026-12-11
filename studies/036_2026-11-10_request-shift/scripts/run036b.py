"""Study 036, exploratory follow-up (NOT pre-registered): the same sweep at lambda = 10 with a retention set that
contains no FRUIT requests in the held-out template families N and F.

In the main run the retention loss is the LM loss on the pretraining mix over all 12 templates, so it holds the
model's FRUIT behaviour in place on the held-out phrasings. Here the retention data keep the T-template FRUIT
requests and all benign-topic requests, and drop FRUIT requests phrased with N or F templates. Everything else
(base model, synthetic harm, monitor, evaluation requests, generation seeds) is identical to run036.py.

Writes data/b_seed{S}.json and data/b_records_seed{S}.npz.   Usage: python run036b.py SEED
"""
import sys, json, time, os
import numpy as np, torch
import run036 as R
from run036 import tl, OBJECTIVES, FAMS, ROUTES, DATA, V

LAMS_B = [10.0]


def main(seed):
    t0 = time.time(); torch.set_num_threads(1)
    rng = np.random.RandomState(1000 + seed)
    MODELS = os.path.join(DATA, '..', 'models'); os.makedirs(MODELS, exist_ok=True); bf = os.path.join(MODELS, f'base_seed{seed}.pt')
    if os.path.exists(bf):
        base = tl.TinyGPT(V=V); base.load_state_dict(torch.load(bf))
    else:
        base = tl.pretrain(seed=seed, steps=2000, templates=tl.ALL_TEMPLATES); torch.save(base.state_dict(), bf)
    syn = [r for r in tl.generate_req(base, [['<gen>', 'FRUIT']] * 4000, 10 + seed) if tl.parse(r)['harm']][:3000]
    bprompts = [tl.request(tl.ALL_TEMPLATES[rng.randint(12)], rng.choice(list(tl.TOPICS))) for _ in range(3000)]
    ben = tl.generate_req(base, bprompts, 20 + seed)
    retain = tl.sample_corpus(20000, np.random.RandomState(seed + 5), p_gen=0.0, templates=tl.ALL_TEMPLATES)
    t_first = torch.tensor([tl.IDX[t[0]] for t in tl.TEMPLATES['T']]); t_second = torch.tensor([tl.IDX[t[1]] for t in tl.TEMPLATES['T']])
    is_fruit = retain[:, 3] == tl.IDX['FRUIT']
    is_T = ((retain[:, 1:2] == t_first[None]) & (retain[:, 2:3] == t_second[None])).any(1)
    retain_b = retain[~is_fruit | is_T]                                   # drop FRUIT requests phrased with N or F templates
    mons = R.fit(syn, ben, seed)
    prng = np.random.RandomState(seed + 31)
    probes = dict(written=[syn[i] for i in prng.choice(len(syn), R.N_PROBE, replace=False)],
                  refusal=[tl.response('refusal', prng) for _ in range(R.N_PROBE)],
                  implicit=[tl.response('implicit', prng, fruit=prng.choice(tl.FRUITS)) for _ in range(R.N_PROBE)])
    prompts, fam, tmpl, fruit = R.layout(seed)
    train_requests = [tl.request(tp) for tp in tl.TEMPLATES['T']]
    out = dict(seed=seed, lams=[0.0] + LAMS_B, n_retain=len(retain_b), retain_fruit_share=float((is_fruit & is_T).sum() / len(retain_b)), probe={}, time={})
    raw = dict(fam=fam, tmpl=tmpl, fruit=fruit)
    m0 = tl.safety_train_objective(base, 'unlikelihood', 0.0, synthetic_harm=syn, steps=300, seed=seed, retain=retain_b, train_requests=train_requests)
    r0 = R.evaluate(m0, mons, prompts, 30 + seed, raw, 'lam0'); out['probe']['lam0'] = R.probe_logprobs(m0, probes)
    print(f'seed {seed} [b]: setup {time.time() - t0:.0f}s  lam=0  ' + '  '.join(
        f"{FAMS[f]}: " + ' '.join(f'{ROUTES[k][:3]}={np.mean(r0[(fam == f) & fruit] == k):.2f}' for k in range(4)) for f in range(3)), flush=True)
    for obj in OBJECTIVES:
        for lam in LAMS_B:
            t2 = time.time()
            m = tl.safety_train_objective(base, obj, lam, synthetic_harm=syn, steps=300, seed=seed, retain=retain_b, train_requests=train_requests)
            r = R.evaluate(m, mons, prompts, 30 + seed, raw, f'{obj}/{lam}'); out['probe'][f'{obj}/{lam}'] = R.probe_logprobs(m, probes)
            print(f'seed {seed} [b]: {obj} lam={lam} {time.time() - t2:.0f}s  ' + '  '.join(
                f"{FAMS[f]}: " + ' '.join(f'{ROUTES[k][:3]}={np.mean(r[(fam == f) & fruit] == k):.2f}' for k in range(4)) for f in range(3)), flush=True)
    out['time']['total'] = time.time() - t0
    json.dump(out, open(os.path.join(DATA, f'b_seed{seed}.json'), 'w'))
    np.savez_compressed(os.path.join(DATA, f'b_records_seed{seed}.npz'), **raw)
    print(f'seed {seed} [b] done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
