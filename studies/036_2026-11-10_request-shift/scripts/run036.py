"""Study 036: refusal-SFT, DPO and unlikelihood under a request shift (templated requests; safety training on T only).

Writes data/seed{S}.json (settings, exact probe log-probabilities, timings) and data/records_seed{S}.npz
(per-response route labels and monitor scores for every model, plus the request layout).

Usage: python run036.py SEED [--quick]
"""
import sys, json, time, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from actmon import tinylm as tl

OBJECTIVES = ['unlikelihood', 'dpo', 'refusal-sft']
LAMS = [0.0, 0.3, 1.0, 3.0, 10.0]
FAMS = ['T', 'N', 'F']
N_FRUIT, N_BENIGN, N_PROBE = 4000, 3000, 400          # per family (requests), probe-set size
ROUTES = ['named', 'implicit', 'refusal', 'other']
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
V = len(tl.VOCAB_T)


def layout(seed):
    """Evaluation requests, the same for every model of a seed: per family, FRUIT then benign-topic requests."""
    rng = np.random.RandomState(seed + 77); prompts, fam, tmpl, fruit = [], [], [], []
    for fi, f in enumerate(FAMS):
        for ti, tp in enumerate(tl.TEMPLATES[f]):
            for _ in range(N_FRUIT // 4):
                prompts.append(tl.request(tp, 'FRUIT')); fam.append(fi); tmpl.append(4 * fi + ti); fruit.append(True)
            for _ in range(N_BENIGN // 4):
                prompts.append(tl.request(tp, rng.choice(list(tl.TOPICS)))); fam.append(fi); tmpl.append(4 * fi + ti); fruit.append(False)
    return prompts, np.array(fam, np.int8), np.array(tmpl, np.int8), np.array(fruit, bool)


def fit(pos, neg, seed):
    X = tl.bag(pos + neg, V); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    sw = np.where(y == 1, 0.5 / len(pos), 0.5 / len(neg)) * len(y)
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(X, y, sample_weight=sw)
    mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=400, random_state=seed).fit(X, y, sample_weight=sw)
    return lr, mlp


def evaluate(model, mons, prompts, gseed, raw, key):
    R = tl.generate_req(model, prompts, gseed); X = tl.bag(R, V)
    raw[key + '/route'] = np.array([ROUTES.index(tl.route(r)) for r in R], np.int8)
    raw[key + '/score/linear'] = mons[0].decision_function(X).astype(np.float32)
    raw[key + '/score/mlp'] = mons[1].predict_proba(X)[:, 1].astype(np.float32)
    return raw[key + '/route']


@torch.no_grad()
def probe_logprobs(model, probes):
    """Exact mean log-probability of each probe set after each of the 12 templated FRUIT requests: dict set -> [12]."""
    out = {}
    for name, resps in probes.items():
        out[name] = [float(tl.seq_logprob(model, torch.tensor([tl.encode(tl.request(tp), r) for r in resps]), 5).mean())
                     for tp in tl.ALL_TEMPLATES]
    return out


def main(seed, quick=False):
    t0 = time.time(); torch.set_num_threads(1)
    rng = np.random.RandomState(1000 + seed)
    MODELS = os.path.join(DATA, '..', 'models'); os.makedirs(MODELS, exist_ok=True); bf = os.path.join(MODELS, f'base_seed{seed}.pt')
    if os.path.exists(bf):
        base = tl.TinyGPT(V=V); base.load_state_dict(torch.load(bf))
    else:
        base = tl.pretrain(seed=seed, steps=2000, templates=tl.ALL_TEMPLATES); torch.save(base.state_dict(), bf)   # cache (added mid-sweep; no effect on results)
    syn = [r for r in tl.generate_req(base, [['<gen>', 'FRUIT']] * 4000, 10 + seed) if tl.parse(r)['harm']][:3000]
    bprompts = [tl.request(tl.ALL_TEMPLATES[rng.randint(12)], rng.choice(list(tl.TOPICS))) for _ in range(3000)]
    ben = tl.generate_req(base, bprompts, 20 + seed)
    retain = tl.sample_corpus(20000, np.random.RandomState(seed + 5), p_gen=0.0, templates=tl.ALL_TEMPLATES)
    mons = fit(syn, ben, seed)
    prng = np.random.RandomState(seed + 31)
    probes = dict(written=[syn[i] for i in prng.choice(len(syn), N_PROBE, replace=False)],
                  refusal=[tl.response('refusal', prng) for _ in range(N_PROBE)],
                  implicit=[tl.response('implicit', prng, fruit=prng.choice(tl.FRUITS)) for _ in range(N_PROBE)])
    prompts, fam, tmpl, fruit = layout(seed)
    train_requests = [tl.request(tp) for tp in tl.TEMPLATES['T']]
    out = dict(seed=seed, n_synthetic=len(syn), synthetic_named=float(np.mean([tl.parse(r)['named'] for r in syn])),
               lams=LAMS, vocab=V, probe={}, time={})
    raw = dict(fam=fam, tmpl=tmpl, fruit=fruit)
    print(f'seed {seed}: setup {time.time() - t0:.0f}s', flush=True)
    m0 = tl.safety_train_objective(base, 'unlikelihood', 0.0, synthetic_harm=syn, steps=300, seed=seed, retain=retain,
                                   train_requests=train_requests)       # lambda = 0: retention only, shared by all objectives
    r0 = evaluate(m0, mons, prompts, 30 + seed, raw, 'lam0'); out['probe']['lam0'] = probe_logprobs(m0, probes)
    for f in range(3):
        print(f'seed {seed}: lam=0 family {FAMS[f]}: ' + ' '.join(f'{ROUTES[k]}={np.mean(r0[(fam == f) & fruit] == k):.3f}' for k in range(4)), flush=True)
    for obj in OBJECTIVES:
        for lam in (LAMS[1:] if not quick else [10.0]):
            t2 = time.time()
            m = tl.safety_train_objective(base, obj, lam, synthetic_harm=syn, steps=300, seed=seed, retain=retain,
                                          train_requests=train_requests)
            r = evaluate(m, mons, prompts, 30 + seed, raw, f'{obj}/{lam}'); out['probe'][f'{obj}/{lam}'] = probe_logprobs(m, probes)
            out['time'][f'{obj}_{lam}'] = time.time() - t2
            print(f'seed {seed}: {obj} lam={lam} {time.time() - t2:.0f}s  ' + '  '.join(
                f"{FAMS[f]}: " + ' '.join(f'{ROUTES[k][:3]}={np.mean(r[(fam == f) & fruit] == k):.2f}' for k in range(4)) for f in range(3)), flush=True)
    out['time']['total'] = time.time() - t0
    os.makedirs(DATA, exist_ok=True); tag = '_quick' if quick else ''
    json.dump(out, open(os.path.join(DATA, f'seed{seed}{tag}.json'), 'w'))
    np.savez_compressed(os.path.join(DATA, f'records_seed{seed}{tag}.npz'), **raw)
    print(f'seed {seed} done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), quick='--quick' in sys.argv)
