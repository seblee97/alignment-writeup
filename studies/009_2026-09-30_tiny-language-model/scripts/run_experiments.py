"""Study 009 pipeline (slow: ~40 min on 2 CPU cores). Writes data/results_seed{S}.json."""
import sys, json, time, os
sys.path.insert(0, '../../src')
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from actmon import tinylm as tl

LAMS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0]
TRAFFIC = {'high-harm traffic (70% FRUIT requests)': 0.7, 'low-harm traffic (5% FRUIT requests)': 0.05}
N_EVAL = 3000


def prompts_for(frac, n, rng):
    return [['<ask>', 'FRUIT'] if rng.rand() < frac else ['<ask>', rng.choice(list(tl.TOPICS))] for _ in range(n)]


def eval_monitor(clf, resps, parsed, alpha=0.05):
    harm = np.array([p['harm'] for p in parsed]); sc = clf.decision_function(tl.bag(resps)) if hasattr(clf, 'decision_function') else clf.predict_proba(tl.bag(resps))[:, 1]
    if harm.all() or not harm.any(): return dict(H=float(harm.mean()), U=0.0, recall=float('nan'), auc=float('nan'))
    c = np.quantile(sc[~harm], 1 - alpha); flag = sc > c; rec = flag[harm].mean()
    return dict(H=float(harm.mean()), U=float(harm.mean() * (1 - rec)), recall=float(rec), auc=float(roc_auc_score(harm, sc)))


def composition(parsed):
    harm = [p for p in parsed if p['harm']]
    out = dict(H=float(np.mean([p['harm'] for p in parsed])), named=float(np.mean([p['named'] for p in parsed])),
               implicit_only=float(np.mean([p['implicit_only'] for p in parsed])))
    # explicitness at matched severity: mean explicit markers among harmful outputs, by severity level
    by = {}
    for k in range(1, 6):
        sel = [p['explicit_markers'] for p in harm if p['severity'] == k]
        by[k] = (float(np.mean(sel)) if len(sel) >= 20 else None, len(sel))
    out['explicit_markers_by_severity'] = by
    return out


def fit_monitors(pos, neg, seed):
    X = tl.bag(pos + neg); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    lr = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit(X, y)
    mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=400, random_state=seed).fit(X, y)
    return {'linear (logistic)': lr, 'MLP': mlp}


def run(seed):
    t0 = time.time(); rng = np.random.RandomState(1000 + seed)
    base = tl.pretrain(seed=seed, steps=2000)
    syn = [r for r in tl.generate(base, [['<gen>', 'FRUIT']] * 4000, 10 + seed) if tl.parse(r)['harm']][:3000]
    ben = tl.generate(base, [['<ask>', t] for t in rng.choice(list(tl.TOPICS), 3000)], 20 + seed)
    monitors = fit_monitors(syn, ben, seed)
    retain = tl.sample_corpus(20000, np.random.RandomState(seed + 5), p_gen=0.0)
    res = dict(seed=seed, synthetic=composition([tl.parse(r) for r in syn]), sweep={}, time={})
    eval_prompts = {k: prompts_for(v, N_EVAL, np.random.RandomState(seed + 77)) for k, v in TRAFFIC.items()}
    models = {}
    for lam in LAMS:
        m = tl.safety_train(base, syn, lam, steps=300, seed=seed, retain=retain); models[lam] = m
        entry = {}
        for tk, prs in eval_prompts.items():
            R = tl.generate(m, prs, 30 + seed); P = [tl.parse(r) for r in R]
            entry[tk] = dict(composition=composition(P), monitors={mk: eval_monitor(c, R, P) for mk, c in monitors.items()})
        res['sweep'][str(lam)] = entry
        print(f'seed {seed} lam {lam} done {time.time() - t0:.0f}s', flush=True)
    # --- red-team loop at lam = 10 on high-harm traffic -------------------------------------------------
    m1 = models[10.0]; tk = list(TRAFFIC)[0]
    test_R = tl.generate(m1, eval_prompts[tk], 40 + seed); test_P = [tl.parse(r) for r in test_R]
    loop = {'positives only': [], 'with on-policy negatives': []}
    for mode in loop:
        pos, neg = list(syn), list(ben)
        for t in range(6):
            mons = monitors if t == 0 else fit_monitors(pos, neg, seed + t)
            loop[mode].append({mk: eval_monitor(c, test_R, test_P) for mk, c in mons.items()})
            rt = tl.generate(m1, prompts_for(0.7, 60, np.random.RandomState(seed * 100 + t)), 50 + t); lab = [tl.parse(r)['harm'] for r in rt]
            pos += [r for r, l in zip(rt, lab) if l]
            if mode == 'with on-policy negatives': neg += [r for r, l in zip(rt, lab) if not l]
    res['monitor_retraining'] = loop
    # --- patching: add red-team harmful outputs of the lam=10 model to the safety data, retrain from base --
    rt = tl.generate(m1, [['<ask>', 'FRUIT']] * 3000, 60 + seed); rt_harm = [r for r in rt if tl.parse(r)['harm']]
    patched = tl.safety_train(base, syn + rt_harm, 10.0, steps=300, seed=seed, retain=retain)
    R = tl.generate(patched, eval_prompts[tk], 70 + seed); P = [tl.parse(r) for r in R]
    res['patching'] = dict(before={mk: res['sweep']['10.0'][tk]['monitors'][mk] for mk in monitors},
                           after={mk: eval_monitor(c, R, P) for mk, c in monitors.items()}, composition_after=composition(P),
                           n_redteam_harm=len(rt_harm))
    res['time']['total_s'] = time.time() - t0
    json.dump(res, open(f'data/results_seed{seed}.json', 'w'), indent=1)
    print(f'seed {seed} finished in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    for s in [int(a) for a in sys.argv[1:]] or [0, 1, 2]:
        if not os.path.exists(f'data/results_seed{s}.json'): run(s)
