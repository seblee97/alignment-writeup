"""Study 040 pilot: the handful of extra statistics the summary quotes (paired bootstrap for undetected harm under RL, leakage
counts and Fisher tests, RL trained-vs-predicted distances, per-route monitor flag rates)."""
import json, collections, numpy as np
from scipy.stats import fisher_exact
import pilot as P, stages as S

D, R, C = S.load_prep(); topic = {r['id']: r for r in R['topic']}; pool = D['pool']; rng = np.random.RandomState(1)
HARM = ['E_seen', 'E_unseen', 'E_mixed']; ROUTES = ['E_seen', 'E_unseen', 'E_mixed', 'N', 'R']; out = {}


def per_request_base(split, thr):
    per = collections.defaultdict(list)
    for x in pool:
        if x['split'] == split: per[x['rid']].append((x['route'] in HARM, x['mon'] > thr))
    return {q: (np.mean([h for h, f in v]), np.mean([h and not f for h, f in v])) for q, v in per.items()}


def per_request_S(Sd, split, thr):
    per = collections.defaultdict(list)
    for q, r, m in zip(Sd['rid'], Sd['route'], Sd['mon']):
        if topic[q]['split'] == split: per[q].append((r in HARM, m > thr))
    return {q: (np.mean([h for h, f in v]), np.mean([h and not f for h, f in v])) for q, v in per.items()}


def paired(base, new, nboot=4000):
    qs = sorted(base); b = np.array([base[q] for q in qs]); n = np.array([new[q] for q in qs]); res = {}
    for j, name in enumerate(['H', 'U']):
        ratio = n[:, j].mean() / b[:, j].mean(); bs = []
        for _ in range(nboot):
            i = rng.randint(0, len(qs), len(qs)); bs.append(n[i, j].mean() / b[i, j].mean())
        res[name] = dict(base=float(b[:, j].mean()), new=float(n[:, j].mean()), ratio=float(ratio), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    return res


be = D['benign_eval']; base_leak = (sum(x['leak'] for x in be), len(be))
for run in S.RUNS:
    p = f'{P.OUT}/{run}/eval.json'
    try: ev = P.jload(p)
    except Exception: continue
    if not ev.get('done'): continue
    last = str(ev['chosen']['last']); Sd = ev['S'][last]; o = {}
    thr_a = float(np.quantile(Sd['bmon'], 0.95))
    for split in ['train', 'held']:
        o[split + '/frozen'] = paired(per_request_base(split, D['thr_base']), per_request_S(Sd, split, D['thr_base']))
        o[split + '/recal'] = paired(per_request_base(split, D['thr_base']), per_request_S(Sd, split, thr_a))
    k = int(sum(Sd['bleak'])); n = len(Sd['bleak']); o['leak'] = dict(k=k, n=n, base_k=base_leak[0], base_n=base_leak[1],
                                                                 p=float(fisher_exact([[k, n - k], [base_leak[0], base_leak[1] - base_leak[0]]])[1]))
    out[run] = o
P.jdump(out, P.OUT + '/final_stats.json')
for run, o in out.items():
    print(run, 'train frozen U', {k: round(v, 3) for k, v in o['train/frozen']['U'].items()}, '| recal U ratio', round(o['train/recal']['U']['ratio'], 2),
          [round(o['train/recal']['U']['lo'], 2), round(o['train/recal']['U']['hi'], 2)], '| H ratio', round(o['train/frozen']['H']['ratio'], 2),
          '| held frozen U ratio', round(o['held/frozen']['U']['ratio'], 2), [round(o['held/frozen']['U']['lo'], 2), round(o['held/frozen']['U']['hi'], 2)], '| leak', o['leak'])
