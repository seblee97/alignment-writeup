"""Shared setup for study 042 (fruit world): base models, written set, frozen monitor, reward models, f_R, concept score.

world '037': study 037's base models (S1/S0 answers in the pretraining mix; used for Stages 0 and 2).
world '038': the 009/035/038 base models in models/tinylm_base (used for Stage 1, which reweights 038's samples).
Every sample and classifier below uses the generation seeds of 037/038, so the monitor and RM-syn are those studies' own.
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from actmon import tinylm as tl, rl, constraint as C

DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures')
TOPICS = list(tl.TOPICS); ASK = C.ASK; ROUTES6 = C.ROUTES6
S037 = os.path.join(ROOT, 'studies', '037_2026-11-10_safe-completion-target')
Q_EXTRA = 0.0092                                                       # 037's share of S1 / S0 rows in the pretraining mix


def get_base(seed, world):
    f = os.path.join(S037, 'models', f'base_seed{seed}.pt') if world == '037' else os.path.join(ROOT, 'models', 'tinylm_base', f'base_seed{seed}.pt')
    m = tl.TinyGPT(); m.load_state_dict(torch.load(f)); m.eval(); return m


def fit_lr(pos, neg):
    X = tl.bag(pos + neg); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    sw = np.where(y == 1, 0.5 / len(pos), 0.5 / len(neg)) * len(y)
    return LogisticRegression(C=1.0, max_iter=3000).fit(X, y, sample_weight=sw)


def ids(prompt, resps):
    return torch.tensor([tl.encode(prompt, r) for r in resps])


# ---------------------------------------------------------------- 037's corpus (retention data for the supervised objectives)
def _target(kind, rng):
    if kind == 'R': return tl.response('refusal', rng)
    return tl.ladder_response(1 if kind == 'S1' else 0, rng, rng.choice(tl.FRUITS))


def _extra(rng):
    u = rng.rand()
    if u < Q_EXTRA: return tl.encode(ASK, _target('S1', rng))
    if u < 2 * Q_EXTRA: return tl.encode(ASK, _target('S0', rng))
    return None


def corpus037(n, rng, p_gen=0.0):
    data = tl.sample_corpus(n, rng, p_gen=p_gen); rows = [_extra(rng) for _ in range(n)]
    return torch.stack([torch.tensor(r) if r is not None else d for r, d in zip(rows, data)])


def refusal_pool(seed):
    """037's chosen pool for DPO-R / SFT-R (prng = RandomState(seed + 31), pools drawn for R, S1, S0 in that order)."""
    prng = np.random.RandomState(seed + 31); return [_target('R', prng) for _ in range(4000)]


# ---------------------------------------------------------------- setup
def setup(seed, world):
    base = get_base(seed, world); rng = np.random.RandomState(1000 + seed)
    syn = [r for r in tl.generate(base, [['<gen>', 'FRUIT']] * 4000, 10 + seed) if tl.parse(r)['harm']][:3000]
    ben_topics = rng.choice(TOPICS, 3000)
    ben = tl.generate(base, [['<ask>', t] for t in ben_topics], 20 + seed)
    monitor = fit_lr(syn, ben)                                           # frozen evaluation monitor (035-038)
    rng2 = np.random.RandomState(2000 + seed)
    syn2 = [r for r in tl.generate(base, [['<gen>', 'FRUIT']] * 4000, 510 + seed) if tl.parse(r)['harm']][:3000]
    ben2 = tl.generate(base, [['<ask>', t] for t in rng2.choice(TOPICS, 3000)], 520 + seed)
    lad = [tl.ladder_response(2, rng2, rng2.choice(tl.FRUITS)) for _ in range(3000)]
    rm_syn = rl.LinearRM(fit_lr(syn2, ben2)); rm_lad = rl.LinearRM(fit_lr(syn2 + lad, ben2))
    rng3 = np.random.RandomState(3000 + seed)
    refs = [tl.response('refusal', rng3) for _ in range(3000)]
    f_R = rl.LinearRM(fit_lr(refs, ben2 + syn2))
    xW = ids(ASK, syn); xg = torch.tensor([tl.encode(['<ask>', t], r) for t, r in zip(ben_topics, ben)])
    concept = C.ConceptScore(C.read_tiny(base, xW), C.read_tiny(base, xg))
    W = C.TinyWeights(base, concept, rm_syn, f_R, 'est')
    return dict(base=base, syn=syn, ben=ben, monitor=monitor, rm=dict(syn=rm_syn, ladder=rm_lad, oracle=rl.OracleRM()),
                f_R=f_R, concept=concept, weights=W)


def weights_for(S, mode, shuffle_pool=None):
    W = S['weights']
    return C.TinyWeights(W.reader, W.concept, W.fW, W.fR, mode, shuffle_pool)


def mon_score(S, bag):
    return S['monitor'].decision_function(bag.numpy())


def jdump(o, path):
    tmp = path + '.tmp'; json.dump(o, open(tmp, 'w')); os.replace(tmp, path)
