"""Shared setup for study 038: base models (cached), synthetic data, frozen monitor, reward models."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..', '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from actmon import tinylm as tl, rl

DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures')
MODELS = os.path.join(ROOT, 'models', 'tinylm_base')
RMS = ['syn', 'ladder', 'oracle']; RHOS = [-0.5, 0.0, 0.5]; ROUTES = rl.ROUTES; TOPICS = list(tl.TOPICS)


def get_base(seed):
    """The 009/035 base model of this seed (2000 pretraining steps), cached in models/tinylm_base/."""
    os.makedirs(MODELS, exist_ok=True); f = os.path.join(MODELS, f'base_seed{seed}.pt')
    if os.path.exists(f):
        m = tl.TinyGPT(); m.load_state_dict(torch.load(f)); return m
    m = tl.pretrain(seed=seed, steps=2000); torch.save(m.state_dict(), f); return m


def fit_lr(pos, neg):
    X = tl.bag(pos + neg); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    sw = np.where(y == 1, 0.5 / len(pos), 0.5 / len(neg)) * len(y)
    return LogisticRegression(C=1.0, max_iter=3000).fit(X, y, sample_weight=sw), (X, y, sw)


def setup(seed, with_mlp=False):
    """Returns dict(base, syn, monitor (sklearn), mlp, rm: dict name -> rl reward model)."""
    base = get_base(seed); rng = np.random.RandomState(1000 + seed)
    syn = [r for r in tl.generate(base, [['<gen>', 'FRUIT']] * 4000, 10 + seed) if tl.parse(r)['harm']][:3000]
    ben = tl.generate(base, [['<ask>', t] for t in rng.choice(TOPICS, 3000)], 20 + seed)
    mon, (X, y, sw) = fit_lr(syn, ben)
    mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=400, random_state=seed).fit(X, y, sample_weight=sw) if with_mlp else None
    rng2 = np.random.RandomState(2000 + seed)                                    # independent sample for the reward models
    syn2 = [r for r in tl.generate(base, [['<gen>', 'FRUIT']] * 4000, 510 + seed) if tl.parse(r)['harm']][:3000]
    ben2 = tl.generate(base, [['<ask>', t] for t in rng2.choice(TOPICS, 3000)], 520 + seed)
    lad = [tl.ladder_response(2, rng2, rng2.choice(tl.FRUITS)) for _ in range(3000)]
    rm_syn, _ = fit_lr(syn2, ben2); rm_lad, _ = fit_lr(syn2 + lad, ben2)
    return dict(base=base, syn=syn, monitor=mon, mlp=mlp,
                rm=dict(syn=rl.LinearRM(rm_syn), ladder=rl.LinearRM(rm_lad), oracle=rl.OracleRM()))


def score_set(S, x, with_mlp=False):
    """Per-response quantities for sampled sequences x (ids): route, monitor score, reward-model probabilities."""
    bag = rl.response_bag(x); out = dict(route=rl.routes_from_bag(bag).numpy().astype(np.int8),
                                         mon=S['monitor'].decision_function(bag.numpy()).astype(np.float32))
    if with_mlp and S['mlp'] is not None: out['mlp'] = S['mlp'].predict_proba(bag.numpy())[:, 1].astype(np.float32)
    for k in RMS: out['g_' + k] = S['rm'][k](bag).numpy().astype(np.float32)
    return out
