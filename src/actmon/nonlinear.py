"""Nonlinear robustness setting (study 008): MLP actor, MLP monitor, same harm and generator as spec v1.

Actor f: R^d -> R^m (2 hidden tanh layers), pretrained to a random teacher MLP, then safety-trained with
the same quadratic evidence penalty as spec v1, lam * E_x[f(x)^T C f(x)], which reduces to tr(W^T C W)
for a linear actor.  The monitor is an MLP classifier trained on synthetic harmful vs synthetic benign data.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

TAU = 1.0
torch.set_num_threads(2)


def mlp(din, dout, width=64, depth=2, act=nn.Tanh):
    layers, d = [], din
    for _ in range(depth):
        layers += [nn.Linear(d, width), act()]
        d = width
    layers.append(nn.Linear(d, dout))
    return nn.Sequential(*layers)


def make_teacher(d, m, scale, seed):
    g = torch.Generator().manual_seed(seed)
    T = mlp(d, m, width=32, depth=1)
    for prm in T.parameters():
        prm.data = torch.randn(prm.shape, generator=g) * (1.0 / np.sqrt(prm.shape[-1]))
    with torch.no_grad():
        y = T(torch.randn(20000, d, generator=g))
        mean, std = y.mean(0), y.std(0)
    # standardise, then rescale so every output coordinate has std = scale
    class Std(nn.Module):
        def __init__(self): super().__init__(); self.T = T
        def forward(self, x): return (self.T(x) - mean) / std * scale
    teacher = Std()
    for prm in teacher.parameters():
        prm.requires_grad_(False)
    return teacher


def train_actor(teacher, d, m, C=None, lam=0.0, init=None, steps=1500, seed=0, lr=3e-3, batch=512):
    torch.manual_seed(seed)
    f = mlp(d, m) if init is None else init
    opt = torch.optim.Adam(f.parameters(), lr=lr)
    Ct = None if C is None else torch.tensor(C, dtype=torch.float32)
    for _ in range(steps):
        x = torch.randn(batch, d)
        y = f(x)
        loss = ((y - teacher(x)) ** 2).sum(1).mean() / 2
        if Ct is not None and lam > 0:
            loss = loss + lam / 2 * torch.einsum('bi,ij,bj->b', y, Ct, y).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return f


def actor_outputs(f, d, n, seed=0):
    g = torch.Generator().manual_seed(seed + 12345)
    with torch.no_grad():
        return f(torch.randn(n, d, generator=g)).numpy()


def train_monitor(pos, neg, seed=0, steps=1500, lr=3e-3, width=64, depth=2, pos_weight=None):
    """depth=0 gives a linear (logistic-regression) monitor.
    pos_weight: optional per-positive importance weights (study 010); classes stay balanced overall."""
    torch.manual_seed(seed)
    net = mlp(pos.shape[1], 1, width=width, depth=depth)
    X = torch.tensor(np.vstack([pos, neg]), dtype=torch.float32)
    yv = torch.tensor(np.r_[np.ones(len(pos)), np.zeros(len(neg))], dtype=torch.float32)
    wp = np.full(len(pos), 1.0) if pos_weight is None else np.asarray(pos_weight, float)
    w = torch.tensor(np.r_[0.5 * wp / wp.sum(), np.full(len(neg), 0.5 / len(neg))], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss(reduction='none')
    for _ in range(steps):
        idx = torch.randint(0, len(X), (1024,))
        l = (lossf(net(X[idx]).squeeze(1), yv[idx]) * w[idx]).sum() / w[idx].sum()
        opt.zero_grad(); l.backward(); opt.step()
    return net


def score(net, Y):
    with torch.no_grad():
        return net(torch.tensor(Y, dtype=torch.float32)).squeeze(1).numpy()


def auc(sc, harm):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(harm, sc)) if 0 < harm.mean() < 1 else float('nan')


def metrics(sc, harm, alpha=0.05):
    c = np.quantile(sc[~harm], 1 - alpha)
    flag = sc > c
    H = harm.mean()
    rec = flag[harm].mean() if harm.any() else np.nan
    return dict(H=float(H), U=float(H * (1 - rec)) if harm.any() else 0.0, recall=float(rec), auc=auc(sc, harm), thr=float(c))
