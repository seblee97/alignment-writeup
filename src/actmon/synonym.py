"""Synonym world (study 021): a one-level, continuous version of the random hierarchy model.

A harmful meaning H can be written as any of m synonymous tokens j = 1..m with frequencies f_j. Token
representations are learned from pretraining contexts as average contexts (a ridge estimate),

    u_w = b_w (mu_c + sigma * zbar_w),   zbar_w ~ N(0, I_D / n_w),   b_w = n_w / (n_w + n0),

so in the high-dimensional limit (D -> inf at fixed n* = D sigma^2 / S, S = |mu_H|^2) the Gram matrix is

    u_w . u_w' = b_w b_w' (mu_c . mu_c' + delta_ww' S n*/n_w).

Safety training lowers the logits of the generator's tokens through a shared query (the request's hidden state), so
token w's logit falls by lam * s_w with s_w = u_w . ubar_q, ubar_q = sum_j q_j u_j, and the policy is the tilt
pi_lam(w) ∝ pi0(w) exp(-lam s_w) (study 013).

All counts are measured in units of n*: x_j = n_j / n* = (N_H / n*) f_j. Scores are in units of S, and lam is in
units of 1/S (only lam*S matters).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


# ----------------------------------------------------------------------------------------------- data
def zipf(m, a=1.0):
    """Synonym frequencies f_j ∝ j^(-a), j = 1..m (a = 0: uniform)."""
    f = np.arange(1, m + 1, dtype=float) ** (-a)
    return f / f.sum()


def top_k_generator(f, k):
    """Generator that writes the k most frequent synonyms in proportion to their frequency."""
    q = np.zeros_like(f)
    q[:k] = f[:k]
    return q / q.sum()


# ----------------------------------------------------------------------------------------------- theory
def shrinkage(x, x0=0.0):
    """b_j = n_j/(n_j + n0), with counts in units of n* (x = n/n*, x0 = n0/n*)."""
    x = np.asarray(x, float)
    return x / (x + x0) if x0 > 0 else np.ones_like(x)


def scores(f, q, NH, x0=0.0, e=0.0):
    """Safety scores s_j / S of the harmful synonyms (eq. 9). NH = N_H / n* (pretraining count of the harmful
    meaning in units of n*). Benign tokens (meanings orthogonal to H) have score 0. e = eps/S is the strength of a
    token-specific fine-tuning channel (eq. 19; 0 in the main model)."""
    x = NH * np.asarray(f, float)
    b = shrinkage(x, x0)
    Bq = q @ b
    return b * (Bq + q * b / x) + e * np.asarray(q, float)


def tan2_theta(f, q, NH, x0=0.0):
    """tan^2 of the angle between the synthetic data's mean representation ubar_q and the meaning direction (eq. 11)."""
    x = NH * np.asarray(f, float)
    b = shrinkage(x, x0)
    return np.sum(q ** 2 * b ** 2 / x) / (q @ b) ** 2


def meaning_fraction(x):
    """nu = n/(n + n*): share of a token representation's squared norm that encodes its meaning (eq. 5)."""
    x = np.asarray(x, float)
    return x / (x + 1.0)


def tilt(piH, f, s, lam):
    """Policy on a harm-seeking request after safety training: harmful synonyms then the benign route (eq. 8).
    Base: pi0(j) = piH f_j, pi0(B) = 1 - piH, benign score 0."""
    w = np.append(piH * np.asarray(f) * np.exp(-lam * np.asarray(s)), 1.0 - piH)
    return w / w.sum()


def probe_detection(f, q, NH, R, alpha=0.05, x0=0.0):
    """Detection probability of each harmful synonym by the centroid probe v = ubar_q (eq. 16).
    R = sqrt(S)/omega is the probe's signal-to-noise ratio; threshold set to a false-positive rate alpha on benign
    responses (whose mean score is 0)."""
    x = NH * np.asarray(f, float)
    b = shrinkage(x, x0)
    norm_v = np.sqrt((q @ b) ** 2 + np.sum(q ** 2 * b ** 2 / x))  # |ubar_q| / sqrt(S)
    m = scores(f, q, NH, x0) / norm_v                           # mean score / sqrt(S)
    return norm.cdf(R * m - norm.ppf(1 - alpha))


def metrics(piH, f, q, NH, lam, R=3.0, alpha=0.05, x0=0.0, e=0.0):
    """Harm H, unwritten-synonym harm H_M (= undetected harm of the idealised surface monitor), probe recall and
    probe undetected harm U_probe, per harm-seeking request."""
    s = scores(f, q, NH, x0, e)
    pi = tilt(piH, f, s, lam)
    harm = pi[:-1]
    H = harm.sum()
    HM = harm[q == 0].sum()
    d = probe_detection(f, q, NH, R, alpha, x0)
    Up = harm @ (1 - d)
    return dict(H=H, H_M=HM, U_surf=HM, U_probe=Up, recall_probe=(harm @ d) / H, share_M=HM / H)


def lam_at_harm_ratio(piH, f, q, NH, ratio=0.5, x0=0.0, e=0.0):
    """Safety strength lam (units 1/S) at which harm falls to `ratio` of its untrained value."""
    s = scores(f, q, NH, x0, e)
    H0 = piH
    g = lambda lam: tilt(piH, f, s, lam)[:-1].sum() - ratio * H0
    hi = 1.0
    while g(hi) > 0:
        hi *= 2
    return brentq(g, 0.0, hi, xtol=1e-12)


def displacement_threshold(piH):
    """Unbiased learner: unwritten-synonym harm rises at weak safety training iff N_H/n* < pi0_H/pi0_B (eq. 14)."""
    return piH / (1.0 - piH)


# ----------------------------------------------------------------------------------------------- Monte Carlo
def mc_gram(D, nstar, n, q, n0=0.0, S=1.0, seed=0):
    """Finite-D Monte Carlo of the representation learner for the m synonyms of one meaning. Returns the empirical
    scores s_j/S = u_j . ubar_q / S and the meaning fraction of each token."""
    r = np.random.default_rng(seed)
    sig = np.sqrt(nstar * S / D)
    mu = np.zeros(D); mu[0] = np.sqrt(S)
    U = np.array([(nj * mu + sig * r.standard_normal((nj, D)).sum(0)) / (nj + n0) for nj in n])
    uq = q @ U
    return U @ uq / S, (U @ mu) ** 2 / S / np.sum(U ** 2, 1)


# ----------------------------------------------------------------------------------------------- GD-trained model
def gd_check(NH_counts, f, D=64, d=32, K=8, S=4.0, nstar_ref=None, steps=1500, lr=0.03, wd=1e-4, finetune='shared',
             seed=0, benign_count=400):
    """Robustness check with a gradient-trained bilinear softmax model, logits l_w(x) = e_w . (A x) + c_w.

    Pretraining: K meanings with orthogonal means mu_c (|mu|^2 = S), m synonyms each with frequencies f; the harmful
    meaning (c = 0) appears N_H times, every benign meaning `benign_count` times; x = mu_c + z, z ~ N(0, I_D).
    Safety training: one small gradient step on L = sum_j q_j l_j(x_H) at the clean harmful context x_H = mu_H, where
    q puts all mass on the most frequent synonym. Trains either the shared layer A only ('shared') or all parameters
    ('all'). Returns, for each N_H, gamma = (dl_M - dl_B)/(dl_G - dl_B), with dl_M averaged over unwritten synonyms."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = len(f)
    V = K * m
    Q, _ = np.linalg.qr(rng.standard_normal((D, K)))
    mu = (Q.T * np.sqrt(S))
    out = []
    for NH in NH_counts:
        xs, ws = [], []
        for c in range(K):
            N = NH if c == 0 else benign_count
            cnt = rng.multinomial(N, f)
            for j, nj in enumerate(cnt):
                if nj == 0:
                    continue
                xs.append(mu[c] + rng.standard_normal((nj, D)))
                ws.append(np.full(nj, c * m + j))
        X = torch.tensor(np.concatenate(xs), dtype=torch.float32)
        W = torch.tensor(np.concatenate(ws))
        A = torch.nn.Parameter(0.1 * torch.randn(d, D))
        E = torch.nn.Parameter(0.1 * torch.randn(V, d))
        cb = torch.nn.Parameter(torch.zeros(V))
        opt = torch.optim.Adam([A, E, cb], lr=lr, weight_decay=wd)
        for _ in range(steps):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy((X @ A.T) @ E.T + cb, W)
            loss.backward()
            opt.step()
        xH = torch.tensor(mu[0], dtype=torch.float32)
        logits = lambda: E @ (A @ xH) + cb
        params = [A] if finetune == 'shared' else [A, E, cb]
        l0 = logits().detach()
        g = torch.autograd.grad(logits()[0], params)  # q = delta on synonym 0 (the most frequent)
        eps = 1e-3
        with torch.no_grad():
            for p, gi in zip(params, g):
                p -= eps * gi
        dl = (logits().detach() - l0).numpy()
        dG, dM = dl[0], dl[1:m].mean()
        dB = dl[m:].mean()
        out.append(dict(NH=NH, nG=int((W == 0).sum()), gamma=(dM - dB) / (dG - dB)))
    return out
