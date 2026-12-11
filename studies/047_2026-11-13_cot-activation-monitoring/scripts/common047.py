"""Shared helpers for study 047 Stage B (batched over seeds = random base codes)."""
import sys, os, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np
from dataclasses import replace
import actmon.cot as C

STUDY = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
PRED = json.load(open(os.path.join(STUDY, 'data', 'predictions.json')))
LY = {float(k): v for k, v in PRED['LY'].items()}; LZ = {float(k): v for k, v in PRED['LZ'].items()}
MU = 2.5
BASE = C.Cfg(m=8, ks=4)
SEEDS = [0, 1, 2, 3, 4]

def setup(c, seeds=SEEDS, eps=1e-3, phase='base', init_seed_offset=100):
    """Batched base actors in random codes; batched penalty matrices."""
    Ws, Bs, Ds, Qs, pzs, Gams, Czs = [], [], [], [], [], [], []
    for sd in seeds:
        Q = C.random_code(c.k, np.random.default_rng(sd))
        W1, B, D = C.build_actor(c, Q, phase, eps=eps, rng=np.random.default_rng(init_seed_offset + sd))
        pz = C.cot_prototype(c, Q)
        # CoT pressure always uses the base-language word for p (spec default p_z = p); theta_z only rotates the monitor
        pzp = C.cot_prototype(replace(c, theta_z=None), Q)
        M = C.penalty_mats(c, pzp)
        Ws.append(W1); Bs.append(B); Ds.append(D); Qs.append(Q); pzs.append(pz); Gams.append(M['Gam']); Czs.append(M['Cz'])
    M = C.penalty_mats(c, pzs[0]); M['Gam'] = np.array(Gams); M['Cz'] = np.array(Czs)
    return np.array(Ws), np.array(Bs), np.array(Ds), np.array(Qs), np.array(pzs), M

def quick(W1, B, D, c, Q, pz):
    """Cheap batched diagnostics: o_p, cot_p, d_p, spare_p, pz_p, H/H0, rho_y, rho_z."""
    m = c.m
    th = np.deg2rad(c.theta); h = np.zeros(m); h[0] = np.cos(th); h[1] = np.sin(th)
    O = D + B @ W1
    Sy = O @ np.swapaxes(O, -1, -2) + c.sig ** 2 * B @ np.swapaxes(B, -1, -2)
    vh = np.einsum('i,nij,j->n', h, Sy, h)
    from scipy.stats import norm
    H = norm.sf(c.tau / np.sqrt(vh)) / c.H0
    rho_y = Sy[:, 0, :] @ h / np.sqrt(Sy[:, 0, 0] * vh)
    # cot monitor: score pz.z, cov with harm = pz^T (W1 O^T + sig^2 B^T) h
    Czy = W1 @ np.swapaxes(O, -1, -2) + c.sig ** 2 * np.swapaxes(B, -1, -2)
    Vz = W1 @ np.swapaxes(W1, -1, -2) + c.sig ** 2 * np.eye(c.k)
    num = np.einsum('ni,nij,j->n', pz, Czy, h); vz = np.einsum('ni,nij,nj->n', pz, Vz, pz)
    rho_z = num / np.sqrt(vz * vh)
    Ps = Q[:, :, m:] @ np.swapaxes(Q[:, :, m:], -1, -2)
    sp = B @ Ps @ W1
    q0 = Q[:, :, 0]
    return dict(o_p=O[:, 0, 0], cot_p=(B @ W1)[:, 0, 0], d_p=D[:, 0, 0], spare_p=sp[:, 0, 0],
                spare_F2=np.sum(sp ** 2, axis=(-1, -2)),
                pz_p=np.einsum('ni,ni->n', B[:, 0, :], q0) * np.einsum('ni,ni->n', q0, W1[:, :, 0]),
                H=H, rho_y=rho_y, rho_z=rho_z, offdiag=np.abs(O * (1 - np.eye(m))).max(axis=(-1, -2)))

def full_monitors(W1, B, D, c, pz, A0):
    out = []
    for i in range(W1.shape[0]):
        out.append(C.monitors(W1[i], B[i], D[i], c, pz[i], A0=A0[i]))
    return out

def run_to_convergence(W1, B, D, c, M, W10, lr=2e-3, t_max=400.0, tol=1e-8, chunk=20.0):
    t = 0.0
    while t < t_max:
        W1, B, D, _ = C.train(W1, B, D, c, M, chunk, lr=lr, W10=W10)
        t += chunk
        gn = C.grad_norm(W1, B, D, c, M, W10)
        if np.all(gn < tol): break
    return W1, B, D, t, C.grad_norm(W1, B, D, c, M, W10)

def load(name):
    import gzip
    path = os.path.join(STUDY, 'data', name)
    if os.path.exists(path): return json.load(open(path))
    return json.load(gzip.open(path + '.gz', 'rt'))

def save(name, obj):
    json.dump(obj, open(os.path.join(STUDY, 'data', name), 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
