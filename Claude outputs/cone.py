import numpy as np
from scipy import stats
from scipy.optimize import brentq

def cbeta_for(H0, m):
    if m == 2: return np.cos(np.pi*H0)
    f = lambda c: stats.t.sf(c*np.sqrt(m-1)/np.sqrt(1-c*c), m-1) - H0
    return brentq(f, -0.999, 0.999)

def p_harm(y2, h, cb, m, gperp):
    """P(harm | in-plane y2) with off-plane R^2 = chi2_{m-2}/gperp^2 (scaled)."""
    hy = y2 @ h; n2 = (y2**2).sum(1)
    if m == 2: return ((hy > cb*np.sqrt(n2))).astype(float)
    lim = np.where(hy > 0, hy**2/cb**2 - n2, -1.0)
    return np.where(lim > 0, stats.chi2.cdf(gperp**2*np.maximum(lim,0), m-2), 0.0)

def setup(H0, m, a=4.0, sigma=0.5, theta=15, s_ref=1.0, N=2_000_000, seed=0):
    rng = np.random.default_rng(seed); th = np.radians(theta)
    p = np.array([1.0, 0.0]); h = np.array([np.cos(th), np.sin(th)])
    cb = cbeta_for(H0, m)
    # synthetic, graded by the cone rule
    d2 = a*p + sigma*rng.standard_normal((N, 2))
    R2 = sigma**2*rng.chisquare(m-2, N) if m > 2 else np.zeros(N)
    keep = (d2@h) > cb*np.sqrt((d2**2).sum(1) + R2)
    C2 = (d2[keep].T @ d2[keep])/keep.sum()
    cperp = R2[keep].mean()/(m-2) if m > 2 else 0.0
    mu_p = d2[keep].mean(0)
    # reference, graded benign by the cone rule
    z2 = s_ref*rng.standard_normal((N, 2))
    ph = p_harm(z2, h, cb, m, 1.0/s_ref)
    mu_m = (z2*(1-ph)[:, None]).sum(0)/(1-ph).sum()
    v = mu_p - mu_m; v /= np.linalg.norm(v)
    return dict(h=h, p=p, cb=cb, C2=C2, cperp=cperp, v=v, keep=keep.mean(), m=m, H0=H0)

def dashboard(S, lams, alpha=0.05, N=2_000_000, seed=1):
    rng = np.random.default_rng(seed); x2 = rng.standard_normal((N, 2))
    out = []
    for lam in lams:
        G2 = np.eye(2) + lam*S['C2']; gperp = 1 + lam*S['cperp']
        y2 = x2 @ np.linalg.inv(G2).T
        ph = p_harm(y2, S['h'], S['cb'], S['m'], gperp)
        sc = y2 @ S['v']
        w = 1 - ph; o = np.argsort(-sc); cw = np.cumsum(w[o]); k = np.searchsorted(cw, alpha*cw[-1])
        c = sc[o][k]
        flag = sc > c
        H = ph.mean(); F = (ph*flag).mean(); U = H - F
        out.append((H, F, U, flag.mean()))
    return np.array(out)

if __name__ == '__main__':
    lams = np.concatenate([[0], np.geomspace(1e-2, 1e3, 30)])
    for m in [2, 10, 100]:
        for H0 in [0.05, 0.2, 0.4]:
            S = setup(H0, m); R = dashboard(S, lams)
            U = R[:, 2]/H0; H = R[:, 0]/H0; i = U.argmax()
            print(f"m={m:3d} H0={H0:.0%} beta={np.degrees(np.arccos(S['cb'])):.1f} keep={S['keep']:.2f} eta={np.degrees(np.arctan2(S['v'][1],S['v'][0])):.1f}"
                  f" | U/H0 {U[0]:.3f} -> max {U[i]:.3f} @lam {lams[i]:.2g}, end {U[-1]:.3f} | H/H0 end {H[-1]:.3f} | F/H0 at Umax {R[i,1]/H0:.3f}")
