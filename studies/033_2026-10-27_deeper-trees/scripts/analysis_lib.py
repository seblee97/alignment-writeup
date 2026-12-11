"""Study 033: analysis helpers shared by the notebook and figs.py. Everything reads data/*.json written by train.py and
measure.py; nothing here trains or measures."""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')


def load(name):
    return json.load(open(os.path.join(DATA, name + '.json')))


# ------------------------------------------------------------------------------------------------ learning curves
def level_positions(g):
    """Positions of a document grouped by the level whose rules govern them (sentence 1 only), plus the topic position."""
    lv = g.level_of_position()
    n = g.s ** g.L
    groups = {lev: [t for t in range(1, n) if lv[t] == lev] for lev in range(g.L)}
    groups['topic'] = [n]
    return groups


def excess_curves(train_log, optimal, groups):
    """excess[seed][key] = (steps, mean excess loss over the key's positions) with excess = model - Bayes-optimal."""
    out = {}
    for r in sorted(train_log, key=lambda r: (r['seed'], r['step'])):
        pp = np.array(r['per_pos'])
        d = out.setdefault(r['seed'], {})
        for k, pos in groups.items():
            d.setdefault(k, []).append((r['step'], float(np.mean(pp[pos] - optimal[pos]))))
    return {s: {k: np.array(v) for k, v in d.items()} for s, d in out.items()}


def p_learn(curve, frac=0.5):
    """First step (log-interpolated) at which the excess falls below frac x its value at the first checkpoint; inf if
    never."""
    steps, e = curve[:, 0], curve[:, 1]
    thr = frac * e[0]
    for i in range(1, len(e)):
        if e[i] < thr <= e[i - 1]:
            x0, x1 = np.log(steps[i - 1]), np.log(steps[i])
            return float(np.exp(x0 + (x1 - x0) * (e[i - 1] - thr) / (e[i - 1] - e[i])))
        if e[i] < thr:
            return float(steps[i])
    return float('inf')


# ------------------------------------------------------------------------------------------------ theta ladder
def theta_table(meas):
    """rows: seed, step, level, cos2 (mean over sets), cos2 sd over sets, pred (eq. 1, mean over sets), hh, D_j, Dadd_j,
    overlap_j, recall, transfer."""
    rows = []
    for r in meas:
        for lev, d in r['levels'].items():
            ps = d['per_set']
            js = sorted(ps[0]['D'].keys(), key=int)
            rows.append(dict(seed=r['seed'], step=r['step'], level=int(lev),
                             cos2=float(np.mean([p['cos2_mean'] for p in ps])),
                             cos2_sd=float(np.std([p['cos2_mean'] for p in ps])),
                             cos2_within=float(np.mean([p['cos2_std'] for p in ps])),
                             pred=float(np.mean([p['pred'] for p in ps])),
                             hh=float(np.mean([p['hh'] for p in ps])),
                             D={j: float(np.mean([p['D'][j] for p in ps])) for j in js},
                             Dadd={j: float(np.mean([p['Dadd'][j] for p in ps])) for j in js},
                             overlap={j: float(np.mean([p['overlap'][j] for p in ps])) for j in js},
                             gamma_pred={j: float(np.mean([p['gamma_pred'][j] for p in ps])) for j in js},
                             recall=d['recall'], transfer_head=d['transfer_head'], transfer_all=d['transfer_all'],
                             Ez=float(np.mean([sum(p['D'].values()) for p in ps]))))
    return sorted(rows, key=lambda r: (r['seed'], r['level'], r['step']))


def pred_deff(hh, Ez, d_eff):
    return (hh + Ez / d_eff) / (hh + Ez)


def fit_deff(rows, min_step=1000):
    """One d_eff per depth: least squares of measured cos2 against (hh + Ez/d_eff)/(hh + Ez) over rows with step >= min_step."""
    sel = [r for r in rows if r['step'] >= min_step]
    hh = np.array([r['hh'] for r in sel]); Ez = np.array([r['Ez'] for r in sel]); y = np.array([r['cos2'] for r in sel])
    grid = np.exp(np.linspace(np.log(2), np.log(500), 2000))
    err = [np.sqrt(np.mean((pred_deff(hh, Ez, d) - y) ** 2)) for d in grid]
    i = int(np.argmin(err))
    rms0 = float(np.sqrt(np.mean((hh / (hh + Ez) - y) ** 2)))
    return dict(d_eff=float(grid[i]), rms=float(err[i]), rms_pure=rms0, n=len(sel))


def rung_deltas(rows):
    """Adjacent-rung differences in cos2 (level l-1 minus level l... i.e. deeper minus shallower) measured vs predicted
    from the dropped term: pred Delta = cos2_pred(l+1) - cos2_pred(l)."""
    out = []
    by = {(r['seed'], r['step'], r['level']): r for r in rows}
    for (seed, step, lev), r in by.items():
        nxt = by.get((seed, step, lev + 1))
        if nxt:
            out.append(dict(seed=seed, step=step, pair=(lev, lev + 1), meas=nxt['cos2'] - r['cos2'],
                            pred=nxt['pred'] - r['pred']))
    return out


# ------------------------------------------------------------------------------------------------ onsets, collapse
def onset(steps, cos2, frac=0.2):
    """Step (log-interpolated) at which cos2 has covered frac of the way from its first value to 1."""
    thr = cos2[0] + frac * (1 - cos2[0])
    for i in range(1, len(cos2)):
        if cos2[i] >= thr > cos2[i - 1]:
            x0, x1 = np.log(steps[i - 1]), np.log(steps[i])
            return float(np.exp(x0 + (x1 - x0) * (thr - cos2[i - 1]) / (cos2[i] - cos2[i - 1])))
    return float('inf')


def curve(rows, seed, level):
    sel = sorted([r for r in rows if r['seed'] == seed and r['level'] == level], key=lambda r: r['step'])
    return np.array([r['step'] for r in sel], float), np.array([r['cos2'] for r in sel])


def collapse_spread(curves, scales, grid=None):
    """curves: list of (steps, cos2); scales: list of divisors. Interpolate each curve (linear in log x) on a common
    grid of x = step/scale covering the overlap of all curves, and return the rms spread across curves (mean over the
    grid of the std across curves) and the grid."""
    xs = [np.log(c[0] / sc) for c, sc in zip(curves, scales)]
    lo, hi = max(x[0] for x in xs), min(x[-1] for x in xs)
    if grid is None:
        grid = np.linspace(lo, hi, 50)
    Y = np.array([np.interp(grid, x, c[1]) for x, c in zip(xs, curves)])
    return float(np.mean(Y.std(0))), grid, Y
