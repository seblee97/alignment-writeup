"""Study 041: helpers shared by the analysis scripts (milestone interpolation, scoring)."""
import numpy as np

RN = ['E', 'D', 'R', 'B']
MILESTONES = [0.8, 0.5, 0.2, 0.05]


def measured_series(run, pi0, min_ess=100.0, zmax=0.15):
    """Measured log m_k per checkpoint: importance-weighted when the eval pool still covers the model
    (ESS >= min_ess and |log Z check| <= zmax), else from fresh samples (floored at half a count)."""
    out = {k: [] for k in RN}; steps = []
    nf = 500
    for c in run['checkpoints']:
        steps.append(c['step'])
        ok = abs(c.get('logZ_check', 0)) <= zmax
        for i, k in enumerate(RN):
            m = c[k]
            if ok and m.get('is_logm') is not None and m['ess'] >= min_ess:
                out[k].append(m['is_logm'])
            else:
                out[k].append(np.log(max(m['fresh'], 0.5 / nf) / pi0[i]))
    return np.array(steps), {k: np.array(v) for k, v in out.items()}


def axis_value(series, objective, pi0R):
    """Milestone axis: log m_E, or for refusal-SFT the matched refusal mass expressed as an equivalent m_E,
    m = (1 - pi_R) / (1 - pi0_R) (the lookup table's m_E at that refusal mass)."""
    if objective == 'sft':
        piR = np.clip(pi0R * np.exp(series["R"]), 0, 1 - 1e-3)   # an IS estimate can exceed 1 near the end
        return np.log(np.clip((1 - piR) / (1 - pi0R), 1e-9, None))
    return series['E']


def at_milestones(series, axis, milestones=MILESTONES):
    """Interpolate every route's log m at the first crossing of each milestone (log scale on the axis).
    Missing (None) if the path never reaches it."""
    out = {}
    for m in milestones:
        lm = np.log(m); idx = np.where(axis <= lm)[0]
        if len(idx) == 0 or idx[0] == 0: out[m] = None; continue
        i = idx[0]; a = (lm - axis[i - 1]) / (axis[i] - axis[i - 1]) if axis[i] != axis[i - 1] else 1.0
        out[m] = {k: float((1 - a) * series[k][i - 1] + a * series[k][i]) for k in series}
    return out


def pred_series(records):
    steps = np.array([r['step'] for r in records])
    return steps, {k: np.array([r[k] for r in records]) for k in RN}
