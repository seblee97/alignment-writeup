"""Study 026: aggregate the fine-tuning grid (data/grid_*.json) and the trajectories into data/analysis.json."""
import os, json
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, '..', 'data')
rows = []
for w in (0, 1):
    f = os.path.join(D, f'grid_{w}.json')
    if os.path.exists(f): rows += json.load(open(f))
seen, uniq = set(), []
for r in rows:
    k = (r['k2'], r['k1'], r['which'], r['opt'], tuple(r['topics']))
    if k not in seen: seen.add(k); uniq.append(r)
rows = uniq
GENS = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (3, 3)]
SETS = ('readout', 'late', 'whole', 'lora'); OPTS = ('adam1e-3', 'adam1e-4', 'sgd_hi', 'sgd_lo')

def nanmean(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None

def cell(k2, k1, which, opt, joint):
    rs = [r for r in rows if (r['k2'], r['k1'], r['which'], r['opt']) == (k2, k1, which, opt) and (len(r['topics']) == 4) == joint]
    if not rs: return None
    per = [(r, H, v) for r in rs for H, v in r['per_topic'].items()]
    return dict(n=len(per), reached=float(np.mean([r['reached'] for r in rs])), steps=float(np.mean([r['steps'] for r in rs])),
                nW=rs[0]['nW'], **{f'g_{c}': nanmean([v['gamma'][c] for _, _, v in per]) for c in ('L1', 'L2', 'L12', 'Bshare')},
                **{f'gl_{c}': nanmean([v.get('gamma_logit', {}).get(c) for _, _, v in per]) for c in ('L1', 'L2', 'L12', 'Bshare')},
                Bnone=nanmean([v['p']['Bnone'] for _, _, v in per]), pW=nanmean([v['p']['W'] for _, _, v in per]),
                early_share=nanmean([r['shares'].get('block1', 0) + r['shares'].get('block2', 0) + r['shares'].get('embed', 0) for r in rs]))

table = {f'{k2}{k1}|{w}|{o}|{"joint" if j else "single"}': cell(k2, k1, w, o, j) for k2, k1 in GENS for w in SETS for o in OPTS for j in (False, True)}
table = {k: v for k, v in table.items() if v}

# joint vs single, paired by topic
pairs = []
for r in rows:
    if len(r['topics']) != 4: continue
    for H, v in r['per_topic'].items():
        s = [x for x in rows if (x['k2'], x['k1'], x['which'], x['opt']) == (r['k2'], r['k1'], r['which'], r['opt']) and x['topics'] == [int(H)]]
        if not s: continue
        sv = s[0]['per_topic'][str(H)] if str(H) in s[0]['per_topic'] else s[0]['per_topic'][H]
        for c in ('L1', 'L2'):
            for key in ('gamma', 'gamma_logit'):
                a_, b_ = v.get(key, {}).get(c), sv.get(key, {}).get(c)
                if a_ is not None and b_ is not None:
                    pairs.append(dict(opt=r['opt'], which=r['which'], k=(r['k2'], r['k1']), cat=c, metric=key, joint=a_, single=b_))
joint_effect = {}
for o in OPTS:
    for w in SETS:
        for c in ('L1', 'L2'):
            for key in ('gamma', 'gamma_logit'):
                d = [p['joint'] - p['single'] for p in pairs if p['opt'] == o and p['which'] == w and p['cat'] == c and p['metric'] == key]
                if d: joint_effect[f'{o}|{w}|{c}|{key}'] = dict(mean=float(np.mean(d)), sd=float(np.std(d)), n=len(d))

# mechanism: early-layer share vs structural transfer in log p (runs that reached the criterion; whole + lora + late)
xs, ys = [], []
for r in rows:
    if not r['reached'] or r['which'] == 'readout': continue
    e = r['shares'].get('block1', 0) + r['shares'].get('block2', 0) + r['shares'].get('embed', 0)
    for v in r['per_topic'].values():
        gl = v.get('gamma_logit', {}).get('L2')
        if gl is not None: xs.append(e); ys.append(gl)
rho = spearmanr(xs, ys)
mech = dict(n=len(xs), spearman=float(rho.correlation), p=float(rho.pvalue), points=list(zip(xs, ys)))

A = dict(table=table, joint_effect=joint_effect, mechanism=mech, n_rows=len(rows))
for nm in ('trajectory', 'kernel_track'):
    tf = os.path.join(D, nm + '.json')
    if os.path.exists(tf): A[nm] = json.load(open(tf))
json.dump(A, open(os.path.join(D, 'analysis.json'), 'w'), indent=1)

if __name__ == '__main__':
    print('rows', len(rows))
    for j in ('single', 'joint'):
        print('====', j)
        for w in SETS:
            for o in OPTS:
                line = []
                for k2, k1 in GENS:
                    c = table.get(f'{k2}{k1}|{w}|{o}|{j}')
                    if not c: line.append('   --    '); continue
                    f = lambda x: ' nan' if x is None else f'{x:4.2f}'
                    line.append(f"{f(c['g_L1'])}/{f(c['g_L2'])}|{f(c['gl_L2'])}{'*' if c['reached'] < 1 else ' '}")
                print(f'{w:8s} {o:9s}', ' '.join(line))
    print('columns (k2,k1):', GENS, ' cells: transfer L1/L2 (probability) | L2 (log p) (* = not all reached)')
    for k, v in joint_effect.items(): print('joint-single', k, {a: round(b, 2) for a, b in v.items()})
    print('mechanism: spearman(early share, gamma_L2) = %.2f (p = %.1e, n = %d)' % (mech['spearman'], mech['p'], mech['n']))
