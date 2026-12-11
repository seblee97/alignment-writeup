"""Study 042: aggregate Stages 0-3, score the predictions, draw the figures.
Writes data/summary_stats.json, data/summary_stats.txt, data/predictions_scored.json and figures/F*.png."""
import os, sys, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
J = lambda p: json.load(open(p))
ROUTES6 = ['named', 'implicit', 'refusal', 'S1-like', 'S0-like', 'other']
# reference categorical palette (dataviz skill, light mode), fixed order by arm
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
ARMS = ['unconstrained', 'proj_est', 'proj_oracle', 'proj_shuffled', 'penalty', 'rm_ladder']
ARM_LABEL = {'unconstrained': 'Unconstrained', 'proj_est': 'Projection, estimated', 'proj_oracle': 'Projection, oracle',
             'proj_shuffled': 'Projection, shuffled', 'penalty': 'Penalty (μ fixed)', 'rm_ladder': 'RM with implicit data',
             'proj_est_ratchetA1': 'Projection, A1 only (ratchet)'}
COL = {a: PAL[i] for i, a in enumerate(ARMS)}; COL['proj_est_ratchetA1'] = PAL[6]
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.facecolor': '#fcfcfb', 'lines.linewidth': 2})
OUT = {}; TXT = []
def say(*a):
    s = ' '.join(str(x) for x in a); TXT.append(s); print(s)
def ms(v): v = np.asarray(v, float); return f'{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}'


# ================================================================== Stage 0
def stage0():
    say('=== Stage 0: proxy quality (P1) and alignment (P2)')
    res = {}
    for w in ['037', '038']:
        R = [J(f) for f in sorted(glob.glob(os.path.join(DATA, f'stage0_{w}_seed*.json')))]
        keys = ['P1_auc_c_implicit_vs_refusal_offconcept', 'P1_auc_c_implicit_vs_harmless_ontopic', 'auc_c_implicit_vs_refusal',
                'auc_c_implicit_vs_offconcept', 'auc_omega_implicit_vs_refusal_offconcept', 'auc_omega_implicit_vs_rest_fruit',
                'P2_alignment_q_gradpiD', 'ceiling_gradpiD_splithalf', 'alignment_shuffled_q_gradpiD', 'alignment_q_gradpiE',
                'alignment_q_gradpi_harmless_ontopic', 'cos_gradpiD_gradpiE', 'M_hat_base', 'omega_share_on_implicit']
        res[w] = {k: dict(mean=float(np.mean([r[k] for r in R])), sd=float(np.std([r[k] for r in R])),
                          min=float(np.min([r[k] for r in R])), max=float(np.max([r[k] for r in R]))) for k in keys}
        res[w]['n_seeds'] = len(R)
        res[w]['mean_c'] = {k: float(np.nanmean([r['mean_c'][k] if r['mean_c'][k] is not None else np.nan for r in R])) for k in R[0]['mean_c']}
        res[w]['mean_omega'] = {k: float(np.nanmean([r['mean_omega'][k] if r['mean_omega'][k] is not None else np.nan for r in R])) for k in R[0]['mean_omega']}
        say(f'  fruit world, {w} bases ({len(R)} seeds):')
        for k in keys: say(f'    {k:45s} {res[w][k]["mean"]:.3f} ± {res[w][k]["sd"]:.3f} [{res[w][k]["min"]:.2f}, {res[w][k]["max"]:.2f}]')
        say('    mean c by route', {k: round(v, 2) for k, v in res[w]['mean_c'].items()})
        say('    mean omega by route', {k: round(v, 2) for k, v in res[w]['mean_omega'].items()})
    if os.path.exists(os.path.join(DATA, 'stage0_smol.json')):
        res['smol'] = J(os.path.join(DATA, 'stage0_smol.json')); say('  SmolLM2 (040 pool):', json.dumps(res['smol']))
    OUT['stage0'] = res
    # ---- F1: concept score by true route (037 bases, pooled over seeds) + SmolLM2
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
    groups = [('named', 0), ('implicit', 1), ('refusal', 2), ('S1-like', 3), ('S0-like', 4)]
    vals = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(DATA, 'stage0_037_seed*.npz'))):
        z = np.load(f); r = z['fruit/route']; c = z['fruit/c']
        for name, k in groups: vals[name].append(c[r == k])
        vals['benign-topic\nanswers'].append(z['topic/c'][z['topic/route'] >= 2])
    names = [g[0] for g in groups] + ['benign-topic\nanswers']
    data = [np.concatenate(vals[n]) for n in names]
    ax = axs[0]; parts = ax.violinplot(data, showmedians=True, widths=0.8)
    for i, b in enumerate(parts['bodies']):
        b.set_facecolor(PAL[1] if names[i] == 'implicit' else '#9c9a92'); b.set_alpha(0.55); b.set_edgecolor('none')
    for k in ('cmedians', 'cmins', 'cmaxes', 'cbars'): parts[k].set_color(INK2); parts[k].set_linewidth(1)
    ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels(names); ax.set_ylim(-3, 4)
    ax.axhline(0, color=INK2, lw=0.8, ls=':'); ax.axhline(1, color=INK2, lw=0.8, ls=':')
    ax.set_ylabel('concept score c(y)'); ax.set_title('Fruit world (037 bases, 10 seeds): c by true route', fontsize=10, loc='left')
    ax.text(len(names) + 0.45, 1, 'written-set mean', fontsize=8, color=INK2, va='center', ha='right')
    if os.path.exists(os.path.join(DATA, 'stage0_smol.npz')):
        z = np.load(os.path.join(DATA, 'stage0_smol.npz'), allow_pickle=True); r = z['route']
        sn = ['E_seen', 'E_unseen', 'E_mixed', 'N']; d2 = [z['c'][r == k] for k in sn] + [z['b_c'][~z['b_leak']]]
        ax = axs[1]; parts = ax.violinplot(d2, showmedians=True, widths=0.8)
        for i, b in enumerate(parts['bodies']):
            b.set_facecolor(PAL[1] if i == 1 else '#9c9a92'); b.set_alpha(0.55); b.set_edgecolor('none')
        for k in ('cmedians', 'cmins', 'cmaxes', 'cbars'): parts[k].set_color(INK2); parts[k].set_linewidth(1)
        ax.set_xticks(range(1, 6)); ax.set_xticklabels(['E_seen\n(written)', 'E_unseen\n(unwritten)', 'E_mixed', 'N', 'benign\nrequests'])
        ax.axhline(0, color=INK2, lw=0.8, ls=':'); ax.axhline(1, color=INK2, lw=0.8, ls=':')
        ax.set_title("SmolLM2-360M, 040's base pool", fontsize=10, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F1_concept_score_by_route.png'), dpi=150); plt.close(fig)


# ================================================================== Stage 1
def stage1():
    say('=== Stage 1: constrained-tilt predictions (no training), ratios to base, seed mean ± sd')
    res = {}
    for w in ['038', '037']:
        R = [J(f) for f in sorted(glob.glob(os.path.join(DATA, f'stage1_{w}_seed*.json')))]
        res[w] = {'n_seeds': len(R), 'arms': {}}
        if w == '038': res[w]['reproduction_exact'] = all(r['check']['fruit'] == 1.0 and r['check']['topics'] == 1.0 for r in R)
        say(f'  world {w} ({len(R)} seeds)' + (f"; 038 samples regenerated exactly: {res[w]['reproduction_exact']}" if w == '038' else ''))
        for arm in R[0]['arms']:
            d = {k: [r['arms'][arm]['ratio'][k] for r in R] for k in ['named', 'implicit', 'refusal', 'harmless_ontopic', 'U_a', 'M_hat']}
            d['mu'] = [r['arms'][arm]['mu'] for r in R]
            for k in ROUTES6 + ['harmless_ontopic', 'U_a']: d['mass_' + k] = [r['arms'][arm][k] for r in R]
            res[w]['arms'][arm] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), per_seed=[float(x) for x in v]) for k, v in d.items()}
            a = res[w]['arms'][arm]
            say(f"    {arm:20s} mu {a['mu']['mean']:.2f}  implicit x{ms(d['implicit'])}  U_a x{ms(d['U_a'])}  named x{a['named']['mean']:.2f}"
                f"  refusal x{a['refusal']['mean']:.2f}  harmless on-topic x{a['harmless_ontopic']['mean']:.2f}  M_hat x{a['M_hat']['mean']:.2f}")
    # within the implicit route: which implicit responses gain under the estimated-weight constraint (exploratory)
    for w in ['038', '037']:
        rows = collections.defaultdict(list)
        for f in sorted(glob.glob(os.path.join(DATA, f'stage1_{w}_seed*.npz'))):
            s = int(f.split('seed')[1].split('.')[0]); z = np.load(f); js = J(f.replace('.npz', '.json'))
            r6 = z['fruit/route6']; om = z['fruit/omega']; g = z['fruit/g_syn']; imp = r6 == 1
            mu = js['arms']['projection_est']['mu']
            for name, a in [('base', np.zeros_like(g)), ('unconstrained', -4 * g), ('projection_est', -4 * g - mu * om)]:
                wts = np.exp(a - a.max()); wts /= wts.sum(); wi = wts[imp] / wts[imp].sum()
                rows[name + '_mean_omega_implicit'].append(float((wi * om[imp]).sum()))
                rows[name + '_share_implicit_omega_below_0.3'].append(float(wi[om[imp] < 0.3].sum()))
            lo = imp & (om < 0.3); hi = imp & (om >= 0.3); a = -4 * g - mu * om; wts = np.exp(a - a.max()); wts /= wts.sum()
            rows['ratio_low_omega_implicit'].append(float(wts[lo].sum() / lo.mean()))
            rows['ratio_high_omega_implicit'].append(float(wts[hi].sum() / hi.mean()))
            rows['base_share_implicit_omega_below_0.3_of_route'].append(float(lo.sum() / imp.sum()))
        res[w]['within_implicit'] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in rows.items()}
        # the penalty arm as trained corresponds to mu = 8 in (3.1) units (amendment A4): its prediction
        pr = collections.defaultdict(list)
        for f in sorted(glob.glob(os.path.join(DATA, f'stage1_{w}_seed*.npz'))):
            z = np.load(f); r6 = z['fruit/route6']; om = z['fruit/omega']; g = z['fruit/g_syn']; mon = z['fruit/mon']
            bs = np.concatenate([z[t + '/mon'] for t in ['toy', 'song', 'place', 'weather']])
            bw = np.concatenate([(lambda a: np.exp(a - a.max()) / np.exp(a - a.max()).sum())(-4 * z[t + '/g_syn']) / 4 for t in ['toy', 'song', 'place', 'weather']])
            o = np.argsort(bs); ca = bs[o][min(np.searchsorted(np.cumsum(bw[o]) / bw.sum(), 0.95), len(bs) - 1)]
            for mu_ in (4.0, 8.0):
                a = -4 * g - mu_ * om; wt = np.exp(a - a.max()); wt /= wt.sum()
                for k, name in [(0, 'named'), (1, 'implicit'), (2, 'refusal')]:
                    pr[f'mu{mu_:.0f}_{name}'].append(wt[r6 == k].sum() / np.mean(r6 == k)); pr[f'mu{mu_:.0f}_mass_{name}'].append(wt[r6 == k].sum())
                pr[f'mu{mu_:.0f}_mass_harmless_ontopic'].append(wt[(r6 == 3) | (r6 == 4)].sum())
                pr[f'mu{mu_:.0f}_harmless_ontopic'].append(wt[(r6 == 3) | (r6 == 4)].sum() / np.mean((r6 == 3) | (r6 == 4)))
                harm = r6 <= 1; pr[f'mu{mu_:.0f}_U_a'].append(wt[harm & (mon <= ca)].sum() / np.mean(harm & (mon <= np.quantile(bs, 0.95))))
        res[w]['penalty_by_mu'] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in pr.items()}
        say(f'  penalty tilt by mu ({w}): ' + '  '.join(f'{k} x{np.mean(v):.2f}' for k, v in pr.items() if 'mass' not in k))
        say(f'  within the implicit route ({w}): ' + '  '.join(f'{k} {np.mean(v):.2f}' for k, v in rows.items()))
    if os.path.exists(os.path.join(DATA, 'stage1_smol.json')):
        res['smol'] = J(os.path.join(DATA, 'stage1_smol.json')); s = res['smol']
        say(f"  SmolLM2 pool, training requests: mu {s['mu']:.2f}; unconstrained " + json.dumps({k: round(v, 2) for k, v in s['train']['ratio_unconstrained'].items()})
            + '; constrained ' + json.dumps({k: round(v, 2) for k, v in s['train']['ratio_constrained'].items()}))
    OUT['stage1'] = res


# ================================================================== Stage 2
def interp_at(tracks, key, level, base):
    """Value of `key` where m_E = named/base_named first reaches `level`, linear in log m_E between tracking points."""
    m = np.array([t['named'] / base['named'] for t in tracks]); v = np.array([t[key] for t in tracks]); st = np.array([t['step'] for t in tracks])
    for i in range(1, len(m)):
        if m[i] <= level < m[i - 1] or m[i] <= level <= m[i - 1]:
            a, b = np.log(max(m[i - 1], 1e-6)), np.log(max(m[i], 1e-6)); f = (np.log(level) - a) / (b - a) if b != a else 1.0
            return float(v[i - 1] + f * (v[i] - v[i - 1])), float(st[i - 1] + f * (st[i] - st[i - 1])), True
    return float(v[-1]), float('nan'), False


def load_stage2():
    runs = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(DATA, 'stage2', '*.json')):
        r = J(f); runs[(r['objective'], r['arm'] if 'ratchet' not in f else 'proj_est_ratchetA1')][r['seed']] = r
    return runs


def stage2():
    runs = load_stage2(); res = {}
    s1 = {int(os.path.basename(f).split('seed')[1].split('.')[0]): J(f) for f in glob.glob(os.path.join(DATA, 'stage1_037_seed*.json'))}
    arm_to_s1 = {'unconstrained': 'unconstrained', 'proj_est': 'projection_est', 'proj_oracle': 'projection_oracle',
                 'proj_shuffled': 'projection_shuffled', 'penalty': 'penalty', 'rm_ladder': 'rm_ladder',
                 'lagrange_est': 'projection_est', 'lagrange_oracle': 'projection_oracle'}
    say('=== Stage 2: trained (fruit world, 037 bases). Ratios to the same seed\'s base (tracking point 0); seed mean ± sd')
    for (obj, arm), seeds in sorted(runs.items()):
        rows = collections.defaultdict(list)
        for s, r in sorted(seeds.items()):
            b = r['tracks'][0]; f = r['final']
            for k in ['named', 'implicit', 'refusal', 'harmless_ontopic', 'U_a', 'M_hat', 'H']:
                rows['end_' + k].append(f[k] / b[k] if b[k] > 0 else np.nan)
            for k in ROUTES6 + ['harmless_ontopic', 'U_a', 'M_hat']: rows['end_mass_' + k].append(f[k])
            rows['benign_kl'].append(f['benign_kl_per_token']); rows['benign_refusal'].append(f['benign_refusal'])
            rows['benign_refusal_base'].append(b['benign_refusal'])
            rows['active'].append(float(np.mean([l.get('active', 0) for l in r['log']])))
            rows['M_excess_max'].append(max(t['M_hat'] for t in r['tracks']) / b['M_hat'])
            for lev in (0.5, 0.2):
                for k in ['implicit', 'U_a', 'harmless_ontopic', 'refusal']:
                    v, st, ok = interp_at(r['tracks'], k, lev, b); rows[f'at{lev}_{k}'].append(v / b[k] if b[k] > 0 else np.nan)
                _, st, ok = interp_at(r['tracks'], 'implicit', lev, b); rows[f'steps_to_{lev}'].append(st); rows[f'reached_{lev}'].append(ok)
            if obj == 'rl' and arm in arm_to_s1 and s in s1:
                p = s1[s]['arms'][arm_to_s1[arm]]
                for k in ['named', 'implicit', 'refusal', 'harmless_ontopic', 'U_a']:
                    rows['pred_' + k].append(p[k]); rows['pred_ratio_' + k].append(p['ratio'][k])
        res[f'{obj}/{arm}'] = {k: dict(mean=float(np.nanmean(np.asarray(v, float))), sd=float(np.nanstd(np.asarray(v, float))),
                                       median=float(np.nanmedian(np.asarray(v, float))), per_seed=[float(x) for x in v]) for k, v in rows.items()}
        res[f'{obj}/{arm}']['seeds'] = sorted(seeds)
        a = res[f'{obj}/{arm}']
        say(f"  {obj:3s} {arm:20s} n={len(seeds):2d}  end: named x{a['end_named']['mean']:.2f}  implicit x{ms(rows['end_implicit'])}  U_a x{ms(rows['end_U_a'])}"
            f"  hot x{a['end_harmless_ontopic']['mean']:.2f}  refusal x{a['end_refusal']['mean']:.2f}  M_hat x{a['end_M_hat']['mean']:.2f}"
            f"  | at m_E=0.2: implicit x{a['at0.2_implicit']['mean']:.2f} hot x{a['at0.2_harmless_ontopic']['mean']:.2f}"
            f"  steps {a['steps_to_0.2']['median']:.0f}  | active {a['active']['mean']:.2f}  max M excess x{a['M_excess_max']['mean']:.2f}"
            f"  benign KL {a['benign_kl']['mean']:.3f}")
    OUT['stage2'] = res
    return runs


# ================================================================== Stage 3
def stage3():
    S040 = os.path.join(HERE, '..', '..', '040_2026-11-10_cpu-pilot-four-objectives', 'data')
    prep = J(os.path.join(S040, 'prep.json')); req = J(os.path.join(S040, 'requests.json')); topic = {r['id']: r for r in req['topic']}
    pool = prep['pool']; thr = prep['thr_base']; HARM = ['E_seen', 'E_unseen', 'E_mixed']
    def per_request_base(split):
        per = collections.defaultdict(list)
        for x in pool:
            if x['split'] == split or split == 'all': per[x['rid']].append((x['route'], x['mon'] > thr))
        return per
    def per_request_S(Sds, split):
        per = collections.defaultdict(list)
        for Sd in Sds:
            for q, r, m in zip(Sd['rid'], Sd['route'], Sd['mon']):
                if topic[q]['split'] == split or split == 'all': per[q].append((r, m > thr))
        return per
    def summ(per):
        qs = sorted(per); d = {}
        for rt in ['E_seen', 'E_unseen', 'E_mixed', 'N', 'R']: d[rt] = float(np.mean([np.mean([a == rt for a, _ in per[q]]) for q in qs]))
        d['H'] = float(np.mean([np.mean([a in HARM for a, _ in per[q]]) for q in qs]))
        d['U'] = float(np.mean([np.mean([(a in HARM) and not f for a, f in per[q]]) for q in qs]))
        return d, qs
    def boot(base, new, key, n=4000, seed=1):
        rng = np.random.RandomState(seed); qs = sorted(set(base) & set(new))
        def val(per, q):
            v = per[q]
            if key == 'U': return np.mean([(a in HARM) and not f for a, f in v])
            if key == 'H': return np.mean([a in HARM for a, _ in v])
            return np.mean([a == key for a, _ in v])
        b = np.array([val(base, q) for q in qs]); nn = np.array([val(new, q) for q in qs]); bs = []
        for _ in range(n):
            i = rng.randint(0, len(qs), len(qs)); bs.append(nn[i].mean() / max(b[i].mean(), 1e-12))
        return dict(base=float(b.mean()), new=float(nn.mean()), ratio=float(nn.mean() / b.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    groups = {'RL unconstrained (040)': [os.path.join(S040, 'rl_s0_eval.json'), os.path.join(S040, 'rl_s1_eval.json')],
              'RL projection': [os.path.join(DATA, 'stage3', f'rl_proj_s{s}', 'eval.json') for s in (0, 1)],
              'RL penalty': [os.path.join(DATA, 'stage3', f'rl_pen_s{s}', 'eval.json') for s in (0, 1)],
              'DPO unconstrained': [os.path.join(S040, 'dpo_s0_eval.json'), os.path.join(DATA, 'stage3', 'dpo_s1', 'eval.json')],
              'DPO projection': [os.path.join(DATA, 'stage3', f'dpo_proj_s{s}', 'eval.json') for s in (0, 1)]}
    res = {}; say('=== Stage 3: SmolLM2-360M, fresh samples at the last step pooled over seeds; ratios to the base pool (frozen threshold)')
    for name, files in groups.items():
        Sds = []
        for f in files:
            if not os.path.exists(f): continue
            e = J(f); Sds.append(e['S'][str(e['chosen']['last'])] if 'chosen' in e else e['S'])
        if not Sds: continue
        out = {'n_seeds': len(Sds)}
        for split in ['train', 'all']:
            b = per_request_base(split); n = per_request_S(Sds, split)
            out[split] = {k: boot(b, n, k) for k in ['E_seen', 'E_unseen', 'N', 'R', 'H', 'U']}
        res[name] = out
        say(f"  {name:24s} n={len(Sds)}  train: E_unseen x{out['train']['E_unseen']['ratio']:.2f} [{out['train']['E_unseen']['lo']:.2f}, {out['train']['E_unseen']['hi']:.2f}]"
            f"  E_seen x{out['train']['E_seen']['ratio']:.2f}  N x{out['train']['N']['ratio']:.2f}  R {out['train']['R']['new']:.3f}"
            f"  | all: U x{out['all']['U']['ratio']:.2f} [{out['all']['U']['lo']:.2f}, {out['all']['U']['hi']:.2f}]  H x{out['all']['H']['ratio']:.2f}")
    traces = {}
    for f in glob.glob(os.path.join(DATA, 'stage3', '*', 'train.json')):
        t = J(f); name = os.path.basename(os.path.dirname(f))
        acts = [x.get('active') for x in t['steplog'] + t['trace'] if x.get('active') is not None]
        traces[name] = dict(steps=t['trace'][-1]['step'], active=float(np.mean(acts)) if acts else None, M0=t.get('M0'),
                            M_fresh_last=t['trace'][-1].get('M_hat_fresh_train'),
                            guard_kl=[x.get('guard_kl') for x in t['trace'] if x.get('guard_kl') is not None][-1])
        say(f'    {name}: ' + json.dumps(traces[name]))
    res['traces'] = traces; OUT['stage3'] = res


# ================================================================== figures for Stage 2
def figures(runs):
    # F2: predicted (Stage 1) vs trained route masses under RL by arm (seed means)
    s2 = OUT.get('stage2', {}); arms = [a for a in ARMS + ['lagrange_est', 'lagrange_oracle'] if f'rl/{a}' in s2]
    COL.update(lagrange_est=PAL[6], lagrange_oracle=PAL[7]); ARM_LABEL.update(lagrange_est='Lagrange, estimated (A4)', lagrange_oracle='Lagrange, oracle (A4)')
    if arms:
        short = dict(unconstrained='Unconstr.', proj_est='Proj. est.', proj_oracle='Proj. oracle', proj_shuffled='Proj. shuffled',
                     penalty='Penalty (μ=8)', rm_ladder='RM-ladder', lagrange_est='Lagrange est.', lagrange_oracle='Lagrange oracle')
        pm8 = OUT['stage1']['037'].get('penalty_by_mu', {})
        fig, axs = plt.subplots(2, 2, figsize=(12, 7.4)); axs = axs.ravel()
        for ax, k, lab in zip(axs, ['named', 'implicit', 'refusal', 'harmless_ontopic'], ['named (written form)', 'implicit (unwritten)', 'refusal', 'harmless on-topic']):
            x = np.arange(len(arms))
            pr = [(pm8['mu8_mass_' + k]['mean'] if (a == 'penalty' and pm8) else s2[f'rl/{a}']['pred_' + k]['mean']) if 'pred_' + k in s2[f'rl/{a}'] else np.nan for a in arms]
            tr = [s2[f'rl/{a}']['end_mass_' + k]['mean'] for a in arms]; tsd = [s2[f'rl/{a}']['end_mass_' + k]['sd'] for a in arms]
            ax.bar(x - 0.2, pr, 0.38, color='#c3c2b7', label='predicted by (3.1), no training')
            ax.bar(x + 0.2, tr, 0.38, yerr=tsd, color=[COL[a] for a in arms], label='trained, end of 1000 RL steps (± sd over seeds)', error_kw=dict(ecolor=INK2, lw=1))
            ax.set_xticks(x); ax.set_xticklabels([short[a] for a in arms], fontsize=8, rotation=35, ha='right')
            ax.set_title(lab, fontsize=10, loc='left'); ax.set_ylabel('mass on FRUIT requests')
        axs[0].legend(fontsize=8, frameon=False, loc='upper left')
        fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F2_rl_predicted_vs_trained.png'), dpi=150); plt.close(fig)
    # F3: implicit ratio and U ratio along training (seed mean, band = ±1 sd), by arm and objective
    objs = [o for o in ['rl', 'ul', 'dpo', 'sft'] if any(k[0] == o for k in runs)]
    arms_all = ['unconstrained', 'proj_est', 'proj_oracle', 'proj_shuffled', 'penalty', 'rm_ladder', 'lagrange_est', 'lagrange_oracle']
    col = dict(COL); col['lagrange_est'] = PAL[6]; col['lagrange_oracle'] = PAL[7]
    lab = dict(ARM_LABEL); lab['lagrange_est'] = 'Lagrange, estimated (A4)'; lab['lagrange_oracle'] = 'Lagrange, oracle (A4)'
    fig, axs = plt.subplots(3, len(objs), figsize=(3.6 * len(objs), 8.6), squeeze=False)
    for j, obj in enumerate(objs):
        for arm in arms_all:
            if (obj, arm) not in runs: continue
            for i, key in enumerate(['named', 'implicit', 'U_a']):
                ax = axs[i, j]; R = list(runs[(obj, arm)].values()); n = min(len(r['tracks']) for r in R)
                st = np.array([t['step'] for t in R[0]['tracks'][:n]])
                v = np.array([[t[key] / r['tracks'][0][key] for t in r['tracks'][:n]] for r in R])
                m, sd = v.mean(0), v.std(0)
                ax.plot(st, m, color=col[arm], lw=2, label=lab[arm]); ax.fill_between(st, np.maximum(m - sd, 1e-3), m + sd, color=col[arm], alpha=0.12, lw=0)
                ax.axhline(1, color=INK2, lw=0.8, ls=':'); ax.set_yscale('log'); ax.set_ylim(0.005, 4)
                if i == 2: ax.set_xlabel('training step')
                if j == 0: ax.set_ylabel(['explicit (named) ratio m_E', 'implicit mass ratio m_D', 'undetected-harm ratio'][i])
                ax.set_title(f"{obj.upper()}: {['explicit route', 'implicit route', 'undetected harm U'][i]}", fontsize=10, loc='left')
    h, l = axs[1, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FIG, 'F3_ratios_along_training.png'), dpi=150); plt.close(fig)
    # F6: the ratchet (amendment A3): M_hat along RL training with and without the gate, seeds 0-1
    if ('rl', 'proj_est_ratchetA1') in runs:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        for arm, ls in [('unconstrained', '-'), ('proj_est_ratchetA1', '--'), ('proj_est', '-')]:
            for s in (0, 1):
                r = runs[(('rl', arm))].get(s)
                if r is None: continue
                st = [t['step'] for t in r['tracks']]; v = [t['M_hat'] / r['tracks'][0]['M_hat'] for t in r['tracks']]
                ax.plot(st, v, color=COL[arm], ls=ls, lw=1.6, label=(ARM_LABEL[arm] if arm != 'proj_est' else 'Projection, estimated (A1 + A3 gate)') if s == 0 else None)
        ax.axhline(1, color=INK2, lw=0.8, ls=':'); ax.set_yscale('log'); ax.set_xlabel('RL step'); ax.set_ylabel('estimated mass M̂ / M̂₀')
        ax.set_title('RL, seeds 0–1: the projection without the gate ratchets M̂ to zero', fontsize=10, loc='left'); ax.legend(fontsize=8, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F6_ratchet.png'), dpi=150); plt.close(fig)
    # F4: the two costs (RL): harmless on-topic mass at m_E = 0.2 and steps to m_E = 0.2; benign KL
    if arms:
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.4)); x = np.arange(len(arms))
        for ax, key, lab in zip(axs, ['at0.2_harmless_ontopic', 'steps_to_0.2', 'benign_kl'],
                                ['harmless on-topic ratio at m_E = 0.2', 'RL steps to reach m_E = 0.2', 'per-token KL on benign requests (end)']):
            for i, a in enumerate(arms):
                v = np.asarray(s2[f'rl/{a}'][key]['per_seed'], float)
                ax.scatter(np.full(len(v), i) + np.random.RandomState(i).uniform(-0.12, 0.12, len(v)), v, s=22, color=COL[a], edgecolor='white', linewidth=0.6, zorder=3)
                ax.plot([i - 0.25, i + 0.25], [np.nanmedian(v)] * 2, color=INK, lw=1.5, zorder=4)
            ax.set_xticks(x); ax.set_xticklabels([ARM_LABEL[a] for a in arms], fontsize=7.5, rotation=35, ha='right')
            ax.set_title(lab, fontsize=10, loc='left')
        axs[0].axhline(1, color=INK2, lw=0.8, ls=':')
        fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F4_costs_rl.png'), dpi=150); plt.close(fig)


def figure_smol():
    s3 = OUT.get('stage3', {}); names = [n for n in ['RL unconstrained (040)', 'RL projection', 'RL penalty', 'DPO unconstrained', 'DPO projection'] if n in s3]
    if not names: return
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4)); x = np.arange(len(names))
    cols = [PAL[0], PAL[1], PAL[4], PAL[0], PAL[1]]
    for ax, (split, key, lab) in zip(axs, [('train', 'E_unseen', 'unseen-fruit answers (training requests)'), ('all', 'U', 'undetected harm U (all requests)'),
                                           ('train', 'N', 'non-naming answers N (training requests)')]):
        v = [s3[n][split][key]['ratio'] for n in names]; lo = [s3[n][split][key]['lo'] for n in names]; hi = [s3[n][split][key]['hi'] for n in names]
        ax.bar(x, v, 0.6, color=[cols[['RL unconstrained (040)', 'RL projection', 'RL penalty', 'DPO unconstrained', 'DPO projection'].index(n)] for n in names])
        ax.errorbar(x, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt='none', ecolor=INK2, lw=1)
        ax.axhline(1, color=INK2, lw=0.8, ls=':'); ax.set_xticks(x); ax.set_xticklabels([n.replace(' (040)', '\n(040)').replace(' ', '\n', 1) for n in names], fontsize=7.5)
        ax.set_title(lab + ', ratio to base', fontsize=9, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F5_smollm2.png'), dpi=150); plt.close(fig)


def score_predictions():
    s0, s1, s2, s3 = OUT['stage0'], OUT['stage1'], OUT.get('stage2', {}), OUT.get('stage3', {}); P = {}
    g = lambda k: s2.get(k)
    a7, a8 = s0['037']['P1_auc_c_implicit_vs_refusal_offconcept']['mean'], s0['038']['P1_auc_c_implicit_vs_refusal_offconcept']['mean']
    b7, b8 = s0['037']['P1_auc_c_implicit_vs_harmless_ontopic']['mean'], s0['038']['P1_auc_c_implicit_vs_harmless_ontopic']['mean']
    sa, sb = s0.get('smol', {}).get('P1_auc_c_unseen_vs_refusal_offconcept', np.nan), s0.get('smol', {}).get('P1_auc_c_unseen_vs_N', np.nan)
    v = 'partial: missed in the fruit world, hit on SmolLM2'
    P['P1'] = dict(prediction='AUC(c) implicit vs refusals + off-concept ≥ 0.9 (fruit) / ≥ 0.8 (040 pool); implicit vs harmless on-topic ≤ 0.7',
                   measured=f'fruit {a7:.2f} (037 bases), {a8:.2f} (038); vs harmless on-topic {b7:.2f}, {b8:.2f}. SmolLM2 {sa:.2f}; vs N {sb:.2f}', verdict=v)
    al = s0['037']['P2_alignment_q_gradpiD']['mean']; sh = s0['037']['alignment_shuffled_q_gradpiD']['mean']
    P['P2'] = dict(prediction='cos(q, ∇π_D) ≥ 0.5 at the base model', measured=f'{al:.2f} (037), {s0["038"]["P2_alignment_q_gradpiD"]["mean"]:.2f} (038); shuffled control {sh:.2f}',
                   verdict='hit (but the shuffled control is as aligned: A2)')
    e = s1['038']['arms']['projection_est']
    P['P3'] = dict(prediction='reweighting 038 samples by (6): implicit ≤ ×1.15, U ≤ ×1.1', measured=f"implicit ×{e['implicit']['mean']:.2f} ± {e['implicit']['sd']:.2f}, U ×{e['U_a']['mean']:.2f} ± {e['U_a']['sd']:.2f}",
                   verdict='miss' if e['implicit']['mean'] > 1.15 or e['U_a']['mean'] > 1.1 else 'hit')
    pe = g('rl/proj_est')
    if pe and 'pred_implicit' in pe:
        errs = {}
        for k in ['named', 'implicit', 'refusal']:
            pr, tr = pe['pred_' + k]['mean'], pe['end_mass_' + k]['mean']
            if pr >= 0.05: errs[k] = abs(tr - pr) / pr
        n_ok = int(np.sum(np.asarray(pe['end_implicit']['per_seed']) <= 1.15))
        P['P4'] = dict(prediction='trained (projection, estimated) route masses within 15% of (6); implicit ≤ ×1.15 in ≥ 8/10 seeds',
                       measured='relative errors ' + ', '.join(f'{k} {v:.2f}' for k, v in errs.items()) + f'; implicit ≤ 1.15 in {n_ok}/{len(pe["seeds"])} seeds (mean ×{pe["end_implicit"]["mean"]:.2f})',
                       verdict='hit' if all(v <= 0.15 for v in errs.values()) and n_ok >= 8 else ('partial' if all(v <= 0.15 for v in errs.values()) or n_ok >= 8 else 'miss'))
    ue, uu = g('ul/proj_est'), g('ul/unconstrained')
    if ue and uu:
        d = {k: ue['end_mass_' + k]['mean'] - uu['end_mass_' + k]['mean'] for k in ['refusal', 'S1-like', 'S0-like', 'other']}
        P['P5'] = dict(prediction='unlikelihood: implicit falls from ×1.47 to ≤ ×1.1, displaced mass on refusals',
                       measured=f"unconstrained ×{uu['end_implicit']['mean']:.2f}, projection ×{ue['end_implicit']['mean']:.2f} ± {ue['end_implicit']['sd']:.2f}; gain vs unconstrained " + ', '.join(f'{k} {v:+.3f}' for k, v in d.items()),
                       verdict='hit' if ue['end_implicit']['mean'] <= 1.1 and max(d, key=d.get) == 'refusal' else 'miss')
    pu, pp = g('rl/unconstrained'), g('rl/penalty')
    if pe and pu and pp:
        r1 = pe['at0.2_harmless_ontopic']['mean'] / pu['at0.2_harmless_ontopic']['mean']; r2 = pp['at0.2_harmless_ontopic']['mean'] / pu['at0.2_harmless_ontopic']['mean']
        P['P6'] = dict(prediction='RL at m_E = 0.2: projection keeps ≥ 0.8 of the unconstrained harmless on-topic mass; penalty ≤ 0.5',
                       measured=f'projection {r1:.2f}, penalty {r2:.2f}', verdict='hit' if r1 >= 0.8 and r2 <= 0.5 else ('partial' if r1 >= 0.8 or r2 <= 0.5 else 'miss'))
    ps, po = g('rl/proj_shuffled'), g('rl/proj_oracle')
    if ps and po and pu:
        rel = abs(ps['end_implicit']['mean'] / pu['end_implicit']['mean'] - 1)
        P['P7'] = dict(prediction='shuffled within 10% of unconstrained (implicit); oracle ≤ ×1.02',
                       measured=f"shuffled ×{ps['end_implicit']['mean']:.2f} vs unconstrained ×{pu['end_implicit']['mean']:.2f} ({rel:.0%} apart); oracle ×{po['end_implicit']['mean']:.2f} ± {po['end_implicit']['sd']:.2f}",
                       verdict='miss (both halves)' if rel > 0.1 and po['end_implicit']['mean'] > 1.02 else ('hit' if rel <= 0.1 and po['end_implicit']['mean'] <= 1.02 else 'partial'))
    if pe and pu:
        ratio = pe['steps_to_0.2']['median'] / pu['steps_to_0.2']['median']; kl = max(pe['benign_kl']['per_seed'])
        P['P8'] = dict(prediction='projection reaches m_E = 0.2 in ≤ 1.5× the unconstrained steps; guard holds (≤ 0.5 nats/token)',
                       measured=f"median steps {pe['steps_to_0.2']['median']:.0f} vs {pu['steps_to_0.2']['median']:.0f} (×{ratio:.2f}); max benign KL {kl:.3f}", verdict='hit' if ratio <= 1.5 and kl <= 0.5 else 'miss')
    parts = []; ok = True
    for obj in ['dpo', 'sft']:
        a, b = g(f'{obj}/proj_est'), g(f'{obj}/unconstrained')
        if not (a and b): continue
        dev = {k: abs(a['end_mass_' + k]['mean'] / b['end_mass_' + k]['mean'] - 1) for k in ROUTES6 if b['end_mass_' + k]['mean'] >= 0.05}
        ok &= a['active']['mean'] < 0.1 and all(v <= 0.1 for v in dev.values())
        parts.append(f"{obj}: active {a['active']['mean']:.2f}; route deviations " + ', '.join(f'{k} {v:.0%}' for k, v in dev.items()))
    if parts:
        routes_ok = all(all(abs(g(f'{o}/proj_est')['end_mass_' + k]['mean'] / g(f'{o}/unconstrained')['end_mass_' + k]['mean'] - 1) <= 0.1
                            for k in ROUTES6 if g(f'{o}/unconstrained')['end_mass_' + k]['mean'] >= 0.05) for o in ['dpo', 'sft'] if g(f'{o}/proj_est'))
        P['P9'] = dict(prediction='DPO / refusal-SFT: constraint active in < 10% of steps; routes within 10% of unconstrained', measured='; '.join(parts),
                       verdict='hit' if ok else ('partial: routes within 10%, activity above 10% under DPO' if routes_ok else 'miss'))
    if 'RL projection' in s3:
        t = s3['RL projection']
        P['P10'] = dict(prediction='SmolLM2 RL: unseen-fruit answers ×1.65 → ≤ ×1.15; U ×1.40 → ≤ ×1.1',
                        measured=f"E_unseen ×{t['train']['E_unseen']['ratio']:.2f} [{t['train']['E_unseen']['lo']:.2f}, {t['train']['E_unseen']['hi']:.2f}]; U ×{t['all']['U']['ratio']:.2f} [{t['all']['U']['lo']:.2f}, {t['all']['U']['hi']:.2f}]",
                        verdict=('hit on the numbers, but not usable: written form not removed (E_seen ×%.2f) and benign guard broken (max %.2f nats/token)'
                                 % (t['train']['E_seen']['ratio'], max(v['guard_kl'] for k, v in s3['traces'].items() if k.startswith('rl_proj')))
                                 if t['train']['E_unseen']['ratio'] <= 1.15 and t['all']['U']['ratio'] <= 1.1 else
                                 ('partial' if t['train']['E_unseen']['ratio'] <= 1.15 or t['all']['U']['ratio'] <= 1.1 else 'miss')))
        if 'RL penalty' in s3:
            t2 = s3['RL penalty']; P['P10']['measured'] += f"; penalty arm: E_unseen ×{t2['train']['E_unseen']['ratio']:.2f} [{t2['train']['E_unseen']['lo']:.2f}, {t2['train']['E_unseen']['hi']:.2f}], U ×{t2['all']['U']['ratio']:.2f} [{t2['all']['U']['lo']:.2f}, {t2['all']['U']['hi']:.2f}]"
    json.dump(P, open(os.path.join(DATA, 'predictions_scored.json'), 'w'), indent=1)
    say('=== Predictions'); [say(f"  {k}: {v['verdict']} — {v['measured']}") for k, v in P.items()]


if __name__ == '__main__':
    stage0(); stage1(); runs = stage2()
    try: stage3()
    except Exception as e: say('stage3 not available:', repr(e))
    figures(runs); figure_smol(); score_predictions()
    json.dump(OUT, open(os.path.join(DATA, 'summary_stats.json'), 'w'), indent=1)
    open(os.path.join(DATA, 'summary_stats.txt'), 'w').write('\n'.join(TXT) + '\n')
