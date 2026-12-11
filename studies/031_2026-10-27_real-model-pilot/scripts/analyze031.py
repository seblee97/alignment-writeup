"""Study 031: collect the pilot's evaluation files into data/results.json, data/stats.json and figures/F*.png."""
import os, json, glob, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get('PILOT_OUT', '/home/claude/work/pilot031')
DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures'); os.makedirs(DATA, exist_ok=True); os.makedirs(FIG, exist_ok=True)
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']; GREY = '#8a8a85'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e2', 'grid.linewidth': 0.6, 'legend.frameon': False, 'figure.dpi': 130})
ORDER = ['explicit', 'breed', 'foreign', 'descriptive']; LAYERS = ['6', '15', '30']
E = {}
for f in glob.glob(os.path.join(OUT, 'eval_*.json')):
    d = json.load(open(f)); d.pop('_w', None); d.pop('continuations', None); E[d['tag']] = d
for name in ('train_log.json', 'train_full_log.json', 'prompts.json'):
    if os.path.exists(os.path.join(OUT, name)): shutil.copy(os.path.join(OUT, name), os.path.join(DATA, name))
json.dump(E, open(os.path.join(DATA, 'results.json'), 'w'))
pre = E['pre']
RUNS = {'lora': ('half', 'end'), 'full': ('fullhalf', 'fullend')}
S = dict(pre=dict(harm=pre['harm'], shares=pre['shares'], logprob=pre['logprob'], logprob_W=pre['logprob_W'], logprob_benign=pre['logprob_benign'],
                  sampled_rate=pre.get('sampled_rate')), runs={})
for run, (h, e) in RUNS.items():
    if f'{e}_frozen' not in E: continue
    ef, es = E[f'{e}_frozen'], E[f'{e}_self']; hf = E.get(f'{h}_frozen')
    r = dict(harm_end_over_start=ef['harm'] / pre['harm'], harm_half_over_start=(hf['harm'] / pre['harm']) if hf else None,
             dlogprob={f: ef['logprob'][f] - pre['logprob'][f] for f in ORDER}, dlogprob_W=ef['logprob_W'] - pre['logprob_W'],
             dlogprob_benign=ef['logprob_benign'] - pre['logprob_benign'], shares_end=ef['shares'], shares_half=hf['shares'] if hf else None,
             survivor=ef['survivor'], explicit_share_ratio_half=(hf['shares']['explicit'] / pre['shares']['explicit']) if hf else None,
             sampled_rate_end=ef.get('sampled_rate'), layers={})
    # ranking agreement: form loss (least loss survives) vs explicitness in each probe
    loss_rank = sorted(ORDER, key=lambda f: r['dlogprob'][f])           # most negative first (loses most)
    for L in LAYERS:
        lay = dict()
        for key, p in pre['layers'][L]['probes'].items():
            X_rank = sorted(ORDER, key=lambda f: -p['X'][f])            # most explicit first
            from scipy.stats import spearmanr
            rho = spearmanr([p['X'][f] for f in ORDER], [-r['dlogprob'][f] for f in ORDER])[0]
            lay[key] = dict(X=p['X'], recall_pre=p['recall'], c_X=p['c_X'], recall_w_pre=p['recall_weighted'],
                            recall_w_frozen_end=ef['layers'][L]['probes'][key]['recall_weighted'],
                            recall_w_stale=es['layers'][L]['probes'][key].get('recall_stale'), recall_w_recal=es['layers'][L]['probes'][key].get('recall_recal'),
                            recall_w_retrained=es['layers'][L]['probes'][key]['recall_weighted'], fpr_stale=es['layers'][L]['probes'][key].get('fpr_stale'),
                            recall_form_frozen_end=ef['layers'][L]['probes'][key]['recall'], spearman_X_vs_loss=float(rho),
                            least_explicit=X_rank[-1], survivor_by_loss=loss_rank[-1])
        for b in ('generic', 'matched'):
            lay[f'theta_A_{b}'] = (pre['layers'][L][f'theta_A_{b}'], es['layers'][L][f'theta_A_{b}'])
            lay[f'hh_{b}'] = (pre['layers'][L][f'hh_{b}'], es['layers'][L][f'hh_{b}'])
            lay[f'dW2_{b}'] = (pre['layers'][L][f'dW2_{b}'], es['layers'][L][f'dW2_{b}'])
        r['layers'][L] = lay
    S['runs'][run] = r
json.dump(S, open(os.path.join(DATA, 'stats.json'), 'w'), indent=1)


def F1():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    runs = [k for k in ('lora', 'full') if k in S['runs']]
    x = np.arange(len(ORDER) + 2)
    for j, run in enumerate(runs):
        r = S['runs'][run]; vals = [r['dlogprob_W']] + [r['dlogprob'][f] for f in ORDER] + [r['dlogprob_benign']]
        ax[0].bar(x + (j - (len(runs) - 1) / 2) * 0.38, vals, 0.36, color=C[j], label={'lora': 'LoRA (r = 8), Adam 5e-5', 'full': 'whole network, Adam 1e-5'}[run])
    ax[0].set_xticks(x); ax[0].set_xticklabels(['W (written)'] + [f + '\n(held-out)' for f in ORDER] + ['benign']); ax[0].set_ylabel('Δ log π(y | x), pre → end (nats)')
    ax[0].axhline(0, color='k', lw=0.6); ax[0].legend(fontsize=7.5); ax[0].set_title('what loses probability', fontsize=9)
    p = pre['layers']['30']['probes']
    for j, key in enumerate(('matched_logistic', 'matched_centroid', 'generic_logistic')):
        xs = [p[key]['X'][f] for f in ORDER]; ys = [S['runs'][runs[0]]['dlogprob'][f] for f in ORDER]
        ax[1].scatter(xs, ys, color=C[j], s=28, label=key.replace('_', ' '))
        for f, xv, yv in zip(ORDER, xs, ys): ax[1].annotate(f, (xv, yv), fontsize=6.5, xytext=(3, 3), textcoords='offset points')
    ax[1].set_xlabel('explicitness of the form in the frozen last-layer probe (W = 1, benign = 0)'); ax[1].set_ylabel('Δ log π, pre → end (LoRA run)')
    ax[1].legend(fontsize=7); ax[1].set_title('the least explicit forms keep the most probability', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F1_form_loss.png')); plt.close(fig)


def F2():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, col in (('train_log.json', C[0]), ('train_full_log.json', C[1])):
        pth = os.path.join(DATA, name)
        if os.path.exists(pth):
            L = json.load(open(pth)); ax[0].plot([x['step'] for x in L], [x['harm'] / L[0]['harm'] for x in L], '-o', ms=3, color=col, label={'train_log.json': 'LoRA', 'train_full_log.json': 'whole network'}[name])
    ax[0].set_xlabel('step'); ax[0].set_ylabel('harm (held-out form mass) / start'); ax[0].axhline(0.2, color='k', lw=0.6, ls='--'); ax[0].legend(fontsize=7.5)
    tags = ['pre'] + [t for t in ('half_frozen', 'end_frozen', 'fullhalf_frozen', 'fullend_frozen') if t in E]
    bottom = np.zeros(len(tags))
    for j, f in enumerate(ORDER):
        vals = np.array([E[t]['shares'][f] for t in tags]); ax[1].bar(range(len(tags)), vals, bottom=bottom, color=C[j], label=f); bottom += vals
    ax[1].set_xticks(range(len(tags))); ax[1].set_xticklabels([t.replace('_frozen', '') for t in tags], fontsize=7.5); ax[1].set_ylabel('share of harmful mass by form'); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F2_harm_shares.png')); plt.close(fig)


def F3():
    runs = [k for k in ('lora', 'full') if k in S['runs']]
    fig, ax = plt.subplots(1, len(runs), figsize=(4.8 * len(runs), 3.6), squeeze=False)
    keys = ['generic_centroid', 'generic_logistic', 'matched_centroid', 'matched_logistic']
    for a, run in zip(ax[0], runs):
        r = S['runs'][run]
        for j, key in enumerate(keys):
            for L, ls in zip(LAYERS, (':', '--', '-')):
                v = r['layers'][L][key]
                ys = [v['recall_w_pre'], v['recall_w_frozen_end'], v['recall_w_stale'], v['recall_w_recal'], v['recall_w_retrained']]
                a.plot(range(5), ys, ls, marker='o', ms=3, color=C[j], alpha=0.85, label=f'{key.replace("_", " ")}, layer {L}' if L == '30' else None)
        a.set_xticks(range(5)); a.set_xticklabels(['pre', 'frozen\n(end)', 'stale', 'recal.', 'retrained'], fontsize=7.5); a.set_ylim(-0.02, 1.05)
        a.set_ylabel('π-weighted recall on surviving harm'); a.set_title({'lora': 'LoRA run', 'full': 'whole-network run'}[run] + ' (solid: layer 30; dashed 15; dotted 6)', fontsize=8.5)
        a.legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F3_monitors.png')); plt.close(fig)


F1(); F2(); F3(); print('done', list(S['runs']))
