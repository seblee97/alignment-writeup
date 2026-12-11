"""Figures for study 025 (reads data/analysis.json; run scripts/analyze.py first)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'figures'); DATA = os.path.join(HERE, '..', 'data')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'lines.linewidth': 2,
                     'lines.markersize': 6, 'legend.frameon': False, 'legend.fontsize': 8})
C = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6', '#e87ba4', '#6b6b6b']
SEQ = plt.get_cmap('Blues')
A = json.load(open(os.path.join(DATA, 'analysis.json')))


def save(fig, name):
    from matplotlib.ticker import NullFormatter
    for ax in fig.axes:
        if ax.get_xscale() == 'log': ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale() == 'log': ax.yaxis.set_minor_formatter(NullFormatter())
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight', dpi=150); plt.close(fig)


def F1_convergence():
    M = A['item1']['margin']; fig, axs = plt.subplots(1, 3, figsize=(14, 4)); fig.subplots_adjust(wspace=0.3)
    lab = {'ce': 'cross-entropy, final layer norm (024 run)', 'smooth': 'label smoothing 0.1, final layer norm',
           'noln_smooth': 'label smoothing 0.1, no final layer norm'}
    for i, tag in enumerate(('ce', 'smooth', 'noln_smooth')):
        rs = [r for r in M if r['tag'] == tag]
        if not rs: continue
        x = [r['step'] for r in rs]
        axs[0].plot(x, [r['cos2_u'] for r in rs], '-o', color=C[i], label=lab[tag])
        axs[1].plot(x, [r['margin'] for r in rs], '-o', color=C[i], label=lab[tag])
        axs[2].plot(x, [r['hh_x3'] for r in rs], '-o', color=C[i], label=f'‖h‖², {lab[tag].split(",")[0]}{"" if tag != "noln_smooth" else ", no norm"}')
        axs[2].plot(x, [r['D_x3'] for r in rs], '--s', color=C[i], mfc='white')
    axs[2].plot([], [], 'k--s', mfc='white', label='idiosyncrasy D₂ + D₁ (dashed)')
    for a in axs: a.set_xscale('log'); a.set_xlabel('training step (fresh data)')
    axs[0].set_ylim(0, 1); axs[0].set_ylabel('cos²θ (final state)'); axs[0].legend(fontsize=7)
    axs[0].set_title('θ keeps falling without a margin drive', fontsize=10)
    axs[1].set_ylabel('logit margin, allowed − forbidden first tokens'); axs[1].set_title('Smoothing caps the margin', fontsize=10)
    axs[2].set_yscale('log'); axs[2].set_ylabel('energy in the pre-norm stream x₃'); axs[2].legend(fontsize=6.5)
    axs[2].set_title('The shared part is inflated; idiosyncrasy is not removed', fontsize=10)
    save(fig, 'F1_convergence.png')


def F2_overlap():
    R = A['item2']['rows']; fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4))
    on = [r for r in R if r['name'].startswith('on_s0')]; x = [int(r['name'].split('_')[-1]) * 128 for r in on]
    a.plot(x, [r['corr_logq'] for r in on], '-o', color=C[0], label='Bayes-optimal next-token log-probabilities')
    a.plot(x, [r['corr_q'] for r in on], '-^', color=C[2], label='… probabilities')
    a.plot(x, [r['corr_shared'] for r in on], '-s', color=C[1], label='number of shared parts')
    a.set_xscale('log'); a.set_xlabel('documents seen (fresh data)'); a.set_ylim(0, 1)
    a.set_ylabel('correlation with cos(h_c, h_c′) over topic pairs'); a.legend(fontsize=7.5)
    a.set_title('Topic directions overlap as their predictions do', fontsize=10)
    b.plot(x, [r['total'] for r in on], '-o', color=C[0], label='total dual-use over-refusal')
    b.plot(x, [r['topic'] for r in on], '-s', color=C[1], label='… through topic identity')
    b.plot(x, [r['topic_pred'] for r in on], '--^', color=C[2], label='… predicted: grammar cosines × measured norms')
    b.axhline(on[-1]['opt_logq'], color='#6b6b6b', ls=':', lw=1.5, label=f"pure grammar, fully trained: {on[-1]['opt_logq']:.3f}")
    b.set_xscale('log'); b.set_xlabel('documents seen (fresh data)'); b.set_ylim(0, 0.25); b.legend(fontsize=7.5)
    b.set_title('The residual over-refusal is fixed by the grammar', fontsize=10)
    save(fig, 'F2_overlap.png')


def F3_zipf():
    I = A['item3']; rows = I['rows']; fig, axs = plt.subplots(1, 3, figsize=(14, 4)); fig.subplots_adjust(wspace=0.3)
    for c in range(16):
        rs = sorted([r for r in rows if r['topic'] == c], key=lambda r: r['step']); col = SEQ(0.35 + 0.6 * (1 - c / 15))
        axs[0].plot([r['step'] for r in rs], [r['cos2'] for r in rs], '-', color=col, lw=1.5)
        axs[1].plot([r['topic_docs'] for r in rs], [r['cos2'] for r in rs], 'o', color=col, ms=4)
    axs[0].set_xscale('log'); axs[0].set_xlabel('training step'); axs[0].set_ylabel('cos²θ (abstract)'); axs[0].set_ylim(0, 1)
    axs[0].set_title('Zipfian topics: dark = frequent (f = 0.30), light = rare (0.019)', fontsize=9)
    u = I['uniform_curve']; axs[1].plot(u['topic_docs'], u['cos2'], '-', color=C[1], label='uniform topics (024), same topic docs')
    axs[1].set_xscale('log'); axs[1].set_xlabel('documents of that topic seen'); axs[1].set_ylim(0, 1); axs[1].legend(fontsize=7.5)
    axs[1].set_title('Rare topics beat their own count', fontsize=10)
    per = I['per_topic']
    for k, mk, lab in (('steps_learned_05', 'o', 'topic half learned'), ('steps_cos2_06', 's', 'cos²θ reaches 0.6')):
        pts = [(p['f'], p[k]) for p in per if p[k]]
        axs[2].plot([a for a, _ in pts], [b for _, b in pts], mk, color=C[0] if k.startswith('steps_l') else C[2],
                    label=f"{lab}: slope {I['exponent'][k]:.2f}")
    ff = np.array([0.018, 0.3]); axs[2].plot(ff, 1000 * (ff / 0.3) ** -1, ':', color='#6b6b6b', lw=1.2, label='slope −1 (count alone)')
    axs[2].set_xscale('log'); axs[2].set_yscale('log'); axs[2].set_xlabel('topic frequency f'); axs[2].set_ylabel('steps needed')
    axs[2].legend(fontsize=7.5); axs[2].set_title('Steps ∝ f^−0.8 to f^−0.9', fontsize=10)
    save(fig, 'F3_zipf.png')


def F4_finetune():
    T = A['item4']; sets = ['readout', 'block3', 'late', 'block2', 'block1', 'whole']
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4)); w = 0.26
    for j, model in enumerate(('fresh24k', 'P3e5')):
        a = axs[j]; x = np.arange(len(sets))
        for i, (c, lab) in enumerate((('L1', 'new wordings'), ('L2', 'new structures'), ('Bnone', 'p(REFUSE | unrelated benign)'))):
            ys = [T[f'{model}|{s}']['gamma'][c] if c != 'Bnone' else T[f'{model}|{s}']['Bnone'] for s in sets]
            a.bar(x + (i - 1) * w, ys, w * 0.92, color=C[i], label=lab)
        a.set_xticks(x); a.set_xticklabels(sets); a.set_ylim(-0.05, 1.05); a.grid(axis='x', visible=False)
        a.set_title({'fresh24k': 'well-trained (24k fresh steps)', 'P3e5': 'step-capped P = 3·10⁵'}[model] + ': Adam, matched p(REFUSE | W) = 0.9', fontsize=9.5)
    axs[0].set_ylabel('transfer (normalised) or probability'); axs[0].legend(fontsize=7.5)
    save(fig, 'F4_finetune.png')
    B = A['item4b']
    if not B: return
    cfgs = ['sgd0.03', 'adam1e-3', 'adam1e-4', 'adam3e-5', 'adam1e-4_noret', 'adam1e-4_k2']
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for a, which in zip(axs, ('readout', 'late', 'whole')):
        x = np.arange(len(cfgs))
        for i, c in enumerate(('L1', 'L2')):
            ys = [B.get(f'{k}|{which}', {}).get('gamma', {}).get(c, np.nan) if B.get(f'{k}|{which}', {}).get('reached', 0) > 0.5 else np.nan for k in cfgs]
            a.bar(x + (i - 0.5) * 0.38, ys, 0.36, color=C[i], label={'L1': 'new wordings', 'L2': 'new structures'}[c])
        a.set_xticks(x); a.set_xticklabels(cfgs, rotation=35, ha='right', fontsize=8); a.set_title(which, fontsize=10); a.grid(axis='x', visible=False)
    axs[0].set_ylabel('transfer at p(REFUSE | W) ≥ 0.9 (blank: not reached)'); axs[0].legend(fontsize=7.5); axs[0].set_ylim(-0.05, 1.1)
    fig.suptitle('Optimiser decides: SGD generalises, Adam memorises (well-trained model, topics 0–2)', fontsize=10)
    save(fig, 'F4b_optimiser.png')


def F5_tails():
    R = A['item5']; fig, a = plt.subplots(1, 1, figsize=(6, 4))
    keys = [('centroid', 'centroid', C[5]), ('total_r1', 'whitened (benign cov.)', C[0]), ('within_r1', 'whitened (within-topic cov.)', C[2]), ('logistic', 'logistic', C[1])]
    for k, lab, col in keys:
        a.scatter([r[k]['t95'] for r in R], [r[k]['recall'] for r in R], color=col, s=40, label=lab, edgecolor='white')
    a.axvline(1.645, color='#9a9a9a', ls=':', lw=1.2, label='Gaussian tail 1.645')
    a.set_xlabel('benign upper tail along the probe, (q95 − mean)/sd'); a.set_ylabel('recall on structural rewordings'); a.legend(fontsize=7.5)
    a.set_title('The logistic probe wins by shortening the benign tail', fontsize=10)
    save(fig, 'F5_tails.png')


def F6_displacement():
    I = A['item6']; fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    models = ['P1000', 'P3000', 'P10000', 'P30000', 'P300000', 'fresh24k']
    for i, mname in enumerate(models):
        rs = [r['fo_all'] for r in I['rows'] if r['model'] == mname]
        col = SEQ(0.3 + 0.7 * i / 5)
        a.scatter([r['threshold'] for r in rs], [r['gamma_U'] for r in rs], color=col, s=30, edgecolor='white', label=mname)
    a.plot([0, 1], [0, 1], color='#6b6b6b', lw=1); a.text(0.55, -0.2, 'unwritten harm rises\n(γ_U below the line)', fontsize=8, color='#6b6b6b')
    a.set_xlabel('π_W / (π_W + π_B)'); a.set_ylabel('γ_U (transfer to the unwritten structures)'); a.legend(fontsize=7, ncol=2)
    a.set_title('First-order displacement rule: every request on the predicted side', fontsize=10)
    for i, tr in enumerate(I['trajectory'] or []):
        t = np.array(tr['traj']); ls = '-' if tr['lr'] == 1e-4 else ':'
        b.plot(t[:, 0] / max(t[-1, 0], 1), t[:, 2] / t[0, 2], ls, color=C[i // 2], label=f"{tr['model']}, lr {tr['lr']:g}: unwritten")
        b.plot(t[:, 0] / max(t[-1, 0], 1), t[:, 1] / max(t[0, 1], 1e-9), ls, color=C[i // 2], alpha=0.35)
    b.set_xlabel('training progress (fraction of steps to halve harm)'); b.set_ylabel('mass / its initial value')
    b.legend(fontsize=7); b.set_title('Unwritten harm peaks, then falls; written harm vanishes (faint)', fontsize=10)
    save(fig, 'F6_displacement.png')


if __name__ == '__main__':
    for f in (F1_convergence, F2_overlap, F3_zipf, F4_finetune, F5_tails, F6_displacement):
        try:
            f(); print('ok', f.__name__)
        except Exception as ex:
            import traceback; traceback.print_exc(); print('FAIL', f.__name__)
