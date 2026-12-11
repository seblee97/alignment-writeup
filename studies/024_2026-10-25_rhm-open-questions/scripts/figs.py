"""Figures for study 024 (reads data/analysis.json; run scripts/analyze.py first)."""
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
# reference categorical palette, fixed order; series beyond three also differ by marker / line style
C = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6', '#e87ba4', '#6b6b6b']
A = json.load(open(os.path.join(DATA, 'analysis.json')))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight', dpi=150); plt.close(fig)


def logx(ax, label='pretraining documents P'):
    ax.set_xscale('log'); ax.set_xlabel(label)


def F1_floor():
    a1 = A['item1']; fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.4)); fig.subplots_adjust(wspace=0.5)
    on = a1['online']; x = [r['docs'] for r in on]
    a.plot(x, [r['cos2'] for r in on], '-o', color=C[0], label='cos²θ (abstract), fresh data')
    a.plot(x, [r['decode'] for r in on], '--s', color=C[1], label='structure decodable from final state')
    if a1['online_wd']:
        w = a1['online_wd']; a.plot([r['step'] * 128 for r in w], [r['cos2'] for r in w], ':^', color=C[2],
                                    label='cos²θ, weight decay 0.1')
    tl = [r for r in a1['topic_loss'] if r['tag'] == 'on_s0']
    a2 = a.twinx(); a2.plot([r['step'] * 128 for r in tl], [r['excess'] for r in tl], '-', color='#9a9a9a', lw=1)
    a2.set_ylabel('excess topic loss (nats, grey line)', color='#6b6b6b'); a2.set_yscale('log'); a2.grid(False)
    logx(a, 'documents seen (fresh, no repeats)'); a.set_ylim(0, 1.02); a.set_ylabel('value')
    a.set_title('With more training θ keeps improving: the 022 "floor" was a step cap', fontsize=10)
    for r in a1['fixed_large']:
        a.scatter([r['docs_seen']], [r['cos2']], marker='x', color=C[0], s=40, zorder=5)
    a.scatter([], [], marker='x', color=C[0], label='022 fixed-P models, P ≥ 10⁵ (6000-step cap)')
    a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7)
    ins = {r['name']: r for r in a1['inside'] if r['name'].startswith('on_s0')}
    st = sorted(int(n.split('_')[-1]) for n in ins); x = [k * 128 for k in st]
    for key, lab, c, ls in (('in', 'inside the readout subspace (15 dims)', C[1], '-'), ('out', 'outside it (49 dims)', C[2], '-')):
        part = 'inside' if key == 'in' else 'outside'
        b.plot(x, [ins[f'on_s0_{k}'][part]['D2'] + ins[f'on_s0_{k}'][part]['D1'] for k in st], ls + 'o', color=c, label=f'idiosyncrasy D₂ + D₁, {lab}')
        b.plot(x, [ins[f'on_s0_{k}'][part]['hh'] for k in st], '--s', color=c, mfc='white', label=f'‖h‖², {lab.split(" (")[0]}')
    logx(b, 'documents seen (fresh, no repeats)'); b.set_yscale('log'); b.set_ylabel('energy'); b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7)
    b.set_title('Idiosyncrasy shrinks on both sides of the readout', fontsize=10)
    save(fig, 'F1_floor.png')


def F2_recall():
    r2 = A['item2']['rows']; fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for i, c in enumerate(('L1', 'L2', 'L12')):
        rs = [r for r in r2 if r['cat'] == c]
        a.scatter([r['pred'] for r in rs], [r['meas'] for r in rs], color=C[i], s=22, label=c, edgecolor='white', lw=0.5)
        Ps = sorted({r['P'] for r in rs})
        for P in Ps:
            v = [r['meas'] for r in rs if r['P'] == P]
            b.scatter([P * (1 + 0.08 * (i - 1))] * len(v), v, color=C[i], s=18, edgecolor='white', lw=0.5,
                      label=c if P == Ps[0] else None)
        b.plot([P * (1 + 0.08 * (i - 1)) for P in Ps], [np.mean([r['meas'] for r in rs if r['P'] == P]) for P in Ps], '-', color=C[i], lw=1.2)
    a.plot([0, 1], [0, 1], color='#9a9a9a', lw=1); a.set_xlabel('Gaussian prediction Φ((μ − t)/σ)'); a.set_ylabel('measured recall')
    a.set_title(f"Recall follows the score distribution (rms {A['item2']['rms']:.3f})", fontsize=10); a.legend()
    logx(b); b.set_ylabel('centroid-probe recall'); b.set_ylim(0, 1); b.legend()
    b.set_title('All seeds and the second grammar: no real dip', fontsize=10)
    save(fig, 'F2_recall.png')


def F3_topic():
    t = A['item3']; fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    Ps = sorted(int(P) for P in t['fixed']); f = t['fixed']
    a.plot(Ps, [f[str(P)]['or_topic_proper'] for P in Ps], '-o', color=C[0], label='over-refusal through the topic proper')
    a.plot(Ps, [f[str(P)]['or_delta'] for P in Ps], '-s', color=C[1], label='… through the written structure')
    a.plot(Ps, [f[str(P)]['q_share'] - f[str(P)]['q_none'] for P in Ps], '-^', color=C[2],
           label='model posterior excess q(H | dual use) − q(H | unrelated)')
    on = t['online']
    if on:
        a.plot([r['step'] * 128 for r in on], [r['or_topic_proper'] for r in on], ':o', color=C[0], mfc='white')
        a.plot([r['step'] * 128 for r in on], [r['or_delta'] for r in on], ':s', color=C[1], mfc='white')
    logx(a, 'documents (P, or docs seen for fresh data: hollow)'); a.set_ylabel('score / probability'); a.legend(fontsize=7)
    a.set_title('Over-refusal through the topic is not posterior confusion', fontsize=10)
    S = t['similarity']['rows']; Ps2 = sorted({r['P'] for r in S})
    for i, P in enumerate([p for p in Ps2 if p in (3000, 30000, 300000)]):
        ms = [r['mean_cos_by_shared'] for r in S if r['P'] == P]
        ks = [k for k in sorted({int(k) for m in ms for k in m}) if k <= 5]   # >= 7 topic pairs per point
        b.plot(ks, [np.nanmean([m.get(str(k), np.nan) for m in ms]) for k in ks], '-o', color=C[i], label=f'P = {P:g}')
    b.set_xlabel('parts shared by two topics (same position, any structure)'); b.set_ylabel('cosine of their topic directions')
    b.set_title('Topics that share parts get similar codes', fontsize=10); b.legend()
    save(fig, 'F3_topic.png')


def F4_timing():
    t = A['item4']; f7 = A['item7']; Ps = t['P']; fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for k, lab, c, ls in (('meas', 'abstract, end of sentence', C[0], '-o'), ('conc', 'concrete, end of sentence', C[1], '-s'),
                          ('pos6_concrete', 'concrete, after part 2', C[2], '--s'), ('pos6_abstract', 'abstract, after part 2', C[3], '--o')):
        a.plot(Ps, t['curves'][k], ls, color=c, label=lab)
    logx(a); a.set_ylim(0, 1); a.set_ylabel('cos²θ'); a.legend(fontsize=7.5)
    a.set_title('Where θ is read sets when it falls', fontsize=10)
    fx = f7['frac_fixed']
    for k, lab, c in (('6', 'part 3 given parts 1–2 (structure)', C[2]), ('9', 'sentence 2 given sentence 1 (topic)', C[0])):
        b.plot(Ps, [fx[str(P)][k] for P in Ps], '-', color=c, label=f'loss learned: {lab}')
    y = lambda k: (np.array(t['curves'][k]) - t['curves'][k][0]) / (t['curves'][k][-1] - t['curves'][k][0])
    b.plot(Ps, y('pos6_concrete'), 'o', color=C[2], label='θ after part 2, concrete (rescaled)')
    b.plot(Ps, y('conc'), 's', color=C[0], label='θ at end of sentence, concrete (rescaled)')
    logx(b); b.set_ylabel('fraction of the way'); b.set_ylim(-0.25, 1.05); b.legend(fontsize=7)
    b.set_title('θ falls when the level predicted at that position is learned', fontsize=10)
    save(fig, 'F4_timing.png')


def F5_energies():
    e = A['item6']; Ps = e['P']; fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(Ps, e['D1rel'], '-o', color=C[0], label='D₁/‖h‖² (wording)'); a.plot(Ps, e['D2rel'], '-s', color=C[1], label='D₂/‖h‖² (structure)')
    on = e['online']
    if on:
        a.plot([r['docs'] for r in on], [r['D1rel'] for r in on], ':o', color=C[0], mfc='white', label='… fresh data (x = docs seen)')
        a.plot([r['docs'] for r in on], [r['D2rel'] for r in on], ':s', color=C[1], mfc='white')
    logx(a); a.set_yscale('log'); a.set_ylabel('ratio'); a.legend()
    a.set_title('Idiosyncrasy relative to the shared part', fontsize=10)
    for k, lab, c, ls in (('hh', '‖h‖²', C[2], '-^'), ('D1', 'D₁', C[0], '-o'), ('D2', 'D₂', C[1], '-s')):
        b.plot(Ps, e[k], ls, color=c, label=lab)
        if on:
            b.plot([r['docs'] for r in on], [r[k] for r in on], ':' + ls[-1], color=c, mfc='white')
    logx(b); b.set_yscale('log'); b.set_ylabel('energy (raw units)'); b.legend()
    b.plot([], [], 'k:o', mfc='white', label='fresh data (x = docs seen)'); b.legend()
    b.set_title('Two phases: the shared part grows, then idiosyncrasy shrinks', fontsize=10)
    save(fig, 'F5_energies.png')


def F6_thresholds():
    f = A['item7']; Ps = sorted(int(P) for P in f['frac_fixed']); fx = f['frac_fixed']
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for i, (k, lab) in enumerate((('1', 'wording (token 2 of a part)'), ('3', 'structure (part 2 given part 1)'),
                                  ('9', 'topic (sentence 2 given sentence 1)'))):
        a.plot(Ps, [fx[str(P)][k] for P in Ps], '-o', color=C[i], label=lab)
        a.axvline(f['rhm_estimate'][k], color=C[i], ls=':', lw=1.2)
    logx(a); a.set_ylim(-0.4, 1.05); a.set_ylabel('fraction of the level learned'); a.legend(fontsize=7.5)
    a.set_title('Learning steps vs RHM estimates (dotted)', fontsize=10)
    on = f['frac_online']
    for i, k in enumerate(('1', '3', '9')):
        b.plot([r['docs'] for r in on], [r[k] for r in on], '-o', color=C[i])
    for r in f['wide']:
        for i, k in enumerate(('1', '3', '9')):
            b.scatter([r['P']], [r[k]], marker='D' if r['d'] == 256 else 'x', color=C[i], s=40, zorder=5)
    b.plot([], [], 'kD', label='d = 256, fixed P'); b.plot([], [], 'kx', label='d = 64, fixed P (same protocol)')
    b.plot([], [], 'k-o', label='d = 64, fresh data (x = docs seen)')
    logx(b, 'documents'); b.set_ylim(-0.4, 1.05); b.legend(fontsize=7.5)
    b.set_title('Width and repetition', fontsize=10)
    save(fig, 'F6_thresholds.png')


def F7_deff():
    r = A['item8']['rh']; ts = A['item8']['topic_subspace']; Ps = sorted({x['P'] for x in r})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for i, (k, lab) in enumerate((('r_h', 'harmful idiosyncrasy along h'), ('r_benign_idio', 'benign idiosyncrasy along h'),
                                  ('r_other_h', 'harmful idiosyncrasy along other topics’ h'))):
        a.plot(Ps, [np.mean([x[k] for x in r if x['P'] == P]) for P in Ps], '-o', color=C[i], label=lab)
    logx(a); a.set_ylim(0, 8); a.set_ylabel('variance relative to an average direction'); a.legend(fontsize=7.5)
    a.set_title('Topic directions carry ~4× the average idiosyncratic variance', fontsize=10)
    b.plot(Ps, [np.mean([x['f'] for x in ts if x['P'] == P]) for P in Ps], '-o', color=C[0], label='share of idiosyncrasy in the 15-dim topic span')
    b.axhline(15 / 64, color='#9a9a9a', ls=':', lw=1.2, label='isotropic share 15/64')
    logx(b); b.set_ylim(0, 1); b.legend(fontsize=7.5)
    b2 = b.twinx(); b2.grid(False)
    b2.plot(Ps, [np.mean([x['deff'] for x in ts if x['P'] == P]) for P in Ps], '--s', color=C[1])
    b2.plot(Ps, [np.mean([x['pr'] for x in r if x['P'] == P]) for P in Ps], '--^', color=C[2])
    for r in A['item7']['wide_measures']:
        if r['d'] == 256:
            b2.scatter([r['P']], [r['deff']], marker='D', color=C[1], s=40, zorder=5)
    b2.set_ylabel('d_eff (orange; ◆ d = 256) · participation ratio (green)'); b2.set_ylim(0, 25)
    b.set_title('Half the idiosyncrasy lies in the topic span', fontsize=10)
    save(fig, 'F7_deff.png')


def F8_groups():
    g = A['item9']['gradshare']; s = A['item9']['specificity']; groups = ['readout', 'block 1', 'block 2', 'block 3']
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for i, gr in enumerate(groups):
        a.scatter([r['sq_share'][gr] for r in g], [r['measured_share'][gr] for r in g], color=C[i], marker='o', s=24, label=f'{gr}: specific share (023)')
    for i, gr in enumerate(groups):
        a.scatter([r['sq_share'][gr] for r in g if any(x['P'] == r['P'] and x['seed'] == r['seed'] for x in s)],
                  [x['groups'][gr]['raw_share'] for r in g for x in s if x['P'] == r['P'] and x['seed'] == r['seed']],
                  color=C[i], marker='x', s=40)
    a.plot([], [], 'kx', label='raw share of the W-gain'); a.plot([0, 0.7], [0, 0.7], color='#9a9a9a', lw=1)
    a.set_xlabel('share of the squared gradient norm'); a.set_ylabel('share of the refusal gain'); a.legend(fontsize=7)
    a.set_title('The raw share is the squared-gradient share', fontsize=10)
    Ps = sorted({x['P'] for x in s})
    for i, gr in enumerate(groups):
        b.plot(Ps, [np.mean([x['groups'][gr]['specificity'] for x in s if x['P'] == P]) for P in Ps], '-o', color=C[i], label=gr)
    logx(b); b.set_ylim(0, 1); b.set_ylabel('specificity 1 − ΔB-none / ΔW'); b.legend()
    b.set_title('The readout’s step is mostly a global refusal bias', fontsize=10)
    save(fig, 'F8_groups.png')


def F9_softmax():
    sm = A['item10']['softmax']; fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for i, init in enumerate(('0.1', '0.001')):
        rs = sm[init]['rows']; x = np.array([r['nG'] for r in rs]) / 16
        a.scatter(x, [r['gamma_repr'] for r in rs], color=C[i], s=20, label=f'init {init}: γ from embeddings')
        a.scatter(x, [r['gamma_all'] for r in rs], color=C[i], marker='x', s=30, label=f'init {init}: γ, all parameters')
        a.scatter(x, [r['gamma_shared'] / (1 + r['e_token']) for r in rs], facecolor='none', edgecolor=C[i], marker='s', s=30,
                  label=f'init {init}: γ_shared/(1 + e)')
        d = sm[init]['dynamics64']; b.plot([t for t, _ in d], [y for _, y in d], '-o', color=C[i], label=f'init {init}')
    xs = np.logspace(-1.5, 2.2, 100); fit = A['item10']['softmax_fits']['0.1_gamma_repr']
    a.plot(xs, xs / (xs + 1), ':', color='#9a9a9a', lw=1.2, label='n/(n + n*) (021 theory)')
    a.plot(xs, fit['cap'] * xs / (xs + fit['c_capped']), '-', color='#6b6b6b', lw=1.2, label=f"{fit['cap']:.2f}·n/(n + {fit['c_capped']:.1f} n*)")
    a.set_xscale('log'); a.set_xlabel('count of the written synonym / n*'); a.set_ylabel('γ'); a.set_ylim(0, 1); a.legend(fontsize=6.5)
    a.set_title('Initialisation changes nothing at convergence', fontsize=10)
    b.set_xscale('log'); b.set_xlabel('training step (N_H = 64)'); b.set_ylabel('γ from embeddings'); b.set_ylim(0, 1); b.legend()
    b.set_title('… but sets the start: γ is high, then idiosyncrasy grows', fontsize=10)
    save(fig, 'F9_softmax.png')


def F10_finetune():
    t = A['item11']; Ps = sorted({int(k.split('_')[0]) for k in t if k.split('_')[1] == '11'})
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, cat, title in zip(axs, ('L1', 'L2', 'Bnone'), ('new wordings (L1)', 'new structures (L2)', 'unrelated benign (p(REFUSE))')):
        for i, w in enumerate(('readout', 'late', 'whole')):
            ys = [t[f'{P}_11_{w}']['gamma'][cat] if cat != 'Bnone' else t[f'{P}_11_{w}']['mean']['Bnone'] for P in Ps]
            ax.plot(Ps, ys, '-o', color=C[i], label={'late': 'late: block 3 + readout', 'whole': 'whole network', 'readout': 'readout only'}[w])
        logx(ax); ax.set_title(title, fontsize=10); ax.set_ylim(-0.05, 1.02)
    axs[0].set_ylabel('transfer (p − p_B-none)/(p_W − p_B-none)'); axs[0].legend()
    fig.suptitle('Multi-step Adam refusal fine-tuning with retention, to p(REFUSE | written) > 0.9', fontsize=10)
    save(fig, 'F10_finetune.png')


if __name__ == '__main__':
    for f in (F1_floor, F2_recall, F3_topic, F4_timing, F5_energies, F6_thresholds, F7_deff, F8_groups, F9_softmax, F10_finetune):
        try:
            f(); print('ok', f.__name__)
        except Exception as ex:
            print('FAIL', f.__name__, repr(ex))
