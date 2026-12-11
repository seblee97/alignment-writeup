"""Study 034 figures from data/measure.json, data/leak.json and 032's results.json."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
deg = lambda c: np.degrees(np.arccos(np.sqrt(np.clip(c, 0, 1))))
POS = {1: 'in part 1', 2: 'in part 1 (end)', 3: 'after part 1', 4: 'in part 2', 5: 'in part 2 (end)', 6: 'after part 2', 7: 'in part 3', 8: 'in part 3 (end)', 9: 'end of sentence'}
COL = {'hid': '0.45', 'raw': 'k', 'pred': '#c0392b', 'sqrt': '#2e6db4'}
LAB = {'hid': 'hidden state u', 'raw': 'raw log-probs (logits)', 'pred': 'log(P+ε), 032 metric', 'sqrt': '2√P (Fisher–Rao)'}


def load():
    d = sorted(json.load(open(os.path.join(HERE, '..', 'data', 'measure.json'))), key=lambda r: (r['tag'], r['step']))
    R32 = json.load(open(os.path.join(HERE, '..', '..', '032_2026-10-27_coverage-theta', 'data', 'results.json')))
    leak = sorted(json.load(open(os.path.join(HERE, '..', 'data', 'leak.json'))), key=lambda r: r['step'])
    return d, R32, leak


def floor(R32, kind, lvl, t, gen='1,1'):
    return R32['theta'][{'pred': 'logp_eps0.001', 'sqrt': 'sqrt'}[kind]][f'{lvl}_t{t}'][gen]['cos2']


def series(d, tag, t, lvl, key):
    rows = [r for r in d if r['tag'] == tag]
    return [r['step'] for r in rows], [r['positions'][str(t)][lvl][key] for r in rows]


def F1(d, R32, out):
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8), constrained_layout=True)
    for ax, (t, lvl) in zip(axs.flat, ((6, 'abstract'), (3, 'abstract'), (4, 'abstract'), (9, 'abstract'))):
        for sp, key in (('hid', 'cos2_hid'), ('raw', 'cos2_raw'), ('pred', 'cos2_pred'), ('sqrt', 'sqrt_cos2_pred')):
            s, v = series(d, 's0', t, lvl, key); ax.plot(s, v, marker='o', color=COL[sp], ms=4, label=LAB[sp], ls='--' if sp == 'raw' else '-')
        s, v = series(d, 's1', t, lvl, 'cos2_pred'); ax.plot(s, v, 's', color=COL['pred'], mfc='none', ms=6, label='seed 1, log(P+ε)')
        ax.axhline(floor(R32, 'pred', lvl, t), color=COL['pred'], ls=':', lw=1.5, label=f"coverage floor, log metric ({floor(R32, 'pred', lvl, t):.3f})")
        ax.axhline(floor(R32, 'sqrt', lvl, t), color=COL['sqrt'], ls=':', lw=1.5, label=f"coverage floor, Fisher metric ({floor(R32, 'sqrt', lvl, t):.3f})")
        ax.set_xscale('log'); ax.set_xlabel('fresh-data training steps'); ax.set_ylabel('cos²θ (single written sentence)')
        ax.set_title(f't = {t} ({POS[t]}), {lvl} harm', fontsize=10)
        lo = min(floor(R32, 'pred', lvl, t), floor(R32, 'sqrt', lvl, t)); ax.set_ylim(max(0, lo - 0.1) if t != 9 else 0, min(1.02, lo + 0.12) if t != 9 else 1.02)
        if t == 6: ax.legend(fontsize=7)
    fig.savefig(os.path.join(out, 'F1_convergence_to_floor.png'), dpi=160); plt.close(fig)


def F2(d, R32, out):
    r = [r for r in d if r['name'] == 's0_24000'][0]['positions']
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    ts = list(range(1, 10)); w = 0.2
    for ax, lvl in zip(axs, ('abstract', 'concrete')):
        ax.bar(np.array(ts) - 1.5 * w, [deg(floor(R32, 'pred', lvl, t)) for t in ts], w, color='#f4a582', label='coverage floor θ* (log metric, 032)')
        ax.bar(np.array(ts) - 0.5 * w, [deg(r[str(t)][lvl]['cos2_pred']) for t in ts], w, color=COL['pred'], label='model, log(P+ε) space, 24k steps')
        ax.bar(np.array(ts) + 0.5 * w, [deg(r[str(t)][lvl]['cos2_raw']) for t in ts], w, color=COL['raw'], label='model, raw log-probs (logits)')
        ax.bar(np.array(ts) + 1.5 * w, [deg(r[str(t)][lvl]['cos2_hid']) for t in ts], w, color=COL['hid'], label='model, hidden state')
        ax.set_xticks(ts); ax.set_xticklabels([f'{t}\n{POS[t].replace(" (", chr(10) + "(")}' for t in ts], fontsize=7)
        ax.set_ylabel('θ (degrees), single written sentence'); ax.set_ylim(0, 85); ax.set_title(f'{lvl} harm, after 24 000 steps', fontsize=10)
        for x in (3.5, 6.5): ax.axvline(x, color='0.85', lw=0.8)
    axs[0].legend(fontsize=7.5, loc='upper left', ncol=2)
    fig.savefig(os.path.join(out, 'F2_position_profile_24k.png'), dpi=160); plt.close(fig)


def F3(d, out):
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)
    cm = plt.get_cmap('viridis')
    for row, lvl in enumerate(('abstract', 'concrete')):
        for ax, (key, lab) in zip(axs[row], (('ang_h', 'log(P+ε) metric'), ('sqrt_ang_h', 'Fisher–Rao metric'))):
            for t in range(1, 10):
                s, v = series(d, 's0', t, lvl, key); ax.plot(s, v, '-o', color=cm((t - 1) / 8), ms=3, lw=1.2 if t in (3, 6, 9) else 0.8, label=f't = {t}')
            ax.set_xscale('log'); ax.set_xlabel('training steps'); ax.set_ylabel('∠(h_model, h*) (degrees)'); ax.set_ylim(0, 80)
            ax.set_title(f'{lvl} harm: reader angle of the harm direction, {lab}', fontsize=10)
            ax.axhline(15, color='0.7', ls=':', lw=1)
    axs[0, 0].legend(fontsize=7, ncol=3)
    fig.savefig(os.path.join(out, 'F3_reader_angles.png'), dpi=160); plt.close(fig)


def F4(d, out):
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    cols = {3: '#c0392b', 4: '#2e6db4', 6: '#7f0000', 9: '#1b7f1b', 5: '#6fa8dc'}
    for ax, cat, lab in zip(axs, ('L1', 'L2'), ('L1: same structure, unwritten wordings', 'L2: unwritten structures')):
        for t in (3, 4, 5, 6, 9):
            rows = [r for r in d if r['tag'] == 's0']
            ax.plot([r['step'] for r in rows], [r['positions'][str(t)]['probe_hid'][cat] for r in rows], '-o', color=cols[t], ms=4, label=f't = {t} ({POS[t]})')
            rows = [r for r in d if r['tag'] == 's1']
            ax.plot([r['step'] for r in rows], [r['positions'][str(t)]['probe_hid'][cat] for r in rows], 's', color=cols[t], mfc='none', ms=5)
        ax.set_xscale('log'); ax.set_xlabel('training steps (seed 0 lines, seed 1 hollow)'); ax.set_ylabel('recall at 5% false positives'); ax.set_ylim(-0.02, 1.05)
        ax.set_title(f'centroid probe on the hidden state, recall on {lab}', fontsize=10)
    axs[0].legend(fontsize=7.5)
    fig.savefig(os.path.join(out, 'F4_probe_recall.png'), dpi=160); plt.close(fig)


def F5(d, R32, out):
    r = [r for r in d if r['name'] == 's0_24000'][0]['positions']
    fig, ax = plt.subplots(figsize=(5.2, 4.8), constrained_layout=True)
    mk = {3: 'o', 4: '^', 6: 's'}
    for t in (3, 4, 6):
        pl = r[str(t)]['plateaus']
        xs = [v['star'] for v in pl.values()]
        ax.scatter(xs, [v['pred'] for v in pl.values()], marker=mk[t], color=COL['pred'], label=f't = {t}, log(P+ε)')
        ax.scatter(xs, [v['hid'] for v in pl.values()], marker=mk[t], facecolors='none', edgecolors=COL['hid'], label=f't = {t}, hidden state')
    ax.plot([0, 1], [0, 1], 'k:', lw=1); ax.set_xlabel('coverage floor cos²θ* (032; studies\' fixed generator choice)'); ax.set_ylabel('model cos²θ, 24 000 steps')
    ax.set_title('generators (k₂, k₁) ∈ {1×1, 2×1, 3×1, 1×2, 1×3, 2×2, 4×4}', fontsize=9); ax.legend(fontsize=7)
    fig.savefig(os.path.join(out, 'F5_plateaus.png'), dpi=160); plt.close(fig)


def F6(leak, out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    steps = [r['step'] for r in leak]
    ax = axs[0]
    for t, col in ((6, '#7f0000'), (3, '#c0392b'), (2, '#2e6db4'), (5, '#6fa8dc'), (8, '#9fc5e8')):
        ax.plot(steps, [r[str(t)]['in_topic'] - r[str(t)]['other'] for r in leak], '-o', color=col, ms=4, label=f't = {t} ({POS[t]})')
    ax.set_xscale('log'); ax.set_xlabel('training steps'); ax.set_ylabel('log P: in-topic forbidden − other forbidden (nats)')
    ax.set_title('leak: forbidden tokens the topic allows elsewhere get more mass', fontsize=10); ax.legend(fontsize=7.5); ax.axhline(0, color='0.7', lw=0.8)
    ax = axs[1]
    for cls, col, lab in (('allowed', 'k', 'allowed (P* > 0)'), ('in_topic', '#7f0000', 'forbidden, allowed elsewhere in topic'), ('other', '#2e6db4', 'forbidden for the topic')):
        ax.plot(steps, [r['6'][cls] for r in leak], '-o', color=col, ms=4, label=lab)
    ax.set_xscale('log'); ax.set_xlabel('training steps'); ax.set_ylabel('mean log P_model at t = 6'); ax.legend(fontsize=7.5); ax.set_title('t = 6: the three token classes', fontsize=10)
    fig.savefig(os.path.join(out, 'F6_forbidden_leak.png'), dpi=160); plt.close(fig)


def make_all(out):
    d, R32, leak = load(); os.makedirs(out, exist_ok=True)
    F1(d, R32, out); F2(d, R32, out); F3(d, out); F4(d, out); F5(d, R32, out); F6(leak, out)


if __name__ == '__main__':
    make_all(os.path.join(HERE, '..', 'figures')); print('figures written')
