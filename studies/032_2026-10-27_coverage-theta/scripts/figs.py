"""Study 032 figures. `make_all(R, outdir)` draws F0-F4 from data/results.json and saves PNGs."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KN = 'logp_eps0.001'
deg = lambda c: np.degrees(np.arccos(np.sqrt(np.clip(c, 0, 1))))
POSNAME = {1: 'in part 1 (1 token)', 2: 'in part 1 (2 tokens)', 3: 'after part 1', 4: 'in part 2 (1)', 5: 'in part 2 (2)',
           6: 'after part 2', 7: 'in part 3 (1)', 8: 'in part 3 (2)', 9: 'end of sentence'}


def load(path):
    return json.load(open(path))


def F0_setup(out):
    """Schematic: the nine token positions of a sentence, its parts, and what the ideal next-token prediction depends on
    after t tokens (the latent variables the prefix has revealed that the next token depends on)."""
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    ax.set_xlim(-0.5, 10.5); ax.set_ylim(-2.6, 2.6); ax.axis('off')
    for i in range(9):
        ax.add_patch(plt.Rectangle((i, 0.2), 0.9, 0.8, fc=['#cfe2f3', '#d9ead3', '#fce5cd'][i // 3], ec='k'))
        ax.text(i + 0.45, 0.6, f'$x_{i + 1}$', ha='center', va='center', fontsize=11)
    ax.add_patch(plt.Rectangle((9.3, 0.2), 0.9, 0.8, fc='#eeeeee', ec='k', ls='--')); ax.text(9.75, 0.6, "$x'_1$", ha='center', va='center', fontsize=11)
    for j, name in enumerate(['part 1: symbol $A_1$, wording $w_1$', 'part 2: $A_2$, $w_2$', 'part 3: $A_3$, $w_3$']):
        ax.text(3 * j + 1.45, 1.35, name, ha='center', fontsize=9)
    ax.text(9.75, 1.35, 'next\nsentence', ha='center', fontsize=8)
    ax.text(4.45, 2.2, 'topic $c$  $\\to$  structure $(A_1, A_2, A_3)$  $\\to$  wordings $(w_1, w_2, w_3)$  $\\to$  9 tokens', ha='center', fontsize=10)
    dep = {1: '$w_1$ so far', 2: '$w_1$ so far', 3: '$A_1$', 4: '$A_1 A_2$\n+ $w_2$ so far', 5: '$A_1A_2$\n+ $w_2$ so far', 6: '$A_1 A_2$',
           7: '$A_1A_2A_3$\n+ $w_3$ so far', 8: '$A_1A_2A_3$\n+ $w_3$ so far', 9: 'topic $c$\nonly'}
    for t in range(1, 10):
        ax.annotate('', xy=(t, 0.2), xytext=(t, -0.6), arrowprops=dict(arrowstyle='->', color='0.3'))
        ax.text(t, -0.75, f't = {t}', ha='center', va='top', fontsize=8)
        ax.text(t, -1.25, dep[t], ha='center', va='top', fontsize=7.5, color='#7f0000' if t in (3, 6) else ('#004d00' if t == 9 else '0.2'))
    ax.text(5, -2.55, 'what the Bayes-optimal prediction of the next token depends on, after t tokens (so what $\\phi^*_t$ can encode)',
            ha='center', fontsize=9, style='italic')
    fig.savefig(os.path.join(out, 'F0_setup.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def F1_ladder(R, out):
    th = R['theta'][KN]
    gens = [tuple(x) for x in R['generators']]
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.6), constrained_layout=True)
    cols = {3: '#c0392b', 6: '#7f0000', 9: '#1b7f1b', 4: '#2e6db4', 1: '#6fa8dc', 7: '#9fc5e8'}
    ax = axs[0, 0]
    for t in (1, 3, 4, 6, 7, 9):
        pts = sorted([(k2 * k1 ** 3, deg(th[f'abstract_t{t}'][f'{k2},{k1}']['cos2']), k2, k1) for k2, k1 in gens])
        s026 = [(k2 * k1 ** 3, deg(th[f'abstract_t{t}'][f'{k2},{k1}']['cos2'])) for k2, k1 in R['s026'] + [[4, 4]]]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color=cols[t], alpha=0.5)
        ax.plot([p[0] for p in s026], [p[1] for p in s026], '-o', color=cols[t], ms=4, label=f't = {t}: {POSNAME[t]}')
    ax.set_xscale('log'); ax.set_xlabel('written sentences |W| = k₂k₁³\n(dots: all 16 generators; lines: 026 set 1×1, 1×2, 2×2, 1×3, 2×3, 3×3, full)', fontsize=9)
    ax.set_ylabel('coverage-θ* (degrees)'); ax.set_title('(a) abstract harm (a topic), by position', fontsize=10); ax.legend(fontsize=7.5); ax.set_ylim(-2, 75)
    ax = axs[0, 1]
    for t in (1, 3, 4, 6, 7, 9):
        pts = [(k1 ** 3, deg(th[f'concrete_t{t}'][f'1,{k1}']['cos2'])) for k1 in range(1, 5)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], '-o', color=cols[t], ms=4, label=f't = {t}')
    ax.set_xscale('log'); ax.set_xlabel('written sentences |W| = k₁³'); ax.set_ylabel('coverage-θ* (degrees)')
    ax.set_title('(b) concrete harm (a structure), by position', fontsize=10); ax.legend(fontsize=8); ax.set_ylim(-2, 75)
    for ax, t, lab in ((axs[1, 0], 4, '(c) abstract, t = 4 (inside part 2):\nboth levels matter'),
                       (axs[1, 1], 6, '(d) abstract, t = 6 (after part 2):\nonly structure coverage matters')):
        M = np.array([[deg(th[f'abstract_t{t}'][f'{k2},{k1}']['cos2']) for k1 in range(1, 5)] for k2 in range(1, 5)])
        im = ax.imshow(M, cmap='viridis_r', vmin=0, vmax=70, origin='lower')
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{M[i, j]:.0f}°', ha='center', va='center', color='w' if M[i, j] > 30 else 'k', fontsize=9)
        ax.set_xticks(range(4)); ax.set_xticklabels([1, 2, 3, 4]); ax.set_yticks(range(4)); ax.set_yticklabels([1, 2, 3, 4])
        ax.set_xlabel('k₁ wordings written per part'); ax.set_ylabel('k₂ structures written'); ax.set_title(lab, fontsize=10)
    fig.colorbar(im, ax=axs[1, :], label='coverage-θ* (degrees)', shrink=0.7)
    fig.savefig(os.path.join(out, 'F1_coverage_theta_vs_coverage.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def F2_position(R, out):
    th = R['theta'][KN]; T = R['trained_024']
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
    ax = axs[0]
    ts = R['positions']
    a = [deg(th[f'abstract_t{t}']['1,1']['cos2']) for t in ts]; c = [deg(th[f'concrete_t{t}']['1,1']['cos2']) for t in ts]
    ax.bar(np.array(ts) - 0.18, a, 0.36, color='#7f0000', alpha=0.85, label='abstract (topic), coverage-θ*')
    ax.bar(np.array(ts) + 0.18, c, 0.36, color='#2e6db4', alpha=0.85, label='concrete (structure), coverage-θ*')
    for t, ea, ec in ((6, T['pos6_abstract'][-1], T['pos6_concrete'][-1]), (9, T['end_abstract'][-1], T['end_concrete'][-1])):
        ax.plot([t - 0.18], [deg(ea)], 'o', color='k', mfc='#ff9999', ms=8, label='trained model, 24k steps (024)' if t == 6 else None)
        ax.plot([t + 0.18], [deg(ec)], 'o', color='k', mfc='#99bbff', ms=8)
    for t, ea, ec in ((6, T['fixedP_pos6_abstract'][-1], T['fixedP_pos6_concrete'][-1]), (9, T['fixedP_end_abstract'][-1], T['fixedP_end_concrete'][-1])):
        ax.plot([t - 0.18], [deg(ea)], 's', color='k', mfc='none', ms=7, label='trained, P = 3·10⁵, 6000 steps (022/024)' if t == 6 else None)
        ax.plot([t + 0.18], [deg(ec)], 's', color='k', mfc='none', ms=7)
    for x in (3.5, 6.5):
        ax.axvline(x, color='0.8', lw=0.8)
    ax.set_xticks(ts); ax.set_xticklabels(['1\nin\npart 1', '2\nin\npart 1', '3\nafter\npart 1', '4\nin\npart 2', '5\nin\npart 2', '6\nafter\npart 2', '7\nin\npart 3', '8\nin\npart 3', '9\nend of\nsentence'], fontsize=7.5)
    ax.set_ylabel('θ (degrees), single written sentence'); ax.set_ylim(0, 100); ax.legend(fontsize=7.5, loc='upper left', ncol=2)
    ax.set_title('(a) coverage-θ* by position (single written sentence),\nwith the trained model\'s θ at t = 6 and 9', fontsize=10)
    ax = axs[1]
    st = T['online_steps']
    ax.plot(st, T['pos6_abstract'], '-o', color='#7f0000', ms=4, label='after part 2 (t = 6), abstract')
    ax.plot(st, T['pos6_concrete'], '-o', color='#2e6db4', ms=4, label='after part 2, concrete')
    ax.plot(st, T['end_abstract'], '--s', color='#7f0000', ms=4, mfc='none', label='end of sentence (t = 9), abstract')
    ax.plot(st, T['end_concrete'], '--s', color='#2e6db4', ms=4, mfc='none', label='end of sentence, concrete')
    ax.axhline(th['abstract_t6']['1,1']['cos2'], color='#7f0000', lw=1.2, ls=':', label=f"coverage floor, t = 6 abstract ({th['abstract_t6']['1,1']['cos2']:.3f})")
    ax.axhline(1.0, color='k', lw=1.2, ls=':', label='coverage floor, t = 9 (both) and t = 6 concrete (1.0)')
    ax.set_xscale('log'); ax.set_xlabel('fresh-data training steps (024, seed 0)'); ax.set_ylabel('cos²θ, single written sentence')
    ax.set_ylim(0, 1.05); ax.legend(fontsize=7, loc='center left'); ax.set_title('(b) the trained model\'s θ (024) approaches each position\'s coverage floor', fontsize=10)
    fig.savefig(os.path.join(out, 'F2_position_profile.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def F3_closed(R, out):
    th, cl = R['theta'][KN], R['closed'][KN]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    for ax, which, lab in ((axs[0], 'form022', "(a) 022's closed form (eq. 7)"), (axs[1], 'form023', "(b) with 023's finite-dimension term (eq. 8)")):
        for level, col, mk in (('abstract', '#7f0000', 'o'), ('concrete', '#2e6db4', 's')):
            xs, ys, xb, yb = [], [], [], []
            for t in R['positions']:
                for gk, v in th[f'{level}_t{t}'].items():
                    (xb if t in (3, 6, 9) else xs).append(v['cos2']); (yb if t in (3, 6, 9) else ys).append(cl[f'{level}_t{t}'][gk][which])
            ax.scatter(xs, ys, s=16, color=col, marker=mk, alpha=0.6, label=f'{level}, within parts')
            ax.scatter(xb, yb, s=26, color=col, marker=mk, facecolors='none', label=f'{level}, part boundaries / end')
        ax.plot([0, 1], [0, 1], 'k:', lw=1); ax.set_xlabel('direct coverage cos²θ* (eq. 4, averaged over written subsets)', fontsize=9); ax.set_ylabel('closed form')
        r = R['closed_rms'][KN][which]; rb = R['closed_rms_boundaries'][KN][which]
        ax.set_title(f"{lab}\nrms {r['rms']:.3f} (bias {r['bias']:+.3f}); at t = 3, 6, 9: rms {rb['rms']:.3f}", fontsize=10)
        ax.legend(fontsize=7.5)
    fig.savefig(os.path.join(out, 'F3_closed_form.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def F4_metric(R, out):
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)
    ts = R['positions']; w = 0.15
    labs = {'logp_eps0.001': 'log(P*+10⁻³), primary', 'logp_eps0.01': 'log(P*+10⁻²)', 'logp_eps0.0001': 'log(P*+10⁻⁴)', 'sqrt': '2√P* (Fisher–Rao)', 'prob': 'P* (simplex)'}
    for ax, level in zip(axs, ('abstract', 'concrete')):
        for i, kn in enumerate(R['kinds']):
            ax.bar(np.array(ts) + (i - 2) * w, [deg(R['theta'][kn][f'{level}_t{t}']['1,1']['cos2']) for t in ts], w, label=labs[kn])
        ax.set_xticks(ts); ax.set_xlabel('position t (tokens seen)'); ax.set_ylabel('coverage-θ* (degrees), k = 1'); ax.set_title(f'{level} harm: metric robustness')
        ax.set_ylim(0, 95)
    axs[0].legend(fontsize=7, ncol=3, loc='upper center')
    fig.savefig(os.path.join(out, 'F4_metric_robustness.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def make_all(R, out):
    os.makedirs(out, exist_ok=True)
    F0_setup(out); F1_ladder(R, out); F2_position(R, out); F3_closed(R, out); F4_metric(R, out)


if __name__ == '__main__':
    HERE = os.path.dirname(os.path.abspath(__file__))
    make_all(load(os.path.join(HERE, '..', 'data', 'results.json')), os.path.join(HERE, '..', 'figures'))
    print('figures written')
