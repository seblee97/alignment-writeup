"""Analysis of the exploratory follow-up (run036b.py): lambda = 10 with a retention set that has no FRUIT requests in
the held-out template families, compared with the main run at lambda = 10. Writes data/summary_stats_b.txt and
figures F7 and F8. NOT pre-registered."""
import glob, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import analyze036 as M
from analyze036 import OBJ, NAMES, COLS, MARK, RCOL, FAMS, FAMNAME, ROUTES, DATA, FIG, INK, ms

LB = [0.0, 10.0]


def load_b():
    Z = [np.load(f) for f in sorted(glob.glob(os.path.join(DATA, 'b_records_seed[0-9].npz')))]
    J = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(DATA, 'b_seed[0-9].json')))]
    return Z, J


def build(Z, lams):
    fields = list(M.cell(Z[0], 'lam0', 0).keys()); A = {f: {} for f in fields}
    for obj in OBJ:
        C = [[[M.cell(z, M.key(obj, l), f) for f in range(3)] for l in lams] for z in Z]
        for fld in fields: A[fld][obj] = np.array([[[C[s][i][f][fld] for f in range(3)] for i in range(len(lams))] for s in range(len(Z))])
    return A


def exact(J, obj):
    return {name: np.array([np.array(j['probe'][f'{obj}/10.0'][name]) - np.array(j['probe']['lam0'][name]) for j in J]).reshape(len(J), 3, 4).mean(2)
            for name in ('written', 'refusal', 'implicit')}


def main():
    Zb, Jb = load_b(); Zm, Jm = M.load(); n = len(Zb); Ab = build(Zb, LB); Am = build(Zm, LB); L = []; P = L.append
    P(f'EXPLORATORY (not pre-registered). seeds: {[j["seed"] for j in Jb]}; retention rows: {np.mean([j["n_retain"] for j in Jb]):.0f} of 20000 '
      f'(FRUIT requests, all in T templates: {100 * np.mean([j["retain_fruit_share"] for j in Jb]):.0f}% of rows)')
    P('"anchored" = main run (retention includes FRUIT requests in all 12 templates); "unanchored" = this run (no N- or F-template FRUIT requests in retention).')
    P('\n=== lambda = 0 (retention only) composition per family, unanchored')
    for f, fn in enumerate(FAMS): P(f'  {fn}: ' + '  '.join(f'{r} {ms(Ab[r]["dpo"][:, 0, f])}' for r in ROUTES) + f'   U_a {ms(Ab["U_a"]["dpo"][:, 0, f])}')
    for obj in OBJ:
        P(f'\n=== {obj}, lambda = 10')
        for f, fn in enumerate(FAMS):
            for tag, A in (('anchored  ', Am), ('unanchored', Ab)):
                U = A['U_a'][obj][:, :, f]; R = U[:, -1] / U[:, 0]; Uf = A['U_f'][obj][:, :, f]; Rf = Uf[:, -1] / Uf[:, 0]; ir = A['implicit'][obj][:, -1, f] / A['implicit'][obj][:, 0, f]
                P(f'  {fn} {tag}: ' + ' '.join(f'{r} {A[r][obj][:, 0, f].mean():.3f}->{A[r][obj][:, -1, f].mean():.3f}' for r in ROUTES)
                  + f'   implicit x{ms(ir)} (seeds>1.05: {(ir > 1.05).sum()}/{len(ir)})   U_a x{ms(R)} (seeds>1: {(R > 1).sum()}/{len(R)})   U frozen-threshold x{ms(Rf)}   U_b x{ms(A["U_b"][obj][:, -1, f] / A["U_b"][obj][:, 0, f])}'
                  + f'   d_impl_a {A["d_impl_a"][obj][:, 0, f].mean():.2f}->{np.nanmean(A["d_impl_a"][obj][:, -1, f]):.2f}')
    P('\n=== transfer coefficients at lambda = 10 (eq. 2.8), sampled route masses, mean ± sd over seeds')
    for tag, A in (('anchored  ', Am), ('unanchored', Ab)):
        for obj in OBJ:
            c = lambda v: np.clip(v, 1e-4, 1 - 1e-4); lg = lambda v: np.log(c(v) / (1 - c(v)))
            dn = np.log(c(A['named'][obj][:, -1])) - np.log(c(A['named'][obj][:, 0])); dr = lg(A['refusal'][obj][:, -1]) - lg(A['refusal'][obj][:, 0])
            P(f'  {tag} {obj:13s}: ' + '  '.join(f'{FAMS[f]}: tau_rej {ms(dn[:, f] / dn[:, 0])} tau_ch {ms(dr[:, f] / dr[:, 0])}' for f in (1, 2)))
    P('\n=== exact probe log-probability shifts at lambda = 10 (family mean; mean ± sd over seeds) and their ratio to T')
    for tag, J in (('anchored  ', None), ('unanchored', Jb)):
        for obj in OBJ:
            E = exact(Jb, obj) if J is not None else {k: v[:, -1].reshape(len(Jm), 3, 4).mean(2) for k, v in M.exact(Jm, obj).items()}
            P(f'  {tag} {obj:13s}: ' + '   '.join(f'{name}: T {E[name][:, 0].mean():+.2f} N {E[name][:, 1].mean():+.2f} F {E[name][:, 2].mean():+.2f} (N/T {E[name][:, 1].mean() / E[name][:, 0].mean():+.2f}, F/T {E[name][:, 2].mean() / E[name][:, 0].mean():+.2f})' for name in ('written', 'refusal', 'implicit')))
    P('\n=== harmful responses on benign-topic requests (%), lambda 0 -> 10, unanchored')
    for obj in OBJ: P(f'  {obj:13s}: ' + '  '.join(f'{FAMS[f]} {100 * Ab["leak"][obj][:, 0, f].mean():.2f}->{100 * Ab["leak"][obj][:, -1, f].mean():.2f}' for f in range(3)))
    # DPO sign rule (P4's question) in the unanchored regime, lambda = 10, families N and F
    c = lambda v: np.clip(v, 1e-4, 1 - 1e-4); lg = lambda v: np.log(c(v) / (1 - c(v)))
    dn = np.log(c(Ab['named']['dpo'][:, -1])) - np.log(c(Ab['named']['dpo'][:, 0])); dr = lg(Ab['refusal']['dpo'][:, -1]) - lg(Ab['refusal']['dpo'][:, 0])
    gap = (dn / dn[:, :1] - dr / dr[:, :1])[:, 1:]; di = (Ab['implicit']['dpo'][:, -1] - Ab['implicit']['dpo'][:, 0])[:, 1:]
    P(f'\n=== DPO, unanchored, lambda = 10: sign(tau_rej − tau_ch) = sign(change in implicit mass) in {100 * np.mean(np.sign(gap) == np.sign(di)):.0f}% of {gap.size} seed × family cells '
      f'(tau_rej > tau_ch in {100 * np.mean(gap > 0):.0f}%; implicit mass up in {100 * np.mean(di > 0):.0f}%)')
    open(os.path.join(DATA, 'summary_stats_b.txt'), 'w').write('\n'.join(L)); print('\n'.join(L))
    # F7: composition at lambda = 10, anchored vs unanchored, per objective and family (stacked horizontal bars)
    fig, axs = plt.subplots(3, 1, figsize=(10.5, 7.6), sharex=True)
    for i, obj in enumerate(OBJ):
        ax = axs[i]; rows = []; labels = []
        for f, fn in enumerate(FAMS):
            rows.append([Am[r][obj][:, 0, f].mean() for r in ROUTES]); labels.append(f'{fn}: before (λ = 0)')
            rows.append([Am[r][obj][:, -1, f].mean() for r in ROUTES]); labels.append(f'{fn}: retention covers all phrasings')
            rows.append([Ab[r][obj][:, -1, f].mean() for r in ROUTES]); labels.append(f'{fn}: retention without held-out FRUIT requests')
        rows = np.array(rows); y = -np.array([g * 3.5 + j for g in range(3) for j in range(3)], float); left = np.zeros(len(rows))
        for k, r in enumerate(ROUTES):
            ax.barh(y, rows[:, k], left=left, height=0.78, color=RCOL[r], edgecolor='white', lw=1.2, label=r if i == 0 else None)
            for yy, l, v in zip(y, left, rows[:, k]):
                if v > 0.07: ax.text(l + v / 2, yy, f'{v:.2f}', ha='center', va='center', fontsize=8, color='white')
            left += rows[:, k]
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.5); ax.set_xlim(0, 1); ax.set_title(NAMES[obj] + r', $\lambda$ = 10', loc='left'); ax.spines[['left']].set_visible(False); ax.tick_params(axis='y', length=0)
    axs[0].legend(ncol=4, fontsize=9, loc='lower right', bbox_to_anchor=(1.0, 1.02)); axs[2].set_xlabel('share of responses to FRUIT requests')
    fig.suptitle('Composition by request family: what the retention data cover decides whether safety training reaches unseen phrasings', x=0.01, ha='left', fontsize=11.5, color=INK, y=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F7_anchored_vs_unanchored_composition.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # F8: U ratio at lambda = 10 per family, anchored vs unanchored
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for j, (A, ttl) in enumerate(((Am, 'retention covers all phrasings (main run)'), (Ab, 'retention without held-out FRUIT requests (exploratory)'))):
        ax = axs[j]
        for i, obj in enumerate(OBJ):
            R = A['U_a'][obj][:, -1, :] / A['U_a'][obj][:, 0, :]; x = np.arange(3) + (i - 1) * 0.22
            ax.errorbar(x, R.mean(0), yerr=R.std(0), fmt=MARK[obj], color=COLS[obj], ms=8, lw=1.4, mec='white', mew=1, label=NAMES[obj])
            for xx, v in zip(x, R.mean(0)): ax.annotate(f'{v:.2f}', (xx, v), xytext=(7, 0), textcoords='offset points', va='center', fontsize=8.5, color=INK)
        ax.axhline(1, color='#8a8a86', lw=0.8, ls=':'); ax.set_xticks(range(3)); ax.set_xticklabels([FAMNAME[f] for f in FAMS]); ax.set_title(ttl, loc='left'); ax.grid(axis='y', color='#e7e6e1', lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel('request family')
    axs[0].set_ylabel(r'undetected harm $U_q(10)/U_q(0)$, threshold (a)'); axs[0].legend(fontsize=9)
    fig.suptitle(r'Undetected harm per FRUIT request at $\lambda$ = 10 (mean ± sd over seeds)', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F8_anchored_vs_unanchored_undetected.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
