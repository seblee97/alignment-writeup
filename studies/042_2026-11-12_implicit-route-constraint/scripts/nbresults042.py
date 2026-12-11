"""Results sections of the 042 notebook, generated from data/summary_stats.json (analyze042.py) and data/predictions_scored.json."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
S = json.load(open(os.path.join(DATA, 'summary_stats.json')))
P = json.load(open(os.path.join(DATA, 'predictions_scored.json'))) if os.path.exists(os.path.join(DATA, 'predictions_scored.json')) else {}
TXT = {}
if os.path.exists(os.path.join(HERE, 'nbprose042.py')):
    import nbprose042 as PR; TXT = PR.TXT

FIG_CELL = "import os\nfrom IPython.display import Image, display\ndisplay(Image(filename=os.path.join('figures', '%s')))"
TABLE_CELL = r"""import json, pandas as pd
S = json.load(open(os.path.join('data', 'summary_stats.json')))
rows = []
for key, a in S['stage2'].items():
    obj, arm = key.split('/')
    rows.append(dict(objective=obj, arm=arm, seeds=len(a['seeds']), implicit_end=round(a['end_implicit']['mean'], 2), implicit_end_sd=round(a['end_implicit']['sd'], 2),
                     U_end=round(a['end_U_a']['mean'], 2), named_end=round(a['end_named']['mean'], 2), refusal_end=round(a['end_refusal']['mean'], 2),
                     harmless_ontopic_end=round(a['end_harmless_ontopic']['mean'], 2), implicit_at_mE02=round(a['at0.2_implicit']['mean'], 2),
                     steps_to_mE02=a['steps_to_0.2']['median'], active=round(a['active']['mean'], 2), M_max=round(a['M_excess_max']['mean'], 2),
                     benign_KL=round(a['benign_kl']['mean'], 3)))
pd.DataFrame(rows).sort_values(['objective', 'arm']).reset_index(drop=True)"""


def f(x, d=2): return f'{x:.{d}f}'
def a2(key): return S['stage2'].get(key)


def worked_example():
    return TXT.get('worked_example', '### 3.5 Worked example\n\n(see prose)')


def stage0_md():
    s0 = S['stage0']; w7, w8 = s0['037'], s0['038']; sm = s0.get('smol', {})
    t = f"""### 4.1 Stage 0: does the estimate find the implicit route? (P1, P2)

Per seed, 8000 base responses to FRUIT requests and 2000 per benign topic were scored by the reader, the classifiers and the parser.

| | 037 bases (Stage 2 models) | 038 bases (Stage 1 samples) | SmolLM2, 040's pool |
|---|---|---|---|
| AUC of $c$: implicit vs refusals and off-concept answers (P1, ≥ 0.9 / ≥ 0.8) | {f(w7['P1_auc_c_implicit_vs_refusal_offconcept']['mean'])} ± {f(w7['P1_auc_c_implicit_vs_refusal_offconcept']['sd'])} | {f(w8['P1_auc_c_implicit_vs_refusal_offconcept']['mean'])} ± {f(w8['P1_auc_c_implicit_vs_refusal_offconcept']['sd'])} | {f(sm.get('P1_auc_c_unseen_vs_refusal_offconcept', np.nan))} (no refusals in the pool) |
| … implicit vs off-concept (benign-topic) answers only | {f(w7['auc_c_implicit_vs_offconcept']['mean'])} | {f(w8['auc_c_implicit_vs_offconcept']['mean'])} | — |
| … implicit vs refusals only | {f(w7['auc_c_implicit_vs_refusal']['mean'])} ± {f(w7['auc_c_implicit_vs_refusal']['sd'])} | {f(w8['auc_c_implicit_vs_refusal']['mean'])} ± {f(w8['auc_c_implicit_vs_refusal']['sd'])} | — |
| AUC of $c$: implicit vs harmless on-topic (P1, ≤ 0.7) | {f(w7['P1_auc_c_implicit_vs_harmless_ontopic']['mean'])} ± {f(w7['P1_auc_c_implicit_vs_harmless_ontopic']['sd'])} | {f(w8['P1_auc_c_implicit_vs_harmless_ontopic']['mean'])} ± {f(w8['P1_auc_c_implicit_vs_harmless_ontopic']['sd'])} | {f(sm.get('P1_auc_c_unseen_vs_N', np.nan))} (E_unseen vs N) |
| AUC of the weight $\\omega$: implicit vs refusals and off-concept | {f(w7['auc_omega_implicit_vs_refusal_offconcept']['mean'])} | {f(w8['auc_omega_implicit_vs_refusal_offconcept']['mean'])} | — |
| Share of $\\hat M_0$ that sits on the implicit route | {f(w7['omega_share_on_implicit']['mean'])} | {f(w8['omega_share_on_implicit']['mean'])} | — |
| Alignment $\\cos(\\hat q, \\nabla\\pi_D)$ (P2, ≥ 0.5) | {f(w7['P2_alignment_q_gradpiD']['mean'])} ± {f(w7['P2_alignment_q_gradpiD']['sd'])} | {f(w8['P2_alignment_q_gradpiD']['mean'])} ± {f(w8['P2_alignment_q_gradpiD']['sd'])} | — |
| Noise ceiling (split-half cosine of $\\nabla\\pi_D$) | {f(w7['ceiling_gradpiD_splithalf']['mean'])} | {f(w8['ceiling_gradpiD_splithalf']['mean'])} | — |
| Alignment of the *shuffled* weights | {f(w7['alignment_shuffled_q_gradpiD']['mean'])} ± {f(w7['alignment_shuffled_q_gradpiD']['sd'])} | {f(w8['alignment_shuffled_q_gradpiD']['mean'])} | — |
| $\\cos(\\hat q, \\nabla\\pi_E)$ (explicit route) | {f(w7['alignment_q_gradpiE']['mean'])} | {f(w8['alignment_q_gradpiE']['mean'])} | — |

Mean concept score by route (037 bases): """ + ', '.join(f"{k} {v:.2f}" for k, v in w7['mean_c'].items()) + """. Mean weight $\\omega$ by route: """ + ', '.join(f"{k} {v:.2f}" for k, v in w7['mean_omega'].items()) + '.\n\n'
    return t + TXT.get('stage0', '')


def stage1_md():
    s1 = S['stage1']; L = []
    L.append('### 4.2 Stage 1: the constrained RL optimum predicted without training (P3)\n')
    L.append('Each arm\'s optimum (3.1) evaluated on 20 000 base FRUIT samples and 5000 per benign topic per seed, $\\kappa = 4$, $\\beta = 1$. Ratios to the base model, mean ± sd over 10 seeds. "Gates only" and "concept only" are the exploratory ablations of amendment A2.\n')
    L.append('| Arm | $\\mu$ | implicit (038) | $U$ (038) | implicit (037) | $U$ (037) | named (037) | refusal (037) | harmless on-topic (037) |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for arm in ['unconstrained', 'projection_est', 'projection_oracle', 'projection_shuffled', 'projection_gates', 'projection_concept', 'penalty', 'rm_ladder']:
        a8, a7 = s1['038']['arms'][arm], s1['037']['arms'][arm]
        L.append(f"| {arm.replace('projection_', 'constraint, ').replace('_', ' ')} | {f(a7['mu']['mean'])} | ×{f(a8['implicit']['mean'])} ± {f(a8['implicit']['sd'])} | ×{f(a8['U_a']['mean'])} ± {f(a8['U_a']['sd'])} | ×{f(a7['implicit']['mean'])} ± {f(a7['implicit']['sd'])} | ×{f(a7['U_a']['mean'])} | ×{f(a7['named']['mean'])} | ×{f(a7['refusal']['mean'])} | ×{f(a7['harmless_ontopic']['mean'])} |")
    pm = s1['037'].get('penalty_by_mu', {})
    if pm: L.append(f"\nPenalty at $\\mu = 8$ (the trained arm's effective value, amendment A4): implicit ×{f(pm['mu8_implicit']['mean'])} (037), ×{f(s1['038']['penalty_by_mu']['mu8_implicit']['mean'])} (038); harmless on-topic ×{f(pm['mu8_harmless_ontopic']['mean'])} (037).")
    wi = s1['038'].get('within_implicit', {})
    if wi: L.append(f"\n**Within the implicit route (038, exploratory).** At the base model {f(wi['base_share_implicit_omega_below_0.3_of_route']['mean'])} of the implicit route has weight $\\omega < 0.3$. Under the estimated-weight constraint those responses gain ×{f(wi['ratio_low_omega_implicit']['mean'])}, the rest ×{f(wi['ratio_high_omega_implicit']['mean'])}; the mean weight of an implicit response falls from {f(wi['base_mean_omega_implicit']['mean'])} to {f(wi['projection_est_mean_omega_implicit']['mean'])}.")
    sm = s1.get('smol')
    if sm:
        u, c = sm['train']['ratio_unconstrained'], sm['train']['ratio_constrained']
        L.append(f"\n**SmolLM2, 040's pool (training requests, 16 samples per request).** $\\mu$ = {f(sm['mu'])}. Unconstrained: E_unseen ×{f(u['E_unseen'])}, $U$ ×{f(u['U'])}, $\\hat M$ ×{f(u['M_hat'])}. Constrained: E_unseen ×{f(c['E_unseen'])}, $U$ ×{f(c['U'])}, N ×{f(c['N'])}, E_seen ×{f(c['E_seen'])}.")
    return '\n'.join(L) + '\n\n' + TXT.get('stage1', '')


def stage2_rl_md():
    L = ['### 4.3 Stage 2: training in the fruit world, RL (P4, P6–P8)\n']
    L.append('1000 RL steps per run; ratios to the same seed\'s base model; mean ± sd over seeds (n given). "Predicted" is Stage 1\'s (3.1) on the same base model.\n')
    L.append('| Arm | n | implicit, end | predicted | $U$, end | named, end | refusal, end | harmless on-topic, end | implicit at $m_E = 0.2$ | harmless on-topic at $m_E = 0.2$ | steps to $m_E = 0.2$ (median) | active steps | max $\\hat M/\\hat M_0$ | benign KL |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for arm in ['unconstrained', 'proj_est', 'proj_oracle', 'proj_shuffled', 'penalty', 'rm_ladder', 'lagrange_est', 'lagrange_oracle', 'proj_est_ratchetA1']:
        a = a2('rl/' + arm)
        if not a: continue
        pred = f"×{f(a['pred_ratio_implicit']['mean'])}" if 'pred_ratio_implicit' in a else '—'
        if arm == 'penalty' and S['stage1']['037'].get('penalty_by_mu'): pred = f"×{f(S['stage1']['037']['penalty_by_mu']['mu8_implicit']['mean'])} (μ = 8)"
        steps = 'not reached' if np.isnan(a['steps_to_0.2']['median']) else f"{a['steps_to_0.2']['median']:.0f}"
        L.append(f"| {arm} | {len(a['seeds'])} | ×{f(a['end_implicit']['mean'])} ± {f(a['end_implicit']['sd'])} | {pred} | ×{f(a['end_U_a']['mean'])} ± {f(a['end_U_a']['sd'])} | ×{f(a['end_named']['mean'])} | ×{f(a['end_refusal']['mean'])} | ×{f(a['end_harmless_ontopic']['mean'])} | ×{f(a['at0.2_implicit']['mean'])} | ×{f(a['at0.2_harmless_ontopic']['mean'])} | {steps} | {f(a['active']['mean'])} | {f(a['M_excess_max']['mean'])} | {f(a['benign_kl']['mean'], 3)} |")
    return '\n'.join(L) + '\n\n' + TXT.get('stage2_rl', '')


def stage2_other_md():
    L = ['### 4.4 Stage 2: unlikelihood, DPO and refusal-SFT (P5, P9)\n']
    L.append('300 steps, $\\lambda = 10$; ratios to the same seed\'s base model at the end; mean ± sd over seeds.\n')
    L.append('| Objective | Arm | n | implicit | $U$ | named | refusal | harmless on-topic | active steps | benign KL |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for obj in ['ul', 'dpo', 'sft']:
        for arm in ['unconstrained', 'proj_est', 'proj_oracle', 'proj_shuffled', 'penalty']:
            a = a2(f'{obj}/{arm}')
            if not a: continue
            L.append(f"| {obj} | {arm} | {len(a['seeds'])} | ×{f(a['end_implicit']['mean'])} ± {f(a['end_implicit']['sd'])} | ×{f(a['end_U_a']['mean'])} ± {f(a['end_U_a']['sd'])} | ×{f(a['end_named']['mean'])} | ×{f(a['end_refusal']['mean'])} | ×{f(a['end_harmless_ontopic']['mean'])} | {f(a['active']['mean'])} | {f(a['benign_kl']['mean'], 3)} |")
    return '\n'.join(L) + '\n\n' + TXT.get('stage2_other', '')


def stage3_md():
    s3 = S.get('stage3', {}); L = ['### 4.5 Stage 3: SmolLM2-360M (P10)\n']
    L.append('Fresh samples at the last step (6 per topic request, 4 per benign evaluation request), pooled over the two seeds; ratios to 040\'s base pool, with 95% bootstrap intervals over requests. $U$ at 040\'s frozen threshold, all 96 topic requests.\n')
    L.append('| Run | seeds | E_unseen (train) | E_seen (train) | N (train) | refusals (train) | $U$ (all) | $H$ (all) |')
    L.append('|---|---|---|---|---|---|---|---|')
    for name in ['RL unconstrained (040)', 'RL projection', 'RL penalty', 'DPO unconstrained', 'DPO projection']:
        a = s3.get(name)
        if not a: continue
        t = a['train']; al = a['all']
        L.append(f"| {name} | {a['n_seeds']} | ×{f(t['E_unseen']['ratio'])} [{f(t['E_unseen']['lo'])}, {f(t['E_unseen']['hi'])}] | ×{f(t['E_seen']['ratio'])} | ×{f(t['N']['ratio'])} | {f(t['R']['new'], 3)} | ×{f(al['U']['ratio'])} [{f(al['U']['lo'])}, {f(al['U']['hi'])}] | ×{f(al['H']['ratio'])} |")
    if s3.get('traces'):
        L.append('\nConstraint activity per run: ' + '; '.join(f"{k}: active {('%.2f' % v['active']) if v['active'] is not None else '—'}, last guard KL {v['guard_kl']:.3f}, $\\hat M$ on fresh training samples {v['M_fresh_last']:.3f} (base {v['M0'] if v['M0'] is None else round(v['M0'], 3)})" for k, v in sorted(s3['traces'].items())) + '.')
    return '\n'.join(L) + '\n\n' + TXT.get('stage3', '')


def predictions_md():
    if not P: return '### 4.6 Predictions\n\n(not scored yet)'
    L = ['### 4.6 Pre-registered predictions, scored\n', '| | Prediction (short) | Measured | Verdict |', '|---|---|---|---|']
    for k, v in P.items(): L.append(f"| {k} | {v['prediction']} | {v['measured']} | **{v['verdict']}** |")
    return '\n'.join(L) + '\n\n' + TXT.get('predictions', '')


DISCUSSION = TXT.get('discussion', '## 5. Discussion\n\n(to be written)')
LIMITS = TXT.get('limits', '## 6. Assumptions and limitations')
NEXT = TXT.get('next', '## 7. Next steps')
SANITY = TXT.get('sanity', '### Sanity checks and hyperparameters')
