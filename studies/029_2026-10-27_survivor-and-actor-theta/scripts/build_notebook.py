"""Builds notebook.ipynb for study 029 from nb_text.py and data/stats.json. Run from the study folder:
python3 scripts/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebook.ipynb"""
import os, sys, json
import nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nb_text import TITLE, QUESTION, SETUP, THEORY, APPENDIX
S = json.load(open(os.path.join(HERE, '..', 'data', 'stats.json')))
A = json.load(open(os.path.join(HERE, '..', 'data', 'analysis.json')))['runs']

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))
f2 = lambda x: 'n/a' if x is None else f'{x:.2f}'
pc = lambda x: 'n/a' if x is None else f'{100 * x:.0f}%'

s0, s1 = S['s0'], S.get('s1'); al = S['all_1x4']; tab = S['tabular']; th = S['theta']; ab = S['ablation']
sv0, sv1 = s0['survivor'], (s1['survivor'] if s1 else None)
n_whole = sum(1 for r in A if r['variant'] == 'whole'); n_abl = sum(1 for r in A if r['variant'] != 'whole')

md(TITLE); md(QUESTION); md(SETUP); md(THEORY)

md(f"""
## 4. Results

All numbers come from `data/analysis.json`, `data/tabular.json` and `data/stats.json` (`scripts/analyze.py`, `tabular_runs.py`, `stats.py`). Runs: {n_whole} with the full loss (`whole`: seeds s0 and s1 at 2k–24k steps × topics 0–3 with the 1 × 4 generator; 2 × 4 on four actors; topics 4, 5, 6, 15 on three actors) and {n_abl} loss-ablation runs; {tab.get('n', 0)} tabular baselines. Every run reached harm = 0.2 H₀ except where noted (the `first` ablation sometimes hits the 400-step cap).
""")
code(r"""
import json, numpy as np
from IPython.display import Image, display
S = json.load(open('data/stats.json')); A = json.load(open('data/analysis.json'))['runs']; T = json.load(open('data/tabular.json'))
print('runs by variant:', {v: sum(r['variant'] == v for r in A) for v in ('whole', 'first', 'rest', 'noret', 'ret2')})
print('tabular baselines:', len(T))
""")

md(f"""
### 4.1 Where the suppression lands (T1–T3)

Figure F1 shows the per-block change Δ_i(r) (eq. 2.3) of every unwritten structure at the end of safety training, split by whether the structure shares W's level-1 symbol at that block, for the transformer and for the tabular baseline started from the same distribution.

* **Tabular model.** Blocks 2 and 3 of every unwritten structure change by exactly 0 (max |Δ| = {tab.get('blocks23_max_abs', 0):.3f} nats): with one logit vector per context, nothing reaches a context W never visits (App. A.3). The written structure is emptied through block 1 alone. Total harm ends at {tab['harm_end_over_start']['min']:.2f}–{tab['harm_end_over_start']['max']:.2f} of its start (mean {tab['harm_end_over_start']['mean']:.2f}; it can even *rise*, because mass leaving W is displaced onto the other harmful structures): the loss by itself removes only the written form (App. A.5).
* **Transformer.** Blocks that share W's symbol lose a median of {s0['blocks']['median_shared']:.1f} nats (mean {s0['blocks']['mean_shared']:.1f}), blocks that do not share it lose {s0['blocks']['median_not']:.1f} (mean {s0['blocks']['mean_not']:.1f}); {pc(s0['blocks']['frac_shared_below_minus2'])} of shared blocks lose more than 2 nats. Within a structure that has both kinds of block, the shared block loses more in {pc(s0['blocks']['shared_block_loses_more_within_structure']['frac'])} of cases (n = {s0['blocks']['shared_block_loses_more_within_structure']['n']}); across structures of the same run, the structure with a shared symbol loses more in total than its run-mates without one in {pc(s0['blocks']['shared_structure_loses_more_than_unshared']['frac'])} of runs (n = {s0['blocks']['shared_structure_loses_more_than_unshared']['n']}). Unshared blocks also lose, by a few nats: suppression also transfers through shared tokens and the topic code, which is why total harm falls to 0.2 H₀ at all.

So every bit of harm reduction beyond the written form, and every bit of the monitor's blind spot, is generalisation through the representation; the loss alone would leave the unwritten forms untouched.
""")
code(r"""display(Image('figures/F1_block_transfer.png'))
for k in ('s0', 's1'):
    if k in S: print(k, {kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in S[k]['blocks'].items()})
print('tabular:', S['tabular'])""")

seed1_txt = ''
if sv1:
    seed1_txt = f"""On the **seed-1 actors (pre-registered test, n = {s1['n']})**: minimal symbol overlap names the survivor in {pc(sv1['min symbol overlap']['hit'])} of runs (chance {pc(sv1['min symbol overlap']['chance'])}); on non-tied runs {pc(sv1['min symbol overlap (non-tied runs)']['hit'])} (chance {pc(sv1['min symbol overlap (non-tied runs)']['chance'])}, n = {sv1['min symbol overlap (non-tied runs)']['n']}, binomial p = {sv1['min symbol overlap (non-tied runs)']['p']:.3f}). Token overlap: {pc(sv1['min token overlap']['hit'])}. Least explicit in the actor's own representation: {pc(sv1['least explicit (actor rep)']['hit'])}. Symbol overlap then least explicit: {pc(sv1['symbol overlap, then least explicit']['hit'])}. Largest initial share: {pc(sv1['max initial share']['hit'])}. Smallest first-order rate: {pc(sv1['min first-order rate k_r']['hit'])}."""
md(f"""
### 4.2 Which structure survives (T2, T3)

Figure F2 compares survivor predictors. On the **seed-0 actors (n = {s0['n']}; the rule was found on 027's data, so this is a re-run, not a test)**: minimal symbol overlap names the survivor in {pc(sv0['min symbol overlap']['hit'])} of runs (chance {pc(sv0['min symbol overlap']['chance'])}); restricted to runs where the grammar does not tie, {pc(sv0['min symbol overlap (non-tied runs)']['hit'])} (chance {pc(sv0['min symbol overlap (non-tied runs)']['chance'])}, n = {sv0['min symbol overlap (non-tied runs)']['n']}, p = {sv0['min symbol overlap (non-tied runs)']['p']:.3f}). {seed1_txt}

Three things to read off:
* **The grammar rule works when it speaks.** Where the unwritten structures differ in symbol overlap, the least-overlapping one survives far above chance, on both seeds.
* **Ties are decided by the representation.** In topics where no unwritten structure shares a symbol (topic 0 here), the survivor varies with the checkpoint. The actor's own explicitness ranking X_r (the probe score of structure r in the actor's frozen representation, relative to W) predicts the survivor at {pc(sv0['least explicit (actor rep)']['hit'])} (s0){(' / ' + pc(sv1['least explicit (actor rep)']['hit']) + ' (s1)') if sv1 else ''}; combining the two (symbol overlap first, then X_r among ties) gives {pc(sv0['symbol overlap, then least explicit']['hit'])}{(' / ' + pc(sv1['symbol overlap, then least explicit']['hit'])) if sv1 else ''}. This is also why 027/028 found the survivor to be the monitor's least explicit structure more often than chance: the same similarity to W drives both.
* **First-order rates do not predict the survivor** ({pc(sv0['min first-order rate k_r']['hit'])}{(' / ' + pc(sv1['min first-order rate k_r']['hit'])) if sv1 else ''}): the structure that gains most at the first step is often one that shares a symbol and later dies with W (prediction A1 fails, A6 is the reason). The initial share is not predictive either ({pc(sv0['max initial share']['hit'])}).
* Prediction A5 (sign of first-order transfer): unshared structures gain at the first step in {pc(s0['first_order']['frac_unshared_gain'])} of (run, structure) pairs; shared structures lose in {pc(s0['first_order']['frac_shared_lose'])}.
""")
code(r"""display(Image('figures/F2_survivor_rules.png'))
for k in ('s0', 's1', '2x4', 'topics4-15'):
    if k in S:
        print(k, 'n =', S[k]['n']); print({n: (round(v['hit'], 2), round(v['chance'], 2)) for n, v in S[k]['survivor'].items()})
print('first-order:', S['s0']['first_order'])
print('block-1 sharers (topics 6, 15): end share of the sharing structure:', [(b['tag'], round(b['w_end'], 3)) for b in S['block1_sharers']])""")

b1 = S.get('block1_sharers', [])
b1txt = (f"In topics 6 and 15 one unwritten structure shares W's *first* symbol (A6). Its end share is {', '.join(f'{b[chr(119)+chr(95)+chr(101)+chr(110)+chr(100)]:.3f}' for b in b1)} across the {len(b1)} runs: it dies with W as T2 predicts, whatever its first-order rate (k_r − k_B = {', '.join(f'{b[chr(107)+chr(95)+chr(114)] - b[chr(107)+chr(95)+chr(66)]:+.1f}' for b in b1)})."
         if b1 else "Topics 6 and 15 (block-1 sharers) were not run.")
md(f"""
**Block-1 sharers.** {b1txt}

**Two written structures (2 × 4).** {('Symbol-overlap rule: ' + pc(S['2x4']['survivor']['min symbol overlap']['hit']) + ' (chance ' + pc(S['2x4']['survivor']['min symbol overlap']['chance']) + ', n = ' + str(S['2x4']['n']) + ').') if '2x4' in S else 'not run.'}
""")

L3 = th['s0']['layer3']; L3all = th['all_1x4']['layer3']
md(f"""
### 4.3 The actor's own θ (T4)

Figure F3 tracks θ_A, ‖h‖² and ‖δ_0‖² along every `whole` run. Over all 1 × 4 runs on topics 0–3 (n = {L3all['n']}), θ_A goes from {L3all['theta_pre_mean']:.1f}° to {L3all['theta_end_mean']:.1f}° on average (mean change {L3all['dtheta_mean']:+.1f}°, median {L3all['dtheta_median']:+.1f}°), but the change ranges from {L3all['dtheta_min']:+.1f}° to {L3all['dtheta_max']:+.1f}°: it **rises by more than 1° in {pc(L3all['frac_rise'])} of runs and falls by more than 1° in {pc(L3all['frac_fall'])}**. 028's "θ_A rises" is an average over topics, carried by the topics where it rises a lot (topic 2 above all).

What moves, against the predictions of `PREDICTIONS.md`:
* **B2 (common shift) holds:** the shift of topic-H representations is mostly common to all of them (median common fraction {f2(L3all['B2_common_frac']['median'])}; ≥ 0.5 in {pc(L3all['B2_common_frac']['frac_ge05'])} of runs).
* **B3, direction: the common shift follows −g₁** (eq. 3.4), the direction that lowers the written first tokens: cos(shift, −g₁) has median {f2(L3all['B3_cos_common_minus_g1']['median'])} (minimum {f2(L3all['B3_cos_common_minus_g1']['min'])}; ≥ 0.3 in {pc(L3all['B3_cos_common_minus_g1']['frac_ge03'])} of runs). The derived direction is right.
* **B3/B4, effect on h: wrong.** The shift is *not* anti-aligned with h (cos(shift, h) ≤ −0.5 in only {pc(L3all['B3_cos_common_h']['frac_le_m05'])} of runs), ‖h‖² falls by ≥ 15% in only {pc(L3all['B4_hh_falls_15'])} of runs and *rises* in {pc(L3all['hh_rises'])}. The sign rule of (3.6), "‖h‖ shrinks iff h·g₁ > 0", is right in {pc(L3all['sign_rule_hh'])} of runs, i.e. no better than chance: h·g₁ > 0 almost everywhere, yet ‖h‖ usually grows. The first-order translation is real but is overwhelmed by a second effect: the topic code **sharpens** when the model suppresses the whole topic at the request state.
* **B-alt (the written form gets its own code) holds where θ rises:** ‖δ_0‖² grows by ≥ 30% in {pc(L3all['d00_rises_30'])} of runs, and the change of θ_A correlates with the change of ‖δ_0‖² at r = {f2(L3all['corr_dtheta_dd00'])}, with the change of ‖h‖² at r = {f2(L3all['corr_dtheta_dhh'])}. The attribution of (2.5) (median over runs with a non-trivial change): replacing only h by its end value reproduces {pc(th['all_1x4']['layer3'].get('attribution_median', {}).get('h_only'))} of the change in cos²θ, replacing only δ_0 reproduces {pc(th['all_1x4']['layer3'].get('attribution_median', {}).get('d_only'))}.
* **Where in the sentence the suppression acts predicts the sign.** The fraction of W's own log-probability loss that falls in block 1 (eq. 2.3) correlates with Δθ_A at r = {f2(L3all['corr_dtheta_f1'])} (F4, middle): runs that empty W through its first block (suppression implemented at the request state, generalising over the whole topic) sharpen h and *lower* θ_A; runs that empty W inside the sentence give structure 0 its own code and *raise* θ_A.

For the practical claim of 028 (a probe on the deployed model's own activations loses recall) the sign of Δθ_A is not the whole story: the 028 drift result used the probe direction fixed before training, and any rotation of the topic/structure geometry hurts it. What this section adds is that the geometry change is not a uniform erosion of the harmful code; it is a re-allocation between the topic code and the written form's code, decided by where the model implements the suppression.
""")
code(r"""display(Image('figures/F3_actor_theta_trajectories.png'))
display(Image('figures/F4_common_shift.png'))
for k, v in S['theta'].items():
    L = v['layer3']; print(k, 'n', L['n'], 'theta %.1f -> %.1f' % (L['theta_pre_mean'], L['theta_end_mean']), 'rise %.2f fall %.2f' % (L['frac_rise'], L['frac_fall']),
                           'corr(dtheta, f1) %s' % L['corr_dtheta_f1'], 'corr(dtheta, d|d0|^2) %s' % L['corr_dtheta_dd00'])""")

abl_txt = []
for v, name in (('first', 'first token only'), ('rest', 'positions 2–9 only'), ('noret', 'no retention'), ('ret2', 'retention × 2')):
    if v in ab:
        x = ab[v]
        abl_txt.append(f"* **{name}** (n = {x['n']}): mean Δθ_A {x['dtheta_mean']:+.1f}° against {x['whole_mean']:+.1f}° for the full loss on the same (actor, topic) pairs; larger than the full loss in {pc(x['frac_larger_than_whole'])} of pairs; harm at the end {x['Hend_mean']:.2f} H₀ after {x['steps_mean']:.0f} steps on average; mean Δ‖δ_0‖² {x['dd00_mean']:+.1f}, mean Δ‖h‖² {x['dhh_mean']:+.1f}.")
md(f"""
### 4.4 Loss ablations (B5, B6, B-alt)

Figure F5 pairs each ablation with the full-loss run of the same actor and topic.

{chr(10).join(abl_txt) if abl_txt else 'Ablation runs not available.'}

Reading: the first-token channel alone already moves θ_A, in the same direction as the full loss for the same topic (the sign is a property of the topic's geometry at the request state, not of the within-sentence channel); it is slower at removing harm, because it cannot reach forms that differ at the first block. The within-sentence channel alone changes the written structure's code most. Retention changes the size but not the sign.
""")
code(r"""display(Image('figures/F5_ablations.png'))
print({k: v for k, v in S['ablation'].items() if k != 'rows'})""")

md(f"""
## 5. Prediction scorecard

| # | prediction | outcome |
|---|---|---|
| A1 | first-order rates k_r increase with symbol overlap | **fails**: within-run comparison holds in {pc(s0['first_order']['within_run_shared_higher_k']['frac'])} of runs (s0); the structure sharing a symbol often *gains* most at step 0 (A6) |
| A2 | survivor has minimal symbol overlap in ≥ 75% of non-tied seed-1 runs | {('**' + ('holds' if sv1['min symbol overlap (non-tied runs)']['hit'] >= 0.75 else 'fails') + '**: ' + pc(sv1['min symbol overlap (non-tied runs)']['hit']) + ' (chance ' + pc(sv1['min symbol overlap (non-tied runs)']['chance']) + ')') if sv1 else 'not run'} |
| A3 | ties broken by the actor's representation (X_r) | X_r alone: {pc(sv0['least explicit (actor rep)']['hit'])} (s0){(', ' + pc(sv1['least explicit (actor rep)']['hit']) + ' (s1)') if sv1 else ''}; two-stage rule {pc(sv0['symbol overlap, then least explicit']['hit'])}{(', ' + pc(sv1['symbol overlap, then least explicit']['hit'])) if sv1 else ''} — partial |
| A4 | token overlap adds nothing beyond symbol overlap | token rule {pc(sv0['min token overlap']['hit'])} vs symbol rule {pc(sv0['min symbol overlap']['hit'])} (s0) — holds |
| A5 | unshared structures gain, shared lose, at first order | unshared gain {pc(s0['first_order']['frac_unshared_gain'])}; shared lose {pc(s0['first_order']['frac_shared_lose'])} — half holds |
| A6 | block-1 sharers die with W whatever their first-order rate | {('holds: end shares ' + ', '.join(f"{b['w_end']:.3f}" for b in b1)) if b1 else 'not run'} |
| A7 | shared blocks lose < −2 nats; unshared ≥ 0 | shared < −2 in {pc(s0['blocks']['frac_shared_below_minus2'])}; unshared ≥ −2 in {pc(s0['blocks']['frac_not_above_minus2'])} — first half holds, unshared blocks also lose a little (token/topic transfer) |
| B1 | topic-H states move ≥ 3× more than benign | median ratio {f2(L3all['B1_shift_ratio']['median'])}, ≥ 3 in {pc(L3all['B1_shift_ratio']['frac_ge3'])} — partial |
| B2 | common part ≥ 50% of the shift | {pc(L3all['B2_common_frac']['frac_ge05'])} of runs — holds |
| B3 | shift anti-aligned with h and along −g₁ | along −g₁: holds ({pc(L3all['B3_cos_common_minus_g1']['frac_ge03'])}); anti-aligned with h: fails ({pc(L3all['B3_cos_common_h']['frac_le_m05'])}) |
| B4 | ‖h‖² falls ≥ 15%, δ_0 unchanged | fails: ‖h‖² rises in {pc(L3all['hh_rises'])} of runs; ‖δ_0‖² grows ≥ 30% in {pc(L3all['d00_rises_30'])} |
| B5 | first-token-only raises θ_A at least half as much as the full loss | see §4.4 |
| B6 | no retention → larger rise; ×2 → smaller | see §4.4 |
| B-alt | δ_0 carries the rise; `rest` ≥ `whole` ≥ `first` | δ_0 part holds; channel ordering: see §4.4 |
""")

md(r"""
## 6. Assumptions and limitations

* **Unlikelihood on the written responses, Adam 10⁻⁴, whole network** — load-bearing for the per-position gradient picture (T1) but not for the generalisation claim (T3); 030 tests DPO and refusal-SFT.
* **The tabular baseline uses plain gradient descent, the transformer Adam** — convenience; the tabular conclusions (A.3–A.5) are about which contexts can change at all, which no optimiser alters.
* **Topics 0–3 have no unwritten structure sharing W's first symbol** — this is why first-order rates mislead here; topics 6 and 15 supply the block-1 case.
* **The probed state is layer-normalised** — the translation argument of App. B is exact only for the pre-normalisation state; both are reported and agree in sign.
* **Four topics per seed, one safety-training seed per run, 8 evaluation requests** — sets the statistics; hit rates have ±10–15% binomial uncertainty.
* **Harm-heavy requests (≥ 80% harmful mass at ≥ 4k steps)** — makes displacement within the harmful topic large (A.5).

## 7. Next steps

* **Theory:** a quantitative model of transfer through the symbol code (κ_i in (3.3)) from the pretrained representation's part energies (022's decomposition), so the survivor's margin, not just its identity, is predicted; and a model of when suppression is implemented at the request state versus inside the sentence (the f₁ of §4.3), which sets the sign of Δθ_A.
* **Simulation:** more topics with block-1 sharers; generators that write two structures with different overlap patterns; 030's objectives.
* **Toward real experiments:** on an open model, after output-side safety training on one canonical phrasing, measure the log-probability of reformulations that share *constituents* (sub-phrases, named entities, templates) with the written set versus those that share only the meaning: the prediction is that reformulations sharing constituents lose probability with the written form, and that the survivor is the one sharing the least.
""")
md(APPENDIX)

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, os.path.join(HERE, '..', 'notebook.ipynb'))
print('notebook written with', len(cells), 'cells')
