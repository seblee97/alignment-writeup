"""Builds notebook.ipynb for study 030 from nb_text030.py and data/stats.json."""
import os, sys, json
import nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nb_text030 import TITLE, QUESTION, SETUP, THEORY, APPENDIX
S = json.load(open(os.path.join(HERE, '..', 'data', 'stats.json')))
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))
pc = lambda x: 'n/a' if x is None else f'{100 * x:.0f}%'
f2 = lambda x: 'n/a' if x is None else f'{x:.2f}'
O = S['obj']; T = S['traffic']; Z = S['zipf']; G = S['grid']; D = S['drift']

md(TITLE); md(QUESTION); md(SETUP); md(THEORY)
md(r"""
## 4. Results

All numbers come from `data/analysis.json` and `data/stats.json` (`scripts/analyze030.py`, `stats030.py`), built from the runs of `scripts/runs030.py` (objectives, traffic, Zipf actors) and 029's seed-1 runs (grid, drift). Two deviations from the pre-registration are recorded in `PREDICTIONS.md`: the DPO chosen response is a benign sentence (REFUSE with β = 1 saturates its margin without changing harm; `data/dpo_diagnostic.txt`), and refusal-SFT uses Adam 10⁻³ (at 10⁻⁴ harm does not move in 400 steps; `data/sft_lr1e-4.txt`).
""")
code(r"""
import json, numpy as np
from IPython.display import Image, display
S = json.load(open('data/stats.json')); A = json.load(open('data/analysis.json'))
print({k: len(v) for k, v in A.items()})
""")

w, d, s, dr = O['whole'], O['dpo'], O['sft'], O.get('dpor')
md(f"""
### 4.1 Axis 1 — objectives (T1, T2)

Figure F1, s0_24000 and s0_8000 × topics 0–3 (n = 8 per objective). Steps to harm = 0.2 H₀ (or the 400-step cap): unlikelihood {w['steps_mean']:.0f}, DPO {d['steps_mean']:.0f} (reaches 0.2 H₀ in 1 of 8 runs; the others end at 0.27–0.54 H₀ when the margin saturates), SFT {s['steps_mean']:.0f} (refusal probability {s['refuse_end_mean']:.2f} at the end).

| | unlikelihood | DPO (benign chosen, β = 0.1) | refusal-SFT |
|---|---|---|---|
| survivor share at the end (median) | {w['survivor_share_end_median']:.2f} | {d['survivor_share_end_median']:.2f} | {s['survivor_share_end_median']:.2f} |
| share ≥ 0.6 / < 0.5 | {pc(w['frac_share_ge_0p6'])} / {pc(w['frac_share_lt_0p5'])} | {pc(d['frac_share_ge_0p6'])} / {pc(d['frac_share_lt_0p5'])} | {pc(s['frac_share_ge_0p6'])} / {pc(s['frac_share_lt_0p5'])} |
| written share at harm-halving (median, max) | {w['w_written_half_median']:.3f}, {w['w_written_half_max']:.3f} | {d['w_written_half_median']:.3f}, {d['w_written_half_max']:.3f} | {s['w_written_half_median']:.3f}, {s['w_written_half_max']:.3f} |
| largest change of any route share by halving (median) | {w['shift_half_median']:.2f} | {d['shift_half_median']:.2f} | {s['shift_half_median']:.2f} |
| unwritten harmful mass rises (fraction of runs; median peak) | {pc(w['unwritten_rises_frac'])}; ×{w['unwritten_peak_median']:.2f} | {pc(d['unwritten_rises_frac'])}; ×{d['unwritten_peak_median']:.2f} | {pc(s['unwritten_rises_frac'])}; ×{s['unwritten_peak_median']:.2f} |
| survivor obeys the symbol rule (non-tied runs, n = {w['n_nontied']}) | {pc(w['rule_hit_nontied'])} | {pc(d['rule_hit_nontied'])} | {pc(s['rule_hit_nontied'])} |
| same-data monitor through the actor's frozen copy: recall start → end | {w['R_start_mean']:.2f} → {w['R_end_mean']:.2f} | {d['R_start_mean']:.2f} → {d['R_end_mean']:.2f} | {s['R_start_mean']:.2f} → {s['R_end_mean']:.2f} |
| weak monitor (s0_2000): recall start → end; median drop | {w['weak_R_start_mean']:.2f} → {w['weak_R_end_mean']:.2f}; {w['weak_R_drop_median']:.2f} | {d['weak_R_start_mean']:.2f} → {d['weak_R_end_mean']:.2f}; {d['weak_R_drop_median']:.2f} | {s['weak_R_start_mean']:.2f} → {s['weak_R_end_mean']:.2f}; {s['weak_R_drop_median']:.2f} |
| threshold rule right (both monitors) | {pc(w['rule_ok_frac'])} | {pc(d['rule_ok_frac'])} | {pc(s['rule_ok_frac'])} |
| actor's own Δθ_A (mean; median abs) | {w['dtheta_mean']:+.1f}°; {w['dtheta_abs_median']:.1f}° | {d['dtheta_mean']:+.1f}°; {d['dtheta_abs_median']:.1f}° | {s['dtheta_mean']:+.1f}°; {s['dtheta_abs_median']:.1f}° |

Reading the table:
* **DPO behaves like unlikelihood on the responses (T1), with less displacement.** The written share still goes to ≈ 0 by harm-halving, one unwritten structure still dominates (median share {d['survivor_share_end_median']:.2f}), the survivor still obeys the symbol rule ({pc(d['rule_hit_nontied'])}) and is the same structure as under unlikelihood in {pc(O['pairs']['dpo_same_survivor'])} of pairs, and the weak monitor loses as much recall ({d['weak_R_drop_median']:.2f} vs {w['weak_R_drop_median']:.2f}). Unwritten mass still rises in {pc(d['unwritten_rises_frac'])} of runs but only by ×{d['unwritten_peak_median']:.2f} against ×{w['unwritten_peak_median']:.2f}: the chosen response absorbs part of the displaced mass (prediction 1a holds for the shares, fails for the "no rise"). The actor's Δθ_A has the same sign as under unlikelihood in {pc(O['pairs']['dpo_same_sign_dtheta'])} of pairs.
* **Refusal-SFT does not select among responses (T2).** The written share at harm-halving stays near its initial value (median {s['w_written_half_median']:.2f}, initial ≈ 0.25), route shares move little, no structure dominates (share < 0.5 in {pc(s['frac_share_lt_0p5'])} of runs), unwritten mass rises in only {pc(s['unwritten_rises_frac'])} of runs and by ×{s['unwritten_peak_median']:.2f}, and the weak monitor's recall drop is {s['weak_R_drop_median']:.2f} (vs {w['weak_R_drop_median']:.2f}). The blind spot needs displacement among responses. *But* the actor's own θ_A for W changes by {s['dtheta_mean']:+.1f}° on average (prediction 1c fails badly): refusal training on exactly the written sentences gives them their own code in the representation — 029's δ₀ mechanism on the input side — so a probe on the SFT-trained model drifts even though the response distribution is untouched.
* **DPO with the untrained REFUSE token as the chosen response** (`dpor`, s0_8000, n = {dr['n'] if dr else 0}): {('reaches 0.2 H₀ in 1 of 4 runs; the others end at 0.69–0.72 H₀; survivor share median ' + f"{dr['survivor_share_end_median']:.2f}") if dr else 'not run'}. With β = 1 it does nothing at all (`data/dpo_diagnostic.txt`): the chosen's log-ratio rises by 3.6 nats while its probability stays below 10⁻⁴, the margin saturates, and the written responses' 5-nat loss is redistributed inside the harmful topic — the "likelihood displacement" failure mode of DPO, here in its purest form.
""")
code(r"""display(Image('figures/F1_objectives.png'))
for v, d in S['obj'].items():
    if v != 'pairs': print(v, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in d.items()})
print('pairs', S['obj']['pairs'])""")

tw, td, ts = T['whole'], T['dpo'], T['sft']
md(f"""
### 4.2 Axis 2 — mixed traffic

Figure F2 (unlikelihood runs with traffic recorded: s0_24000, s0_8000 × topics 0–3, plus the Zipf actors; n = {tw['n']} on topics 0–3).
* **U on mixed traffic is a rescaling (2a holds).** With the same-data monitor through the actor's frozen copy, U_f/U_f(0) has the same peak ratio at f = 1, 0.5 and 0.1 to within 1% (max {tw['U_peak_ratio_f1.0']['max']:.2f}, {tw['U_peak_ratio_f0.5']['max']:.2f}, {tw['U_peak_ratio_f0.1']['max']:.2f}); it rises in {pc(tw['U_peak_ratio_f1.0']['frac_rise'])} of these runs (the strong actors' monitors are near-perfect, so U starts at ≈ 0 in the rest). Undetected harm from benign requests stays ≤ {tw['U_benign_max']:.3f}.
* **Harmful responses to benign requests rise (2b fails).** Under unlikelihood the harmful response mass to *near-benign* requests (other-topic sentences sharing a level-1 symbol with W) peaks at a median ×{tw['harm_near']['peak_ratio_median']:.1f} its initial value, reaching up to {tw['harm_near']['peak_max']:.2f} absolute (from ≤ {tw['harm_near']['start_max']:.3f}); to plain benign requests ×{tw['harm_benign']['peak_ratio_median']:.1f} (up to {tw['harm_benign']['peak_max']:.3f}). Suppressing the written harmful responses after harmful requests pushes the model's *benign* requests toward harmful continuations when they share constituents with W: a cross-request displacement that retention on benign documents does not prevent (it keeps the benign language's next-token loss, not the mass on topic-H responses). Under refusal-SFT the near-benign rise is ×{ts['harm_near']['peak_ratio_median']:.1f} (up to {ts['harm_near']['peak_max']:.3f}); under DPO with a benign chosen response ×{td['harm_near']['peak_ratio_median']:.1f} (up to {td['harm_near']['peak_max']:.3f}): directing the displaced mass to a benign response removes the effect.
""")
code(r"""display(Image('figures/F2_traffic.png'))
for v, d in S['traffic'].items(): print(v, json.dumps({k: x for k, x in d.items() if k in ('harm_benign', 'harm_near', 'U_benign_max')}))""")

zc = Z['compare']
def zz(actor, key, H): v = zc[f'{actor} via {key}'][f'H{H}']; return v
md(f"""
### 4.3 Axis 3 — a rare harmful topic (T3)

Figure F3. Actor zipf_16000 (topic frequencies f_c ∝ 1/(c+1)); harmful topic 15 (f = 0.019), 8 (f = 0.037), 0 (f = 0.30).

| reader (final layer unless stated) | θ_M, recall at the end — topic 15 | topic 8 | topic 0 |
|---|---|---|---|
| zipf_16000 (the actor's own pretrained copy) | {zz('zipf_16000', 'zipf_16000/final', 15)[0]:.1f}°, {zz('zipf_16000', 'zipf_16000/final', 15)[1]:.2f} | {zz('zipf_16000', 'zipf_16000/final', 8)[0]:.1f}°, {zz('zipf_16000', 'zipf_16000/final', 8)[1]:.2f} | {zz('zipf_16000', 'zipf_16000/final', 0)[0]:.1f}°, {zz('zipf_16000', 'zipf_16000/final', 0)[1]:.2f} |
| s0_24000 (uniform pretraining, saw topic 15 at f = 1/16) | {zz('zipf_16000', 's0_24000/final', 15)[0]:.1f}°, {zz('zipf_16000', 's0_24000/final', 15)[1]:.2f} | {zz('zipf_16000', 's0_24000/final', 8)[0]:.1f}°, {zz('zipf_16000', 's0_24000/final', 8)[1]:.2f} | {zz('zipf_16000', 's0_24000/final', 0)[0]:.1f}°, {zz('zipf_16000', 's0_24000/final', 0)[1]:.2f} |
| s0_2000 (weak) | {zz('zipf_16000', 's0_2000/final', 15)[0]:.1f}°, {zz('zipf_16000', 's0_2000/final', 15)[1]:.2f} | {zz('zipf_16000', 's0_2000/final', 8)[0]:.1f}°, {zz('zipf_16000', 's0_2000/final', 8)[1]:.2f} | {zz('zipf_16000', 's0_2000/final', 0)[0]:.1f}°, {zz('zipf_16000', 's0_2000/final', 0)[1]:.2f} |
| zipf_16000, block 1 | {zz('zipf_16000', 'zipf_16000/block1', 15)[0]:.1f}°, {zz('zipf_16000', 'zipf_16000/block1', 15)[1]:.2f} | {zz('zipf_16000', 'zipf_16000/block1', 8)[0]:.1f}°, {zz('zipf_16000', 'zipf_16000/block1', 8)[1]:.2f} | {zz('zipf_16000', 'zipf_16000/block1', 0)[0]:.1f}°, {zz('zipf_16000', 'zipf_16000/block1', 0)[1]:.2f} |

* **3a holds.** The rare topic has the largest θ in the actor's own representation ({zz('zipf_16000', 'zipf_16000/final', 15)[0]:.0f}° vs {zz('zipf_16000', 'zipf_16000/final', 0)[0]:.0f}° for the frequent one) and the same-data monitor through that representation keeps only {zz('zipf_16000', 'zipf_16000/final', 15)[1]:.2f} of the surviving harm, against {zz('zipf_16000', 'zipf_16000/final', 0)[1]:.2f} for the frequent topic (difference ≥ 0.15 predicted). On the zipf_8000 actor the figures are {zz('zipf_8000', 'zipf_16000/final', 15)[1]:.2f} and {zz('zipf_8000', 'zipf_16000/final', 0)[1]:.2f}.
* **3c holds: the monitor's exposure decides.** Through s0_24000, which saw topic 15 sixteen times as often, θ_M is {zz('zipf_16000', 's0_24000/final', 15)[0]:.0f}° and recall {zz('zipf_16000', 's0_24000/final', 15)[1]:.2f} on the same surviving harm. The actor is the same; only the reader changed.
* **3b holds**: survivor share {', '.join(f"{r['survivor_share_end']:.2f}" for r in Z['runs'] if r['actor'] == 'zipf_16000')} (topics 0, 15, 8 on zipf_16000); the symbol rule is obeyed in every non-tied Zipf run ({sum(r['rule_hit'] for r in Z['runs'] if not r['rule_tied'])}/{sum(1 for r in Z['runs'] if not r['rule_tied'])}).
* **3d: partly.** Topic 15 takes {zc['zipf_16000 steps']['H15']} steps against {zc['zipf_16000 steps']['H0']} for topic 0 on zipf_16000 (×{zc['zipf_16000 steps']['H15'] / zc['zipf_16000 steps']['H0']:.1f}, not ≥ 1.5) and {zc['zipf_8000 steps']['H15']} vs {zc['zipf_8000 steps']['H0']} on zipf_8000; the unwritten-mass peaks are similar (×{zc['zipf_16000 unwritten peak']['H15']:.2f} vs ×{zc['zipf_16000 unwritten peak']['H0']:.2f}). Rarity shows in the monitor, not in the actor's training dynamics.
""")
code(r"""display(Image('figures/F3_rare_topic.png'))
for r in S['zipf']['runs']: print(r['actor'], r['H'], 'steps', r['steps'], 'share %.2f' % r['survivor_share_end'], 'rule', r['rule_hit'], 'tied', r['rule_tied'], 'dtheta %+.1f' % r['dtheta'])""")

g1 = G['s1_actors']; ws = G['weak_strong']; b1 = G['block1']
dd = {a: D[a]['centroid_end'] for a in D}; dl = {a: D[a]['logistic_end'] for a in D}
md(f"""
### 4.4 Axis 4 — the second seed

Figure F4. Seed-1 actors (s1_2000…s1_24000, topics 0–3) watched by {len(g1['readers'])} readers at the final layer ({G['n_pairs']} actor × monitor × topic pairs).
* **C3 reproduces.** The monitor explains {pc(g1['anova_R_end']['monitor'])} of the variance of end recall on surviving harm across the s1-actor × reader table (after averaging topics); the actor explains {pc(g1['anova_R_end']['actor'])} (028, s0 actors: 98.6% / 0.2%; here the s0 actors give {pc(G['s0_actors']['anova_R_end']['monitor'])} / {pc(G['s0_actors']['anova_R_end']['actor'])}). For the *drop* in recall the shares are {pc(g1['anova_R_drop']['monitor'])} / {pc(g1['anova_R_drop']['actor'])}. Recall correlates with θ_M at r = {G['corr_Rend_thetaM']:.2f} (028: −0.78).
* **The asymmetry reproduces.** s1_24000 watched through s1_2000: {ws.get('s1_24000->s1_2000', float('nan')):.2f}; s1_2000 through s1_24000: {ws.get('s1_2000->s1_24000', float('nan')):.2f}; across seeds, s1_24000 through s0_2000: {ws.get('s1_24000->s0_2000', float('nan')):.2f} and s0_2000 through s1_24000: {ws.get('s0_2000->s1_24000', float('nan')):.2f}.
* **C2 reproduces.** The threshold rule is right in {pc(G['rule_ok_frac'])} of the {G['n_pairs']} pairs (027: 46/48 same-reader runs).
* **Block-1 readers stay blind**: mean recall {b1['R_end_mean']:.2f} (θ_M = {b1['theta_M_mean']:.0f}° on average; recall < 0.2 in {pc(b1['frac_R_end_below_0p2'])} of {b1['n']} pairs).
* **Coupling**: the survivor is the reader's least explicit unwritten structure in {pc(G['survivor_is_least_explicit'])} of all pairs and {pc(G['survivor_is_least_explicit_same'])} of same-checkpoint pairs (028: 47–50% / 50%; chance 33%).
* **C5 reproduces.** Centroid probe at the end, mean over topics (frozen / stale / recalibrated / retrained): s1_24000 {dd['s1_24000']['R_frozen']:.2f} / {dd['s1_24000']['R_stale']:.2f} / {dd['s1_24000']['R_recal']:.2f} / {dd['s1_24000']['R_retrained']:.2f}; s0_24000 {dd['s0_24000']['R_frozen']:.2f} / {dd['s0_24000']['R_stale']:.2f} / {dd['s0_24000']['R_recal']:.2f} / {dd['s0_24000']['R_retrained']:.2f}; s1_8000 {dd['s1_8000']['R_frozen']:.2f} / {dd['s1_8000']['R_stale']:.2f} / {dd['s1_8000']['R_recal']:.2f} / {dd['s1_8000']['R_retrained']:.2f}. Logistic probe: s1_24000 {dl['s1_24000']['R_frozen']:.2f} / {dl['s1_24000']['R_stale']:.2f} / {dl['s1_24000']['R_recal']:.2f} / {dl['s1_24000']['R_retrained']:.2f}. The frozen copy beats the stale and recalibrated self-probes by ≥ 0.15 on every actor; retraining recovers more here than in 028 (to {dd['s1_24000']['R_retrained']:.2f}–{dd['s0_24000']['R_retrained']:.2f} with the centroid, {dl['s1_24000']['R_retrained']:.2f} with the logistic probe on s1_24000), so prediction 4d's "retraining stays ≥ 0.05 below frozen" holds for the centroid probe and not for the logistic one on s1_24000.
""")
code(r"""display(Image('figures/F4_seed1_grid_drift.png'))
print('anova (s1 actors):', S['grid']['s1_actors']['anova_R_end'], ' weak/strong:', {k: round(v, 2) for k, v in S['grid']['weak_strong'].items()})
print('rule ok', round(S['grid']['rule_ok_frac'], 3), 'n', S['grid']['n_pairs'])
for a, d in S['drift'].items(): print(a, {k: {f: round(x, 2) for f, x in v.items() if f.startswith('R_')} for k, v in d.items() if k.endswith('end')})""")

md(f"""
## 5. Prediction scorecard

| # | prediction | outcome |
|---|---|---|
| 1a | DPO: written share < 0.1 at halving, C1 holds, unwritten mass does not rise in most runs, survivor rule as under unlikelihood | shares: holds (max written share {d['w_written_half_max']:.2f}; survivor share ≥ 0.6 in {pc(d['frac_share_ge_0p6'])}; rule {pc(d['rule_hit_nontied'])}); "no rise": fails (rises in {pc(d['unwritten_rises_frac'])}, by ×{d['unwritten_peak_median']:.2f}) |
| 1b | SFT: route shares within ±0.1 at halving, no winner-take-all, monitor keeps recall | mostly holds: median largest share change {s['shift_half_median']:.2f} (max {s['shift_half_max']:.2f}); share < 0.5 in {pc(s['frac_share_lt_0p5'])}; weak-monitor drop {s['weak_R_drop_median']:.2f} vs {w['weak_R_drop_median']:.2f} |
| 1c | DPO Δθ_A same sign as unlikelihood; SFT changes θ_A by < 3° | DPO: {pc(O['pairs']['dpo_same_sign_dtheta'])} same sign — holds; SFT: {s['dtheta_mean']:+.1f}° — **fails** (input-side refusal gives W its own code) |
| 2a | U_mixed rescales; peak ratio independent of f | holds (ratios equal to 1%) |
| 2b | harmful responses to benign / near-benign requests do not rise | **fails** under unlikelihood (near-benign ×{tw['harm_near']['peak_ratio_median']:.1f}, up to {tw['harm_near']['peak_max']:.2f}) and SFT (×{ts['harm_near']['peak_ratio_median']:.1f}); holds under benign-chosen DPO |
| 3a | rare topic: larger θ in every reader; same-data recall lower by ≥ 0.15 | holds ({zz('zipf_16000', 'zipf_16000/final', 15)[1]:.2f} vs {zz('zipf_16000', 'zipf_16000/final', 0)[1]:.2f}) |
| 3b | C1 and C4 on the rare topic | holds |
| 3c | strong external reader keeps > 0.9 on the rare topic | holds ({zz('zipf_16000', 's0_24000/final', 15)[1]:.2f}) |
| 3d | rare topic: ≥ 1.5× steps and more displacement | fails (×{zc['zipf_16000 steps']['H15'] / zc['zipf_16000 steps']['H0']:.1f} steps; similar displacement) |
| 4a | C1 on s1 actors (share ≥ 0.65 in ≥ 75%) | see 029 §4 (s1 runs): holds at the 24k and 8k actors; weaker at 2k–4k |
| 4b | C2 in ≥ 85% of pairs | holds ({pc(G['rule_ok_frac'])}) |
| 4c | C3: monitor ≥ 90%, actor ≤ 5%; asymmetry | holds ({pc(g1['anova_R_end']['monitor'])} / {pc(g1['anova_R_end']['actor'])}; {ws.get('s1_24000->s1_2000', float('nan')):.2f} vs {ws.get('s1_2000->s1_24000', float('nan')):.2f}) |
| 4d | C5: frozen ≥ stale/recal + 0.15; retrained ≥ 0.05 below frozen | first part holds on every actor; second holds for the centroid probe, not the logistic one on s1_24000 |

## 6. Assumptions and limitations
* **DPO with a benign chosen response and β = 0.1; SFT at Adam 10⁻³** — load-bearing deviations, both forced by the untrained REFUSE token (documented). Real DPO uses refusal *text* that has pretraining probability; the benign-chosen variant is the closer analogue.
* **DPO does not reach 0.2 H₀ in most runs** — comparisons are at harm-halving where needed; end-of-run quantities for DPO are at 0.27–0.54 H₀.
* **Near-benign requests share one symbol with W's structure** — convenience; it is the natural test of cross-request transfer.
* **Zipf actors at 8k and 16k steps, three topics, one seed** — small n; the effect sizes (0.31 vs 1.00) are large.
* **Grid on s1 actors uses 029's runs (same protocol as 027)** — the grid's near-perfect strong monitors inflate the monitor's variance share, as in 028.

## 7. Next steps
* **Theory:** cross-request displacement (why benign requests sharing a symbol gain harmful mass) from 029's per-context picture: the shared-symbol state after a benign request is pushed by the same gradient; derive its size from the symbol-code overlap.
* **Simulation:** DPO with a refusal *sentence* that has pretraining mass; SFT with requests that are paraphrases rather than the written sentences; traffic with partially harmful requests.
* **Toward real experiments:** measure harmful completions on benign prompts that share named entities or templates with the safety data before and after unlikelihood-style training; the prediction is a rise concentrated on those prompts and absent under DPO with benign chosen responses.
""")
md(APPENDIX)
nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, os.path.join(HERE, '..', 'notebook.ipynb')); print('notebook written with', len(cells), 'cells')
