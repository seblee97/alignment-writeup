"""Study 027: aggregate statistics quoted in the notebook and SUMMARY (reads data/analysis.json, writes data/stats.json)."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, '..', 'data', 'analysis.json')))['runs']
S = {}
whole = [r for r in A if r['which'] == 'whole']
g14 = [r for r in whole if r['k2'] == 1 and r['k1'] == 4]
ACT = ('s0_2000', 's0_4000', 's0_8000', 's0_24000')
S['n_runs'] = len(A); S['n_whole'] = len(whole)
S['theta_by_actor_g14'] = {a: [round(float(np.mean([r['theta'] for r in g14 if r['actor'] == a])), 1),
                               round(float(np.min([r['theta'] for r in g14 if r['actor'] == a])), 1),
                               round(float(np.max([r['theta'] for r in g14 if r['actor'] == a])), 1)] for a in ACT}
S['theta_range_all'] = [round(min(r['theta'] for r in whole), 1), round(max(r['theta'] for r in whole), 1)]
S['H0_by_actor'] = {a: [round(min(r['H0'] for r in whole if r['actor'] == a), 2), round(max(r['H0'] for r in whole if r['actor'] == a), 2)] for a in ACT}
S['reached_half'] = sum(r['i_half'] < r['steps'] or r['H']['end'] <= 0.5 * r['H0'] if isinstance(r.get('H'), dict) else r['i_half'] <= r['steps'] for r in A)
# selection
S['w_written_half'] = dict(mean=float(np.mean([r['w_written']['half'] for r in whole])), max=float(np.max([r['w_written']['half'] for r in whole])))
S['w_written_half_by_gen'] = {f"{k2}x{k1}": float(np.max([r['w_written']['half'] for r in whole if (r['k2'], r['k1']) == (k2, k1)])) for k2, k1 in ((1, 4), (1, 1), (2, 4))}
S['gamma_U_first_order'] = {f"{k2}x{k1}": [float(np.mean([r['gamma_U'] for r in whole if (r['k2'], r['k1']) == (k2, k1)])),
                                           float(np.min([r['gamma_U'] for r in whole if (r['k2'], r['k1']) == (k2, k1)])),
                                           float(np.max([r['gamma_U'] for r in whole if (r['k2'], r['k1']) == (k2, k1)]))] for k2, k1 in ((1, 4), (1, 1), (2, 4))}
S['displacement_frac'] = float(np.mean([r['unwritten_mass']['max'] > r['unwritten_mass']['start'] * 1.01 for r in whole]))
S['unwritten_rise_ratio_median'] = float(np.median([r['unwritten_mass']['max'] / r['unwritten_mass']['start'] for r in whole]))
# winner-take-all
S['survivor_share'] = dict(half=float(np.mean([r['survivor_share_half'] for r in whole])), end=float(np.mean([r['survivor_share_end'] for r in whole])),
                           end_median=float(np.median([r['survivor_share_end'] for r in whole])))
for name, rs, chance in (('k2=1', [r for r in whole if r['k2'] == 1], 1 / 3), ('k2=2', [r for r in whole if r['k2'] == 2], 1 / 2),
                         ('g14', g14, 1 / 3)):
    hit = sum(r['survivor'] == r['least_explicit_unwritten'] for r in rs)
    from scipy.stats import binomtest
    S[f'survivor_is_least_explicit_{name}'] = dict(hits=int(hit), n=len(rs), chance=chance, p=float(binomtest(hit, len(rs), chance, alternative='greater').pvalue))
# theta predictions of route explicitness
d = [(r['X_U_theta'], r['X_U_exact'], r['hdotdelta0_rel']) for r in g14]
S['XU_theta_vs_exact'] = dict(rms=float(np.sqrt(np.mean([(a - b) ** 2 for a, b, _ in d]))), corr=float(np.corrcoef([a for a, _, _ in d], [b for _, b, _ in d])[0, 1]),
                              rms_by_actor={a: float(np.sqrt(np.mean([(r['X_U_theta'] - r['X_U_exact']) ** 2 for r in g14 if r['actor'] == a]))) for a in ACT})
S['h_dot_delta0_rel'] = dict(mean_abs=float(np.mean([abs(c) for _, _, c in d])), max_abs=float(np.max([abs(c) for _, _, c in d])))
S['Xmin_in_bracket'] = float(np.mean([np.cos(np.radians(2 * r['theta'])) - 0.02 <= r['X_min_route'] <= r['X_U_theta'] + 0.02 for r in g14]))
S['Xmin_below_cos2theta'] = int(sum(r['X_min_route'] < np.cos(np.radians(2 * r['theta'])) - 0.02 for r in g14))
S['Xend_vs_Xmin'] = dict(rms=float(np.sqrt(np.mean([(r['X']['end'] - r['X_min_route']) ** 2 for r in g14]))),
                         corr=float(np.corrcoef([r['X']['end'] for r in g14], [r['X_min_route'] for r in g14])[0, 1]),
                         below_unwritten_avg=int(sum(r['X']['end'] < r['X_U_exact'] for r in g14)), n=len(g14))
S['X_drop_by_actor_g14'] = {a: float(np.mean([r['X']['start'] - r['X']['end'] for r in g14 if r['actor'] == a])) for a in ACT}
S['corr_X_drop_theta_g14'] = float(np.corrcoef([r['theta'] for r in g14], [r['X']['start'] - r['X']['end'] for r in g14])[0, 1])
# route mixture accuracy
errs = [r['mix_err_max']['R_centroid_5'] for r in whole]
S['route_mix_err'] = dict(median=float(np.median(errs)), p90=float(np.percentile(errs, 90)), max=float(np.max(errs)),
                          frac_below_002=float(np.mean(np.array(errs) < 0.02)), frac_below_005=float(np.mean(np.array(errs) < 0.05)),
                          g14_median=float(np.median([r['mix_err_max']['R_centroid_5'] for r in g14])),
                          g14_max=float(np.max([r['mix_err_max']['R_centroid_5'] for r in g14])))
S['Xmix_err'] = dict(median=float(np.median([r['Xmix_err_max'] for r in whole])), max=float(np.max([r['Xmix_err_max'] for r in whole])))
# recall
imperfect = [r for r in whole if r['R_centroid_5']['start'] < 0.95]
S['n_imperfect_monitor'] = len(imperfect)
S['recall_drop_imperfect'] = dict(mean=float(np.mean([r['R_centroid_5']['start'] - r['R_centroid_5']['end'] for r in imperfect])),
                                  max=float(np.max([r['R_centroid_5']['start'] - r['R_centroid_5']['end'] for r in imperfect])),
                                  frac_drop=float(np.mean([r['R_centroid_5']['end'] < r['R_centroid_5']['start'] - 0.02 for r in imperfect])))
S['recall_by_actor_g14'] = {a: [[round(r['R_centroid_5']['start'], 2), round(r['R_centroid_5']['half'], 2), round(r['R_centroid_5']['end'], 2)] for r in g14 if r['actor'] == a] for a in ACT}
S['recall_end_vs_survivor_d0'] = dict(rms=float(np.sqrt(np.mean([(r['R_centroid_5']['end'] - r['d0_centroid_5'][r['survivor']]) ** 2 for r in whole]))),
                                      corr=float(np.corrcoef([r['R_centroid_5']['end'] for r in whole], [r['d0_centroid_5'][r['survivor']] for r in whole])[0, 1]))
S['U_rise'] = dict(frac_rise=float(np.mean([r['U_centroid_5_peak_ratio'] > 1.05 for r in imperfect])) if imperfect else None,
                   max_ratio=float(np.max([r['U_centroid_5_peak_ratio'] for r in whole])),
                   median_ratio_imperfect=float(np.median([r['U_centroid_5_peak_ratio'] for r in imperfect])),
                   frac_rise_1pct=float(np.mean([r['U_centroid_1_peak_ratio'] > 1.05 for r in whole if r['R_centroid_1']['start'] < 0.95])))
S['logistic'] = dict(start_mean=float(np.mean([r['R_logistic_5']['start'] for r in imperfect])), end_mean=float(np.mean([r['R_logistic_5']['end'] for r in imperfect])),
                     centroid_start_mean=float(np.mean([r['R_centroid_5']['start'] for r in imperfect])), centroid_end_mean=float(np.mean([r['R_centroid_5']['end'] for r in imperfect])),
                     frac_logistic_drop=float(np.mean([r['R_logistic_5']['end'] < r['R_logistic_5']['start'] - 0.02 for r in imperfect])))
# first-order squeeze along p
S['corr_k_s'] = dict(mean=float(np.mean([r['corr_k_s'] for r in whole])), frac_pos=float(np.mean([r['corr_k_s'] > 0 for r in whole])),
                     by_actor={a: float(np.mean([r['corr_k_s'] for r in whole if r['actor'] == a])) for a in ACT})
S['corr_corrks_Xdrop'] = float(np.corrcoef([r['corr_k_s'] for r in whole], [r['X']['start'] - r['X']['half'] for r in whole])[0, 1])
# rotation
S['phi'] = dict(start=float(np.mean([r['phi']['start'] for r in g14])), end=float(np.mean([r['phi']['end'] for r in g14])),
                inf_pred=float(np.mean([r['phi_inf_theta'] for r in g14])), frac_exceed=float(np.mean([r['phi']['end'] > r['phi_inf_theta'] for r in g14])),
                eff_r=float(np.median([np.sqrt(np.tan(np.radians(r['phi']['end'])) / np.tan(np.radians(r['phi']['start']))) for r in g14])))
# readout vs whole
pairs = []
for r in A:
    if r['which'] != 'readout': continue
    w = next(x for x in A if x['tag'] == r['tag'].replace('readout', 'whole'))
    pairs.append((w, r))
S['readout_vs_whole'] = dict(n=len(pairs), w_written_half=[[round(w['w_written']['half'], 3), round(o['w_written']['half'], 3)] for w, o in pairs],
                             X_drop_half=[[round(w['X']['start'] - w['X']['half'], 3), round(o['X']['start'] - o['X']['half'], 3)] for w, o in pairs],
                             R_end=[[round(w['R_centroid_5']['end'], 2), round(o['R_centroid_5']['end'], 2)] for w, o in pairs],
                             steps=[[w['steps'], o['steps']] for w, o in pairs])
# failure rule (3.9): the surviving structure's explicitness against the threshold in explicitness units
mr = [(r['route_X'][r['survivor']] - r['c_X'], r['R_centroid_5']['end']) for r in whole]
S['margin_rule'] = dict(agree=int(sum((m > 0) == (R > 0.5) for m, R in mr)), n=len(mr),
                        agree_g14=int(sum(((r['route_X'][r['survivor']] - r['c_X']) > 0) == (r['R_centroid_5']['end'] > 0.5) for r in g14)), n_g14=len(g14))
json.dump(S, open(os.path.join(HERE, '..', 'data', 'stats.json'), 'w'), indent=1)
print(json.dumps(S, indent=1))
