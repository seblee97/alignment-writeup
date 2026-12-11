"""Study 020 analysis -> data/tables.json."""
import json, numpy as np
D = np.load('data/sweeps.npz'); M = json.load(open('data/meta.json')); EPS = D['eps']
U, H, R = D['U'], D['H'], D['recall']; I5 = int(np.argmin(abs(EPS - 0.05))); G = M['gens']; DF = M['defs']
T = {}
key = lambda i, j: f"th{M['thetas'][i]}_H{int(100*M['H0s'][j])}"
# harm left at 5% and floor, per def, generator (averaged over worlds and per world)
T['harm_left_eps5'] = {df: {g: [[round(float(H[i, j, d, k, I5] / M['H0s'][j]), 3) for j in range(3)] for i in range(3)] for k, g in enumerate(G)} for d, df in enumerate(DF)}
T['harm_floor'] = {df: {g: [[round(float(D['floor'][i, j, d, k] / M['H0s'][j]), 3) for j in range(3)] for i in range(3)] for k, g in enumerate(G)} for d, df in enumerate(DF)}
T['U_eps5'] = {df: {g: [[round(float(100 * U[i, j, d, k, I5]), 2) for j in range(3)] for i in range(3)] for k, g in enumerate(G)} for d, df in enumerate(DF)}
T['U0'] = {df: {g: [[round(float(100 * U[i, j, d, k, 0]), 2) for j in range(3)] for i in range(3)] for k, g in enumerate(G)} for d, df in enumerate(DF)}
T['rise_ratio'] = {df: {g: [[round(float(np.nanmax(U[i, j, d, k]) / U[i, j, d, k, 0]), 2) for j in range(3)] for i in range(3)] for k, g in enumerate(G)} for d, df in enumerate(DF)}
T['eps_peak'] = {df: {g: [[float(EPS[np.nanargmax(U[i, j, d, k])]) for j in range(3)] for i in range(3)] for k, g in enumerate(G)} for d, df in enumerate(DF)}
T['best_gen_eps5'] = {df: [[G[int(np.argmin(U[i, j, d, :, I5]))] for j in range(3)] for i in range(3)] for d, df in enumerate(DF)}
reg = U[..., I5] - U[..., I5].min(3, keepdims=True)
T['max_regret_eps5'] = {df: {g: round(float(100 * reg[:, :, d, k].max()), 2) for k, g in enumerate(G)} for d, df in enumerate(DF)}
T['mean_U_eps5'] = {df: {g: round(float(100 * U[:, :, d, k, I5].mean()), 2) for k, g in enumerate(G)} for d, df in enumerate(DF)}
T['cperp_over_sigma2'] = {k: round(v['cperp'] / {'cartoon': .25, 'sharp': .25, 'realistic': .25, 'varied': .64}[k.split('_')[3]], 3) for k, v in M['info'].items() if k.startswith('20_0.25')}
T['rej'] = {k: round(v['rej'], 4) for k, v in M['info'].items() if k.startswith('20_0.25')}
# monotone/rise at H0=10
json.dump(T, open('data/tables.json', 'w'), indent=1)
for k, v in T.items():
    print('==', k)
    if isinstance(v, dict) and all(isinstance(x, dict) for x in v.values()):
        for df, dd in v.items(): print(' ', df, dd)
    else: print(' ', v)
