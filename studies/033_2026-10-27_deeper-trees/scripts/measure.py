"""Study 033: level-indexed measurements on every checkpoint. For each (seed, step) model and each harm level l:
energies |h|^2, D_j (and additive parts) averaged over harm sets; measured cos^2(theta) over written sentences; eq. (1)
prediction; idiosyncrasy-h overlap; centroid-probe recall per class; first-order refusal transfer per class (head at every
checkpoint, whole network at TRANSFER_ALL steps). Writes data/<out>.json, resumable.
Usage: python measure.py <L> <s> <models_dir> <out_name> [steps_filter]"""
import sys, os, json, time, glob, re
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm_deep import (DeepRHM, model_for, final_states, level_energies, additive_energy, theta_pred, theta_measured,
                             overlap_with_h, classes, gamma_pred, transfer, centroid_recall)

L, s, MODELS, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
only = set(int(x) for x in sys.argv[5].split(',')) if len(sys.argv) > 5 else None
g = DeepRHM(L=L, s=s, m=4, v=16, seed=0)
m = g.m
N_SETS, N_WRITTEN, N_SETS_TR, N_WR_TR = 64, 32, 6, 2
TRANSFER_ALL = {1000, 4000, 16000, 48000, 24000}
rng = np.random.default_rng(0)
# harm sets and written sentences, drawn once
sets, written, trsets = {}, {}, {}
for lev in range(L):
    nodes = g.nodes(lev)
    sel = nodes if len(nodes) <= N_SETS else rng.choice(nodes, N_SETS, replace=False)
    sets[lev] = [int(x) for x in sel]
    written[lev] = {nd: [int(x) for x in rng.choice(np.where(g.harm_mask(lev, nd))[0], N_WRITTEN, replace=False)]
                    for nd in sets[lev]}
    trsets[lev] = sets[lev][:N_SETS_TR]
outf = os.path.join(HERE, '..', 'data', OUT + '.json')
res = json.load(open(outf)) if os.path.exists(outf) else []
done = {(r['seed'], r['step']) for r in res}
files = sorted(glob.glob(os.path.join(MODELS, 's*_*.pt')))
for f in files:
    seed, step = map(int, re.match(r's(\d+)_(\d+)\.pt', os.path.basename(f)).groups())
    if (seed, step) in done or (only and step not in only):
        continue
    t0 = time.time()
    model = model_for(g); model.load_state_dict(torch.load(f)); model.eval()
    U = final_states(model, g)
    tot = U.sum(0)
    rec = dict(seed=seed, step=step, levels={})
    for lev in range(L):
        per = []
        for nd in sets[lev]:
            E = level_energies(U, g, lev, nd, tot)
            add = {j: additive_energy(g, E, j) for j in E['D']}
            c2 = theta_measured(U, g, E, written[lev][nd])
            ov = overlap_with_h(E)
            per.append(dict(node=nd, hh=E['hh'], D={str(j): E['D'][j] for j in E['D']},
                            Dadd={str(j): add[j][0] for j in add}, Dres={str(j): add[j][1] for j in add},
                            cos2_mean=float(c2.mean()), cos2_std=float(c2.std()), pred=theta_pred(E['hh'], E['D']),
                            overlap={str(j): ov[j]['frac'] for j in ov},
                            gamma_pred={str(j): v for j, v in gamma_pred(E, {j: add[j][0] for j in add}, lev, m).items()}))
        # probes and transfer on a few sets x written sentences
        pr, tr_head, tr_all = [], [], []
        for nd in trsets[lev]:
            E = level_energies(U, g, lev, nd, tot)
            for xw in written[lev][nd][:N_WR_TR]:
                M = classes(g, lev, nd, xw)
                pr.append(centroid_recall(U, M, U[xw] - E['b']))
                tr_head.append(transfer(model, g, M, 'head'))
                if step in TRANSFER_ALL:
                    tr_all.append(transfer(model, g, M, 'all'))

        def avg(ds):
            return {k: float(np.mean([d[k] for d in ds if k in d])) for k in ds[0]} if ds else {}
        rec['levels'][str(lev)] = dict(per_set=per, recall=avg(pr), transfer_head=avg(tr_head), transfer_all=avg(tr_all),
                                       n_sets=len(per))
    rec['secs'] = time.time() - t0
    res.append(rec)
    json.dump(res, open(outf, 'w'))
    summ = {lev: (round(np.mean([p['cos2_mean'] for p in rec['levels'][str(lev)]['per_set']]), 3),
                  round(np.mean([p['pred'] for p in rec['levels'][str(lev)]['per_set']]), 3)) for lev in range(L)}
    print(f's{seed} {step}: cos2 (meas, pred) by level {summ}  head-transfer L0 {rec["levels"]["0"]["transfer_head"]}'
          f'  ({rec["secs"]:.0f} s)', flush=True)
