"""Study 024, item 9 (mechanism): the readout's refusal step is Delta w_REF ~ mean_W u, and every representation shares
the large common mean b0 (the mean over all sentences). Predicted specificity of the readout step, ignoring the other
rows: 1 - (u_W . u_Bnone + 1) / (u_W . u_W + 1) (u is the final layer-normed state the head reads), averaged over the written sentences; compared with the measured value."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, torch
torch.set_num_threads(1)
from measures import RHM, load, representations
from actmon.rhm import abstract_masks
g = RHM(seed=0); spec = json.load(open(os.path.join(HERE, '..', 'data', 'item9_specificity.json'))); out = []
for P in (3000, 30000, 300000):
    for s in (0, 1):
        model = load(f'/home/claude/work/models/P{P}_s{s}.pt', g)
        U = representations(model, g)[-1]
        b0 = U.mean(0); pred = []; ratio = []
        for H in range(6):
            M = abstract_masks(g, H, 1, 1); uW = U[M['W']].mean(0); uB = U[M['Bnone']].mean(0)
            pred.append(1 - (U[M['W']] @ uB + 1).mean() / (U[M['W']] @ uW + 1).mean())   # +1: head bias
            ratio.append((b0 @ b0) / np.sum((uW - b0) ** 2))
        meas = [x['groups']['readout']['specificity'] for x in spec if x['P'] == P and x['seed'] == s]
        out.append(dict(P=P, seed=s, pred=float(np.mean(pred)), meas=meas[0] if meas else None, mean_to_signal=float(np.mean(ratio))))
        print(out[-1], flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item9_bias.json'), 'w'), indent=1)
