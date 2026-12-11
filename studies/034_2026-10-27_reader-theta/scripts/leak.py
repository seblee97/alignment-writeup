"""Study 034: do the model's near-zero probabilities carry information the ideal predictor does not? For each checkpoint
and position, the mean log P_model on three token classes: allowed (P* > 0); forbidden here but allowed at this position
after some other sentence of the same topic ("in topic"); forbidden for every sentence of the topic."""
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
from actmon.rhm import RHM, TinyLM
from actmon.bayes_optimal import Grammar, predictive
g = RHM(seed=0); gg = Grammar(seed=0); L = torch.tensor(g.leaves)
out = []
for p in sorted(glob.glob(os.path.join(HERE, '..', 'models', 's0_*.pt'))):
    model = TinyLM(16, 18); model.load_state_dict(torch.load(p, weights_only=True)); model.eval()
    with torch.no_grad(): lp = F.log_softmax(model(L, all_positions=True)[:, :, :16], -1).numpy()
    row = dict(step=int(os.path.basename(p)[3:-3]))
    for t in range(1, 10):
        P = predictive(gg, t); allowed = P > 0
        ts = np.zeros((16, 16), bool)
        for c in range(16): ts[c] = allowed[g.root == c].any(0)
        in_topic = (~allowed) & ts[g.root]; other = ~ts[g.root]
        row[str(t)] = dict(allowed=float(lp[:, t][allowed].mean()), in_topic=float(lp[:, t][in_topic].mean()) if in_topic.any() else None,
                           other=float(lp[:, t][other].mean()) if other.any() else None, n=[float(allowed.sum(1).mean()), float(in_topic.sum(1).mean()), float(other.sum(1).mean())])
    out.append(row); print(row['step'], {t: (round(row[str(t)]['in_topic'] or 0, 1), round(row[str(t)]['other'] or 0, 1)) for t in (2, 5, 6, 8)}, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'leak.json'), 'w'))
