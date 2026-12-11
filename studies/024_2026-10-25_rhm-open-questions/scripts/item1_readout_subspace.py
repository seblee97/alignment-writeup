"""Study 024, item 1 (mechanism): the next-token readout only uses the span of its leaf rows (16 directions of the 64).
If the network has no pressure to remove structure information from the final state, theta measured inside the readout
subspace should be much smaller than theta in the full representation, and structure should stay decodable outside it.
Writes data/item1_readout_subspace.json."""
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, representations, topic_energies

def stats(U, g, Hs=range(16)):
    a, d2 = [], []
    for H in Hs:
        te = topic_energies(U, g, H); h, hh = te['h'], te['hh']
        harm = g.root == H; b = U[~harm].mean(0); X = U[harm] - b
        a.append(np.mean((X @ h) ** 2 / (np.sum(X ** 2, 1) * hh))); d2.append(te['D2'] / hh)
    return float(np.mean(a)), float(np.mean(d2))

g = RHM(seed=0)
paths = [(f'P{P}_s{s}', f'/home/claude/work/models/P{P}_s{s}.pt') for P in (1000, 3000, 10000, 30000, 100000, 300000) for s in (0, 1)]
paths += [(os.path.basename(f)[:-3], f) for f in sorted(glob.glob('/home/claude/work/models024/on_*.pt'))]
outf = os.path.join(HERE, '..', 'data', 'item1_readout_subspace.json')
out = json.load(open(outf)) if os.path.exists(outf) else []
done = {r['name'] for r in out}
for name, path in paths:
    if name in done:
        continue
    model = TinyLM(g.v, 18); model.load_state_dict(torch.load(path)); model.eval()
    U = representations(model, g)[-1]
    Wl = model.head.weight.detach().numpy()[:g.v]                  # leaf rows (REFUSE excluded)
    Q, _ = np.linalg.qr(Wl.T)                                      # 64 x 16 orthonormal basis of the readout's row space
    Uin = U @ Q @ Q.T; Uout = U - Uin
    full, d2f = stats(U, g); inside, d2i = stats(Uin, g); outside, d2o = stats(Uout, g)
    frac_in = float(np.sum((U - U.mean(0)) @ Q * ((U - U.mean(0)) @ Q)) / np.sum((U - U.mean(0)) ** 2))
    out.append(dict(name=name, cos2_full=full, cos2_readout=inside, cos2_outside=outside, D2rel_full=d2f, D2rel_readout=d2i,
                    D2rel_outside=d2o, var_frac_readout=frac_in))
    json.dump(out, open(outf, 'w'))
    print(name, 'cos2 full %.3f readout-subspace %.3f outside %.3f | D2/hh full %.3f readout %.3f outside %.3f | var in readout %.2f'
          % (full, inside, outside, d2f, d2i, d2o, frac_in), flush=True)
