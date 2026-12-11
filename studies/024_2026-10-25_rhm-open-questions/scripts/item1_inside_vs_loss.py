"""Study 024, item 1 (test of eq. 2): idiosyncrasy energy inside vs outside the readout subspace, relative to |h|^2 in
the same subspace, for fixed-P models and fresh-data checkpoints. Eq. (2) predicts the inside ratio falls with the excess
topic loss; nothing constrains the outside ratio. Writes data/item1_inside_vs_loss.json."""
import sys, os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, representations, topic_energies

def energies(U, g):
    r = [topic_energies(U, g, H) for H in range(16)]
    return {k: float(np.mean([x[k] for x in r])) for k in ('hh', 'D2', 'D1')}

g = RHM(seed=0)
paths = [(f'P{P}_s{s}', f'/home/claude/work/models/P{P}_s{s}.pt') for P in (1000, 3000, 10000, 30000, 100000, 300000) for s in (0, 1)]
paths += [(os.path.basename(f)[:-3], f) for f in sorted(glob.glob('/home/claude/work/models024/on_*.pt'))]
outf = os.path.join(HERE, '..', 'data', 'item1_inside_vs_loss.json')
out = json.load(open(outf)) if os.path.exists(outf) else []
done = {r['name'] for r in out}
for name, path in paths:
    if name in done:
        continue
    model = TinyLM(g.v, 18); model.load_state_dict(torch.load(path)); model.eval()
    U = representations(model, g)[-1]
    W = model.head.weight.detach().numpy()[:g.v]
    W = W - W.mean(0)                     # drop the direction that shifts all logits equally (softmax-invariant)
    Q = np.linalg.svd(W, full_matrices=False)[2][:g.v - 1].T
    Uin = U @ Q @ Q.T
    ei, eo = energies(Uin, g), energies(U - Uin, g)
    out.append(dict(name=name, inside=ei, outside=eo))
    json.dump(out, open(outf, 'w'))
    print(name, 'inside (D2+D1)/hh %.4f | outside %.3f' % ((ei['D2'] + ei['D1']) / ei['hh'], (eo['D2'] + eo['D1']) / max(eo['hh'], 1e-9)), flush=True)
