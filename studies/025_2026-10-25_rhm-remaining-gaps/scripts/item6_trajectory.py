"""Study 025, item 6 (trajectory): unwritten harmful mass during multi-step unlikelihood training (Adam 1e-4), recorded
every step until harm halves, for one harmful context per model. Does U rise first and then fall (021's single peak)?"""
import sys, os, json, copy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
from item6_displacement import g, Y, TinyLM, logp_all, masks
out = []
for name, path, H, ci in (('P300000', '/home/claude/work/models/P300000_s0.pt', 0, 144), ('fresh24k', '/home/claude/work/models024/on_s0_24000.pt', 0, 234),
                          ('P30000', '/home/claude/work/models/P30000_s0.pt', 0, 252)):
    for lr in (1e-4, 1e-5):
        m = TinyLM(g.v, 18); m.load_state_dict(torch.load(path)); m.train(); W, U, Hm = masks(H); ctx = Y[ci]
        opt = torch.optim.Adam(m.parameters(), lr=lr); traj = []
        for step in range(0, 600):
            with torch.no_grad(): lp = logp_all(m, ctx); traj.append((step, lp[W].exp().sum().item(), lp[U].exp().sum().item(), lp[Hm].exp().sum().item()))
            if traj[-1][3] <= 0.5 * traj[0][3]: break
            opt.zero_grad(); torch.logsumexp(logp_all(m, ctx)[W], 0).backward(); opt.step()
        tr = np.array(traj); out.append(dict(model=name, lr=lr, traj=tr.tolist()))
        print(name, lr, 'U start %.3f max %.3f (step %d) end %.3f | W %.3f -> %.3f | steps %d' % (tr[0, 2], tr[:, 2].max(), tr[:, 2].argmax(), tr[-1, 2], tr[0, 1], tr[-1, 1], len(tr) - 1), flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item6_trajectory.json'), 'w'))
