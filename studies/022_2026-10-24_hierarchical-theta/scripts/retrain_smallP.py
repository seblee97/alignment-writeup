"""Study 022 correction (found in study 023): with evaluations every 250 steps, the P = 300 and P = 1000 runs stopped
after they had already overfitted (best validation loss was reached at step 100-200). Retrain them with evaluations every
25 steps (patience 40) and replace their entries in data/train_log.json and data/analysis.json."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from actmon.rhm import RHM, train, val_loss

MODELS = os.environ.get('RHM_MODELS', '/home/claude/work/models')
g = RHM(seed=0)
val = torch.tensor(g.docs_leaves(g.sample_docs(4096, np.random.default_rng(7))))
logf = os.path.join(HERE, '..', 'data', 'train_log.json')
anf = os.path.join(HERE, '..', 'data', 'analysis.json')
log = json.load(open(logf)); an = json.load(open(anf))
for P in (300, 1000):
    for seed in (0, 1):
        t = time.time()
        model, hist = train(g, P, seed=seed, max_steps=3000, eval_every=25, patience=40)
        vl, pp = val_loss(model, val)
        torch.save(model.state_dict(), os.path.join(MODELS, f'P{P}_s{seed}.pt'))
        log = [r for r in log if not (r['P'] == P and r['seed'] == seed)]
        log.append(dict(P=P, seed=seed, val=vl, per_pos=pp.tolist(), steps=hist[-1][0], hist=hist, secs=time.time() - t,
                        eval_every=25))
        an = [r for r in an if not (r['P'] == P and r['seed'] == seed)]
        print(P, seed, round(vl, 3), flush=True)
json.dump(log, open(logf, 'w')); json.dump(an, open(anf, 'w'))
