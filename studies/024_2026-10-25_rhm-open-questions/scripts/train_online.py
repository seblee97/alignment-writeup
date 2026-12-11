"""Study 024, item 1: no data limit. Train on fresh documents for 24k steps (3.1M documents), saving checkpoints.
Runs: seed 0 (no weight decay, 24k steps) and seed 0 with weight decay 0.1 (4k steps; `wd_wide` argument, own log, run after the wide models). Then two wide models (d = 256) at P = 1000, 3000 (item 7)."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, train_online, train, val_loss
MODELS = os.environ.get('RHM024_MODELS', '/home/claude/work/models024')
g = RHM(seed=0)
CK = (250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 24000)
logf = os.path.join(HERE, '..', 'data', 'train_online.json' if len(sys.argv) == 1 else 'train_online_wd.json')
log = json.load(open(logf)) if os.path.exists(logf) else []
def online_runs():
    RUNS = [('on_s0', 0, 0.0, 24000), ('on_wd', 0, 0.1, 4000)]
    if len(sys.argv) > 1 and sys.argv[1] == 'wd_wide':
        RUNS = RUNS[1:]
    for tag, seed, wd, nmax in RUNS:
        if any(r['tag'] == tag for r in log):
            continue
        t = time.time()
        def cb(step, model, vl, pp, tag=tag):
            torch.save(model.state_dict(), os.path.join(MODELS, f'{tag}_{step}.pt'))
            log.append(dict(tag=tag, seed=seed, wd=wd, step=step, val=vl, per_pos=pp.tolist(), secs=time.time() - t))
            json.dump(log, open(logf, 'w'))
            print(tag, step, round(vl, 4), round(pp[9], 3), round(time.time() - t), flush=True)
        train_online(g, nmax, seed=seed, wd=wd, ckpts=tuple(c for c in CK if c <= nmax), on_ckpt=cb)


def wide_runs():
    # wide models (item 7)
    wlog = os.path.join(HERE, '..', 'data', 'train_wide.json')
    wl = json.load(open(wlog)) if os.path.exists(wlog) else []
    val = torch.tensor(g.docs_leaves(g.sample_docs(4096, np.random.default_rng(7))))
    for P in (1000, 3000):
        for d, heads in ((64, 4), (256, 8)):
            if any(r['P'] == P and r['d'] == d for r in wl):
                continue
            t = time.time()
            model, hist = train(g, P, seed=0, d=d, heads=heads, max_steps=6000, eval_every=25, patience=40)
            vl, pp = val_loss(model, val)
            torch.save(model.state_dict(), os.path.join(MODELS, f'wide_P{P}_d{d}.pt'))
            wl.append(dict(P=P, d=d, val=vl, per_pos=pp.tolist(), steps=hist[-1][0], secs=time.time() - t))
            json.dump(wl, open(wlog, 'w'))
            print('wide', P, d, round(vl, 3), round(time.time() - t), flush=True)


if len(sys.argv) > 1 and sys.argv[1] == 'wd_wide':
    wide_runs(); online_runs()
else:
    online_runs()
