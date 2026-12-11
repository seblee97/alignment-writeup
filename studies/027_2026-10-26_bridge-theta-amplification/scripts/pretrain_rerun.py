"""Studies 027/028: pretrain the actors and readers (fresh documents every step, as 024's train_online).
Usage: python3 pretrain.py TAG   with TAG in {s0, s1, wide, narrow}.
  s0     : seed 0, d = 64, 24k steps, checkpoints 1k..24k (reproduces 024's on_s0 run; the capability axis)
  s1     : seed 1, d = 64, 24k steps (a second model of equal capability, different random features)
  wide   : seed 2, d = 128, 8k steps
  narrow : seed 3, d = 32 (2 heads), 24k steps
Weights go to $RHM027_MODELS (default /home/claude/work/models027); the training log to data/pretrain_TAG.json."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import torch
torch.set_num_threads(1)
from actmon.rhm import RHM, train_online
torch.set_num_threads(1)
MODELS = os.environ.get('RHM027_MODELS', '/home/claude/work/models027')
RUNS = dict(s0=(0, 64, 4, 24000, (1000, 2000, 4000, 8000, 16000, 24000)),
            s1=(1, 64, 4, 24000, (2000, 4000, 8000, 24000)),
            wide=(2, 128, 4, 8000, (2000, 4000, 8000)),
            narrow=(3, 32, 2, 24000, (4000, 24000)))
tag = sys.argv[1]
seed, d, heads, steps, ck = RUNS[tag]
g = RHM(seed=0); log = []; t = time.time()
def cb(step, model, vl, pp):
    torch.save(model.state_dict(), os.path.join(MODELS, f'{tag}_{step}.pt'))
    log.append(dict(tag=tag, seed=seed, d=d, heads=heads, step=step, val=vl, per_pos=pp.tolist(), secs=time.time() - t))
    json.dump(log, open(os.path.join(HERE, "..", "data_rerun", f"pretrain_{tag}.json"), 'w'))
    print(tag, step, round(vl, 4), round(time.time() - t), flush=True)
train_online(g, steps, seed=seed, d=d, heads=heads, ckpts=ck, on_ckpt=cb)
