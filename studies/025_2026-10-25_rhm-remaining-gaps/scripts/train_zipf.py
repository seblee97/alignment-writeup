"""Study 025, item 3: fresh-data training with Zipfian topic frequencies f_c ~ 1/(c+1) (topic c = 0 most frequent,
f_0 = 0.30, f_15 = 0.019). Saves checkpoints zipf_{step}.pt in /home/claude/work/models025 and logs data/train_zipf.json."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, train_online

MODELS = '/home/claude/work/models025'; os.makedirs(MODELS, exist_ok=True)
F = 1.0 / np.arange(1, 17); F /= F.sum()


class ZipfRHM(RHM):
    def sample_docs(self, P, rng):
        c = rng.choice(self.v, size=P, p=F)
        k = len(self.by_root[0]); a = np.array([self.by_root[ci] for ci in c])
        return np.stack([a[np.arange(P), rng.integers(0, k, P)], a[np.arange(P), rng.integers(0, k, P)]], 1)


if __name__ == '__main__':
    g = ZipfRHM(seed=0)
    CK = (250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 24000)
    logf = os.path.join(HERE, '..', 'data', 'train_zipf.json'); log = []; t = time.time()
    def cb(step, model, vl, pp):
        torch.save(model.state_dict(), os.path.join(MODELS, f'zipf_{step}.pt'))
        log.append(dict(step=step, val=vl, per_pos=pp.tolist(), secs=time.time() - t)); json.dump(log, open(logf, 'w'))
        print(step, round(vl, 4), round(time.time() - t), flush=True)
    train_online(g, max(CK), seed=0, ckpts=CK, on_ckpt=cb)   # stopped by hand after the 16000 checkpoint (CPU budget)
