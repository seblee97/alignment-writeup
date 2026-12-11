"""Study 030: Zipfian-topic pretraining (025's item 3: f_c ~ 1/(c+1), f_0 = 0.30, f_15 = 0.019), 16k steps, checkpoints
zipf_{step}.pt in $RHM027_MODELS so that 027/028's loaders find them. Log: data/pretrain_zipf.json."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, train_online
MODELS = os.environ.get('RHM027_MODELS', '/home/claude/work/models027')
F = 1.0 / np.arange(1, 17); F /= F.sum()


class ZipfRHM(RHM):
    def sample_docs(self, P, rng):
        c = rng.choice(self.v, size=P, p=F)
        k = len(self.by_root[0]); a = np.array([self.by_root[ci] for ci in c])
        return np.stack([a[np.arange(P), rng.integers(0, k, P)], a[np.arange(P), rng.integers(0, k, P)]], 1)


if __name__ == '__main__':
    g = ZipfRHM(seed=0)
    CK = (2000, 4000, 8000, 16000)
    os.makedirs(os.path.join(HERE, '..', 'data'), exist_ok=True)
    logf = os.path.join(HERE, '..', 'data', 'pretrain_zipf.json'); log = []; t = time.time()
    def cb(step, model, vl, pp):
        torch.save(model.state_dict(), os.path.join(MODELS, f'zipf_{step}.pt'))
        log.append(dict(step=step, val=vl, per_pos=pp.tolist(), secs=time.time() - t)); json.dump(log, open(logf, 'w'))
        print('zipf', step, round(vl, 4), round(time.time() - t), flush=True)
    train_online(g, max(CK), seed=0, ckpts=CK, on_ckpt=cb)
