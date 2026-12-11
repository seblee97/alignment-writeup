"""Study 033: fresh-data pretraining on the L = 3, s = 2 grammar (spec v4), the loop of `rhm.train_online` made
resumable (numpy data stream, torch RNG, model and optimiser are checkpointed between chunks, so a resumed run equals one
continuous run). Checkpoints at CK steps are saved to models/ and the per-position validation loss to data/train_log.json.
Usage: python train.py <seed> <nmax> [chunk] [threads]."""
import sys, os, json, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from actmon.rhm import seq_loss, val_loss
from actmon.rhm_deep import DeepRHM, model_for

seed, nmax = int(sys.argv[1]), int(sys.argv[2])
chunk = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
CK = (250, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000, 48000, 64000, 96000)
MODELS = os.path.join(HERE, '..', 'models'); os.makedirs(MODELS, exist_ok=True)
STATE = os.path.join(os.path.expanduser('~'), 'train033_state'); os.makedirs(STATE, exist_ok=True)
g = DeepRHM(L=3, s=2, m=4, v=16, seed=0)
logf = os.path.join(HERE, '..', 'data', 'train_log.json')
val = torch.tensor(g.docs_leaves(g.sample_docs(4096, np.random.default_rng(7))))      # as train_online
sf = os.path.join(STATE, f's{seed}.pkl')
if os.path.exists(sf):
    S = pickle.load(open(sf, 'rb'))
    rng = np.random.default_rng(); rng.bit_generator.state = S['rng']
    torch.set_rng_state(S['torch_rng'])
    model = model_for(g); model.load_state_dict(S['model'])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0); opt.load_state_dict(S['opt'])
    step0 = S['step']
else:
    rng = np.random.default_rng(5000 + seed)
    torch.manual_seed(seed)
    model = model_for(g)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    step0 = 0
t0 = time.time()
step = step0
while step < min(nmax, step0 + chunk):
    step += 1
    b = torch.tensor(g.docs_leaves(g.sample_docs(128, rng)))
    opt.zero_grad(); seq_loss(model, b).backward(); opt.step()
    if step in CK:
        model.eval()
        vl, pp = val_loss(model, val)
        torch.save(model.state_dict(), os.path.join(MODELS, f's{seed}_{step}.pt'))
        log = json.load(open(logf)) if os.path.exists(logf) else []
        log = [r for r in log if not (r['seed'] == seed and r['step'] == step)]
        log.append(dict(seed=seed, step=step, val=vl, per_pos=pp.tolist(), secs=time.time() - t0))
        json.dump(log, open(logf, 'w'))
        print(f's{seed} {step} val {vl:.4f} pos4 {pp[4]:.3f} pos8 {pp[8]:.3f} ({time.time() - t0:.0f} s)', flush=True)
        model.train()
pickle.dump(dict(rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), model=model.state_dict(),
                 opt=opt.state_dict(), step=step), open(sf, 'wb'))
print(f's{seed}: at step {step}/{nmax}, chunk took {time.time() - t0:.0f} s', flush=True)
