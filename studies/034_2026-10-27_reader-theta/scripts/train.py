"""Study 034: repeat 024's fresh-data training (`rhm.train_online`, whose weights no longer exist) as a resumable run in
chunks (the shell that runs it is limited to 3 minutes per call). The loop is train_online's loop; the numpy data
stream, the torch RNG, the model and the optimiser are checkpointed between chunks, so the result equals one
continuous run. Checkpoints at 024's steps are kept in models/. Usage: python train.py <tag> <seed> <nmax> <chunk>."""
import sys, os, json, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(4)
from actmon.rhm import RHM, TinyLM, seq_loss, val_loss
MODELS = os.path.join(HERE, '..', 'models'); os.makedirs(MODELS, exist_ok=True)
STATE = os.path.join(os.path.expanduser('~'), 'train034_state')          # scratch, outside the project folder
os.makedirs(STATE, exist_ok=True)
tag, seed, nmax, chunk = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
CK = (250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 24000)
g = RHM(seed=0)
logf = os.path.join(HERE, '..', 'data', 'train_log.json')
log = json.load(open(logf)) if os.path.exists(logf) else []
val = torch.tensor(g.docs_leaves(g.sample_docs(4096, np.random.default_rng(7))))      # as train_online (n_val = 4096)
sf = os.path.join(STATE, f'{tag}.pkl')
if os.path.exists(sf):
    S = pickle.load(open(sf, 'rb'))
    rng = np.random.default_rng(); rng.bit_generator.state = S['rng']
    torch.set_rng_state(S['torch_rng'])
    model = TinyLM(g.v, 2 * g.s ** 2); model.load_state_dict(S['model'])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0); opt.load_state_dict(S['opt'])
    step0 = S['step']
else:
    rng = np.random.default_rng(5000 + seed)
    torch.manual_seed(seed)
    model = TinyLM(g.v, 2 * g.s ** 2)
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
        torch.save(model.state_dict(), os.path.join(MODELS, f'{tag}_{step}.pt'))
        log.append(dict(tag=tag, seed=seed, step=step, val=vl, per_pos=pp.tolist()))
        json.dump(log, open(logf, 'w'))
        print(tag, step, round(vl, 4), 'pos9', round(pp[9], 3), flush=True)
        model.train()
pickle.dump(dict(rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), model=model.state_dict(),
                 opt=opt.state_dict(), step=step), open(sf, 'wb'))
print(f'{tag}: at step {step}/{nmax}, chunk took {time.time() - t0:.0f} s', flush=True)
