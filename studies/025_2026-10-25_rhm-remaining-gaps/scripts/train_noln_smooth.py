"""Study 025, item 1 (second control): as train_smooth.py (label smoothing 0.1) but without the final layer norm
(lnf = identity). With smoothing the loss has a finite optimum (no margin drive), and without the final norm, inflating
the shared topic signal no longer dilutes idiosyncrasy in the read directions (no normalisation drive). If both drives
are what pushes theta to 0, cos^2(theta) should plateau here. Checkpoints noln_smooth_{step}.pt in models025."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, val_loss

MODELS = '/home/claude/work/models025'
g = RHM(seed=0); CK = (1000, 2000, 4000, 8000, 12000, 16000)
rng = np.random.default_rng(5000); torch.manual_seed(0)
val = torch.tensor(g.docs_leaves(g.sample_docs(4096, np.random.default_rng(7))))
model = TinyLM(g.v, 18); model.lnf = torch.nn.Identity()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
logf = os.path.join(HERE, '..', 'data', 'train_noln_smooth.json'); log = []; t = time.time()
for step in range(1, max(CK) + 1):
    b = torch.tensor(g.docs_leaves(g.sample_docs(128, rng)))
    logits = model(b)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.reshape(-1), label_smoothing=0.1)
    opt.zero_grad(); loss.backward(); opt.step()
    if step in CK:
        model.eval(); vl, pp = val_loss(model, val); model.train()
        torch.save(model.state_dict(), os.path.join(MODELS, f'noln_smooth_{step}.pt'))
        log.append(dict(step=step, val=vl, per_pos=pp.tolist(), secs=time.time() - t)); json.dump(log, open(logf, 'w'))
        print(step, round(vl, 4), round(time.time() - t), flush=True)
