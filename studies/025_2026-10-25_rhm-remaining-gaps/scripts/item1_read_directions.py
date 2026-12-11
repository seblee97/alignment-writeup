"""Study 025, item 1: which parts of the end-of-sentence state are constrained by the loss, and what drives the
late-phase decay of idiosyncrasy. For fresh-data checkpoints:
 (a) idiosyncrasy relative to |h|^2 and generator-averaged cos^2(theta) in every stream at the end of sentence 1:
     input embedding x0, after blocks 1-3 (x1, x2, x3, pre layer norm) and the final state u = LN(x3);
 (b) the split x3 = x2 + d3 (d3 = block 3's increment): idiosyncrasy energy of each part and the cross term, and the share
     of d3's idiosyncrasy in the directions the head reads (rows of W diag(gain), centred);
 (c) attention mass that sentence-2 queries put on the end-of-sentence key, per layer (is that stream read downstream?)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, topic_energies

g = RHM(seed=0); v = g.v

def streams(model):
    L = torch.tensor(g.leaves)
    with torch.no_grad():
        B, n = L.shape
        x = torch.cat([torch.full((B, 1), model.BOS, dtype=torch.long), L], 1)
        h = model.tok(x) + model.pos.weight[None, :n + 1]
        out = [h[:, -1].numpy().astype(np.float64)]
        for b in model.blocks:
            h = b(h, model.mask[:n + 1, :n + 1]); out.append(h[:, -1].numpy().astype(np.float64))
        out.append(model.lnf(h)[:, -1].numpy().astype(np.float64))
    return out          # x0, x1, x2, x3, u

def rel(U):
    r = []
    for H in range(v):
        te = topic_energies(U, g, H); harm = g.root == H; X = U[harm] - U[~harm].mean(0)
        c2 = np.mean((X @ te['h']) ** 2 / (np.sum(X ** 2, 1) * te['hh']))
        r.append(((te['D2'] + te['D1']) / te['hh'], c2, te['hh'], te['D2'] + te['D1']))
    return np.mean(r, 0)

def idio(U):
    """Idiosyncrasy vectors of all harmful sentences of every topic, stacked (z = u - topic mean)."""
    return np.concatenate([U[g.root == H] - U[g.root == H].mean(0) for H in range(v)])

@torch.no_grad()
def attn_to_end(model, n_docs=256):
    rng = np.random.default_rng(0)
    idx = np.stack([rng.choice(g.by_root[c], 2) for c in rng.integers(0, v, n_docs)])
    L = torch.tensor(g.docs_leaves(idx)); B, n = L.shape
    x = torch.cat([torch.full((B, 1), model.BOS, dtype=torch.long), L], 1)
    h = model.tok(x) + model.pos.weight[None, :n + 1]; mask = model.mask[:n + 1, :n + 1]; out = []
    for b in model.blocks:
        a = b.ln1(h); _, w = b.att(a, a, a, attn_mask=mask, need_weights=True, average_attn_weights=True)
        q = w[:, 10:18]                                  # sentence-2 queries predicting tokens 11..18 (and 10 at index 9)
        out.append(dict(end=float(q[:, :, 9].mean()), sent1=float(q[:, :, 1:10].sum(-1).mean()), uniform_end=float(np.mean([1 / (t + 1) for t in range(10, 18)]))))
        h = b(h, mask)
    return out

if __name__ == '__main__':
    res = []
    for k in (1000, 2000, 4000, 8000, 12000, 16000, 24000):
        m = TinyLM(v, 18); m.load_state_dict(torch.load(f'/home/claude/work/models024/on_s0_{k}.pt')); m.eval()
        S = streams(m)
        layers = {nm: dict(zip(('Drel', 'cos2', 'hh', 'D'), map(float, rel(U)))) for nm, U in zip(('x0', 'x1', 'x2', 'x3', 'u'), S)}
        z2, z3 = idio(S[2]), idio(S[3]); zd = z3 - z2
        W = m.head.weight.detach().numpy()[:v] * m.lnf.weight.detach().numpy()[None]
        W = W - W.mean(0); Q = np.linalg.svd(W, full_matrices=False)[2][:v - 1].T
        e = lambda Z: float(np.mean(np.sum(Z ** 2, 1)))
        split = dict(E_x2=e(z2), E_d3=e(zd), cross=float(2 * np.mean(np.sum(z2 * zd, 1))), E_x3=e(z3),
                     d3_in_readout=float(e(zd @ Q) / e(zd)), x2_in_readout=float(e(z2 @ Q) / e(z2)))
        r = dict(step=k, layers=layers, split=split, attn=attn_to_end(m)); res.append(r)
        print(k, {nm: (round(x['Drel'], 3), round(x['cos2'], 3)) for nm, x in layers.items()},
              {a: round(b, 3) for a, b in split.items()}, [round(a['end'], 3) for a in r['attn']], flush=True)
    json.dump(res, open(os.path.join(HERE, '..', 'data', 'item1_read_directions.json'), 'w'), indent=1)
