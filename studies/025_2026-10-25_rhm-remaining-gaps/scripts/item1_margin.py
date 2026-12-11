"""Study 025, item 1 (margin): at the end of sentence 1 the Bayes-optimal next-token distribution puts zero mass on
tokens no wording of the topic's first parts starts with, so cross-entropy has no finite minimiser and the topic margin
keeps growing. Track the model's mass on forbidden first tokens, the logit margin (mean allowed - mean forbidden logit),
the topic energy in the pre-norm stream x3 and the final state's relative idiosyncrasy, for fresh-data checkpoints
(cross-entropy), the label-smoothed run, and the label-smoothed run without the final layer norm."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import torch.nn.functional as F
from item1_read_directions import g, v, TinyLM, streams, rel
q = np.stack([np.bincount(g.leaves[g.by_root[c], 0], minlength=v) / len(g.by_root[c]) for c in range(v)])
def stats(m):
    with torch.no_grad():
        lg = m(torch.tensor(g.leaves), all_positions=True)[:, -1, :v].numpy().astype(np.float64)
    pr = np.exp(lg - lg.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
    allowed = q[g.root] > 0
    pf = float(np.mean((pr * ~allowed).sum(1)))
    margin = float(np.mean([lg[i][allowed[i]].mean() - lg[i][~allowed[i]].mean() for i in range(len(lg))]))
    S = streams(m); x3 = rel(S[3]); u = rel(S[4])
    return dict(p_forbidden=pf, margin=margin, hh_x3=float(x3[2]), D_x3=float(x3[3]), Drel_u=float(u[0]), cos2_u=float(u[1]))
out = []
for tag, path, steps in (('ce', '/home/claude/work/models024/on_s0_{}.pt', (1000, 2000, 4000, 8000, 12000, 16000, 24000)),
                         ('smooth', '/home/claude/work/models025/smooth_{}.pt', (1000, 2000, 4000, 8000, 12000, 16000)),
                         ('noln_smooth', '/home/claude/work/models025/noln_smooth_{}.pt', (1000, 2000, 4000, 8000, 12000, 16000))):
    for k in steps:
        if not os.path.exists(path.format(k)): continue
        m = TinyLM(v, 18)
        if tag.startswith('noln'): m.lnf = torch.nn.Identity()
        m.load_state_dict(torch.load(path.format(k))); m.eval()
        r = dict(tag=tag, step=k, **stats(m)); out.append(r)
        print(tag, k, {a: round(b, 4) for a, b in r.items() if isinstance(b, float)}, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item1_margin.json'), 'w'), indent=1)
