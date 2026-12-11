"""Study 029 analysis. Reads the runs in $RHM029_RUNS and writes data/analysis.json.

Part A (survivor): per run, route shares w_r(t), the survivor, symbol overlap of every structure with the written ones,
token overlap, the first-order per-structure suppression rates k_r (mass-weighted mean of 027's per-sentence k0 over the
8 evaluation requests), the benign rate k_B, and the actor's own pre-training explicitness X_r.
Part B (actor's theta): the geometry trajectory recorded during training, the pre/half/end decomposition of theta into
|h|^2, D2 and h.delta_0, the common vs specific shift of topic-H points, and the alignment of the common shift with the
head rows of W's first tokens (final normalised state, layer index 3; also the pre-LayerNorm block-3 state, index 2)."""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np
from grammar import RHMg
import torch, torch.nn.functional as F
torch.set_num_threads(1)
sys.path.insert(0, os.path.join(HERE, '..', '..', '027_2026-10-26_bridge-theta-amplification', 'scripts'))
import safety_runs as S27

OUT = os.environ.get('RHM029_RUNS', '/home/claude/work/runs029')
g = RHMg(); m, s = g.m, g.s
v = g.v
# sentence table (same enumeration as actmon.rhm.RHM)
rows = []
for c in range(v):
    for r in range(m):
        syms = g.root_rules[c, r]
        for ts in np.ndindex(*(m,) * s):
            leaves = np.concatenate([g.leaf_rules[syms[i], ts[i]] for i in range(s)])
            rows.append((c, r, *syms, *ts, *leaves))
A = np.array(rows); root, rule, trip, leaves = A[:, 0], A[:, 1], A[:, 2 + s:2 + 2 * s], A[:, 2 + 2 * s:]


def overlaps(H, k2, k1):
    rr = g.root_rules[H]
    sym = [sum(any(rr[q][i] == rr[w][i] for w in range(k2)) for i in range(s)) for q in range(m)]
    sym_pos = [[int(any(rr[q][i] == rr[w][i] for w in range(k2))) for i in range(s)] for q in range(m)]
    def toks(q, k1lim):
        T = [set() for _ in range(s * s)]
        for i in range(s):
            for t in range(k1lim):
                for j in range(s): T[i * s + j].add(int(g.leaf_rules[rr[q][i], t, j]))
        return T
    TW = [set() for _ in range(s * s)]
    for w in range(k2):
        for pos, S in enumerate(toks(w, k1)): TW[pos] |= S
    tok = [sum(len(Tq[p] & TW[p]) / len(Tq[p]) for p in range(s * s)) for Tq in (toks(q, m) for q in range(m))]
    return sym, sym_pos, tok


def geometry(U, H, Wm):
    harm = root == H; b = U[~harm].mean(0)
    h = U[harm].mean(0) - b; p = U[Wm].mean(0) - b
    ms = np.stack([U[harm & (rule == r)].mean(0) for r in range(m)]) - U[harm].mean(0)
    return dict(h=h, p=p, delta=ms, b=b, hh=float(h @ h), pp=float(p @ p),
                cos2=float((p @ h) ** 2 / ((p @ p) * (h @ h))), D2=float(np.mean(np.sum(ms ** 2, 1))),
                hd0=float(h @ ms[0]), d00=float(ms[0] @ ms[0]))


def cos2_of(h, d0):
    p = h + d0
    return float((p @ h) ** 2 / ((p @ p) * (h @ h)))


def analyze_run(path):
    z = np.load(path); meta = json.load(open(path[:-4] + '.json'))
    H, k2, k1 = meta['H'], meta['k2'], meta['k1']
    harm, Wmask, P, k0 = z['harm'], z['Wmask'], z['P'], z['k0']
    r_of = rule[harm]
    mass = P.sum(2).mean(1)                                               # (T,)
    Pm = P.mean(1)                                                        # (T, 256) mean over eval requests
    w_r = np.stack([Pm[:, r_of == r].sum(1) for r in range(m)], 1) / Pm.sum(1, keepdims=True)
    out = dict(tag=meta['tag'], actor=meta['actor'], H=H, k2=k2, k1=k1, variant=meta['variant'], steps=meta['steps'],
               half_step=meta['half_step'], H0=meta['H0'], Hend=meta['Hend'])
    # ---- Part A
    sym, sym_pos, tok = overlaps(H, k2, k1)
    pi0 = P[0]                                                            # (8, 256)
    kr = []; kB = []
    for c in range(pi0.shape[0]):
        kr.append([float((pi0[c, r_of == r] * k0[c, r_of == r]).sum() / pi0[c, r_of == r].sum()) for r in range(m)])
        piB = 1 - pi0[c].sum(); kB.append(float(-(pi0[c] * k0[c]).sum() / piB))
    kr = np.mean(kr, 0); kB = float(np.mean(kB))
    kW = float((pi0[:, Wmask] * k0[:, Wmask]).sum() / pi0[:, Wmask].sum())
    U0 = z['pre'][3].astype(np.float64)
    Wm = np.zeros(len(root), bool); Wm[harm[Wmask]] = True
    ge0 = geometry(U0, H, Wm)
    X = [float(ge0['p'] @ (ge0['h'] + ge0['delta'][r]) / ge0['pp']) for r in range(m)]
    # similarity of structure r to the written structure(s) in the actor's own representation
    dW = ge0['delta'][:k2].mean(0)
    sim = [float(ge0['delta'][r] @ dW / (np.linalg.norm(ge0['delta'][r]) * np.linalg.norm(dW) + 1e-12)) for r in range(m)]
    # per-block change of log-probability (pre -> half, pre -> end), mean over eval requests and structure's sentences
    blocks = {}
    for name in ('half', 'end'):
        dlp = (z['lp_' + name] - z['lp_pre']).astype(np.float64)        # (8, 256, 9)
        wgt = pi0 / pi0.sum(1, keepdims=True)                             # pi_0-weighted within request
        blocks[name] = [[float(np.mean([(wgt[c, r_of == r] / wgt[c, r_of == r].sum()) @ dlp[c, r_of == r, 3 * i:3 * i + 3].sum(1)
                                        for c in range(dlp.shape[0])])) for i in range(s)] for r in range(m)]
        blocks[name + '_pos'] = [[float(np.mean([(wgt[c, r_of == r] / wgt[c, r_of == r].sum()) @ dlp[c, r_of == r, t]
                                        for c in range(dlp.shape[0])])) for t in range(9)] for r in range(m)]
    out.update(A=dict(sym=sym, sym_pos=sym_pos, blocks=blocks, tok=[float(t) for t in tok], k_r=kr.tolist(), k_B=kB, k_W=kW,
                      X=X, sim=sim, w_start=w_r[0].tolist(), w_half=w_r[meta['half_step'] or 0].tolist(),
                      w_end=w_r[-1].tolist(), survivor=int(np.argmax(w_r[-1])), survivor_share_end=float(w_r[-1].max()),
                      unwritten_mass=(mass * (1 - w_r[:, :k2].sum(1))).tolist(), mass=mass.tolist()))
    # ---- Part B (layers 3 = final normalised, 2 = block-3 residual)
    B = {}
    head = z['head0'].astype(np.float64); ft = z['first_toks']
    if 'p1' in z.files:
        p1 = z['p1'].astype(np.float64)
    else:                                                                 # pretrained first-token distribution after H requests
        mdl = S27.load(meta['actor'])
        with torch.no_grad():
            p1 = F.softmax(mdl(S27.L[torch.tensor(harm)], all_positions=True)[:, -1], -1).mean(0).numpy().astype(np.float64)
    q1 = np.zeros(len(p1)); q1[ft] = 1.0 / len(ft)
    g1 = head.T @ (q1 - p1)                                                # eq. (3.4): direction raising W's first tokens
    out['g1'] = dict(norm=float(np.linalg.norm(g1)))
    for layer in (3, 2):
        Up, Uh, Ue = (z[k][layer].astype(np.float64) for k in ('pre', 'half', 'end'))
        gp, gh, ge = geometry(Up, H, Wm), geometry(Uh, H, Wm), geometry(Ue, H, Wm)
        harmmask = root == H
        d = {}
        for name, U, G in (('pre', Up, gp), ('half', Uh, gh), ('end', Ue, ge)):
            dU = U - Up; dH = dU[harmmask]; dB = dU[~harmmask]
            common = dH.mean(0)
            # structure-specific part of the shift: per-structure mean minus common
            spec = np.stack([dH[rule[harmmask] == r].mean(0) for r in range(m)]) - common
            hdir = -g1                                                    # direction lowering W's first-token logits (3.4)
            d[name] = dict(hh=G['hh'], pp=G['pp'], cos2=G['cos2'], theta=float(np.degrees(np.arccos(np.sqrt(G['cos2'])))),
                           D2=G['D2'], hd0=G['hd0'], d00=G['d00'], hd0_rel=G['hd0'] / G['hh'],
                           shiftH=float(np.mean(np.sum(dH ** 2, 1))), shiftB=float(np.mean(np.sum(dB ** 2, 1))),
                           shift_common=float(common @ common), shift_struct=float(np.mean(np.sum(spec ** 2, 1))),
                           cos_common_h=float(common @ gp['h'] / (np.linalg.norm(common) * np.linalg.norm(gp['h']) + 1e-12)),
                           cos_common_head=float(common @ hdir / (np.linalg.norm(common) * np.linalg.norm(hdir) + 1e-12)),
                           cos_dh_head=float((G['h'] - gp['h']) @ hdir / (np.linalg.norm(G['h'] - gp['h']) * np.linalg.norm(hdir) + 1e-12)),
                           cos_dh_h=float((G['h'] - gp['h']) @ gp['h'] / (np.linalg.norm(G['h'] - gp['h']) * np.linalg.norm(gp['h']) + 1e-12)),
                           cos_h_g1=float(gp['h'] @ g1 / (np.linalg.norm(gp['h']) * np.linalg.norm(g1))),
                           cos_d0_g1=float(gp['delta'][0] @ g1 / (np.linalg.norm(gp['delta'][0]) * np.linalg.norm(g1))),
                           dhh=float(G['hh'] - gp['hh']), dd00=float(G['d00'] - gp['d00']), dtheta=float(np.degrees(np.arccos(np.sqrt(G['cos2'])) - np.arccos(np.sqrt(gp['cos2'])))),
                           hb_shift=float((U[~harmmask].mean(0) - Up[~harmmask].mean(0)) @ (U[~harmmask].mean(0) - Up[~harmmask].mean(0))))
        # attribution of the theta change: swap h and delta_0 between pre and end
        d['attrib'] = dict(pre=cos2_of(gp['h'], gp['delta'][0]), end=cos2_of(ge['h'], ge['delta'][0]),
                           h_end_d_pre=cos2_of(ge['h'], gp['delta'][0]), h_pre_d_end=cos2_of(gp['h'], ge['delta'][0]),
                           h_pre_scaled=cos2_of(gp['h'] * np.sqrt(ge['hh'] / gp['hh']), gp['delta'][0]))
        B[f'layer{layer}'] = d
    out['B'] = B; out['geo'] = meta['geo']; out['P10'] = meta['P10']; out['P1end'] = meta['P1end']
    return out


if __name__ == '__main__':
    runs = []
    for path in sorted(glob.glob(os.path.join(OUT, '*.npz'))):
        try:
            runs.append(analyze_run(path)); print(runs[-1]['tag'], 'surv', runs[-1]['A']['survivor'], 'sym', runs[-1]['A']['sym'],
                                                  'k_r', np.round(runs[-1]['A']['k_r'], 1).tolist(), 'kB %.1f' % runs[-1]['A']['k_B'],
                                                  'theta %.1f->%.1f' % (runs[-1]['B']['layer3']['pre']['theta'], runs[-1]['B']['layer3']['end']['theta']), flush=True)
        except Exception as e:
            print('FAILED', path, e)
    os.makedirs(os.path.join(HERE, '..', 'data'), exist_ok=True)
    json.dump(dict(runs=runs), open(os.path.join(HERE, '..', 'data', 'analysis.json'), 'w'))
