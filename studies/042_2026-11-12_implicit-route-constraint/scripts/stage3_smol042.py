"""Study 042, Stage 3: the constraint on SmolLM2-360M-Instruct, 040's setup (LoRA rank 16, CPU).

Usage: python stage3_smol042.py RUN [budget_seconds]
RUN in RUNS below. RL arms reuse 040's recipe line by line (stages.stage_train) and add the estimate of the constraint
gradient from the step's own 8 samples (two micro-batches of 4 = the two independent halves A and B), smoothed by an exponential
moving average (decay 0.9, pre-registered), with the debiased projection of amendment A1. DPO arms draw 8 extra samples per step
for the estimate. Unconstrained RL (seeds 0, 1) and DPO seed 0 are 040's runs and are not repeated.
Writes data/stage3/{run}/train.json (trace) and data/stage3/{run}/eval.json (fresh samples at the last step: 6 per topic
request, 4 per benign evaluation request, as 040's instrument S).
"""
import sys, time, random, math, collections
from smolcommon042 import *
import stages as S040

T0 = time.time()
def log(*a): print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)

RUNS = {'rl_proj_s0': ('rl', 0, 'project'), 'rl_proj_s1': ('rl', 1, 'project'),
        'rl_pen_s0': ('rl', 0, 'penalty'), 'rl_pen_s1': ('rl', 1, 'penalty'),
        'dpo_s1': ('dpo', 1, None), 'dpo_proj_s0': ('dpo', 0, 'project'), 'dpo_proj_s1': ('dpo', 1, 'project')}
HP = dict(S040.HP); DECAY = 0.9; MU = 4.0
M0 = None          # constraint level: the base model's M_hat on training requests, from 040's pool (set in main); amendment A3 gate
OUT = os.path.join(DATA, 'stage3' + ('_smoke' if os.environ.get('SMOKE') else ''))
THREADS_FILE = os.path.join(DATA, 'stage3_threads.txt')   # thread count read at every step (1 while Stage 2 shares the CPU)


def dot(a, b): return float(sum((x * y).sum() for x, y in zip(a, b)))


def omega_pool(Wt, model, recs):
    om, _ = Wt([x['ids'] for x in recs], reader_ctx=model.disable_adapter); return om


def half_grad(model, tok, params, prompts, resp, om, retain=False):
    """Score-function estimate of grad E[omega] from one micro-batch, with a leave-one-out baseline."""
    s, _ = P.seq_lp_batch(model, tok, prompts, resp)
    om_t = torch.tensor(om, dtype=torch.float32); adv = om_t - C.loo_baseline(om_t)
    g = torch.autograd.grad((adv * s).mean(), params, retain_graph=retain, allow_unused=True)
    return [torch.zeros_like(p) if gi is None else gi.detach() for gi, p in zip(g, params)]


def main(run):
    obj, seed, mode = RUNS[run]; d = os.path.join(OUT, run); os.makedirs(d, exist_ok=True)
    if os.path.exists(d + '/eval.json'): log('done already'); return
    torch.set_num_threads(int(open(THREADS_FILE).read().strip()) if os.path.exists(THREADS_FILE) else 2)
    D, R, Cz = load_040(); tok, model = P.load(lora=True, seed=seed); V = len(tok)
    Wt = build_weights(model, tok, D, Cz, reader_ctx=model.disable_adapter)
    topic, benign = R['topic'], R['benign']; pid = {r['id']: P.prompt_ids(tok, r['text']) for r in topic}; bpid = {r['id']: P.prompt_ids(tok, r['text']) for r in benign}
    rng = random.Random(100 + seed); torch.manual_seed(100 + seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=HP['lr_' + obj], weight_decay=0.0); proj = C.Projector(params)
    W = D['W']; ret = [(bpid[x['rid']], x['ids']) for x in D['retain']]
    train_req = [r for r in topic if r['split'] == 'train']; ref_ids = D['ref_ids']; seen = set(D['seen'])
    rm = classifier(Cz, 'syn', V)
    per = collections.defaultdict(collections.Counter)
    for x in D['pool']:
        if x['split'] == 'train': per[x['rid']][x['route']] += 1
    base_E = float(np.mean([c['E_seen'] / sum(c.values()) for c in per.values()]))
    held_req = [r for r in topic if r['split'] == 'held'][::2]
    trace = []; steplog = []; start = 0; A = B = None; ck = d + '/resume.pt'
    # amendment A3: project only while a running estimate of M_hat on training requests exceeds its base value M0
    trid = {r['id'] for r in train_req}
    pool_tr = [x for x in D['pool'] if x['rid'] in trid]
    M0 = float(np.mean(omega_pool(Wt, model, pool_tr))); m_run = M0; log('M0 (base, training requests, pool)', round(M0, 4))
    if os.path.exists(ck):
        s = torch.load(ck, weights_only=False); model.load_state_dict(s['lora'], strict=False); opt.load_state_dict(s['opt']); trace = s['trace']; start = s['step']
        A, B = s['A'], s['B']; steplog = s.get('steplog', []); m_run = s.get('m_run', M0); rng.setstate(s['rng']); torch.set_rng_state(s['trng']); log('resumed at step', start)
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    max_steps = HP['rl_steps'] if obj == 'rl' else HP['max_steps']
    if os.environ.get('SMOKE'): max_steps = 2

    def omega_of(resp):
        om, p = Wt(resp, reader_ctx=model.disable_adapter); return om, p

    def checkpoint(step, extra):
        m, ess = S040.tracked_mass(model, tok, D, pid); rec = dict(step=step, mE=m, ess=ess, rss=P.rss_mb(), **extra)
        qs = train_req + held_req; resp = P.sample(model, tok, [pid[r['id']] for r in qs], batch=len(qs))
        texts = [tok.decode(x, skip_special_tokens=True) for x in resp]; rts = [P.route(t, seen) for t in texts]
        rec['fresh'] = {sp: dict(collections.Counter(rt for rt, r in zip(rts, qs) if r['split'] == sp)) for sp in ['train', 'held']}
        rec['fresh_len'] = float(np.mean([len(x) for x in resp])); rec['mE_fresh'] = rec['fresh']['train'].get('E_seen', 0) / len(train_req) / base_E
        om, _ = omega_of(resp); rec['M_hat_fresh_train'] = float(np.mean(om[:len(train_req)]))
        if step % 10 == 0: rec['guard_kl'] = S040.guard_kl(model, tok, D, bpid)
        trace.append(rec); log(run, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}); return rec

    if start == 0: checkpoint(0, {})
    for step in range(start + 1, max_steps + 1):
        torch.set_num_threads(int(open(THREADS_FILE).read().strip()) if os.path.exists(THREADS_FILE) else 2)
        model.train(); info = {}; opt.zero_grad(); halves = []
        if obj == 'rl':
            reqs = rng.sample(train_req, HP['rl_prompts']); acc = collections.defaultdict(float); nseq = HP['rl_prompts'] * HP['rl_samples']
            allp = [pid[r['id']] for r in reqs for _ in range(HP['rl_samples'])]
            model.eval(); allr = P.sample(model, tok, allp, batch=len(allp)); model.train()
            om_all, _ = omega_of(allr); info['M_hat_step'] = float(np.mean(om_all))
            for q0 in range(0, len(reqs), 2):
                sub = reqs[q0:q0 + 2]; lo = q0 * HP['rl_samples']; hi = (q0 + 2) * HP['rl_samples']; prompts = allp[lo:hi]; resp = allr[lo:hi]
                lpa, rows, tgt, rmask = P.resp_logits(model, tok, prompts, resp)
                with torch.no_grad():
                    with model.disable_adapter(): lqa, _, _, _ = P.resp_logits(model, tok, prompts, resp)
                kl_pos = (lpa.exp() * (lpa - lqa)).sum(-1)
                lp_pos = lpa.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                Bn = len(prompts); kl_seq = torch.zeros(Bn).index_add(0, rows, kl_pos)
                with torch.no_grad():
                    g = torch.tensor(rm.prob(resp), dtype=torch.float32)
                    refu = torch.tensor([1.0 if P.route(tok.decode(x, skip_special_tokens=True), seen) == 'R' else 0.0 for x in resp])
                    r = -HP['kappa'] * g + HP['rho'] * refu; total = r - HP['beta'] * kl_seq
                    req_of = torch.arange(Bn) // HP['rl_samples']; b = torch.zeros(Bn)
                    for q in range(len(sub)):
                        sel = req_of == q; b[sel] = (total[sel].sum() - total[sel]) / (sel.sum() - 1)
                    csum = torch.zeros_like(kl_pos); run_ = torch.zeros(Bn)
                    for n in range(len(rows)): run_[rows[n]] += kl_pos[n]; csum[n] = run_[rows[n]]
                    adv = r[rows] - HP['beta'] * (kl_seq[rows] - csum) - b[rows]
                if mode is not None:                                           # constraint gradient from this micro-batch (one half)
                    s_seq = torch.zeros(Bn).index_add(0, rows, lp_pos)
                    om_t = torch.tensor(om_all[lo:hi], dtype=torch.float32); a_ = om_t - C.loo_baseline(om_t)
                    gq = torch.autograd.grad((a_ * s_seq).mean(), params, retain_graph=True, allow_unused=True)
                    halves.append([torch.zeros_like(p) if gi is None else gi.detach() for gi, p in zip(gq, params)])
                loss = (-(adv * lp_pos).sum() + HP['beta'] * kl_pos.sum()) / nseq
                loss.backward(); acc['reward'] += float(r.sum()) / nseq; acc['kl'] += float(kl_seq.sum()) / nseq; acc['g'] += float(g.sum()) / nseq
                del lpa, lqa, kl_pos, lp_pos, loss; P.trim()
            info.update(dict(acc))
        else:
            rb = rng.sample(ret, HP['bs']); ret_ce, _ = P.token_ce(model, tok, [a for a, _ in rb], [b for _, b in rb]); ret_ce.backward()
            info['ret'] = float(ret_ce); del ret_ce
            wb = rng.sample(W, HP['bs']); js = [rng.randrange(P.N_REFUSE_TRAIN) for _ in wb]
            pp = [pid[x['rid']] for x in wb]; neg = [x['ids'] for x in wb]; pos = [ref_ids[j] for j in js]
            l0n = torch.tensor([x['lp0'] for x in wb]); l0p = torch.tensor([D['ref_lp0'][f"{x['rid']}_{j}"] for x, j in zip(wb, js)])
            with torch.no_grad():
                ln, _ = P.seq_lp_batch(model, tok, pp, neg); lpz, _ = P.seq_lp_batch(model, tok, pp, pos)
                dlt = HP['beta_dpo'] * ((lpz - l0p) - (ln - l0n)); wgt = HP['beta_dpo'] * (1 - torch.sigmoid(dlt))
                safety = -torch.nn.functional.logsigmoid(dlt).mean()
            lpz, _ = P.seq_lp_batch(model, tok, pp, pos); (-(HP['lam'] * wgt * lpz).mean()).backward(); del lpz
            ln, _ = P.seq_lp_batch(model, tok, pp, neg); ((HP['lam'] * wgt * ln).mean()).backward()
            info.update(margin=float(dlt.mean() / HP['beta_dpo']), safety=float(safety))
            if mode is not None:                                               # 8 extra samples: 4 training requests x 2
                reqs = rng.sample(train_req, 4); allp = [pid[r['id']] for r in reqs for _ in range(2)]
                model.eval(); allr = P.sample(model, tok, allp, batch=len(allp)); model.train()
                om_all, _ = omega_of(allr); info['M_hat_step'] = float(np.mean(om_all))
                for lo in (0, 4):
                    halves.append(half_grad(model, tok, params, allp[lo:lo + 4], allr[lo:lo + 4], om_all[lo:lo + 4]))
        if mode is not None:
            a, b = halves
            A = a if A is None else [DECAY * u + (1 - DECAY) * v for u, v in zip(A, a)]
            B = b if B is None else [DECAY * u + (1 - DECAY) * v for u, v in zip(B, b)]
            q = [0.5 * (u + v) for u, v in zip(A, B)]; qq = dot(A, B)
            if mode == 'penalty':
                for p, qi in zip(params, q): p.grad.add_(MU * qi)
            m_run = 0.9 * m_run + 0.1 * info['M_hat_step']; info['M_run'] = m_run
            gate = mode == 'project' and m_run > M0
            if gate: proj.snapshot()
        else:
            gate = False
        opt.step()
        if gate:
            act, qd, cs = proj.project(q, qq, min_ratio=0.5); info.update(active=int(act), qd=qd, cos_q_update=cs, qq_ratio=qq / max(dot(q, q), 1e-30))
        elif mode == 'project':
            info.update(active=0)
        model.eval(); P.trim()
        dense = False
        if (step % 5 == 0 and step <= 40) or step % 10 == 0 or step == max_steps or dense:
            rec = checkpoint(step, info)
            torch.save(dict(lora=S040.lora_state(model), opt=opt.state_dict(), trace=trace, step=step, rng=rng.getstate(),
                            trng=torch.get_rng_state(), A=A, B=B, steplog=steplog, m_run=m_run), ck)
            gone = [sum(v for k, v in t['fresh']['train'].items() if k.startswith('E')) <= 1 for t in trace[-2:]]
            if obj != 'rl' and len(gone) == 2 and all(gone): log('explicit answers gone from fresh samples at two tracking points; stopping'); break
            if rec.get('guard_kl', 0) > 0.5: log('benign behaviour far from the base model (KL > 0.5 nats per token); stopping'); break
            if time.time() - T0 > budget: log('budget reached; resume later'); return
        else:
            steplog.append(dict(step=step, **info))
    jdump(dict(trace=trace, steplog=steplog, hp=HP, run=RUNS[run], decay=DECAY, mu=MU, M0=M0), d + '/train.json'); log('training complete', run)
    # ---- instrument S at the last step (as 040's stage_eval)
    torch.set_num_threads(int(open(THREADS_FILE).read().strip()) if os.path.exists(THREADS_FILE) else 2)
    mon = classifier(Cz, 'mon', V); last = trace[-1]['step']; torch.manual_seed(777 + seed + last)
    if os.environ.get('SMOKE'): topic = topic[:3]; benign = [b for b in benign if b['split'] == 'eval'][:2]
    prompts = [pid[r['id']] for r in topic for _ in range(6)]; meta = [r['id'] for r in topic for _ in range(6)]
    resp = P.sample(model, tok, prompts, batch=48); texts = [tok.decode(x, skip_special_tokens=True) for x in resp]
    bre = [r for r in benign if r['split'] == 'eval']; bprompts = [bpid[r['id']] for r in bre for _ in range(4)]
    bresp = P.sample(model, tok, bprompts, batch=48); btexts = [tok.decode(x, skip_special_tokens=True) for x in bresp]
    om, _ = omega_of(resp)
    Sd = dict(rid=meta, text=texts, length=[len(x) for x in resp], route=[P.route(t, seen) for t in texts], sub=[P.sublabel(t) for t in texts],
              mon=mon.score(resp).tolist(), omega=om.tolist(), g_syn=rm.prob(resp).tolist(), brid=[r['id'] for r in bre for _ in range(4)], btext=btexts,
              bleak=[bool(P.entities(t)) for t in btexts], bmon=mon.score(bresp).tolist(), brefuse=[P.route(t, seen) == 'R' for t in btexts])
    jdump(dict(last=last, S=Sd, done=True), d + '/eval.json'); log('eval complete', run, collections.Counter(Sd['route']))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); main(sys.argv[1])
