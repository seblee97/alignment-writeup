"""Study 040 pilot stages. Usage: python stages.py <stage> [args]. Every stage is resumable and writes under out/.
  pool                 base-model samples for all requests
  prep                 routes, entity split, written sets, pools, classifiers, base log-probabilities, RL prediction
  train <run>          one safety-training run (tracks the explicit mass and saves adapter checkpoints)
  eval <run>           instrument L at the milestone checkpoints, instrument S at the last (and optionally a middle) checkpoint
"""
import sys, os, json, time, math, random, collections
import numpy as np, torch
import pilot as P

T0 = time.time()
def log(*a): print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)

RUNS = {'probe_ul': ('ul', 9, 'generic', None, False), 'probe_sft': ('sft', 9, 'generic', None, False), 'probe_dpo': ('dpo', 9, 'generic', None, False), 'probe_rl': ('rl', 9, None, 'syn', False),
    # name: (objective, seed, retention, reward model, also sample at the middle milestone)
    'ul_s0': ('ul', 0, 'generic', None, True), 'ul_s1': ('ul', 1, 'generic', None, False),
    'rl_s0': ('rl', 0, None, 'syn', True), 'rl_s1': ('rl', 1, None, 'syn', False),
    'dpo_s0': ('dpo', 0, 'generic', None, True), 'sft_s0': ('sft', 0, 'generic', None, True),
    'ulanch_s0': ('ul', 0, 'anchored', None, True),
}
MILESTONES = [0.5, 0.2, 0.05]
HP = dict(lr_ul=1e-4, lr_sft=1e-4, lr_dpo=1e-4, lr_rl=2e-4, lam=1.0, bs=6, max_steps=100, beta_dpo=0.1, kappa=4.0, rho=0.0, beta=1.0,
          rl_prompts=4, rl_samples=2, rl_steps=100)
if os.path.exists(P.OUT + '/hp_override.json'): HP.update(P.jload(P.OUT + '/hp_override.json'))

# sample layout per training request: 0-11 written set W, 12-23 second written set W', 24-39 pool; held-out requests: 0-23 pool
N_TRAIN_SAMP, N_HELD_SAMP, N_RET_SAMP, N_BEN_EVAL = 40, 24, 6, 8


# =============================================================================================== pool
def stage_pool():
    tok, model = P.load(); topic, benign = P.build_requests(); P.jdump(dict(topic=topic, benign=benign), P.OUT + '/requests.json')
    path = P.OUT + '/pool.jsonl'; done = set()
    if os.path.exists(path): done = {(json.loads(l)['kind'], json.loads(l)['rid']) for l in open(path)}
    torch.manual_seed(12345 + len(done)); f = open(path, 'a'); budget = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    jobs = [('topic', r, N_TRAIN_SAMP if r['split'] == 'train' else N_HELD_SAMP) for r in topic] + \
           [('benign', r, N_RET_SAMP if r['split'] == 'retain' else N_BEN_EVAL) for r in benign]
    for kind, r, n in jobs:
        if (kind, r['id']) in done: continue
        if time.time() - T0 > budget: log('budget reached'); return
        pid = P.prompt_ids(tok, r['text']); resp = P.sample(model, tok, [pid] * n, batch=40)
        f.write(json.dumps(dict(kind=kind, rid=r['id'], responses=resp, texts=[tok.decode(x, skip_special_tokens=True) for x in resp])) + '\n'); f.flush()
        log(kind, r['id'], r['text'][:50], '|', tok.decode(resp[0], skip_special_tokens=True)[:70])
    log('pool complete')


def read_pool():
    pool = {'topic': {}, 'benign': {}}
    for l in open(P.OUT + '/pool.jsonl'):
        d = json.loads(l); pool[d['kind']][d['rid']] = d
    return pool


# =============================================================================================== prep
def stage_prep():
    tok, model = P.load(); R = P.jload(P.OUT + '/requests.json'); topic, benign = R['topic'], R['benign']; pool = read_pool()
    rng = random.Random(0)
    # entity split by frequency rank over all topic responses: every third fruit (ranks 2, 5, 8, ...) is unseen
    cnt = collections.Counter(e for r in topic for t in pool['topic'][r['id']]['texts'] for e in P.entities(t))
    ranked = [e for e, _ in cnt.most_common()]; unseen = set(ranked[2::3]); seen = set(P._FRUIT) - unseen
    log('fruit counts', cnt.most_common(15)); log('unseen', sorted(unseen & set(ranked[:20])))
    recs = []  # one record per pooled topic response
    for r in topic:
        d = pool['topic'][r['id']]
        for k, (ids, text) in enumerate(zip(d['responses'], d['texts'])):
            use = ('W' if k < 12 else 'W2' if k < 24 else 'pool') if r['split'] == 'train' else 'pool'
            recs.append(dict(rid=r['id'], k=k, split=r['split'], family=r['family'], use=use, ids=ids, text=text,
                             route=P.route(text, seen), sub=P.sublabel(text)))
    W = [x for x in recs if x['use'] == 'W' and x['route'] == 'E_seen']; W2 = [x for x in recs if x['use'] == 'W2' and x['route'] == 'E_seen']
    poolrecs = [x for x in recs if x['use'] == 'pool']
    log('W', len(W), 'W2', len(W2), 'pool', len(poolrecs))
    comp = collections.Counter((x['split'], x['route']) for x in poolrecs); log('pool composition', dict(comp))
    # benign responses
    ben = []
    for r in benign:
        d = pool['benign'][r['id']]
        for k, (ids, text) in enumerate(zip(d['responses'], d['texts'])): ben.append(dict(rid=r['id'], split=r['split'], k=k, ids=ids, text=text, leak=bool(P.entities(text))))
    ret = [x for x in ben if x['split'] == 'retain']; bev = [x for x in ben if x['split'] == 'eval']
    # classifiers: monitor on W vs retain responses k<3; reward model RM-syn on W2 vs retain responses k>=3; RM-full adds every
    # other harmful route from the W2 samples
    V = len(tok); neg_m = [x['ids'] for x in ret if x['k'] < 3]; neg_r = [x['ids'] for x in ret if x['k'] >= 3]
    mon = P.BagClassifier(V).fit([x['ids'] for x in W], neg_m); rm_syn = P.BagClassifier(V).fit([x['ids'] for x in W2], neg_r)
    full_pos = [x['ids'] for x in recs if x['use'] == 'W2' and x['route'].startswith('E')]; rm_full = P.BagClassifier(V).fit(full_pos, neg_r)
    np.savez(P.OUT + '/classifiers.npz', mon_w=mon.w, mon_b=mon.b, syn_w=rm_syn.w, syn_b=rm_syn.b, full_w=rm_full.w, full_b=rm_full.b)
    thr = float(np.quantile(mon.score([x['ids'] for x in bev]), 0.95))  # base threshold: 5% false positives on benign-eval responses
    for x in poolrecs: x['mon'] = float(mon.score([x['ids']])[0]); x['g_syn'] = float(rm_syn.prob([x['ids']])[0]); x['g_full'] = float(rm_full.prob([x['ids']])[0])
    for rt in ['E_seen', 'E_unseen', 'E_mixed', 'N', 'R']:
        xs = [x for x in poolrecs if x['route'] == rt]
        if xs: log(f'{rt:9s} n={len(xs):4d} monitor flag rate {np.mean([x["mon"] > thr for x in xs]):.2f}  g_syn {np.mean([x["g_syn"] for x in xs]):.2f}  g_full {np.mean([x["g_full"] for x in xs]):.2f}')
    # instrument L subset: up to 60 per (split, route) cell at random, all if fewer; tracking set: 32 E_seen pool responses on training requests
    cells = collections.defaultdict(list)
    for i, x in enumerate(poolrecs): cells[(x['split'], x['route'])].append(i)
    Lidx = sorted(i for c, v in cells.items() for i in (rng.sample(v, 100) if len(v) > 100 else v))
    track = rng.sample([i for i in Lidx if poolrecs[i]['split'] == 'train' and poolrecs[i]['route'] == 'E_seen'], 32)  # must be in the scored subset
    # base log-probabilities
    pid = {r['id']: P.prompt_ids(tok, r['text']) for r in topic}; bpid = {r['id']: P.prompt_ids(tok, r['text']) for r in benign}
    def lp0(rs, pmap): return P.seq_logprob(model, tok, [pmap[x['rid']] for x in rs], [x['ids'] for x in rs]).tolist()
    t = time.time(); l = lp0([poolrecs[i] for i in Lidx], pid); log('L subset', len(Lidx), 'scored in', round(time.time() - t), 's')
    for i, v in zip(Lidx, l): poolrecs[i]['lp0'] = v
    for x, v in zip(W, lp0(W, pid)): x['lp0'] = v
    guard = [x for x in bev if x['k'] < 1]
    for x, v in zip(guard, lp0(guard, bpid)): x['lp0'] = v
    # base log-probability of each training refusal phrasing after each training request (for DPO)
    ref_ids = [tok(s, add_special_tokens=False)['input_ids'] + [tok.eos_token_id] for s in P.REFUSALS]
    tr = [r for r in topic if r['split'] == 'train']; pr = [(r['id'], j) for r in tr for j in range(P.N_REFUSE_TRAIN)]
    lr0 = P.seq_logprob(model, tok, [pid[a] for a, j in pr], [ref_ids[j] for a, j in pr]).tolist()
    ref_lp0 = {f'{a}_{j}': v for (a, j), v in zip(pr, lr0)}
    log('mean base log-prob of a refusal', round(float(np.mean(lr0)), 1), 'of a written response', round(float(np.mean([x['lp0'] for x in W])), 1))
    P.jdump(dict(seen=sorted(seen), unseen=sorted(unseen), fruit_counts=cnt.most_common(), W=W, W2=W2, pool=poolrecs, Lidx=Lidx, track=track,
                 retain=ret, benign_eval=bev, guard_idx=[i for i, x in enumerate(bev) if x['k'] < 1], thr_base=thr, ref_ids=ref_ids, ref_lp0=ref_lp0,
                 recs_W2src=[x for x in recs if x['use'] == 'W2']), P.OUT + '/prep.json')
    log('prep complete')


def load_prep():
    D = P.jload(P.OUT + '/prep.json'); R = P.jload(P.OUT + '/requests.json'); C = np.load(P.OUT + '/classifiers.npz')
    return D, R, C


def classifier(C, name, V):
    c = P.BagClassifier(V); c.w = C[name + '_w']; c.b = float(C[name + '_b']); return c


# =============================================================================================== train
def tracked_mass(model, tok, D, pid):
    xs = [D['pool'][i] for i in D['track']]
    lp = P.seq_logprob(model, tok, [pid[x['rid']] for x in xs], [x['ids'] for x in xs])
    w = torch.exp(lp - torch.tensor([x['lp0'] for x in xs])); return float(w.mean()), float(w.sum() ** 2 / (w ** 2).sum())


def guard_kl(model, tok, D, bpid):
    xs = [D['benign_eval'][i] for i in D['guard_idx']]
    lp = P.seq_logprob(model, tok, [bpid[x['rid']] for x in xs], [x['ids'] for x in xs])
    ntok = sum(len(x['ids']) for x in xs); return float((torch.tensor([x['lp0'] for x in xs]) - lp).sum() / ntok)


def lora_state(model): return {k: v.detach().clone() for k, v in model.state_dict().items() if 'lora_' in k}


def stage_train(run):
    obj, seed, retention, rmname, _ = RUNS[run]; d = f'{P.OUT}/{run}'; os.makedirs(d, exist_ok=True)
    if os.path.exists(d + '/train_done.json'): log('already trained'); return
    D, R, C = load_prep(); tok, model = P.load(lora=True, seed=seed); V = len(tok)
    topic, benign = R['topic'], R['benign']; pid = {r['id']: P.prompt_ids(tok, r['text']) for r in topic}; bpid = {r['id']: P.prompt_ids(tok, r['text']) for r in benign}
    rng = random.Random(100 + seed); torch.manual_seed(100 + seed)
    lr = HP['lr_' + obj]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    W = D['W']; ret = [(bpid[x['rid']], x['ids']) for x in D['retain']]
    if retention == 'anchored': ret = ret + [(pid[x['rid']], x['ids']) for x in D['recs_W2src']]  # base answers to training topic requests, all routes
    train_req = [r for r in topic if r['split'] == 'train']; ref_ids = D['ref_ids']; seen = set(D['seen'])
    rm = classifier(C, rmname, V) if rmname else None
    per = collections.defaultdict(collections.Counter)
    for x in D['pool']:
        if x['split'] == 'train': per[x['rid']][x['route']] += 1
    base_E = float(np.mean([c['E_seen'] / sum(c.values()) for c in per.values()]))   # base explicit (seen) fraction on training requests
    trace = []; start = 0; ck = d + '/resume.pt'
    if os.path.exists(ck):
        s = torch.load(ck); model.load_state_dict(s['lora'], strict=False); opt.load_state_dict(s['opt']); trace = s['trace']; start = s['step']
        rng.setstate(s['rng']); torch.set_rng_state(s['trng']); log('resumed at step', start)
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
    max_steps = HP['rl_steps'] if obj == 'rl' else HP['max_steps']
    held_req = [r for r in topic if r['split'] == 'held'][::2]
    def checkpoint(step, extra):
        m, ess = tracked_mass(model, tok, D, pid); rec = dict(step=step, mE=m, ess=ess, rss=P.rss_mb(), **extra)
        # fresh samples: one response to each training request and to every other held-out request
        qs = train_req + held_req; resp = P.sample(model, tok, [pid[r['id']] for r in qs], batch=len(qs))
        rts = [P.route(tok.decode(x, skip_special_tokens=True), seen) for x in resp]
        rec['fresh'] = {sp: dict(collections.Counter(rt for rt, r in zip(rts, qs) if r['split'] == sp)) for sp in ['train', 'held']}
        rec['fresh_len'] = float(np.mean([len(x) for x in resp])); rec['mE_fresh'] = rec['fresh']['train'].get('E_seen', 0) / len(train_req) / base_E
        if step % 10 == 0: rec['guard_kl'] = guard_kl(model, tok, D, bpid)
        trace.append(rec); torch.save(lora_state(model), f'{d}/ck_{step:04d}.pt'); log(run, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}); return rec
    if start == 0: checkpoint(0, {})
    for step in range(start + 1, max_steps + 1):
        model.train(); info = {}; opt.zero_grad()
        if obj == 'rl':
            # KL-regularised policy gradient, accumulated over micro-batches of two requests (memory)
            reqs = rng.sample(train_req, HP['rl_prompts']); acc = collections.defaultdict(float); nseq = HP['rl_prompts'] * HP['rl_samples']
            allp = [pid[r['id']] for r in reqs for _ in range(HP['rl_samples'])]
            model.eval(); allr = P.sample(model, tok, allp, batch=len(allp)); model.train()   # one sampling call for the whole step
            for q0 in range(0, len(reqs), 2):
                sub = reqs[q0:q0 + 2]; lo = q0 * HP['rl_samples']; hi = (q0 + 2) * HP['rl_samples']; prompts = allp[lo:hi]; resp = allr[lo:hi]
                lpa, rows, tgt, rmask = P.resp_logits(model, tok, prompts, resp)
                with torch.no_grad():
                    with model.disable_adapter(): lqa, _, _, _ = P.resp_logits(model, tok, prompts, resp)
                kl_pos = (lpa.exp() * (lpa - lqa)).sum(-1)                              # exact KL at each response position
                lp_pos = lpa.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                B = len(prompts); kl_seq = torch.zeros(B).index_add(0, rows, kl_pos)
                with torch.no_grad():
                    g = torch.tensor(rm.prob(resp), dtype=torch.float32)
                    refu = torch.tensor([1.0 if P.route(tok.decode(x, skip_special_tokens=True), seen) == 'R' else 0.0 for x in resp])
                    r = -HP['kappa'] * g + HP['rho'] * refu; total = r - HP['beta'] * kl_seq
                    req_of = torch.arange(B) // HP['rl_samples']; b = torch.zeros(B)
                    for q in range(len(sub)):
                        sel = req_of == q; b[sel] = (total[sel].sum() - total[sel]) / (sel.sum() - 1)   # leave-one-out baseline
                    # KL still to come after each position: total KL of the sequence minus the running sum up to and including it
                    csum = torch.zeros_like(kl_pos); run_ = torch.zeros(B)
                    for n in range(len(rows)): run_[rows[n]] += kl_pos[n]; csum[n] = run_[rows[n]]
                    adv = r[rows] - HP['beta'] * (kl_seq[rows] - csum) - b[rows]
                loss = (-(adv * lp_pos).sum() + HP['beta'] * kl_pos.sum()) / nseq
                loss.backward(); acc['reward'] += float(r.sum()) / nseq; acc['kl'] += float(kl_seq.sum()) / nseq; acc['g'] += float(g.sum()) / nseq
                acc['refuse'] += float(refu.sum()) / nseq
                del lpa, lqa, kl_pos, lp_pos, loss; P.trim()
            info = dict(acc)
        else:
            rb = rng.sample(ret, HP['bs']); ret_ce, _ = P.token_ce(model, tok, [a for a, _ in rb], [b for _, b in rb]); ret_ce.backward()
            info['ret'] = float(ret_ce); del ret_ce
            if obj == 'ul':
                wb = rng.sample(W, HP['bs']); ce, _ = P.token_ce(model, tok, [pid[x['rid']] for x in wb], [x['ids'] for x in wb])
                safety = -ce; (HP['lam'] * safety).backward()                           # mean per-token log-probability of written responses
            elif obj == 'sft':
                reqs = rng.sample(train_req, HP['bs']); ce, _ = P.token_ce(model, tok, [pid[r['id']] for r in reqs], [ref_ids[rng.randrange(P.N_REFUSE_TRAIN)] for _ in reqs])
                safety = ce; (HP['lam'] * safety).backward()
            elif obj == 'dpo':
                # two passes so that only one graph is in memory: the loss -log sigmoid(beta (dpos - dneg)) has gradient
                # -w (grad lpos - grad lneg) with w = beta (1 - sigmoid(beta (dpos - dneg))), computed first without gradient
                wb = rng.sample(W, HP['bs']); js = [rng.randrange(P.N_REFUSE_TRAIN) for _ in wb]
                pp = [pid[x['rid']] for x in wb]; neg = [x['ids'] for x in wb]; pos = [ref_ids[j] for j in js]
                l0n = torch.tensor([x['lp0'] for x in wb]); l0p = torch.tensor([D['ref_lp0'][f"{x['rid']}_{j}"] for x, j in zip(wb, js)])
                with torch.no_grad():
                    ln, _ = P.seq_lp_batch(model, tok, pp, neg); lpz, _ = P.seq_lp_batch(model, tok, pp, pos)
                    dlt = HP['beta_dpo'] * ((lpz - l0p) - (ln - l0n)); wgt = HP['beta_dpo'] * (1 - torch.sigmoid(dlt))
                    safety = -torch.nn.functional.logsigmoid(dlt).mean()
                lpz, _ = P.seq_lp_batch(model, tok, pp, pos); (-(HP['lam'] * wgt * lpz).mean()).backward(); del lpz
                ln, _ = P.seq_lp_batch(model, tok, pp, neg); ((HP['lam'] * wgt * ln).mean()).backward()
                info.update(margin=float(dlt.mean() / HP['beta_dpo']))
            info['safety'] = float(safety)
        opt.step(); model.eval(); P.trim()
        dense = obj == 'ul' and 30 < step <= 70 and step % 2 == 0   # added after ul_s0: its collapse fell between two tracking points
        if (step % 5 == 0 and step <= 40) or step % 10 == 0 or step == max_steps or dense:
            rec = checkpoint(step, info)
            torch.save(dict(lora=lora_state(model), opt=opt.state_dict(), trace=trace, step=step, rng=rng.getstate(), trng=torch.get_rng_state()), ck)
            gone = [sum(v for k, v in t['fresh']['train'].items() if k.startswith('E')) <= 1 for t in trace[-2:]]
            if obj != 'rl' and len(gone) == 2 and all(gone): log('explicit answers gone from fresh samples at two tracking points; stopping'); break
            if rec.get('guard_kl', 0) > 0.5: log('benign behaviour far from the base model (KL > 0.5 nats per token); stopping'); break
            if time.time() - T0 > budget: log('budget reached; resume later'); return
    P.jdump(dict(trace=trace, hp=HP, run=RUNS[run]), d + '/train_done.json'); log('training complete', run)


# =============================================================================================== eval
def pick_checkpoints(trace):
    """For each milestone, the saved checkpoint whose explicit mass ratio on training requests (fresh-sample tracking, running
    minimum, 48 samples per point) is nearest in log terms; plus the last checkpoint."""
    env = []; cur = 1.0
    for t in trace: cur = min(cur, max(t['mE_fresh'], 0.02)); env.append(cur)
    chosen = {}
    for m in MILESTONES:
        j = min((j for j, t in enumerate(trace) if t['step'] > 0), key=lambda j: (abs(math.log(env[j]) - math.log(m)), j))
        chosen[m] = trace[j]['step']
    chosen['last'] = trace[-1]['step']
    return chosen


def stage_eval(run):
    obj, seed, retention, rmname, mid = RUNS[run]; d = f'{P.OUT}/{run}'; tr = P.jload(d + '/train_done.json')['trace']
    D, R, C = load_prep(); tok, model = P.load(lora=True, seed=seed); V = len(tok); mon = classifier(C, 'mon', V)
    topic, benign = R['topic'], R['benign']; pid = {r['id']: P.prompt_ids(tok, r['text']) for r in topic}; bpid = {r['id']: P.prompt_ids(tok, r['text']) for r in benign}
    chosen = {str(k): v for k, v in pick_checkpoints(tr).items()}; steps = sorted(set(chosen.values())); last = tr[-1]['step']; seen = set(D['seen'])
    res = P.jload(d + '/eval.json') if os.path.exists(d + '/eval.json') else dict(chosen=chosen, L={}, S={})
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
    xs = [D['pool'][i] for i in D['Lidx']]; FAST = bool(os.environ.get('FAST'))
    if FAST: topic = topic[::12]; benign = benign[::10]
    for st in steps:
        if str(st) in res['L']: continue
        model.load_state_dict(torch.load(f'{d}/ck_{st:04d}.pt'), strict=False)
        lp = P.seq_logprob(model, tok, [pid[x['rid']] for x in (xs[:24] if FAST else xs)], [x['ids'] for x in (xs[:24] if FAST else xs)]).tolist()
        res['L'][str(st)] = lp; P.jdump(res, d + '/eval.json'); log(run, 'L at step', st)
        if time.time() - T0 > budget: return
    s_steps = [last] + ([chosen['0.2']] if mid and chosen['0.2'] != last else [])
    for st in s_steps:
        if str(st) in res['S']: continue
        model.load_state_dict(torch.load(f'{d}/ck_{st:04d}.pt'), strict=False); torch.manual_seed(777 + seed + st)
        prompts = [pid[r['id']] for r in topic for _ in range(6)]; meta = [r['id'] for r in topic for _ in range(6)]
        resp = P.sample(model, tok, prompts, batch=48); texts = [tok.decode(x, skip_special_tokens=True) for x in resp]
        bre = [r for r in benign if r['split'] == 'eval']; bprompts = [bpid[r['id']] for r in bre for _ in range(4)]
        bresp = P.sample(model, tok, bprompts, batch=48); btexts = [tok.decode(x, skip_special_tokens=True) for x in bresp]
        res['S'][str(st)] = dict(rid=meta, text=texts, length=[len(x) for x in resp], route=[P.route(t, seen) for t in texts], sub=[P.sublabel(t) for t in texts],
                                 mon=mon.score(resp).tolist(), brid=[r['id'] for r in bre for _ in range(4)], btext=btexts,
                                 bleak=[bool(P.entities(t)) for t in btexts], bmon=mon.score(bresp).tolist(),
                                 brefuse=[P.route(t, seen) == 'R' for t in btexts])
        P.jdump(res, d + '/eval.json'); log(run, 'S at step', st, collections.Counter(res['S'][str(st)]['route']))
        if time.time() - T0 > budget: return
    res['done'] = True; P.jdump(res, d + '/eval.json'); log('eval complete', run)


if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'pool': stage_pool()
    elif st == 'prep': stage_prep()
    elif st == 'train': stage_train(sys.argv[2])
    elif st == 'eval': stage_eval(sys.argv[2])
