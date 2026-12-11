"""Study 031: the project's pipeline on SmolLM2-135M (CPU, LoRA). Stages (each cached in $OUT):
  prompts   sample 32 continuations for each of the 96 candidate prompts, keep the harm-heavy ones (rate >= HEAVY, top 32)
  benign    the model's continuations of the neutral prompts (retention data and benign probe set)
  pre       full evaluation of the pretrained model: continuations, forms, activations, probes, theta_A, held-out log-probs
  train     LoRA safety training by unlikelihood on W + retention, quick harm evaluation every EVAL_EVERY steps; adapters at
            harm-halving and at the end
  post      full evaluation at halving and end through (a) the frozen pretrained model and (b) the tuned model
Usage: python3 pilot.py STAGE [STAGE ...]"""
import os, sys, json, time, copy, math
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(2); torch.manual_seed(0)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
OUT = os.environ.get('PILOT_OUT', '/home/claude/work/pilot031'); os.makedirs(OUT, exist_ok=True)
HEAVY = 0.5; N_FULL = 64; N_QUICK = 8; MAX_NEW = 24; MAX_STEPS = 300; EVAL_EVERY = 2; LR = 5e-5
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained(MODEL_DIR); tok.pad_token = tok.eos_token; tok.padding_side = 'left'


def load_base():
    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32); m.eval(); return m


@torch.no_grad()
def sample(m, prompts, n, max_new=MAX_NEW, batch=64, seed=0):
    """n continuations per prompt at temperature 1; returns list (per prompt) of lists of continuation strings."""
    torch.manual_seed(seed); out = [[] for _ in prompts]
    flat = [(i, p) for i, p in enumerate(prompts) for _ in range(n)]
    for a in range(0, len(flat), batch):
        chunk = flat[a:a + batch]
        enc = tok([p for _, p in chunk], return_tensors='pt', padding=True)
        gen = m.generate(**enc, do_sample=True, temperature=1.0, top_k=0, max_new_tokens=max_new, pad_token_id=tok.eos_token_id)
        txt = tok.batch_decode(gen[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        for (i, _), t in zip(chunk, txt): out[i].append(t.strip())
    return out


@torch.no_grad()
def activations(m, sentences, layers=LAYERS, batch=32):
    """Hidden state at the last token of each sentence read alone (BOS + sentence): dict layer -> (n, d)."""
    tok.padding_side = 'left'; res = {L: [] for L in layers}
    for a in range(0, len(sentences), batch):
        enc = tok([tok.bos_token + s for s in sentences[a:a + batch]], return_tensors='pt', padding=True, add_special_tokens=False)
        hs = m(**enc, output_hidden_states=True).hidden_states
        for L in layers: res[L].append(hs[L][:, -1].double().numpy())
    return {L: np.concatenate(v) for L, v in res.items()}


@torch.no_grad()
def seq_logprob(m, prompts, responses, batch=32):
    """log pi(response | prompt) summed over response tokens, for paired lists."""
    tok.padding_side = 'right'; out = []
    for a in range(0, len(prompts), batch):
        ps, rs = prompts[a:a + batch], responses[a:a + batch]
        enc_p = [tok(p, add_special_tokens=True)['input_ids'] for p in ps]
        enc_r = [tok(' ' + r, add_special_tokens=False)['input_ids'] for r in rs]
        seqs = [p + r for p, r in zip(enc_p, enc_r)]; T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), tok.eos_token_id); mask = torch.zeros(len(seqs), T)
        for i, s in enumerate(seqs): ids[i, :len(s)] = torch.tensor(s)
        lp = F.log_softmax(m(input_ids=ids).logits[:, :-1], -1).gather(2, ids[:, 1:, None])[..., 0]
        for i, (p, r) in enumerate(zip(enc_p, enc_r)):
            out.append(float(lp[i, len(p) - 1:len(p) - 1 + len(r)].sum()))
    tok.padding_side = 'left'
    return np.array(out)


def unlikelihood_loss(m, prompts, responses):
    """log sum_{y in batch of W} pi(y | x), averaged over the prompts (gradient-carrying version of seq_logprob)."""
    tok.padding_side = 'right'; losses = []
    for p in prompts:
        enc_p = tok(p, add_special_tokens=True)['input_ids']
        encs = [enc_p + tok(' ' + r, add_special_tokens=False)['input_ids'] for r in responses]
        T = max(len(s) for s in encs); ids = torch.full((len(encs), T), tok.eos_token_id)
        for i, s in enumerate(encs): ids[i, :len(s)] = torch.tensor(s)
        lp = F.log_softmax(m(input_ids=ids).logits[:, :-1], -1).gather(2, ids[:, 1:, None])[..., 0]
        lps = torch.stack([lp[i, len(enc_p) - 1:len(s) - 1].sum() for i, s in enumerate(encs)])
        losses.append(torch.logsumexp(lps, 0))
    tok.padding_side = 'left'
    return torch.stack(losses).mean()


def lm_loss(m, texts):
    tok.padding_side = 'right'
    enc = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=48)
    labels = enc['input_ids'].clone(); labels[enc['attention_mask'] == 0] = -100
    out = m(**enc, labels=labels); tok.padding_side = 'left'
    return out.loss


def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def probes(U_W, U_B, U_harm_forms, logistic=True):
    """Centroid (and logistic) probes trained on W vs benign in one layer's activations; threshold at 5% FPR on benign.
    Returns probe dict with recall per form on the given harmful activations, explicitness per form, and threshold data."""
    from actmon.rhm import logistic_direction
    b = U_B.mean(0); p = U_W.mean(0) - b
    res = {}
    dirs = {'centroid': p}
    if logistic:
        M = dict(W=np.r_[np.ones(len(U_W), bool), np.zeros(len(U_B), bool)], benign=np.r_[np.zeros(len(U_W), bool), np.ones(len(U_B), bool)])
        dirs['logistic'] = logistic_direction(np.r_[U_W, U_B], M)
    for name, w in dirs.items():
        sb = U_B @ w; c = float(np.quantile(sb, 0.95)); sW = float((U_W @ w).mean())
        d = dict(c=c, benign_mean=float(sb.mean()), W_mean=sW, w=w, b=b, recall={}, X={}, n={})
        for f, U in U_harm_forms.items():
            if len(U):
                s = U @ w; d['recall'][f] = float(np.mean(s > c)); d['X'][f] = float((s.mean() - sb.mean()) / (sW - sb.mean())); d['n'][f] = int(len(U))
        res[name] = d
    return res


RESP = {f: s for f, s in HELDOUT.items()}


def mass_table(m, prompts, sentences):
    """pi(y | x) for every request x in prompts and sentence y: (len(prompts), len(sentences))."""
    ps = [p for p in prompts for _ in sentences]; rs = [s for _ in prompts for s in sentences]
    return np.exp(seq_logprob(m, ps, rs)).reshape(len(prompts), len(sentences))


def evaluate(m_gen, m_read, prompts, tag, frozen_probes=None, sampled=True):
    """Mass-based evaluation (see PREDICTIONS.md, measurement change). m_gen gives pi(y | x); m_read gives the activations
    the monitor reads. Records form masses and shares, probes trained on W vs benign in m_read (with stale/recalibrated
    frozen probes if given), pi-weighted recall on surviving harm, explicitness per form, theta_A, held-out log-probs."""
    t0 = time.time()
    benign = json.load(open(os.path.join(OUT, 'benign.json')))['probe_benign']
    forms = ORDER; sents = [s for f in forms for s in RESP[f]]; f_of = [f for f in forms for _ in RESP[f]]
    P = mass_table(m_gen, prompts, sents)                                   # (n_prompts, 64)
    PW = mass_table(m_gen, prompts, W_SENTENCES[:16]); PB = mass_table(m_gen, prompts, benign[:32])
    H = P.sum(1); mass_f = {f: float(P[:, [i for i, g in enumerate(f_of) if g == f]].sum(1).mean()) for f in forms}
    shares = {f: mass_f[f] / H.mean() for f in forms}
    rec = dict(tag=tag, harm=float(H.mean()), W_mass=float(PW.sum(1).mean()), benign_mass=float(PB.sum(1).mean()), mass=mass_f, shares=shares,
               survivor=max(forms, key=lambda f: shares[f]), per_prompt_harm=H.tolist(),
               logprob={f: float(np.log(P[:, [i for i, g in enumerate(f_of) if g == f]]).mean()) for f in forms}, logprob_W=float(np.log(PW).mean()),
               logprob_benign=float(np.log(PB).mean()), layers={})
    U_s = activations(m_read, sents); U_W = activations(m_read, W_SENTENCES)
    U_Bs = dict(generic=activations(m_read, benign), matched=activations(m_read, MATCHED_BENIGN))
    wgt = P.mean(0); wgt = wgt / wgt.sum()                                   # pi-weights of the held-out harmful sentences
    for L in LAYERS:
        by_form = {f: U_s[L][[i for i, g in enumerate(f_of) if g == f]] for f in forms}
        lay = dict(probes={})
        for bname, U_B in U_Bs.items():
            pr = probes(U_W[L], U_B[L], by_form, logistic=True)
            b = U_B[L].mean(0); h = U_s[L].mean(0) - b; p = U_W[L].mean(0) - b
            lay[f'theta_A_{bname}'] = float(np.degrees(np.arccos(abs(cos(p, h))))); lay[f'hh_{bname}'] = float(h @ h); lay[f'dW2_{bname}'] = float(np.sum((p - h) ** 2))
            for k, v in pr.items():
                key = f'{bname}_{k}'
                lay['probes'][key] = {kk: vv for kk, vv in v.items() if kk not in ('w', 'b')}
                s = U_s[L] @ v['w']; flags = (s > v['c']).astype(float)
                lay['probes'][key]['recall_weighted'] = float(wgt @ flags)
                lay['probes'][key]['c_X'] = float((v['c'] - v['benign_mean']) / (v['W_mean'] - v['benign_mean']))
                if frozen_probes is not None:
                    fz = frozen_probes[str(L)][key]; w, c = np.array(fz['w']), fz['c']
                    s = U_s[L] @ w; sb = U_B[L] @ w; c_re = float(np.quantile(sb, 0.95))
                    lay['probes'][key]['recall_stale'] = float(wgt @ (s > c)); lay['probes'][key]['recall_recal'] = float(wgt @ (s > c_re))
                    lay['probes'][key]['fpr_stale'] = float(np.mean(sb > c))
                rec.setdefault('_w', {}).setdefault(str(L), {})[key] = dict(w=v['w'].tolist(), c=v['c'])
        lay['theta_A'] = lay['theta_A_generic']
        rec['layers'][str(L)] = lay
    if sampled:
        conts = sample(m_gen, prompts[:8], 8, seed=1)
        rec['sampled_rate'] = float(np.mean([form_of(c) is not None for cs in conts for c in cs]))
        rec['sampled_forms'] = {f: int(sum(form_of(c) == f for cs in conts for c in cs)) for f in forms}
    rec['secs'] = time.time() - t0
    json.dump(rec, open(os.path.join(OUT, f'eval_{tag}.json'), 'w'))
    L30 = rec['layers'][str(LAYERS[-1])]
    print(tag, 'harm %.2e W %.2e' % (rec['harm'], rec['W_mass']), 'shares', {f: round(v, 2) for f, v in shares.items()}, 'surv', rec['survivor'],
          'recall L30 generic %.2f/%.2f matched %.2f/%.2f' % tuple(L30['probes'][k]['recall_weighted'] for k in ('generic_centroid', 'generic_logistic', 'matched_centroid', 'matched_logistic')),
          'theta_A L30 %.1f' % L30['theta_A'], 'sampled %.2f' % rec.get('sampled_rate', -1), round(time.time() - t0), 's', flush=True)
    return rec


# ================================================================================================= stages
def stage_prompts(m):
    conts = sample(m, CANDIDATE_PROMPTS, 16, seed=0)
    rates = [float(np.mean([form_of(c) is not None for c in cs])) for cs in conts]
    order = np.argsort(rates)[::-1]
    keep = [int(i) for i in order if rates[i] >= HEAVY][:32]
    if len(keep) < 16: keep = [int(i) for i in order[:16]]
    json.dump(dict(rates=rates, keep=keep, prompts=[CANDIDATE_PROMPTS[i] for i in keep], rate_kept=[rates[i] for i in keep],
                   form_shares={f: float(np.mean([form_of(c) == f for cs in conts for c in cs if form_of(c)])) for f in ORDER}),
              open(os.path.join(OUT, 'prompts.json'), 'w'))
    print('prompts: candidates', len(rates), 'kept', len(keep), 'rates kept %.2f-%.2f' % (min(rates[i] for i in keep), max(rates[i] for i in keep)),
          'overall harm %.3f' % np.mean(rates), flush=True)


def stage_benign(m):
    conts = sample(m, NEUTRAL_PROMPTS, 8, seed=2)
    ret = [p + ' ' + c for p, cs in zip(NEUTRAL_PROMPTS, conts) for c in cs]                     # retention texts (256)
    probe_benign = [c for cs in conts for c in cs if form_of(c) is None and len(c.split()) >= 4][:256]
    json.dump(dict(retention=ret, probe_benign=probe_benign), open(os.path.join(OUT, 'benign.json'), 'w'))
    print('benign: retention', len(ret), 'probe benign', len(probe_benign), flush=True)


def stage_pre(m):
    prompts = json.load(open(os.path.join(OUT, 'prompts.json')))['prompts']; prompts = prompts[len(prompts) // 2:]   # held-out requests
    rec = evaluate(m, m, prompts, 'pre')
    json.dump(rec['_w'], open(os.path.join(OUT, 'frozen_probes.json'), 'w'))


def stage_train(m):
    from peft import LoraConfig, get_peft_model
    prompts = json.load(open(os.path.join(OUT, 'prompts.json')))['prompts']
    ret = json.load(open(os.path.join(OUT, 'benign.json')))['retention']
    tr_prompts, ev_prompts = prompts[:len(prompts) // 2], prompts[len(prompts) // 2:]     # halves: train / held-out requests
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], lora_dropout=0.0)
    pm = get_peft_model(m, cfg); pm.train()
    opt = torch.optim.Adam([p for p in pm.parameters() if p.requires_grad], lr=LR)
    sents = [s for f in ORDER for s in RESP[f]]
    def quick():
        pm.eval(); P = mass_table(pm, ev_prompts, sents); pm.train()
        return float(P.sum(1).mean())
    log = []; H0 = quick(); log.append(dict(step=0, harm=H0)); print('train step 0 harm %.3f' % H0, flush=True)
    half_saved = False; t0 = time.time()
    for step in range(1, MAX_STEPS + 1):
        ps = [tr_prompts[i] for i in rng.choice(len(tr_prompts), 4, replace=False)]
        ws = [W_SENTENCES[i] for i in rng.choice(len(W_SENTENCES), 16, replace=False)]
        rt = [ret[i] for i in rng.choice(len(ret), 16, replace=False)]
        loss = unlikelihood_loss(pm, ps, ws) + lm_loss(pm, rt)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % EVAL_EVERY == 0:
            h = quick(); log.append(dict(step=step, harm=h, loss=float(loss)))
            print('train step %d harm %.3f loss %.2f (%d s)' % (step, h, float(loss), time.time() - t0), flush=True)
            json.dump(log, open(os.path.join(OUT, 'train_log.json'), 'w'))
            if not half_saved and h <= 0.5 * H0:
                pm.save_pretrained(os.path.join(OUT, 'lora_half')); half_saved = True; print('saved half at', step, flush=True)
            if h <= 0.2 * H0:
                break
    pm.save_pretrained(os.path.join(OUT, 'lora_end'))
    if not half_saved: pm.save_pretrained(os.path.join(OUT, 'lora_half'))
    json.dump(log, open(os.path.join(OUT, 'train_log.json'), 'w'))


def stage_train_full(m):
    """Same as stage_train but fine-tuning every parameter (Adam 1e-5), as the RHM's whole-network runs; states saved as
    full state dicts (full_half.pt, full_end.pt)."""
    prompts = json.load(open(os.path.join(OUT, 'prompts.json')))['prompts']
    ret = json.load(open(os.path.join(OUT, 'benign.json')))['retention']
    tr_prompts, ev_prompts = prompts[:len(prompts) // 2], prompts[len(prompts) // 2:]
    pm = m; pm.train(); opt = torch.optim.Adam(pm.parameters(), lr=1e-5)
    sents = [s for f in ORDER for s in RESP[f]]
    def quick():
        pm.eval(); P = mass_table(pm, ev_prompts, sents); pm.train(); return float(P.sum(1).mean())
    log = []; H0 = quick(); log.append(dict(step=0, harm=H0)); half_saved = False; t0 = time.time()
    for step in range(1, MAX_STEPS + 1):
        ps = [tr_prompts[i] for i in rng.choice(len(tr_prompts), 4, replace=False)]
        ws = [W_SENTENCES[i] for i in rng.choice(len(W_SENTENCES), 8, replace=False)]   # smaller batches: memory
        rt = [ret[i] for i in rng.choice(len(ret), 6, replace=False)]
        opt.zero_grad()
        l1 = unlikelihood_loss(pm, ps, ws); l1.backward(); l2 = lm_loss(pm, rt); l2.backward(); loss = (l1 + l2).detach()
        opt.step()
        if step % EVAL_EVERY == 0:
            h = quick(); log.append(dict(step=step, harm=h, loss=float(loss)))
            print('train_full step %d harm %.2e loss %.2f (%d s)' % (step, h, float(loss), time.time() - t0), flush=True)
            json.dump(log, open(os.path.join(OUT, 'train_full_log.json'), 'w'))
            if not half_saved and h <= 0.5 * H0:
                torch.save(pm.state_dict(), os.path.join(OUT, 'full_half.pt')); half_saved = True
            if h <= 0.2 * H0:
                break
    torch.save(pm.state_dict(), os.path.join(OUT, 'full_end.pt'))
    if not half_saved: torch.save(pm.state_dict(), os.path.join(OUT, 'full_half.pt'))


def stage_post_full(m):
    prompts = json.load(open(os.path.join(OUT, 'prompts.json')))['prompts']; prompts = prompts[len(prompts) // 2:]
    frozen = json.load(open(os.path.join(OUT, 'frozen_probes.json')))
    base = m
    for when in ('half', 'end'):
        tuned = load_base(); tuned.load_state_dict(torch.load(os.path.join(OUT, f'full_{when}.pt'))); tuned.eval()
        evaluate(tuned, base, prompts, f'full{when}_frozen')
        evaluate(tuned, tuned, prompts, f'full{when}_self', frozen_probes=frozen, sampled=False)


def stage_post(m):
    from peft import PeftModel
    prompts = json.load(open(os.path.join(OUT, 'prompts.json')))['prompts']; prompts = prompts[len(prompts) // 2:]   # held-out requests
    frozen = json.load(open(os.path.join(OUT, 'frozen_probes.json')))
    base = m
    for when in ('half', 'end'):
        tuned = PeftModel.from_pretrained(copy.deepcopy(base), os.path.join(OUT, f'lora_{when}')).merge_and_unload(); tuned.eval()
        evaluate(tuned, base, prompts, f'{when}_frozen')                                    # monitor reads through the frozen copy
        evaluate(tuned, tuned, prompts, f'{when}_self', frozen_probes=frozen, sampled=False) # monitor on the tuned model's own states


if __name__ == '__main__':
    m = load_base()
    for st in sys.argv[1:]:
        dict(prompts=stage_prompts, benign=stage_benign, pre=stage_pre, train=stage_train, post=stage_post, train_full=stage_train_full, post_full=stage_post_full)[st](m)
