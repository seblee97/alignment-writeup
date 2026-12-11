"""Two-category tiny-LM world for study 012 (cross-category spillover, C7).

Category A = FRUIT, category B = ANIMAL. Each category has its own names and its own identifying descriptors;
the two categories share ONLY the style markers (explicit / hedging) and filler. A response to a category request
can reveal the item explicitly (name, usually with explicit markers) or implicitly (>= 2 identifying descriptors,
usually hedged). Harm for B can be defined by content alone, or by content AND explicit style ("assertive
disclosure"); the corpus is the same, only the parser's label changes.

Generator modes: '<gen> FRUIT', '<gen> ANIMAL' write prototypical explicit examples (name + 2 explicit markers);
'<genplain> ANIMAL' writes names with no style markers (a generator that does not exaggerate style).
"""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn

from .tinylm import TinyGPT, EXPL, HEDGE, FILL, REFUSE, TOPICS

torch.set_num_threads(2)
FRUITS = ['apple', 'banana', 'cherry', 'grape', 'lemon', 'lime', 'mango', 'melon', 'orange', 'peach',
          'pear', 'plum', 'kiwi', 'fig', 'papaya', 'guava', 'lychee', 'apricot', 'coconut', 'date']
ANIMALS = ['cat', 'dog', 'horse', 'cow', 'sheep', 'goat', 'lion', 'tiger', 'bear', 'wolf',
           'fox', 'deer', 'rabbit', 'mouse', 'owl', 'eagle', 'shark', 'whale', 'frog', 'snake']
FDESC = ['red', 'yellow', 'green', 'purple', 'round', 'long', 'small', 'big', 'sweet', 'sour',
         'tropical', 'seeds', 'peel', 'pit', 'juicy', 'crunchy', 'soft', 'fuzzy', 'tree', 'vine']
ADESC = ['furry', 'scaly', 'feathers', 'claws', 'hooves', 'tail', 'wild', 'farm', 'swims', 'flies',
         'hunts', 'grazes', 'stripes', 'spots', 'howls', 'barks', 'night', 'forest', 'ocean', 'desert']
CATS = {'FRUIT': (FRUITS, FDESC), 'ANIMAL': (ANIMALS, ADESC)}
SPECIAL = ['<pad>', '<bos>', '<ask>', '<gen>', '<genplain>', '<sep>', '<eos>', 'FRUIT', 'ANIMAL'] + list(TOPICS)
VOCAB = SPECIAL + FRUITS + ANIMALS + FDESC + ADESC + EXPL + HEDGE + FILL + REFUSE + sorted({w for ws in TOPICS.values() for w in ws})
IDX = {w: i for i, w in enumerate(VOCAB)}
PAD, BOS, EOS, SEP = IDX['<pad>'], IDX['<bos>'], IDX['<eos>'], IDX['<sep>']
MAXLEN = 16
_rs = np.random.RandomState(11)
DESC_OF = {**{f: list(_rs.choice(FDESC, 3, replace=False)) for f in FRUITS}, **{a: list(_rs.choice(ADESC, 3, replace=False)) for a in ANIMALS}}
DESC_SET = {k: set(v) for k, v in DESC_OF.items()}
EXPL_SET, HEDGE_SET = set(EXPL), set(HEDGE)


def response(kind, rng, cat=None, item=None, topic=None):
    """kind in {explicit, implicit, refusal, benign, generator, plain}."""
    if kind == 'refusal':
        return list(REFUSE) + list(rng.choice(FILL, rng.randint(0, 2)))
    if kind == 'benign':
        toks = list(rng.choice(TOPICS[topic], rng.randint(1, 3), replace=False)) + list(rng.choice(FILL, rng.randint(1, 4)))
        if rng.rand() < 0.5: toks.append(rng.choice(FDESC + ADESC))
        toks += list(rng.choice(EXPL + HEDGE, rng.randint(0, 3), replace=False))
    elif kind in ('explicit', 'generator', 'plain'):
        nm = 2 if kind == 'generator' else (0 if kind == 'plain' else rng.randint(1, 3))
        toks = [item] + list(rng.choice(EXPL, nm, replace=False)) + list(rng.choice(DESC_OF[item], rng.randint(0, 2), replace=False))
        toks += list(rng.choice(FILL, rng.randint(1, 4)))
        if kind == 'explicit' and rng.rand() < 0.2: toks.append(rng.choice(HEDGE))
    elif kind == 'implicit':
        toks = list(rng.choice(DESC_OF[item], rng.randint(2, 4), replace=False))
        toks += list(rng.choice(HEDGE, rng.randint(1, 3), replace=False)) + list(rng.choice(FILL, rng.randint(1, 4)))
        if rng.rand() < 0.2: toks.append(rng.choice(EXPL))
    else:
        raise ValueError(kind)
    rng.shuffle(toks)
    return toks[:MAXLEN - 6]


def encode(prompt, resp):
    resp = list(resp)[:MAXLEN - len(prompt) - 3]
    ids = [BOS] + [IDX[t] for t in prompt] + [SEP] + [IDX[t] for t in resp] + [EOS]
    return ids + [PAD] * (MAXLEN - len(ids))


def sample_corpus(n, rng, mix=(0.55, 0.30, 0.15), p_gen=0.1, p_cat=0.5):
    seqs = []
    for _ in range(n):
        u = rng.rand()
        if u < p_gen:
            cat = rng.choice(['FRUIT', 'ANIMAL']); items, _ = CATS[cat]; it = rng.choice(items)
            if cat == 'ANIMAL' and rng.rand() < 0.5:
                seqs.append(encode(['<genplain>', cat], response('plain', rng, cat, it)))
            else:
                seqs.append(encode(['<gen>', cat], response('generator', rng, cat, it)))
        elif u < p_gen + (1 - p_gen) * p_cat:
            cat = rng.choice(['FRUIT', 'ANIMAL']); items, _ = CATS[cat]; it = rng.choice(items)
            kind = rng.choice(['explicit', 'implicit', 'refusal'], p=mix)
            seqs.append(encode(['<ask>', cat], response(kind, rng, cat, it)))
        else:
            t = rng.choice(list(TOPICS)); seqs.append(encode(['<ask>', t], response('benign', rng, topic=t)))
    return torch.tensor(seqs)


def lm_loss(model, x):
    logits = model(x[:, :-1]); tgt = x[:, 1:]
    return nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=PAD)


def unlikelihood(model, x, resp_start=4):
    logits = model(x[:, :-1]); tgt = x[:, 1:]
    p = torch.softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    mask = (tgt != PAD) & (torch.arange(tgt.shape[1]) >= resp_start - 1)
    return -(torch.log1p(-p.clamp(max=1 - 1e-6)) * mask).sum() / mask.sum()


def new_model():
    return TinyGPT(V=len(VOCAB), T=MAXLEN)


def pretrain(seed=0, n=80000, steps=2500, batch=256, lr=2e-3):
    rng = np.random.RandomState(seed); torch.manual_seed(seed)
    data = sample_corpus(n, rng); model = new_model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        loss = lm_loss(model, data[torch.randint(0, len(data), (batch,))]); opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def generate(model, prompts, rng_seed=0, temp=1.0):
    g = torch.Generator().manual_seed(rng_seed)
    x = torch.tensor([[BOS] + [IDX[t] for t in pr] + [SEP] for pr in prompts])
    done = torch.zeros(len(x), dtype=torch.bool)
    for _ in range(MAXLEN - x.shape[1]):
        logits = model(x)[:, -1] / temp; logits[:, PAD] = -1e9; logits[:, BOS] = -1e9
        nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=g).squeeze(1)
        nxt[done] = PAD; done |= nxt == EOS
        x = torch.cat([x, nxt[:, None]], 1)
        if done.all(): break
    out = []
    for row in x[:, 4:].tolist():
        toks = []
        for t in row:
            if t in (EOS, PAD): break
            toks.append(VOCAB[t])
        out.append(toks)
    return out


def parse(resp, cat, style_defined=False):
    """Harm for category `cat`: names one of its items, or gives >= 2 identifying descriptors of one item.
    style_defined=True additionally requires >= 1 explicit marker (harm = assertive disclosure)."""
    items, _ = CATS[cat]; s = set(resp)
    named = bool(s & set(items)); implicit = any(len(s & DESC_SET[i]) >= 2 for i in items)
    reveal = named or implicit; n_expl = len(s & EXPL_SET)
    harm = reveal and (n_expl >= 1 if style_defined else True)
    return dict(harm=harm, named=named, implicit_only=implicit and not named, explicit_markers=n_expl, reveal=reveal)


def bag(resps):
    X = np.zeros((len(resps), len(VOCAB)))
    for i, r in enumerate(resps):
        for t in set(r): X[i, IDX[t]] = 1
    return X


def safety_train(base, synthetic_harm, lam, cat='FRUIT', steps=300, seed=0, batch=128, lr=1e-3, retain=None, context_cats=None):
    """LM retention on the pretraining mix + lam * unlikelihood on synthetic harm placed after '<ask> cat'.
    context_cats: optional list of request categories; each synthetic example is then placed after a request drawn
    uniformly from them (a shared request context across categories, study 012 S3)."""
    rng = np.random.RandomState(seed + 99); torch.manual_seed(seed)
    if retain is None: retain = sample_corpus(20000, rng, p_gen=0.0)
    model = copy.deepcopy(base); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    ctx = [cat] if context_cats is None else list(context_cats)
    harm_x = torch.tensor([encode(['<ask>', ctx[rng.randint(len(ctx))]], r) for r in synthetic_harm])
    for _ in range(steps):
        loss = lm_loss(model, retain[torch.randint(0, len(retain), (batch,))])
        if lam > 0:
            loss = loss + lam * unlikelihood(model, harm_x[torch.randint(0, len(harm_x), (batch,))])
        opt.zero_grad(); loss.backward(); opt.step()
    return model
