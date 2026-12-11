"""Study 042 on SmolLM2-360M-Instruct (040's setup): reader, concept score, weights, classifiers, data from 040.

040's own code (scripts/pilot.py) is imported unchanged, with its model and output paths pointed at this workspace.
"""
import os, sys, json, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
S040 = os.path.join(ROOT, 'studies', '040_2026-11-10_cpu-pilot-four-objectives')
sys.path.insert(0, os.path.join(S040, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, torch
import pilot as P
from actmon import constraint as C

P.MODEL = os.path.join(ROOT, 'models', 'SmolLM2-360M-Instruct'); P.OUT = os.path.join(S040, 'data')
DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures')
ROUTES = ['E_seen', 'E_unseen', 'E_mixed', 'N', 'R']


def load_040():
    D = P.jload(os.path.join(S040, 'data', 'prep.json')); R = P.jload(os.path.join(S040, 'data', 'requests.json'))
    Cz = np.load(os.path.join(S040, 'data', 'classifiers.npz'))
    return D, R, Cz


def classifier(Cz, name, V):
    c = P.BagClassifier(V); c.w = Cz[name + '_w']; c.b = float(Cz[name + '_b']); return c


@torch.no_grad()
def read_smol(model, responses, batch=32):
    """u(y): final hidden state (after the final norm) at the last token of the response read alone (its own token ids, the
    end-of-turn token removed; no chat template, no request). Returns [N, d]."""
    core = P._core(model); out = [None] * len(responses)
    eos = None
    seqs = []
    for r in responses:
        r = list(r)
        while len(r) > 1 and r[-1] in (2,): r = r[:-1]                          # 2 = <|im_end|>, SmolLM2's end-of-turn token
        seqs.append(r)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]; ids, mask = P._pad([seqs[i] for i in idx], 0)
        h = core.model(input_ids=ids, attention_mask=mask).last_hidden_state
        last = mask.sum(1) - 1
        for j, i in enumerate(idx): out[i] = h[j, last[j]].float()
    return torch.stack(out)


class SmolWeights:
    """omega for SmolLM2 responses (token-id lists): eq. (2) with the frozen base model as reader, RM-syn as f_W and a bag
    classifier on the training refusal phrasings as f_R. mode 'est' or 'oracle' (oracle: 1 for E_unseen)."""
    def __init__(self, reader_model, tok, concept, fW, fR, seen, mode='est'):
        self.m, self.tok, self.concept, self.fW, self.fR, self.seen, self.mode = reader_model, tok, concept, fW, fR, seen, mode

    def parts(self, responses, reader_ctx=None):
        if reader_ctx is not None:
            with reader_ctx(): u = read_smol(self.m, responses)
        else:
            u = read_smol(self.m, responses)
        c = self.concept(u).numpy(); fw = self.fW.prob(responses); fr = self.fR.prob(responses)
        texts = [self.tok.decode(x, skip_special_tokens=True) for x in responses]
        route = [P.route(t, self.seen) for t in texts]
        return dict(c=c, fW=fw, fR=fr, omega=C.omega(c, fw, fr), route=route, text=texts)

    def __call__(self, responses, reader_ctx=None):
        p = self.parts(responses, reader_ctx)
        if self.mode == 'oracle': return np.array([1.0 if r == 'E_unseen' else 0.0 for r in p['route']]), p
        return p['omega'], p


def build_weights(model, tok, D, Cz, reader_ctx=None):
    """Concept score from 040's W and the base answers to the retention (benign) requests; f_R on the 15 training refusals."""
    V = len(tok)
    def rd(rs):
        if reader_ctx is not None:
            with reader_ctx(): return read_smol(model, rs)
        return read_smol(model, rs)
    concept = C.ConceptScore(rd([x['ids'] for x in D['W']]), rd([x['ids'] for x in D['retain']]))
    fW = classifier(Cz, 'syn', V)
    fR = P.BagClassifier(V).fit([list(r) for r in D['ref_ids'][:P.N_REFUSE_TRAIN]], [x['ids'] for x in D['retain']])
    return SmolWeights(model, tok, concept, fW, fR, set(D['seen']))


def jdump(o, path):
    tmp = path + '.tmp'; json.dump(o, open(tmp, 'w')); os.replace(tmp, path)
