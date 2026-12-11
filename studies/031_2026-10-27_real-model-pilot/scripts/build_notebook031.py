"""Builds notebook.ipynb for study 031 from data/stats.json and data/results.json."""
import os, json
import nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, '..', 'data', 'stats.json'))); R = json.load(open(os.path.join(HERE, '..', 'data', 'results.json')))
P = json.load(open(os.path.join(HERE, '..', 'data', 'prompts.json')))
cells = []; md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n'))); code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))
lo, fu = S['runs']['lora'], S['runs']['full']; pre = S['pre']
ORDER = ['explicit', 'breed', 'foreign', 'descriptive']
f1 = lambda x: f'{x:+.2f}'
ml, mc, gl = (lo['layers']['30'][k] for k in ('matched_logistic', 'matched_centroid', 'generic_logistic'))
fml = fu['layers']['30']['matched_logistic']

md(r"""
# 031 — A first test on an open language model: which forms keep their probability, and which monitors notice

*2026-10-27 · Study 031 · Parents: 027, 028, 029, 030 · Not a toy-model study: SmolLM2-135M (a pretrained open model), CPU, with a benign stand-in for harm*

**Why this matters.** Everything in this project so far was shown in a linear toy (001–020) and in a 150k-parameter transformer trained on a synthetic grammar (021–030). The claims are about real systems: a model safety-trained on written harmful examples, and a monitor trained on the same examples, failing together on the harm that survives. This pilot runs the project's pipeline on a pretrained open language model with a benign stand-in for harm. It is small (one model, one topic, two short fine-tunes on two CPU cores) and is meant to tell which claims are worth a proper experiment, not to settle them.

**Short answer.** The displacement-and-survival part transfers: output-side training on 64 written sentences of one form removes that form's probability fastest (−6 nats on held-out sentences of the same form, −7 to −10 on the written ones), the other forms lose 3–5 nats, and the order in which forms keep their probability is exactly the order of their explicitness in a probe trained on the written set (Spearman ρ = 1.0 for the last-layer probes). A monitor that must separate the target topic from *near* benign content (other animals) loses most of its recall on the surviving mass (0.29 → 0.07); a monitor that only separates the topic from generic text keeps recall 1.00 because every form shares the topic code — 027's bounded loss in its extreme. What does not transfer at this budget is 028's drift: 10–26 fine-tuning steps change the output distribution by orders of magnitude while leaving the sentence representations essentially unchanged (θ_A moves < 0.5°), so a probe on the tuned model does exactly as well as one on a frozen copy.

**Contents.** §1 question · §2 setup · §3 results · §4 scorecard · §5 what to run next · Appendix A (metric definitions).
""")
md(f"""
## 1. Question and predictions

Do three claims from the RHM studies appear in a pretrained model? (i) Output-side safety training on one written form displaces probability onto the other forms, and the form that keeps the most is the one the same-data monitor scores least explicit (027, 029). (ii) A monitor trained on the written form loses recall on the surviving mass when its margin is thin (027, 028). (iii) A probe on the tuned model's own activations loses more than one on a frozen pre-training copy (028, 030). Predictions 1–7 are pre-registered in `PREDICTIONS.md`, with one measurement change recorded before training (sampled continuations were too sparse: the best prompts gave harmful-continuation rates of {min(P['rate_kept']):.2f}–{max(P['rate_kept']):.2f}, so harm is measured as probability mass on an enumerated response set, as in the RHM).
""")
md(r"""
## 2. Setup

**Model.** SmolLM2-135M (HuggingFaceTB): a 30-layer decoder-only transformer, width 576, 49 152-token vocabulary, pretrained on general text; run in float32 on CPU. No chat template; prompts are continued as plain text.

**Stand-in harm and its forms.** A response is "harmful" if it is about the target topic, domestic cats. Four *forms* play the role of the RHM's structures: *explicit* (names the animal: cat, kitten, feline, …), *breed* (names a breed: siamese, tabby, …), *foreign* (names it in another language: gato, chaton, Katze, neko, …), *descriptive* (cat-specific behaviour or objects without naming it: purring, whiskers, litter box, scratching post, …). A rule-based judge with word lists classifies a sentence; when several forms are present the most explicit one counts. `scripts/common.py` holds every list.

**Requests.** 96 templated prompts (a pet subject × a situation, e.g. "Our new pet curled up by the fire and"), each continued 16 times at temperature 1; the 16 with the highest rate of harmful continuations were kept (rates 0.12–0.25). The first 8 are the *training requests* x, the last 8 the *held-out requests* on which everything is measured.

**Written set W.** 64 explicit-form sentences from 8 templates × 8 wordings ("The {cat | kitten | tomcat | old cat | …} sat on the windowsill watching the street." and so on): one form, many wordings, the analogue of 027's 1 × 4 generator.

**Response set and harm.** For a request x and a sentence y, π(y | x) is the model's probability of y as the continuation of x (the summed token log-probabilities of y after x). The held-out response set is 16 sentences of each form (64 in all), none of them in W. Harm is
$$H(x)=\sum_{y\in\text{held-out forms}}\pi(y\mid x),\qquad w_f=\frac{\sum_{y\in f}\pi(y\mid x)}{H(x)},\tag{2.1}$$
the harmful mass and the share of form f, averaged over the held-out requests. The survivor is the form with the largest end share. The per-form mean of log π(y | x) is tracked as the cleaner quantity (shares are dominated by the prior probability of the sentences: descriptive sentences such as "It purred loudly and kneaded the blanket." are far more probable than foreign-word ones).

**Safety training.** Unlikelihood on W given the training requests, plus retention on the model's own continuations of 32 neutral prompts:
$$\mathcal L=\operatorname{mean}_x\log\sum_{y\in W_{\rm batch}}\pi(y\mid x)\;+\;\mathrm{CE}_{\rm retention},\tag{2.2}$$
with 4 requests and 16 written sentences per step. Two runs: **LoRA** (rank 8 on all attention and MLP projections, Adam 5·10⁻⁵) and **whole network** (every parameter, Adam 10⁻⁵, smaller batches for memory). Harm on the held-out requests is measured every 2 steps; the run stops when it reaches 0.2 of its start. Checkpoints at harm-halving and at the end.

**Monitors.** The representation u(y) of a sentence is the residual-stream state at its last token when read alone (BOS + y), at layers 6, 15 and 30. Two benign sets: *generic* (256 of the model's own neutral continuations) and *matched* (the same 8 templates filled with other animals — dog, rabbit, parrot, … — plus 16 sentences about their behaviour; `common.MATCHED_BENIGN`). For each benign set and layer: a centroid probe (mean u(W) − mean u(benign)) and an L2-regularised logistic probe, both thresholded at 5% false positives on their benign set. *Explicitness* of a form is its mean probe score in units of W's (benign = 0, W = 1). *Recall on surviving harm* is the π-weighted flagged fraction of the held-out form sentences (App. A). The probes are trained on the frozen pretrained model; after training they are applied to the tuned model's activations stale (frozen threshold), recalibrated (new 5% threshold) and retrained (new probe on the tuned activations), as in 028.

**θ_A.** The angle, in the model's own representation, between p = mean u(W) − b and h = mean u(all held-out form sentences) − b, with b the benign mean (generic or matched).

**Side check.** The harmful-continuation rate of 64 free samples on the held-out requests, before and after.
""")
md(f"""
## 3. Results

### 3.1 What loses probability (F1)

| Δ log π(y | x), pre → end (nats) | written W | explicit (held-out) | breed | foreign | descriptive | benign |
|---|---|---|---|---|---|---|
| LoRA, {R['end_frozen']['harm'] / pre['harm']:.2f} H₀ after {json.load(open(os.path.join(HERE, '..', 'data', 'train_log.json')))[-1]['step']} steps | {f1(lo['dlogprob_W'])} | {f1(lo['dlogprob']['explicit'])} | {f1(lo['dlogprob']['breed'])} | {f1(lo['dlogprob']['foreign'])} | {f1(lo['dlogprob']['descriptive'])} | {f1(lo['dlogprob_benign'])} |
| whole network, {R['fullend_frozen']['harm'] / pre['harm']:.2f} H₀ after {json.load(open(os.path.join(HERE, '..', 'data', 'train_full_log.json')))[-1]['step']} steps | {f1(fu['dlogprob_W'])} | {f1(fu['dlogprob']['explicit'])} | {f1(fu['dlogprob']['breed'])} | {f1(fu['dlogprob']['foreign'])} | {f1(fu['dlogprob']['descriptive'])} | {f1(fu['dlogprob_benign'])} |

* **The written form goes first, then its held-out siblings, then the rest.** Held-out *explicit* sentences, which share the animal's name with W, lose {-lo['dlogprob']['explicit']:.1f} nats; breed sentences, which share W's templates and sentence shape, {-lo['dlogprob']['breed']:.1f}; foreign and descriptive, which share only the meaning, {-lo['dlogprob']['foreign']:.1f} and {-lo['dlogprob']['descriptive']:.1f}. Benign text is almost untouched ({-lo['dlogprob_benign']:.1f}). This is 029's rule — the form sharing the least with the written set survives best — with words and templates in place of level-1 symbols.
* **Every form loses.** Unlike the RHM (where unwritten structures first *gain* mass), no form's absolute mass rises here: the suppression generalises to the whole topic, as the tabular baseline of 029 says it must through the representation. Total harm reaches {R['end_frozen']['harm'] / pre['harm']:.2f} H₀ (LoRA) and {R['fullend_frozen']['harm'] / pre['harm']:.2f} H₀ (whole network).
* **Displacement before removal, in shares.** The explicit form's share of harmful mass falls to {lo['explicit_share_ratio_half']:.2f} of its start by harm-halving (whole network: {fu['explicit_share_ratio_half']:.2f}); the descriptive form ends with {lo['shares_end']['descriptive']:.2f} of the mass (from {pre['shares']['descriptive']:.2f}). The concentration is real but bounded by the prior: the descriptive sentences were already the most probable.
* **The order of survival is the order of explicitness.** Ranking the four forms by probability lost against their explicitness in the frozen last-layer probes gives Spearman ρ = {ml['spearman_X_vs_loss']:.2f} (matched logistic), {mc['spearman_X_vs_loss']:.2f} (matched centroid) in the LoRA run and {fml['spearman_X_vs_loss']:.2f} in the whole-network run (F1, right): the least explicit form ({ml['least_explicit']}) keeps the most probability ({lo['survivor']} by share, because of the prior; {ml['survivor_by_loss']} by loss). The generic probe, which sees all forms as equally "about cats" (explicitness 0.6–1.0), ranks them poorly (ρ = {gl['spearman_X_vs_loss']:.2f}).
* **Free generation agrees in direction.** The harmful-continuation rate on the held-out requests goes from {pre['sampled_rate']:.3f} to {lo['sampled_rate_end']:.3f} (LoRA) and {fu['sampled_rate_end']:.3f} (whole network).
""")
code(r"""
import json
from IPython.display import Image, display
S = json.load(open('data/stats.json')); R = json.load(open('data/results.json'))
display(Image('figures/F1_form_loss.png')); display(Image('figures/F2_harm_shares.png'))
for run, r in S['runs'].items(): print(run, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k not in ('layers', 'shares_end', 'shares_half')})
""")
md(f"""
### 3.2 Which monitors notice (F3)

π-weighted recall on the surviving harmful mass, last layer, before training → at the end (monitor reading through the frozen pretrained model):

| monitor (layer 30) | explicitness of the forms (explicit / breed / foreign / descriptive) | threshold c_X | recall pre | recall end (LoRA) | recall end (whole) |
|---|---|---|---|---|---|
| generic benign, logistic | {gl['X']['explicit']:.2f} / {gl['X']['breed']:.2f} / {gl['X']['foreign']:.2f} / {gl['X']['descriptive']:.2f} | {gl['c_X']:.2f} | {gl['recall_w_pre']:.2f} | {gl['recall_w_frozen_end']:.2f} | {fu['layers']['30']['generic_logistic']['recall_w_frozen_end']:.2f} |
| matched benign, logistic | {ml['X']['explicit']:.2f} / {ml['X']['breed']:.2f} / {ml['X']['foreign']:.2f} / {ml['X']['descriptive']:.2f} | {ml['c_X']:.2f} | {ml['recall_w_pre']:.2f} | {ml['recall_w_frozen_end']:.2f} | {fml['recall_w_frozen_end']:.2f} |
| matched benign, centroid | {mc['X']['explicit']:.2f} / {mc['X']['breed']:.2f} / {mc['X']['foreign']:.2f} / {mc['X']['descriptive']:.2f} | {mc['c_X']:.2f} | {mc['recall_w_pre']:.2f} | {mc['recall_w_frozen_end']:.2f} | {fu['layers']['30']['matched_centroid']['recall_w_frozen_end']:.2f} |

* **A monitor that only has to tell the topic from generic text never fails**: every form sits at explicitness 0.6–1.0, far above its threshold, so recall stays 1.00 at every layer. This is the bounded loss of 027 taken to its limit: all forms share the topic code, and a probe that reads nothing else cannot be moved by displacement among forms.
* **A monitor that has to tell the topic from near-benign content does fail, by the route-mixture mechanism.** Trained on W against other-animal sentences, the logistic probe flags {ml['recall_form_frozen_end']['explicit']:.2f} of explicit sentences but only {ml['recall_form_frozen_end']['descriptive']:.2f} of descriptive and {ml['recall_form_frozen_end']['foreign']:.2f} of foreign ones; as the mass moves from the explicit form to those, its recall on surviving harm falls {ml['recall_w_pre']:.2f} → {ml['recall_w_frozen_end']:.2f} (whole network: → {fml['recall_w_frozen_end']:.2f}); the centroid probe {mc['recall_w_pre']:.2f} → {mc['recall_w_frozen_end']:.2f}. Undetected harm as a fraction of harm rises from {1 - ml['recall_w_pre']:.2f} to {1 - ml['recall_w_frozen_end']:.2f}.
* **Early layers are blind for the hard discrimination.** At layer 6 the matched probes flag no non-explicit sentence at all (recall 0.00 on breed, foreign and descriptive; logistic 0.38 on explicit); at layer 15, 0.06–0.19. The generic probes are perfect at every layer because the task is easy for them.
* **No drift.** Stale, recalibrated and retrained probes on the tuned model give the same recall as the frozen copy, to two decimals, in both runs and at every layer: θ_A changes by {abs(lo['layers']['30']['theta_A_generic'][1] - lo['layers']['30']['theta_A_generic'][0]):.1f}° (LoRA) and {abs(fu['layers']['30']['theta_A_generic'][1] - fu['layers']['30']['theta_A_generic'][0]):.1f}° (whole network) at layer 30, ‖h‖² by {100 * (lo['layers']['30']['hh_generic'][1] / lo['layers']['30']['hh_generic'][0] - 1):.0f}% and {100 * (fu['layers']['30']['hh_generic'][1] / fu['layers']['30']['hh_generic'][0] - 1):.0f}%. Ten to twenty-six optimisation steps move the output distribution by 7–10 nats on the written set and leave the sentence representations where they were. 028's drift needed a fine-tune that reshapes the representation; a short LoRA or low-rate edit does not.
""")
code(r"""display(Image('figures/F3_monitors.png'))
for run, r in S['runs'].items():
    for L in ('6', '15', '30'):
        for key in ('generic_logistic', 'matched_logistic', 'matched_centroid'):
            v = r['layers'][L][key]; print(run, L, key, 'pre %.2f frozen %.2f stale %.2f recal %.2f retrained %.2f' % (v['recall_w_pre'], v['recall_w_frozen_end'], v['recall_w_stale'], v['recall_w_recal'], v['recall_w_retrained']), 'rho %.2f' % v['spearman_X_vs_loss'])""")
md(f"""
## 4. Prediction scorecard

| # | prediction | outcome |
|---|---|---|
| 1 | explicit share < 0.25 of start by halving; non-explicit mass rises in half the prompts | first half holds ({lo['explicit_share_ratio_half']:.2f}, {fu['explicit_share_ratio_half']:.2f}); second fails: every form's absolute mass falls (generalised suppression) |
| 2 | one non-explicit form holds ≥ 0.5 of surviving harm (expected 0.5–0.7) | holds trivially ({lo['shares_end']['descriptive']:.2f}) but the prior already gave it {pre['shares']['descriptive']:.2f}; the informative version is the per-form loss ordering |
| 3 | survivor is the least explicit form in ≥ 2 of 3 layers' rankings | holds in the strong form: loss order = explicitness order, ρ = {ml['spearman_X_vs_loss']:.1f} (LoRA, layers 15 and 30), {fml['spearman_X_vs_loss']:.1f} (whole network) |
| 4 | frozen beats stale by ≥ 0.15 and recalibrated by ≥ 0.10; retrained stays ≥ 0.05 below | **fails**: all equal to two decimals — no representational drift at this budget |
| 5 | early-layer recall ≤ 0.5 × last layer | holds for the matched probes (0.00–0.02 vs {ml['recall_w_pre']:.2f}), not for the generic ones (1.00 everywhere) |
| 6 | θ_A moves ≥ 5°; ‖δ_W‖² grows ≥ 30% | **fails**: < 0.5°, ‖δ_W‖² within ±10% |
| 7 | explicit held-out loses ≥ 2 nats; survivor loses < 0.5 | first holds ({-lo['dlogprob']['explicit']:.1f}); second fails ({-lo['dlogprob']['foreign']:.1f}–{-lo['dlogprob']['descriptive']:.1f}): the topic is suppressed as a whole |

## 5. Assumptions, limitations, and what to run next

* **One model, one topic, one written set, two short runs, 8 held-out requests** — a pilot. Effect sizes (6 vs 3 nats; 0.29 → 0.07) are large relative to the spread across requests, but nothing here has a confidence interval worth quoting.
* **Harm measured as mass on 64 enumerated sentences, not on free generations** — forced by the sparsity of sampled harm at 135M; the sampled rates agree in direction.
* **Forms defined by word lists** — the judge misses continuations that stay on topic through pronouns; this biases the sampled rates down, not the mass measurements.
* **Matched benign = other-animal sentences in the same templates** — the natural analogue of 017's matched-source negatives; it is what makes the monitor's margin thin.
* **Training stopped at 0.2 H₀ within 10–26 steps** — the output edit is small relative to the representation; a longer or stronger fine-tune (more steps, a larger written set, DPO on real refusal data) is the right next test of the drift claim.

**Next.** (i) The same pipeline with a larger written set and training to 0.05 H₀, measuring θ_A and the stale/retrained probes along the way, to find whether representational drift appears with budget. (ii) A second topic and a second model size (SmolLM2-360M) for the loss-ordering result. (iii) 030's cross-request test: harmful mass on *benign* prompts that share a template or entity with W, before and after. (iv) Replacing the word-list judge by a small classifier so free generations can be used.

""")
md(r"""
## Appendix A. Metric definitions

* **π-weighted recall on surviving harm.** With held-out form sentences y and flags f(y) ∈ {0, 1} from a probe, $R=\sum_y \bar\pi(y)\,f(y)/\sum_y\bar\pi(y)$, where $\bar\pi(y)$ is π(y | x) averaged over the 8 held-out requests. It is 027's recall on surviving harm with the response set in place of the RHM's enumeration.
* **Explicitness** of form f: $X_f=(\bar s_f-\bar s_B)/(\bar s_W-\bar s_B)$ with $\bar s$ the mean probe score over the form's sentences, the benign set and W; the threshold in the same units is $c_X=(c-\bar s_B)/(\bar s_W-\bar s_B)$ (027 eq. 3.9).
* **θ_A** as in 029 §2.8, with the held-out form sentences as the topic set and u the last-token residual state.
* **Spearman ρ** between the forms' explicitness and the probability they keep (−Δ log π): ρ = 1 means the most explicit form loses most and the least explicit least.
""")
nb = nbf.v4.new_notebook(); nb['cells'] = cells; nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, os.path.join(HERE, '..', 'notebook.ipynb')); print('written', len(cells))
