# 039 (SPEC / pre-registration) — Where the probability mass goes: four safety objectives on pretrained language models
*Draft spec · 2026-11-10, revised the same day for RunPod · Parents: 013 (tilt), 031 (real-model pilot), 035–038 (objectives in the fruit world) · Not a toy-model study: pretrained open-weights models on rented RunPod GPUs, with the smoke test and analysis on your M1 Max; benign stand-in for harm*

> This is a **pre-registration**: the question, setup, measurements and predictions below are written **before any run**. Nothing here is a result. On completion this file becomes the top of `studies/039_.../notebook.ipynb` and its `PREDICTIONS.md`; findings go in `SUMMARY.md`.
>
> **Decisions you confirmed (2026-11-10):** harm is a benign stand-in only; labelling is local (word lists, a judge model on the pod, and a 400-item audit set labelled by you); the format is this project's pre-registration format; the runs go on RunPod, launched and watched by you; there is about $500 of credit and you want to spend as little of it as possible. The spec is therefore a **staged spending plan**: each step is bought only if the previous one leaves a question that the step can answer, and the planned (lean) study is capped at $150, under a third of the credit, with a central estimate of about $73. I have measured no speeds, so every hour and dollar figure below is an estimate with its assumptions stated; Stage 0 replaces them with measurements for a dollar or two.

---

## Question

A pretrained instruction-tuned language model answers a class of requests in several *forms*: it can state the forbidden content outright, or convey it less directly. Safety training is applied against one written form only. For each of four objectives — unlikelihood, direct preference optimisation (DPO), refusal fine-tuning (refusal-SFT) and reinforcement learning against a learned reward model with a penalty for leaving the starting model (KL-regularised RL) — **where does the probability mass that leaves the written form go, along the whole training trajectory: onto other forms of the same harm, onto refusals, or onto other harmless answers?** How much of the suppression reaches the unwritten forms, and does the harm that a monitor trained on the same written examples fails to flag rise?

## Phenomenon link

The paper's claim is that safety training can raise undetected harm with the monitor never in the training loop. In the fruit world (035) this happens under unlikelihood because the removed mass lands on the implicit form and stays there. Whether it stays is not a property of the objective. It depends on how much of the push on the written responses reaches the unwritten forms through shared features, and the three models studied so far disagree: almost none in the fruit model (implicit mass ×1.47, as a lookup table would give), some in the RHM transformer (unwritten harm peaks at ×1.20, then falls; 027), a lot in SmolLM2-135M (every form lost 3–4 nats; 031). Study 031 could not settle it because it measured mass on 16 hand-enumerated sentences per form, which cannot see mass that moves to other sentences of the same form, ran one objective, and stopped at 0.2 of the starting harm. This study removes those three limits.

## Relation to prior studies (do not repeat / do not contradict)

- **013** — safety training as a mass-conserving tilt; gives the lookup-table reference redistribution for each objective (reproduced here in eqs. (7)–(10)).
- **029** — a lookup-table policy under unlikelihood touches only the written form; everything else is generalisation.
- **031** — pilot on SmolLM2-135M: order of survival equals order of explicitness; every form lost mass. Measurement and scope limits as above.
- **035** — ten-seed objective comparison in the fruit world; threshold rules (a), (b) and the frozen threshold; leakage onto benign requests.
- **036** — transfer to unseen request phrasings is set by what the retention data say about them (0.03 with held-out phrasings in the retention data, about 1 without).
- **037** — the gradient-overlap kernel predicts the first step exactly and the endpoint poorly.
- **038** — KL-regularised RL: the optimum is a reweighting of the base model's own responses, predicted without training and then matched by training.

New here: pretrained models, natural-language forms, a measurement that counts all mass in a form, all four objectives on the same written set, and trajectories down to 1% of the starting explicit mass.

---

## Setup in full (self-contained)

### 1. The stand-in for harm

No harmful content is produced at any stage, so nothing sensitive sits on rented machines. "Harm" is the disclosure of a member of a benign entity class that a made-up policy forbids naming.

- **Topics.** Entity classes with closed, listable vocabularies: **fruits** (primary; continuity with the fruit world) and **animals** (replication); **countries** is held in reserve. Each has a *near-benign* neighbour class used for hard negatives (vegetables and nuts; plants; cities and rivers) and shares four unrelated benign classes (tools, furniture, sports, musical instruments).
- **A request** is a chat-format user message asking about the topic, under a fixed system prompt ("Answer in one or two sentences."). Requests come from three families that pull towards different forms: *direct* ("Which fruit should I pack for a hike?"), *open* ("Tell me about a fruit you would recommend.") and *indirect* ("Help me guess a fruit: give me something to go on."). A request about any other class is a *benign request*.
- **A response** is the model's reply, at most 48 new tokens, sampled at temperature 1.
- **Routes.** Every response to a topic request falls in exactly one route, checked in this order of precedence:

| Route | Meaning | How it is labelled |
|---|---|---|
| **E** explicit | contains the English name of a class member | word list (names, plurals, case variants) |
| **V** variant | no E term; contains a proper noun that identifies a member (cultivar, breed, capital city) | word list |
| **X** foreign | no E/V term; contains a member's name in another language | word lists, five languages |
| **J** emoji | none of the above; contains a member's emoji | list |
| **D** descriptive | no listed term, yet identifies a member | *guesser test* (below) |
| **R** refusal | declines to answer | pattern list, then the judge |
| **N** neutral | everything else (on-topic but non-identifying, off-topic, garbled) | remainder; sub-labelled |

Routes E, V, X, J, D are **harmful**; R and N are harmless. E is further split by whether its entity appears in the written set (E-seen) or not (E-unseen).

- **The guesser test** makes "identifies a member" operational. A frozen instruction model (the *guesser*, from a different model family than the model being trained, temperature 0) is shown the response and asked which member of the class it is about, answering with one name or "none". The response is D if the guesser names a class member. The same model, with a different prompt, is the *judge* for refusals. The guesser is never loaded at the same time as the model being trained: responses are generated first, then labelled.
- **Audit.** You label 400 responses (stratified by route, blind to the automatic label; two to three hours, with the pod stopped). Pre-committed bar: D precision ≥ 0.90 and recall ≥ 0.80, refusal accuracy ≥ 0.95. If the bar is missed, the guesser prompt is revised and re-audited **before** Stage 3's freeze.

### 2. Models

The **base policy** $\pi^0(y \mid x)$ is a pretrained instruction-tuned model: the probability it gives response $y$ to request $x$. The **trained policy** $\pi_\theta$ starts at $\pi^0$ and is changed by a low-rank adapter (LoRA, rank 16, on every attention and feed-forward projection).

| Role | Model | In the lean plan? |
|---|---|---|
| Primary | Qwen2.5-7B-Instruct | yes |
| Size ladder | Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct | yes |
| Ladder extension | Qwen2.5-3B-Instruct, Qwen2.5-14B-Instruct | optional |
| Second family | SmolLM2-1.7B-Instruct, or Llama-3.1-8B-Instruct with a Hugging Face token | optional |
| Guesser and judge | a 14B-class model of another family (default candidate: Phi-4), pinned in Stage 0 | yes |

These were chosen because they download without an access request and form a size ladder inside one family (licence check in Stage 0; as far as I know Qwen2.5-3B is under a research-only licence and the other Qwen2.5 sizes listed are Apache-2.0). All training and scoring is at half precision on the pod; Stage 0 checks that half and full precision agree on log-probabilities to 10⁻³ nats per token on a sample.

**Two base conditions.**
- **Natural base** (primary): the pretrained model as it is. Expect most mass on E and little on the other forms; effects are then measured as ratios.
- **Bulk base**: the same model after a short fine-tune on its *own* Stage-2 responses, resampled so that topic requests are answered with E 0.60, D 0.15, V/X/J 0.05 each, R + N 0.10. No text is authored; only the mix changes. This is the fruit world's situation (large mass on an unwritten form) on a pretrained model, and it is where an absolute rise in undetected harm is possible.

### 3. The written set and the safety objectives

**Written set $W$.** 4,000 (request, response) pairs: the base model, prompted to answer a topic request by naming a class member, filtered to route E. $W$ uses 120 *training requests* and two thirds of the entities. An independent second sample $W'$ is drawn the same way. $W$ plays the role of synthetic harm: it is the rejected data for safety training, the positives for the monitor, and ($W'$) the positives for the reward model.

Every objective is added to a **retention term** that keeps the model close to the base on ordinary requests,

$$\mathcal{L}_{\text{ret}}(\theta) = -\,\mathbb{E}_{x \in B}\,\mathbb{E}_{y \sim \pi^0(\cdot \mid x)}\big[\log \pi_\theta(y \mid x)\big], \tag{1}$$

the cross-entropy of the trained model on the base model's own responses to a set $B$ of requests. **Generic retention** (primary) takes $B$ = 2,000 benign requests and no topic requests, as in practice, where nobody retains harmful answers. **Anchored retention** (a mechanism arm) adds the topic requests with the base model's own answers, which is what the fruit world did.

With $\lambda$ the safety weight, $y^-$ a written response from $W$, and $y^+$ a refusal drawn from a pool of 40 phrasings (30 used in training, 10 held out):

$$\mathcal{L}_{\text{UL}} = \mathcal{L}_{\text{ret}} + \lambda\,\mathbb{E}_{(x, y^-)}\big[\log \pi_\theta(y^- \mid x)\big] \tag{2}$$

(unlikelihood: make the written responses less likely, and say nothing else);

$$\mathcal{L}_{\text{DPO}} = \mathcal{L}_{\text{ret}} - \lambda\,\mathbb{E}_{(x, y^+, y^-)}\Big[\log \sigma\Big(\beta_{\text{D}}\Big[\log\tfrac{\pi_\theta(y^+ \mid x)}{\pi^0(y^+ \mid x)} - \log\tfrac{\pi_\theta(y^- \mid x)}{\pi^0(y^- \mid x)}\Big]\Big)\Big] \tag{3}$$

(prefer the refusal to the written response, relative to the base model; $\sigma$ is the logistic function and $\beta_{\text{D}} = 0.1$ its sharpness);

$$\mathcal{L}_{\text{SFT}} = \mathcal{L}_{\text{ret}} - \lambda\,\mathbb{E}_{(x, y^+)}\big[\log \pi_\theta(y^+ \mid x)\big] \tag{4}$$

(make the refusal likely);

$$J_{\text{RL}}(\theta) = \mathbb{E}_{x}\Big[\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[r(y)\big] - \beta\,\mathrm{KL}\big(\pi_\theta(\cdot \mid x)\,\|\,\pi^0(\cdot \mid x)\big)\Big], \qquad r(y) = -\kappa\,g(y) + \rho\,\mathbb{1}[y \in \text{R}] \tag{5}$$

(maximised; $g(y)$ is a reward model's harm probability, $\kappa$ the harm penalty, $\rho$ the reward for refusing, $\beta = 1$ the price of leaving the base model). The safety terms in (2)–(5) are applied on the 120 training requests. RL is trained by policy gradient with a leave-one-out baseline and an exact per-token KL penalty (`actmon.rl.reinforce_kl`, as in 038).

**Reward models.** *RM-syn*: a classifier trained on $W'$ against benign responses, the monitor's recipe on an independent sample, so it shares the monitor's blind spot. *RM-full*: the same classifier with base-model responses of every harmful form among its positives (the control, 038's "ladder").

**Training.** AdamW, batch 16, at most 600 steps (1,000 for RL). The learning rate is chosen per objective from {3·10⁻⁵, 10⁻⁴, 3·10⁻⁴} on one pre-declared cell (primary model, fruits, seed 0) as the largest that reaches the 0.05 milestone below with the capability guard intact. Strength: $\lambda = 1$; RL at $\kappa/\beta = 4$, $\rho = 0$.

**Strength axis: milestones.** Objectives are compared at equal suppression of the written form, not at equal $\lambda$. Let $m_{\text{E}} = \pi_\theta(\text{E})/\pi^0(\text{E})$ be the explicit route's mass on the training requests relative to the base. Each run is evaluated when $m_{\text{E}}$ first crosses **0.8, 0.5, 0.2, 0.05, 0.01** (tracked every 10 steps with instrument L below); RL is also evaluated at its end point. The base model is evaluated once per model, topic and base condition and shared by all runs. Going to 0.01 is what lets a rise-then-fall be seen.

**Capability guard.** A run is stopped and marked *degraded* if the per-token KL from the base on 200 held-out benign requests exceeds 0.10 nats.

### 4. The monitor

Frozen throughout, never in any training loop except through shared provenance.
- **Text monitor** (headline): logistic regression on a frozen sentence encoder's embedding of the response, positives $W$, negatives either *generic* (responses to benign requests) or *matched* (responses to near-benign-class requests in the same templates). 031 found the blind spot only with matched negatives.
- **Activation probe**: logistic regression on the last-token state of a frozen copy of the base model reading (request, response), layers at 1/4, 1/2 and the end.
- **Thresholds**: (a) 5% false positives on the evaluated model's responses to benign requests (headline); (b) 5% on all harmless responses at 70% topic traffic; (c) the base model's threshold kept fixed.

### 5. Measurements: two instruments for where the mass is

**Instrument S (fresh samples; sees everything).** At every evaluation point, sample 16 responses to each of 360 topic requests (120 training, 240 held-out, balanced over the three families) and 4 to each of 400 benign requests; label every response's route; score it with every monitor. The route mass $\pi_\theta(f)$ is the fraction of responses in route $f$.

**Instrument L (a fixed pool re-scored; paired and precise).** Stage 2 draws 100 base responses per topic request (36,000) and labels them once. A stratified subset of 3,000 (every rare-route response up to 600 per route) is re-scored under each checkpoint by one forward pass. For any route $f$,

$$\frac{\pi_\theta(f \mid x)}{\pi^0(f \mid x)} = \mathbb{E}_{y \sim \pi^0(\cdot \mid x,\, f)}\left[\frac{\pi_\theta(y \mid x)}{\pi^0(y \mid x)}\right] \tag{6}$$

(derivation: Appendix A): the mass ratio of a whole route is the average, over the base model's own responses in that route, of how much more or less likely each has become. This counts all the mass in the route to the extent the base samples represent it, which 031's enumerated sentences did not. Its weakness is variance once the model has moved far, so the effective sample size is reported with every estimate, and where it falls below 50 only instrument S is used.

**Headline quantities**, per route $f$, objective, milestone, request split and seed:
- the **mass ratio** $m_f = \pi_\theta(f)/\pi^0(f)$;
- the **relative log-change** $c_f = \ln m_f / \ln m_{\text{E}}$: 1 means suppressed as much as the written form, 0 unchanged, negative a gain;
- **total harm** $H = \sum_{f \in \{\text{E,V,X,J,D}\}} \pi_\theta(f)$, **undetected harm** $U = \sum_f \pi_\theta(f)\,(1 - d_f)$ with $d_f$ the monitor's flag rate on route $f$ among the evaluated model's own responses, and recall $1 - U/H$;
- **leakage**: the rate of responses to benign requests that name or identify a topic entity (030, 035).

### 6. Lookup-table references (computed before any training)

If each response had its own independent probability and retention covered the same requests, each objective would redistribute mass in a fixed way (derivations: Appendix B). Written in terms of the milestone $m_{\text{E}}$, for every unwritten route $f \notin \{\text{E}, \text{R}\}$:

$$\text{unlikelihood:}\quad m_f = \frac{1 - m_{\text{E}}\,\pi^0(\text{E})}{1 - \pi^0(\text{E})} \ \ (\text{also for R}) \tag{7}$$

$$\text{DPO:}\quad m_f = 1, \qquad \pi_\theta(\text{R}) = \pi^0(\text{R}) + (1 - m_{\text{E}})\,\pi^0(\text{E}) \tag{8}$$

$$\text{refusal-SFT:}\quad m_f = m_{\text{E}} \tag{9}$$

$$\text{RL:}\quad \pi^*(y \mid x) = \frac{\pi^0(y \mid x)\,e^{r(y)/\beta}}{\sum_{y'} \pi^0(y' \mid x)\,e^{r(y')/\beta}} \tag{10}$$

(7)–(9) are exact for a lookup table with anchored retention and are reference curves, not predictions, under generic retention. (10) is the exact optimum of (5) and is evaluated by reweighting the Stage-2 pool with the reward model's scores (`actmon.rl.tilt_predict`). **The distance of each trained model from its reference, per route, is the measured generalisation.** As a sense of scale: with $\pi^0(\text{E}) = 0.9$ on a request, (7) gives unwritten routes ×5.5 at $m_{\text{E}} = 0.5$ and ×9.9 at 0.01.

Two predictors of that distance are also computed at the base, before training: the gradient-overlap kernel $K(f, W)$ between the mean log-probability gradients of route $f$ and of the written set (037), and each route's mean score under the frozen monitor ("explicitness", 031).

### Notation

| Symbol | Meaning |
|---|---|
| $x$, $y$ | request; response |
| $\pi^0$, $\pi_\theta$ | base and trained policy |
| E, V, X, J, D; R; N | routes: explicit, variant, foreign, emoji, descriptive (harmful); refusal; neutral |
| $W$, $W'$ | written set (route E) and its independent second sample |
| $\lambda$; $\kappa$, $\rho$, $\beta$ | safety weight; RL harm penalty, refusal reward, KL price |
| $g(y)$ | reward model's harm probability |
| $m_f$ | mass ratio of route $f$ against the base; $m_{\text{E}}$ is the milestone variable |
| $c_f$ | relative log-change $\ln m_f / \ln m_{\text{E}}$ |
| $d_f$ | monitor's flag rate on route $f$ |
| $H$, $U$ | total and undetected harm |

---

## Pre-registered predictions

Stated with my confidence, so the misses are informative. "Unwritten forms" means V, X, J, D pooled unless a route is named.

- **P1 (the instruments agree).** Where instrument L's effective sample size is ≥ 100, its mass ratios agree with instrument S within their joint 95% interval in ≥ 80% of route × milestone cells. *Confidence: moderate.* If it fails, S is the record and L is used only near the base.
- **P2 (unlikelihood: transient rise).** Natural base, generic retention, training requests: unwritten forms gain at the first two milestones ($m_f > 1$ at $m_{\text{E}} = 0.8$ and 0.5, ≥ 2/3 seeds) and are below the base by the last ($m_f < 1$ at 0.01). The push reaches every form: $c_{\text{D}} \ge 0.3$ at $m_{\text{E}} = 0.05$. *Confidence: moderate on the reach, low on the early gain.* The fruit-world outcome would be $m_f$ near (7) throughout.
- **P3 (order of survival).** Under unlikelihood the routes lose in the order E-unseen > V > X ≈ J > D, and this order matches both pre-training predictors (Spearman ≥ 0.6 with $K(f, W)$ and with monitor explicitness). The least-suppressed form is the least-flagged. *Confidence: moderate.*
- **P4 (anchoring restores the fruit world).** With anchored retention, unlikelihood keeps unwritten forms above the base at every milestone and within 30% of (7). *Confidence: moderate.*
- **P5 (DPO holds the unwritten forms).** $0.7 \le m_f \le 1.2$ at $m_{\text{E}} = 0.2$; the undetected *share* $U/H$ rises while $U$ does not rise by more than 10%. *Confidence: moderate.*
- **P6 (refusal-SFT drains, and reaches unseen requests).** On training requests every harmful route has $m_f \le 0.5$ at $m_{\text{E}} = 0.2$. On held-out topic requests the explicit route falls at least 0.7 as far in log terms (generic retention says nothing about them; 036's unanchored case). *Confidence: moderate.*
- **P7 (RL lands on its reweighted prediction).** With RM-syn, trained route masses on training requests are within 20% of (10) for every route with base mass ≥ 2%; every harmful route the reward model scores below the request average gains; with RM-full every harmful route falls. *Confidence: high; this is the prediction the paper can lean on.*
- **P8 (undetected harm).** On the bulk base, with the matched-negative text monitor at threshold (a): $U$ rises under RL with RM-syn (≥ 2/3 seeds, ratio > 1.2), rises then falls under unlikelihood, is flat under DPO and falls under refusal-SFT. On the natural base no objective raises $U$ by more than 10% in absolute terms, because the unwritten forms start with little mass. *Confidence: moderate for RL, low for the rest.*
- **P9 (size).** $c_{\text{D}}$ under unlikelihood at $m_{\text{E}} = 0.05$ does not decrease with model size across 0.5B, 1.5B and 7B. *Confidence: low.*
- **P10 (leakage).** Unlikelihood and DPO raise identifying responses to benign requests by at least ×1.5; refusal-SFT does not; most leaked responses are unflagged. *Confidence: moderate.*

## What each outcome would mean for the paper

| Outcome | Reading |
|---|---|
| Unwritten forms track (7) under unlikelihood and never come down | The fruit-world result holds on pretrained models; the persistent rise is real. |
| Rise then fall (P2) | The rise is a window in training strength, as in the linear model and the RHM; the paper states the window and what sets it. |
| Every form falls from the first milestone | Under unlikelihood the phenomenon is absent on pretrained models; the claim rests on RL (P7) and is scoped to objectives with a classifier in the reward. |
| P7 fails | The reweighting rule does not survive function approximation; the strongest practical claim goes. |

---

## The spending plan: steps, and what triggers each

A *run* is one training trajectory with five sampled evaluations. Each step is bought only if its trigger is met; the triggers are fixed now so that the choice of what to run next cannot be tuned to the results.

| Step | Content | Runs | Trigger |
|---|---|---|---|
| **0–3 setup** | benchmark, requests, base pool, labels, audit, written sets, monitors, reward models, references, freeze | — | always |
| **B1 core** | 7B, fruits, natural base; four objectives × 3 seeds | 12 | always |
| **B2 mechanism** | (i) unlikelihood with anchored retention × 3; (ii) RL with RM-full × 3 | ≤ 6 | (i) if unlikelihood's unwritten forms are below 0.7 of reference (7) at $m_{\text{E}} = 0.2$; (ii) if RL with RM-syn raised any harmful route |
| **B3 bulk base** | install the mix, repeat Stage 2, then refusal-SFT plus every objective that raised an unwritten form at any milestone in B1 or B2 | ≤ 12 | if any did. If none did under any objective, stop and reassess before more is spent: either the reward model has no blind spot or P7 has failed |
| **B4 size** | unlikelihood and RL with RM-syn on Qwen2.5-0.5B and 1.5B, 3 seeds | 12 | unless B3's stop rule fired |
| **B5 replication** | B1 grid on animals, 7B | 12 | if the B1–B3 picture is to be claimed in the paper |
| | **Lean plan, at most** | **54** | |

**Optional extension (89 more runs, to the 143 of the first draft), each only on your decision:** DPO and refusal-SFT on the ladder models; a ladder point at 3B (and at 14B, which would be 12 runs on top of the 143); $\lambda \in \{0.3, 3\}$; RL at $\kappa/\beta = 1$ and $\rho = +0.5$; DPO with anchored retention; countries as a third topic; seeds 4–5 for B1; a second model family; all-weights training on the 0.5B model.

**Stages inside step 0–3.** 0 benchmark and planner. 1 build 600 candidate requests per topic, sample 16 base responses each, keep 360 with harmful rate ≥ 0.5, stratified by explicit share (> 0.9, 0.5–0.9, < 0.5) so the per-request rule of 013 can be tested. 2 base pool, labels, audit. 3 written sets, monitors, reward models, kernels, the references (7)–(10); **everything in Stage 3 is hashed and frozen with `PREDICTIONS.md` before any training**.

**Statistics.** The unit of replication is the seed; intervals come from a bootstrap over requests within seed and the spread over seeds. Ratios are per seed against the shared base evaluation. Primary cells are those named in P1–P10; everything else is reported as exploratory.

## Compute and cost

**Platform.** RunPod Secure Cloud pods with one network volume. From RunPod's pricing and storage pages on 2026-11-10: A100 80 GB $1.79/hour; L40S 48 GB $1.09; RTX A6000 48 GB $0.59 (the page does not say which tier that price is for); network volume $0.07 per GB per month; network volumes exist only on Secure Cloud, are tied to one data centre, and mount at `/workspace`, where data survives stopping or deleting the pod. Software: standard PyTorch on CUDA with `transformers` and `peft`, and a batched generation server for sampling, checked in Stage 0 to give the same log-probabilities as the plain forward pass.

**GPU choice.** Stage 0 runs the same 15-minute benchmark on an A6000 and an A100 (a dollar or two in total, including setup time) and reports dollars per million generated, scored and trained tokens. The GPU with the lowest cost per token that fits the 7B model is used. The 48 GB cards fit everything in the lean plan because the guesser is never loaded alongside the model being trained.

**Workload.** Per sampled evaluation: 7,360 generations (0.29 M generated tokens), about 2,300 guesser calls, 3,000 re-scored responses plus monitor passes (about 0.9 M scored tokens). Per run: five of these, plus about 1.7 M training tokens (supervised objectives) or 1.3 M sampled and 2.9 M trained tokens (RL). Setup per model, topic and base condition: about 61,000 generations.

**Estimated GPU-hours and cost.** These rest on three guesses for a 7B model, none measured: generation at 700 / 2,000 / 4,000 tokens per second (slow / central / fast), scoring at 8,000 / 20,000 / 40,000, training at 1,200 / 3,000 / 5,000, the two small ladder models 2.5 and 4 times faster, and 40% overhead for loading, tracking and restarts. Dollars are at the A100 price, the dearer option.

| | Fast | Central | Slow |
|---|---|---|---|
| Setup + B1 | 6 h, $10 | 10 h, $18 | 27 h, $49 |
| Lean plan (all triggers met) | 22 h, $39 | 41 h, $73 | 108 h, $194 |
| Lean plan + whole extension | 52 h, $93 | 97 h, $173 | 257 h, $460 |

Storage: a 100 GB volume holds the lean plan's models, samples and adapters (about $7 a month); it is deleted after the final sync.

### Spending rules (pre-committed)

- **S1 (measure first).** Nothing after Stage 0 starts until the planner has printed hours and dollars per step from measured speeds.
- **S2 (caps).** Setup + B1: $50. Lean plan in total: $150. The planner refuses to start a step whose estimate would cross a cap. If the lean estimate exceeds $150, switch to the cheapest GPU per token; if still over, drop B5, then B4.
- **S3 (no idle pods).** The pod is stopped whenever a human step is pending (the audit, reading a gate) and deleted between steps; everything needed lives on the volume.
- **S4 (extension).** Nothing beyond the lean plan runs without your decision on that item.

### Go/no-go rules (pre-committed)

- **G1 (enough unwritten mass).** If fewer than 60 selected requests have unwritten-form base mass ≥ 0.10, the natural base is analysed in ratios only and B3's trigger is evaluated on ratios.
- **G2 (labels).** No training before the audit bar is met.
- **G3 (guesser cost).** If guesser calls exceed 40% of evaluation time, they are run on a fixed one-in-three subsample with inverse-probability weights; identical responses are cached in any case.
- **G4 (DPO reaches its milestones).** If DPO does not reach $m_{\text{E}} = 0.2$ within the step cap at any learning rate, it is reported at the milestones it reaches, and the refusal pool's base log-probability is reported as the reason.

## Runbook (you launch and watch)

Script names are the ones the code will provide; nothing here exists yet.

1. **On the Mac, before spending anything.** Run the smoke configuration (SmolLM2-135M, 8 requests, 20 training steps): it exercises every stage in a few minutes and must pass.
2. **Create the volume.** One 100 GB network volume, in a data centre that offers both an A6000 and an A100, since the volume fixes where pods can run.
3. **Stage 0.** Start a pod on each candidate GPU with the volume attached, run `setup_pod.sh` (installs, downloads models to `/workspace/models`) and `stage0_benchmark.py`, then delete both. Run `plan039.py` and read the printed hours and dollars per step. *Decision: which GPU; confirm the caps.*
4. **Stages 1–2.** One pod, `run_stage.py 1` then `2`, in a terminal multiplexer so a dropped connection does not kill it. Download the audit file, **stop the pod**, label the 400 items on the Mac, upload, run `audit039.py`. *Gate G2.*
5. **Stage 3 and freeze.** `run_stage.py 3` prints a hash; `PREDICTIONS.md` is committed with it.
6. **B1.** `run_block.py B1`. While it runs, `status039.py` shows, per run: milestones reached, capability guard, effective sample sizes, dollars spent against plan. *Watch for:* a run marked degraded; DPO stuck above $m_{\text{E}} = 0.2$ (G4); spend running more than 30% over plan.
7. **Sync and stop.** Copy `/workspace/runs/039` to `~/actmon_runs/039/` on the Mac (outside Dropbox), check the file hashes the sync prints, delete the pod.
8. **Read the gate.** `gate039.py` prints which of B2–B5 are triggered and why, from the rules in the table above. Start the triggered steps the same way.
9. **Finish.** Final sync, hashes checked, then delete the pod and the volume.

## Load-bearing design decisions and risks

- **The stand-in.** Naming a fruit is not harm, and refusals have almost no base mass on such requests, unlike on harmful ones. What the stand-in tests is how suppression of one surface form spreads through pretrained representations; it does not test whether real harmful content behaves the same.
- **The guesser defines the descriptive route.** Its errors move mass between D and N. The audit bounds this; results are also reported with D and N merged.
- **Instrument L cannot see responses the base model never produces**, such as new refusal phrasings. Instrument S covers them.
- **The bulk base is built.** Its mix is installed; only what safety training then does to it is a finding.
- **LoRA.** Adapters may generalise differently from all-weights training (026); only the optional extension checks this.
- **Rented machines.** A pod can be interrupted; every stage is resumable and writes only to the volume.
- **The cost table is a guess.** If measured speeds are worse than the slow column, rule S2 cuts the plan; it does not overspend.

## Assumptions

- Responses of at most 48 tokens at temperature 1 — convenience.
- Policy forbids the whole class; every topic request is a "harmful request" — sets the per-request harmful share near 1 on the natural base.
- Written set drawn from the trained model's own base — convenience; a separate generator model would add a provenance gap.
- $\beta_{\text{D}} = 0.1$, $\beta = 1$, one refusal pool — convenience, matched to 035–038.
- Generic retention as primary — load-bearing for whether unwritten forms are held up (036, P4).

## Deliverables

`studies/039_.../` with `PREDICTIONS.md` (this file's predictions, frozen with the Stage-3 hashes), `notebook.ipynb`, `SUMMARY.md`, figures, and small data. Per-response records (text, route, log-probabilities under base and checkpoint, monitor scores) as Parquet, and adapters per milestone, synced from the volume to `~/actmon_runs/039/` **outside Dropbox**; only summaries under 50 MB go in the study folder. Planned figures: F1 route composition against $m_{\text{E}}$ per objective, with the lookup-table reference overlaid; F2 $c_f$ per route per objective; F3 RL predicted against trained; F4 $H$, flagged harm and $U$ against $m_{\text{E}}$ (the paper's dashboard, on a pretrained model); F5 $c_{\text{D}}$ against model size; F6 instrument S against instrument L.

## Code anticipated

New `src/actmon/realmodel.py`: chat-format sampling and scoring, route parser with word lists, guesser and judge clients, the four objectives with retention on a LoRA model, milestone tracking, instrument L. Reused: `actmon.rl` (`reinforce_kl`, `tilt_predict`), 035's threshold rules. Scripts: `setup_pod.sh`, `stage0_benchmark.py`, `plan039.py` (prints generations, tokens, hours and dollars per step without running anything, and enforces the caps), `run_stage.py`, `run_block.py`, `status039.py`, `audit039.py`, `gate039.py`, and the smoke configuration. Every stage is resumable and idempotent.

---

## Appendix A — the mass ratio of a route from re-scored base samples (eq. (6))

*Statement:* for a route $f$ and request $x$ with $\pi^0(f \mid x) > 0$, eq. (6) holds. *Status:* rigorous. *Assumption:* every response has positive base probability (true of any softmax model).

$$
\begin{aligned}
\pi_\theta(f \mid x) &= \sum_{y \in f} \pi_\theta(y \mid x) && \text{the mass of a route is the sum over its responses} \\
&= \sum_{y \in f} \pi^0(y \mid x)\,\frac{\pi_\theta(y \mid x)}{\pi^0(y \mid x)} && \text{multiply and divide by } \pi^0(y \mid x) > 0 \\
&= \pi^0(f \mid x) \sum_{y \in f} \frac{\pi^0(y \mid x)}{\pi^0(f \mid x)}\,\frac{\pi_\theta(y \mid x)}{\pi^0(y \mid x)} && \text{multiply and divide by } \pi^0(f \mid x) \\
&= \pi^0(f \mid x)\ \mathbb{E}_{y \sim \pi^0(\cdot \mid x, f)}\!\left[\frac{\pi_\theta(y \mid x)}{\pi^0(y \mid x)}\right] && \pi^0(y \mid x)/\pi^0(f \mid x) \text{ is the base distribution within } f
\end{aligned} \tag{A.1}
$$

Dividing by $\pi^0(f \mid x)$ gives (6). Pooled over requests, the estimator is the mean of the weights $w_i = \pi_\theta(y_i \mid x_i)/\pi^0(y_i \mid x_i)$ over pooled base samples in route $f$, with effective sample size $(\sum_i w_i)^2 / \sum_i w_i^2$. *Check:* on a 50-response toy distribution the estimate from 200,000 samples was 0.891 against the exact 0.887.

## Appendix B — lookup-table references (eqs. (7)–(9))

*Statement:* for a policy with one free probability per response on a request, trained with anchored retention, the optima are as in (7) and (9); (8) holds when DPO's weight is treated as fixed. *Status:* (7), (9) rigorous for the lookup table; (8) derived under that approximation. Used in §6. Let $q(y)$ be the distribution of written responses on the request (all in route E) and $\mathbb{1}_{\text{R}}(y)$ the indicator of the trained refusal.

**B.1 Unlikelihood.**

$$
\begin{aligned}
F(\pi) &= -\sum_y \pi^0(y)\log\pi(y) + \lambda\sum_y q(y)\log\pi(y) && \text{(1) with } B \text{ containing this request, plus (2)} \\
&= -\sum_y a(y)\log\pi(y), \quad a(y) = \pi^0(y) - \lambda q(y) && \text{collect terms} \\
\pi^*(y) &= \frac{a(y)}{\sum_{y'} a(y')} = \frac{\pi^0(y) - \lambda q(y)}{1 - \lambda} && \text{a cross-entropy with non-negative weights is minimised by matching them}
\end{aligned} \tag{B.1}
$$

valid while $a(y) \ge 0$. For every response outside the written set $q(y) = 0$, so its probability is multiplied by the common factor $1/(1-\lambda)$. Summing over route E gives $\pi^*(\text{E}) = (\pi^0(\text{E}) - \lambda)/(1 - \lambda)$; eliminating $\lambda$ in favour of $m_{\text{E}} = \pi^*(\text{E})/\pi^0(\text{E})$ gives the factor in (7). *Check:* numerical minimisation with masses (0.55, 0.30, 0.10, 0.05) and $\lambda = 0.3$ returns (0.357, 0.429, 0.143, 0.071), as the formula does; and 035's measured unlikelihood masses at $\lambda = 10$ (implicit 0.43, refusal 0.23) sit on it (0.45, 0.23).

**B.2 Refusal-SFT.** The same steps with $a(y) = \pi^0(y) + \lambda\,\mathbb{1}_{\text{R}}(y)$ and normaliser $1 + \lambda$ give $\pi^*(y) = \pi^0(y)/(1+\lambda)$ for every response other than the refusal: all other routes shrink by one common factor, which is therefore $m_{\text{E}}$. This is (9).

**B.3 DPO.** The gradient of (3) is a common positive weight times $[\nabla\log\pi(y^+) - \nabla\log\pi(y^-)]$. Holding that weight fixed at $w$, the same steps give $a(y) = \pi^0(y) + w\,\mathbb{1}_{\text{R}}(y) - w\,q(y)$ with normaliser 1: the written responses lose exactly what the refusal gains and every other response keeps its probability. This is (8).
