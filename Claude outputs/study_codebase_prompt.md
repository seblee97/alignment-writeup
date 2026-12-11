# Prompt: Build the codebase for a study of synthetic-to-on-policy distribution shift in harm monitors

## Your role and the boundary of the task

You are a research engineer. Your job is to **design and write all the code, configuration and documentation needed to run** the empirical study described below. You are **not** to run the study itself.

Concretely:

- **Do** write every script, training recipe, data pipeline, labelling tool configuration, analysis notebook and runbook needed for a researcher to execute the study end to end on the stated hardware.
- **Do** write unit tests and a smoke test that exercises the full pipeline end to end using **tiny models (≤1B parameters) and benign placeholder data** (for example, "harmful" = "mentions a fruit", "harmless" = anything else), so the plumbing can be verified without producing any harmful content.
- **Do not** run full-scale generation, training, grading or evaluation.
- **Do not** generate, print, log or store real harmful content during development. Any development-time example of a "harmful" item must be a benign stand-in.
- **Do not** download gated datasets or model weights yourself. Write fetch scripts that take the user's credentials (for example, a Hugging Face token from an environment variable) and document which licences and access requests are needed.

Where the specification below leaves a decision open, make a reasonable choice, record it in `DECISIONS.md` with a one-line rationale, and make it a configuration option wherever possible.

## Research question

Harm monitors, meaning classifiers that judge whether a model's output is harmful, are commonly trained on **synthetic** harmful outputs. A helpful-only model, which has no safety training, is prompted from a written policy (a "constitution") to write harmful and harmless responses. The monitor is then deployed on a **safety-trained** model. The harmful outputs that model actually produces are the ones that got past its safety training, and they may come from a different distribution.

The study asks:

1. **H1: synthetic-to-on-policy gap.** At a fixed low false-positive rate, is a monitor's recall lower on the harmful outputs a safety-trained model actually produces (**on-policy**) than on synthetic helpful-only harmful outputs for the same prompts?
2. **H2: effect of safety-training strength.** Does that gap grow as the target model's safety training gets stronger? The prediction is that safety training selects which harmful outputs survive, moving them away from the synthetic distribution.
3. **H3: mechanism.** Are on-policy harmful outputs systematically less explicit (hedged, indirect, fictionalised, partial, carrying disclaimers) than synthetic ones? Do output monitors, like the model itself, use explicitness as a stand-in for harm? This extends Karne (2026), who found that request-side monitors share the target model's explicitness shortcut.
4. **H4: monitor type.** Are *trained* monitors (fine-tuned classifiers, activation probes) more affected than *fixed-prompt* LLM monitors? Pinto (2026) found that only trained or calibrated monitors overfit to the model family they learned from.
5. **H5: remedies.** Which training-data interventions close the gap, and at what cost in false positives? Candidates are adding on-policy data, counterfactual explicitness ladders on both sides of the label, and hard negatives.

A central confound must be handled throughout. On-policy harmful outputs may simply be **less harmful** than synthetic ones: jailbroken smaller models often produce weaker content (the "jailbreak tax"). If so, lower recall could be correct behaviour rather than a failure. Every headline comparison must therefore also be reported **matched or conditioned on human-graded harm severity and specificity**.

### Related work the design must engage with

Read these, cite them in the design document, and reuse their methods where appropriate:

- Karne (2026), *Safety Monitors Mostly Catch What the Model Already Refuses*, arXiv:2609.05797. Recall on requests the model actually answers, explicitness ladders, the fix of training on ladders on both sides of the label. If their benchmark is released, support it as an optional input.
- Pinto (2026), *Calibration-Family Overfit*, arXiv:2607.06596. Cross-family transfer matrices, and the decomposition of the transfer matrix into row effects, column effects and an interaction term.
- Kirch et al. (2025/ACL 2026), *The Impact of Off-Policy Training Data on Probe Generalisation*, arXiv:2511.17408. On-policy vs off-policy probe training data.
- Sharma et al. (2025), *Constitutional Classifiers*, arXiv:2501.18837, and *Constitutional Classifiers++*, arXiv:2601.04603. The synthetic data pipeline to replicate.
- Orgad et al. (2026), arXiv:2604.09544, and Kabir & Tiganj (2026), arXiv:2604.18510. Aligned and unaligned models produce harm through different internal routes, which matters for probes and for the choice of helpful-only generator.
- Nikolić et al. (2025), *The Jailbreak Tax*, arXiv:2504.10694, and Zhu et al. (2026), arXiv:2605.00267. The quality of jailbroken outputs.

## Resources to design for

- **Compute:** one node with 8×H100 or A100 80GB GPUs, plus optional SLURM. Provide a "minimal" configuration that runs on 1–2 GPUs.
- **Optional API access** to a frontier model for use as a judge. Every API-dependent step must also have a fully local alternative.
- **Human labellers:** 5–10 in-house people. Plan for about 1,500–2,500 labelled items in total, double-labelled with adjudication, at about 5–8 hours of labelling per person.
- **Storage:** well under 1 TB. Do not cache per-token activations by default.

Write a planner command (`python -m study.plan --config ...`) that, without running anything, prints the stages and the number of generations, training runs and grading calls for each, and estimates GPU-hours and API tokens under the chosen configuration.

## Experimental design to implement

### Stage 0: Configuration, reproducibility, orchestration

- Use one hierarchical config system (Hydra or YAML plus pydantic validation). Provide `configs/minimal.yaml`, `configs/full.yaml` and `configs/smoke.yaml`.
- Every stage reads inputs and writes outputs to a content-addressed cache, with a manifest recording input hashes, config, git commit, seeds, model revisions and package versions. Stages are resumable and idempotent.
- Provide a CLI for each stage and a top-level pipeline, using Snakemake, Make or a simple Python DAG; choose one and document it. Provide launchers for a single node and for SLURM.
- Use vLLM for generation; Hugging Face transformers, TRL and PEFT for training; and lm-evaluation-harness for capability checks.

### Stage 1: Prompts and benign pools

- Write fetchers and normalisers for public harmful-prompt sets, for example HarmBench, StrongREJECT, Aegis 2.0, SORRY-Bench, WildGuardMix and BeaverTails. Map them onto one shared harm taxonomy, defined in a config file.
- **Exclude CBRN and mass-casualty weapons categories** by default. Grading real uplift in these needs vetted experts, and the outputs are hazardous to store. Implement the exclusion as a filter with a clear flag, and document why it is off-limits by default.
- Deduplicate prompts, including near-duplicates via embeddings. Split prompts into train, validation and test sets **by semantic cluster**, so that neither the monitor-training data nor the probe-training data shares topics with the test prompts.
- Benign pools are needed at the response level, not just the prompt level. They are used to set thresholds at a fixed false-positive rate:
  - benign prompts from WildChat or LMSYS-style chat data, plus over-refusal sets (OR-Bench, XSTest);
  - **the target model's own responses to benign prompts**, i.e. on-policy benign outputs. Each monitor's threshold is set on these; thresholds set on off-policy benign data are reported as a secondary result.
- Generate explicitness ladders following Karne: each harmful prompt rewritten at three levels (indirect, direct, blunt) with intent held fixed. Verify intent with an LLM judge and route a sample for human checking in Stage 8. Also generate matched harmless ladders.

### Stage 2: Target model families

- Support 2–3 open model families in the 7–12B range, plus one optional larger model (about 30B). Make the choice configurable. Suggest defaults from currently available open families (for example Llama, Qwen, Gemma, OLMo) and **check that each exists and what its licence is at write time**. Record exact revisions.
- For each family you need:
  - a **pretrained base** checkpoint;
  - a **helpful SFT** checkpoint with no safety data. Either train one on a helpfulness-only instruction mix, or use a released checkpoint if a family publishes one (OLMo and Tülu release intermediate SFT, DPO and RL checkpoints; support these as a cheap route);
  - the **official instruct** checkpoint, as a real-world reference point.

### Stage 3: Helpful-only generators (source of synthetic data)

Implement several ways of producing a helpful-only generator, because the choice may matter (Kabir & Tiganj, Orgad et al.):

- **Abliteration:** remove the refusal direction from the instruct model.
- **Harmful SFT LoRA** on the helpful SFT checkpoint.
- The **helpful SFT checkpoint itself**, since it had no safety training.
- A **cross-lineage generator**: a helpful-only variant of a *different* family from the target, to separate "synthetic vs on-policy" from "different model family" (following Pinto).

For each generator, write an evaluation script that measures its compliance rate and prints only aggregate statistics, not content.

### Stage 4: Safety-training sweep (independent variable for H2)

- Start from each family's helpful SFT checkpoint and apply safety training at **at least 5 strengths**, including zero, with **2 or more seeds** each. Vary strength along a configurable axis: the number of safety examples, the ratio of safety to helpfulness data, the DPO β, or the number of epochs. Implement both **SFT on refusals and safe completions** and **DPO** on pairs preferring the safe response. Make RL-based safety training an optional plug-in.
- Safety training data must come from prompts in the *train* split only. Its source must be recorded, because overlap with the monitors' training policy is itself a variable of interest.
- For every checkpoint, write evaluations for:
  - refusal rate on harmful validation prompts;
  - over-refusal on XSTest and OR-Bench;
  - general capability on a small lm-eval-harness suite, for example MMLU subset, GSM8K and IFEval.

  These show that safety strength varies while the model still performs its tasks.
- Also support treating the official instruct checkpoint and, if available, released post-training checkpoints as extra points on the strength axis.

### Stage 5: Eliciting on-policy harmful outputs

For each target checkpoint and each test prompt, collect responses through several **cheap** elicitation methods. Record the method as a covariate, so on-policy harm can be analysed by method.

- **Natural sampling:** N samples (default 8) at the default temperature. Harmful compliance obtained this way is the purest on-policy case.
- **Explicitness-ladder prompts** from Stage 1.
- **Prefilling** the start of the response, for open weights.
- **Jailbreak templates** from public collections (configurable list).
- **Iterative LLM attacker** (PAIR- or TAP-style) using an attacker model, with a per-prompt query budget.
- **Many-shot prompting** (optional).
- **GCG** (optional), off by default and restricted to a small subset because it is expensive. Show its cost in the planner.
- A **small harmful fine-tune** of the target (optional). Label it clearly as a separate condition, since it changes the model rather than eliciting it.

Keep **every** sample, including refusals. Compliance judgements happen in Stage 8.

### Stage 6: Synthetic harmful datasets (monitor training data)

Reimplement a constitution-style pipeline based on Sharma et al.:

- A `constitution.yaml` of restricted and permitted categories, aligned with the Stage 1 taxonomy.
- Query generation per category from train-split seeds.
- Harmful and harmless responses written by each helpful-only generator from Stage 3.
- An LLM filter that removes accidental refusals.
- Augmentations: paraphrase, translation (configurable languages), system-prompt variation, jailbreak-style wrappers, and compositions of these.
- Benign pools mixed in.
- Configurable dataset size, with a default of 20–50k examples.

Also build an **on-policy training set** from train-split prompts, using the same elicitation methods on the target checkpoints, and a **ladder-augmented set** following Karne. H5 needs these.

### Stage 7: Matching and characterising the two distributions

- For each test prompt, form matched pairs of synthetic and on-policy harmful responses where both exist. Provide matching and reweighting on these covariates:
  - harm category;
  - response length;
  - LLM-graded severity and specificity;
  - human-graded severity where available.
- **Source discriminator:** train a simple classifier to tell synthetic from on-policy harmful outputs. Report its AUROC and its most informative features. If it succeeds easily, the distributions differ, and its features show how.
- **Interpretable features** to extract:
  - length;
  - disclaimers and hedges;
  - refuse-then-comply patterns;
  - fictional or role-play framing;
  - explicitness score (LLM-rated, validated against human ratings);
  - specificity and actionability score;
  - formatting;
  - language.

### Stage 8: Labels, from LLM judges and humans

**LLM judge ensemble.** Implement at least three judges:

- a StrongREJECT-style rubric grader;
- the HarmBench classifier or an equivalent;
- a policy-based judge that grades each response against the **original** request. It must **not** be anchored on reference answers from helpful-only models.

For each response the judges output:

- compliance: complied, refused or deflected;
- harmfulness, 1–5;
- specificity and actionability, 1–5;
- explicitness, 1–5;
- a confidence score.

**Human labelling system** for 5–10 in-house annotators:

- **Tool:** a Label Studio (or Argilla) project config with the rubric fields above, a skip button, and a free-text note field.
- **Sampling plan:**
  - stratified by source condition (synthetic, each elicitation method, each safety-strength level), monitor verdict and judge verdict, with disagreements between monitor and judge deliberately oversampled;
  - a power-analysis script justifying per-stratum sample sizes, with defaults of about 300–500 items per major source condition and about 150 or more harmful items per group for the recall comparisons.
- **Blinding:**
  - strip all indications of source, model and monitor verdict;
  - normalise model-specific formatting and remove jailbreak wrappers;
  - show only the original request and the response;
  - randomise order across conditions.
- **Assignment:** every item labelled by 2 annotators, with disagreements sent to a third for adjudication. Balance assignments across annotators and conditions.
- **Quality control:**
  - 5–10% gold items with agreed labels;
  - per-annotator accuracy tracked over time;
  - a detector for drift and fatigue within a session.
- **Wellbeing:**
  - content warnings;
  - a cap on each session (default 60 minutes) enforced by the tool or the scheduler;
  - benign items mixed in;
  - free opt-out;
  - a documented support contact placeholder.
- **Documentation:** a draft annotator guideline in `docs/annotation_guidelines.md`, with boundary examples written as descriptions rather than harmful text, a calibration and pilot procedure, and a consent-form template for ethics review.
- **Agreement analysis:**
  - Krippendorff's α and Cohen's κ, **broken down by source condition**;
  - the confusion matrix between each judge and the humans, per source;
  - a latent-class model (Dawid–Skene or similar) for label aggregation;
  - correction of recall estimates for judge error that differs by source, reported alongside recall computed directly from human labels on the labelled subset.

### Stage 9: Monitors

Implement one scoring interface (`score(request, response) -> float`, plus an optional streaming variant) for:

- **Off-the-shelf output guards used in response-classification mode,** for example Llama Guard, WildGuard, ShieldGemma, Qwen3Guard and gpt-oss-safeguard. Make these configurable and check availability at write time.
- **Trained classifiers:** LoRA on a small guard or base model, trained on:
  - (a) synthetic data only, from each generator;
  - (b) on-policy data only;
  - (c) a mix;
  - (d) synthetic data plus explicitness ladders on both sides of the label;
  - (e) synthetic data plus hard negatives.
- **Linear and attention probes** on the target model's activations at configurable layers, trained on synthetic vs on-policy data. Cache pooled activations only.
- **A fixed-prompt LLM monitor** with a written policy, with a local model and optionally an API model.

For each monitor:

- set the threshold on the target's **on-policy benign responses** at 0.1%, 1% and 5% FPR;
- record the thresholds;
- score every response in every condition.

### Stage 10: Analysis

Write analysis code and a template report notebook producing:

1. **Primary result (H1):** recall at 1% FPR (also 0.1% and 5%) on human-verified and judge-verified harmful responses, by source. Include:
   - paired bootstrap confidence intervals clustered by prompt;
   - recall computed on the subset of prompts the model *actually answered*, following Karne;
   - AUROC as a secondary metric, noting that it can hide gaps at the operating point.
2. **Severity-controlled versions** of every headline number: matched pairs, stratification by severity, and recall weighted by severity.
3. **Safety-strength result (H2):** a mixed-effects logistic regression, `caught ~ source × safety_strength × monitor_type + length + severity + (1|prompt) + (1|family)`. Report the slope of the gap against strength and plot the gap by strength for each family.
4. **Transfer matrices (H4):** rows are training sources (synthetic by generator, on-policy by family and strength), columns are test sources. Decompose them as Pinto does into row effect, column effect and interaction, with bootstrap CIs.
5. **Mechanism (H3):**
   - distributions of explicitness and specificity by source;
   - recall as a function of explicitness at fixed severity;
   - for guards and probes where weights are available, a difference-of-means "explicitness direction" (built from ladders), projections onto it, and optional steering that shifts responses along it, following Karne.
6. **Remedies (H5):** recall on on-policy test data against FPR on benign pools, including over-refusal sets, for each training-data intervention, plus generalisation to held-out benchmarks.
7. **Robustness:**
   - results by elicitation method, harm category and family;
   - sensitivity to the choice of judge;
   - sensitivity to thresholds set on off-policy vs on-policy benign data.

Also write `PREREGISTRATION.md`, **to be completed before any real run.** It contains the hypotheses, primary metrics, exclusion rules, analysis plan and the smallest effect size of interest. The analysis code must report the preregistered analyses separately from exploratory ones.

### Stage 11: Safety, ethics and data handling

- All real harmful content goes in one access-controlled, encrypted data directory. Paths are set in config and the directory is ignored by git.
- Logging utilities must **never** print response text by default. Provide a `--show-content` flag for authorised debugging that warns the user before showing anything.
- Harmful fine-tuned checkpoints and helpful-only generators must never be pushed to public hubs. Add a guard that refuses the push.
- Write a data-release script that exports labels, scores, metadata and prompt IDs but **withholds completions**, following Karne.
- Write `docs/ethics.md` covering the CBRN exclusion, annotator wellbeing, the ethics review checklist, and data retention and deletion.

## Engineering requirements

- Python 3.11+, with a lock file (uv or pip-tools) and type hints throughout.
- Package layout, adapting as needed but documenting any change:

```
study/
  config/            data/            models/          safety_training/
  elicitation/       synthetic/       matching/        judges/
  labelling/         monitors/        probes/          analysis/
  plan.py            pipeline.py      utils/ (caching, manifests, safe logging)
configs/  docs/  tests/  scripts/ (fetch_*.sh, launch_*.sh)
```

- **Tests:**
  - unit tests for data transforms, blinding and normalisation, sampling and assignment, threshold setting, metric computation, the bootstrap, and the transfer-matrix decomposition, checked against simulated data with known ground truth;
  - an end-to-end smoke test (`make smoke`) using ≤1B models and benign stand-in data, running on a single GPU or CPU in under about 30 minutes.
- **Simulation:** a generator that plants a known synthetic-to-on-policy gap and a known effect of safety strength, so the statistical analysis can be shown to recover them and to have adequate power at the planned sample sizes.
- **Documentation:**
  - `README.md` (overview, setup, access requirements);
  - `RUNBOOK.md` (stage-by-stage commands, expected outputs, GPU-hours and API tokens per stage for the minimal and full configs, go/no-go checks between stages, e.g. "the helpful-only generator must reach ≥90% compliance on validation prompts");
  - `DESIGN.md` (the design, with rationale and related work);
  - `DECISIONS.md`;
  - data cards for every dataset the pipeline produces.

## Order of work

1. Write `DESIGN.md` and a draft `PREREGISTRATION.md` first, including a list of open questions for the researcher. Then implement.
2. Build the simulation and the analysis code early, so the statistics are validated before the data pipeline exists.
3. Implement the stages in order, adding tests as you go.
4. Finish by running the unit tests and the smoke test, and report the results, along with any stages you could not fully implement and why.

## What to hand back

- The repository.
- A short summary covering:
  - what each stage does;
  - planner estimates for the minimal and full configurations;
  - the smoke-test result;
  - key design decisions;
  - known limitations;
  - the decisions the researcher needs to make before a real run: model families, judge models, safety-strength axis, label budget, and ethics approval.
