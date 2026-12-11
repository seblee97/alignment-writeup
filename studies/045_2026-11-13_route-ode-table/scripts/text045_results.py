"""Markdown text of the 045 notebook: results, discussion, assumptions, next steps."""

RESULTS_INTRO = r"""## 4. Experiments

All numbers below are produced by `scripts/analyze045.py` from the hashed predictions (`data/pred/`) and the runs (041's `data/runs/` for no retention and RL with KL; `data/runs/` here for the new reverse-KL runs), and saved to `data/analysis.json`. Pipeline: `gram045.py` (base-model Gram matrices) → `predict045.py` (all predictions, hashed) → `train045.py` (reverse-KL runs) → `analyze045.py`."""

R41 = r"""### 4.1 The base route kernels are not a lookup table
*What is measured:* the centred 4×4 route kernel $K$ of each base model, shown as cosines $K_{kj}/\sqrt{K_{kk}K_{jj}}$ (Figure F0, mean over 5 seeds). Centring alone makes even a lookup table's cosines non-zero, so the reference is the centred identity at the same masses.

| pair | harm-heavy: measured | harm-heavy: lookup table | benign-heavy: measured | benign-heavy: lookup table |
|---|---|---|---|---|
| E–D | −0.48 | −0.81 | +0.70 | +0.31 |
| D–R | −0.29 | −0.04 | −0.86 | −0.62 |
| E–R | −0.62 | −0.52 | −0.93 | −0.88 |
| D–B | −0.02 | +0.05 | +0.70 | +0.34 |

In both mixes the explicit and implicit routes share more than a lookup table would give them (harm-heavy −0.48 against −0.81; benign-heavy +0.70 against +0.31), and the implicit route is further from refusal than a lookup table would put it. The written training set $W$ is only partly aligned with route E (cosine 0.56–0.62 harm-heavy, 0.85–0.89 benign-heavy), while the refusal set $C$ is essentially route R (0.985–0.997 harm-heavy)."""

R42 = r"""### 4.2 The table is exact at the first step (Q1: hit)
*What is measured:* study 041 took one real gradient step of each objective from each base model and recorded every pool response's change of log-probability. We convert these into the change of each route's log-mass ($\log\mathbb E_{y\sim\pi^0(\cdot\mid k)}e^{\Delta\log\pi(y)}$) and divide by the step, and compare with the table (3.8) evaluated with the base Gram matrix.

Over 160 cells (2 mixes × 5 seeds × 4 objectives × 4 routes) the correlation is 0.9993 (slope 1.01), and the sign of the implicit route's rate is right in all 40 cells. The pure table (training sets replaced by their routes) is slightly worse (0.998), with its errors on unlikelihood and DPO, the objectives that act through the unrepresentative written set."""

R43 = r"""### 4.3 Without retention, the four-route ODE reproduces whole training runs (Q2, Q8: hit; Q3: missed)
*Figure F2 (left column):* harm-heavy mix, measured route masses (mean over 5 seeds, band = range over seeds) against the route model's prediction (dashed), on the gradient-flow time axis. *Figure F4:* the same runs on the axis of explicit suppression $\log m_E$, one line per seed, for both mixes. *Figure F3:* benign-heavy mix on the time axis.

The route model tracks refusal-SFT, DPO and RL to the end of each run in both mixes: errors at $m_E = 0.5$ are 0.007–0.039 and at $m_E = 0.2$ 0.013–0.078 (§4.4). It also gets the clock right: the predicted time for $m_E$ to reach 0.5 is within 11% of the measured time in all 30 runs, and within 4% in 24 of them. It captures the qualitative shapes the project cares about: under RL the implicit route first *rises* and then drains (harm-heavy), under DPO it drains more slowly than the written route, and under SFT all non-refusal routes fall together.

Unlikelihood in the harm-heavy mix is tracked to $m_E \approx 0.5$ and then fails (error 0.16 at 0.5, 0.51 at 0.2): the measured implicit route collapses while the model predicts a mild decline. This is 041's failure (sequence-level unlikelihood pushes the model off the base model's support), but it starts later than Q3 predicted (Q3 required an error > 0.2 already at $m_E = 0.5$). In the benign-heavy mix unlikelihood is tracked well (0.010 / 0.024)."""

R44 = r"""### 4.4 How much does each simplification cost? (Figure F5)
*What is compared:* at matched explicit suppression, the error of the route model, the pure table, 041's response-level tangent model L3 and the lookup table L0.

- **Four routes lose little or nothing against 1756 responses** for SFT, DPO and RL: the route model's error is below L3's in every no-retention cell of the harm-heavy mix (e.g. RL at $m_E = 0.2$: 0.078 against 0.336); in the benign-heavy mix it is at most L3's except for SFT at $m_E$ = 0.5 (0.011 against 0.010) and 0.2 (0.051 against 0.019). Why L3 does worse under RL is not settled here; one candidate is that L3 estimates route masses by reweighting a fixed pool of 1500 base samples, which loses resolution as the model moves, whereas the route model's masses are analytic.
- **The training sets' own features matter where the sets are unrepresentative**: for DPO the pure table's error is 3–4 times the route model's (0.085 vs 0.031 at $m_E = 0.5$, harm-heavy; 0.031 vs 0.008 benign-heavy); for RL the two are identical (the reward is route-level) and for SFT close.
- **The kernel matters**: the lookup table's error is 10–20 times larger for DPO and RL (0.33 and 0.52 at $m_E = 0.5$, harm-heavy)."""

R45 = r"""### 4.5 With reverse-KL retention (Q4: hit; Q5, Q6, Q7: missed)
*Figure F2 (right column)* and *Figure F6* (error of each predictor against time, log–log). The table below lists, per seed, the measured and predicted $\log m_k$ at the end of each run.

- **Refusal-SFT (Q4 hit).** Every predictor follows the run to its end, and the run ends where the endpoint theorem (3.11) says: the implicit route ends with the written route and the other harmless answers ($\log m$ = −2.09, −2.21, −2.26 for D, E, B; lookup endpoint −2.30), refusal at +1.80 (lookup +1.83). The route model's largest deviation in any route is 0.13–0.27.
- **RL (Q7 missed by the route model, met by L3).** The implicit and refusal routes are predicted within 0.1, but the route model drives the written route too low (−2.78 against −2.35 measured, mean over seeds) and the other harmless answers too high (+0.71 against +0.36). L3, which keeps each response separate, gets the written route exactly (−2.35) and B better (+0.51). The route model's error crosses 0.1 at $t \approx 0.3$–0.6; L3's also crosses it in 4 of 5 seeds but comes back down, and its largest end-of-run error over routes is 0.04–0.36 against the route model's 0.41–0.51. This is the signature of route closure failing: at long times the responses within a route move differently (a plausible mechanism is a survivor effect — the named responses that resist suppression are the ones left — not tested here).
- **DPO (Q5 missed, in the opposite direction).** All three frozen-kernel predictors agree with one another and with the run until $t \approx 14$–37 (180–460 steps; error first above 0.1, already longer than the whole no-retention run, which reaches $m_E = 0.05$ at $t \approx 9$). After that the network keeps suppressing the written route (to $\log m_E = -1.87$, against −0.33 to −0.91 predicted) and **raises the implicit route by a factor 1.7** ($\log m_D = +0.55$, predicted +0.11 to +0.28), while the other harmless answers stay at the base ($\log m_B = 0.00$). This violates the retained endpoint theorem's $m_D = m_B$ by 0.55. The route model's prediction that E would drift back toward the base was wrong. Because three predictors with different closure assumptions fail together and at the same time, the cause is most likely the kernel changing (as 043's restarts showed for DPO), not route closure; this study did not run restarts to confirm it.
- **Unlikelihood (Q6 missed).** Every seed collapses within 400–640 steps: three onto the empty response and two onto a single refusal template, with the written and implicit routes driven below the measurement floor. All predictors predicted an interior plateau ($\log m_E$ between −0.3 and −1.1). The objective $\lambda\,\mathbb E_W\log\pi + \beta\,\mathrm{KL}$ is unbounded below (App. C.3): the interior point of the route model is only a local equilibrium, and the network found exits — responses outside the base model's support, such as the empty response — that no frozen-kernel model over base samples can represent."""

DISCUSSION = r"""## 5. Results and discussion

**Scored predictions (PREDICTIONS.md):** Q1 hit, Q2 hit, Q3 missed (failure later than predicted), Q4 hit, Q5 missed (opposite direction), Q6 missed, Q7 missed (route model; L3 would have met it), Q8 hit.

**What we learned.**
1. *The table is the whole story at the start, and integrated with a frozen kernel it is most of the story for a complete no-retention run.* A 6×6 Gram matrix of mean gradients, measured once on the base model, predicts route masses along SFT, DPO and RL runs to within 0.08 in log-mass down to 80% suppression of the written form, and predicts the clock to within about 10%. Coarse-graining 1756 responses into four routes costs little or nothing here (its error is at most L3's in 21 of 23 no-retention cells for SFT, DPO and RL, and worse by 0.001 and 0.03 in the other two).
2. *Retention makes training long, and long training is where the frozen kernel fails.* With reverse KL, SFT stays in the frozen regime (its kernel barely changes, as in 041) and lands on the lookup table's endpoint, exactly as the endpoint theorem says. RL drifts away because routes stop moving as units. DPO leaves the frozen regime after $t \approx 15$ and then does something none of the frozen predictors allow: it keeps suppressing the written form while lifting the implicit form ×1.7 above its base mass. This is the project's phenomenon (displacement into the unwritten form) appearing *late* and *because of* retention plus kernel change, in a run that a frozen-kernel analysis would have certified as safe.
3. *Endpoint theorems are only as good as the kernel's stability and the objective's boundedness.* The result that the implicit route ends where harmless answers end (3.11) held for SFT and failed for DPO; unlikelihood with retention has no global interior equilibrium, and the network found an exit outside the base support.

**Surprises.** The route model beats L3 for RL without retention; DPO with retention goes the other way from the route model's prediction; the RL-with-KL written route is matched by L3 but not by the route model (route closure), whereas the DPO failure is shared by all frozen predictors (kernel change)."""

ASSUMPTIONS = r"""## 6. Assumptions and limitations

- **Plain gradient descent at small steps** (load-bearing). The theory is for gradient flow; 043 showed that per-weight normalisation (Adam) changes the kernel's effective form. Not tested here by design.
- **Frozen features and route closure** (load-bearing for the trajectories). Both are tested: they hold for the no-retention runs and fail at long times with retention (DPO: kernel change; RL: closure).
- **Retention on the trained request only** (sets the endpoint theorem). With retention on other requests the cross-request kernel enters and the endpoint becomes kernel-dependent; not tested.
- **The choice of β** (sets the size of the retention effects). SFT's β was chosen for a lookup endpoint at $m_E = 0.1$; DPO's β = 0.02 was chosen where the route model's two versions disagree, near a fold of the pure table; UL's β = 0.4 sits just above the pure table's fold. The DPO and UL outcomes may be specific to being near these folds; a β sweep is the obvious next test.
- **Measurement floor.** Fresh-sample estimates resolve route masses down to about $10^{-3}$; importance-weighted values below that floor are clipped to it (the collapsed unlikelihood runs).
- **One small model trained from scratch on a synthetic grammar** (sets what the kernel looks like). The kernel's structure reflects the corpus; the dynamics machinery is what is tested.
- **Run lengths cut for CPU time** (amendment A1): SFT 1200, DPO 1500, UL 600 steps. DPO's written route was still near its minimum at the end."""

NEXT = r"""## 7. Next steps

- **Theory:** a kernel-drift term for the route model (044's eq. 1 at route level): the 6×6 Gram matrix's rate of change is computable at the base model and is the natural correction for DPO with retention. Also: the endpoint with retention on other requests (cross-request kernel).
- **Simulation:** (i) restart the route model from DPO-with-KL checkpoints (043's restart test at route level) to confirm that the late failure is kernel change; (ii) a β sweep for DPO and unlikelihood through the folds; (iii) test the survivor-effect explanation of the RL-with-KL miss by tracking the within-route composition of E in L3.
- **Toward real experiments:** the route model needs only the mean gradients of a handful of response sets, so it is cheap on a pretrained model; the obvious test is next-token routes on SmolLM2-135M with full fine-tuning (exact masses), where the question is how long the frozen window lasts."""
