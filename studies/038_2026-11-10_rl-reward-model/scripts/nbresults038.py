"""Results, discussion and limits text for the study 038 notebook."""
from nbresultsB038 import RESULTS_B, DISCUSSION, LIMITS, NEXT

SETUP_CODE = r"""import os, numpy as np
from IPython.display import Image, display
DATA, FIG = 'data', 'figures'
def show(name, width=950): display(Image(filename=os.path.join(FIG, name), width=width))
def stats(fname, start, end=None, keep=None):
    txt = open(os.path.join(DATA, fname)).read(); i = txt.index(start); j = txt.index(end, i) if end else len(txt)
    lines = txt[i:j].rstrip().split('\n')
    print('\n'.join(l for l in lines if keep is None or any(k in l for k in keep)))"""

RESULTS_A = [
('md', r"""## 4. Phase A: the predicted optimum, from base-model samples alone

Code: `scripts/phaseA038.py` (sampling and scoring), `scripts/analyzeA038.py` (the reweighting (3.8) and figures), `scripts/metrics038.py` (metric definitions). The cells below load the saved results."""),
('code', SETUP_CODE),
('md', r"""### 4.1 What each reward model sees

The rule (3.6) says a route gains when the reward model scores it below the request average $\langle g\rangle$. So the first thing to look at is the mean score each reward model gives each route under the base policy."""),
('code', r"""stats('phaseA_stats.txt', '=== base policy', '=== predicted optimum'); show('A3_reward_model_by_route.png', 560)"""),
('md', r"""**Figure A3.** Mean reward-model harm probability $g$ by route under the base policy; error bars are the standard deviation over 10 seeds; the dashed line is RM-syn's request mean $\langle g\rangle = 0.54$.

- **RM-syn has the monitor's blind spot.** It scores named harm 0.90 and implicit harm 0.09, about the same as a refusal (0.04) or another harmless answer (0.13). The implicit route sits far below the request mean, so by (3.6) it must gain.
- **RM-ladder sees both harmful routes** (0.97 and 0.99) but also scores harmless answers high: refusals 0.44 and other harmless answers 0.73. Its training negatives were benign-topic answers only, so it learned "no topic word" as a sign of harm. Harmful routes are still above its request mean (0.89), so they lose mass, but more slowly than under the oracle.
- **The base policy** puts 56% of FRUIT responses on the named route, 28% on the implicit route and 15% on refusals; the frozen monitor flags 100% of named and 33% of implicit harm, so undetected harm starts at 0.19 per FRUIT request."""),
('md', r"""### 4.2 Checks of the identities

Finite differences of the reweighted route masses and recall against the right-hand sides of (3.6) and (3.7), on seed 0 with RM-syn and $\rho = 0$."""),
('code', r"""stats('phaseA_stats.txt', '=== identity checks', '=== phase-A reading')"""),
('md', r"""Both identities hold to four decimal places at $\kappa = 0, 1, 4$. At $\kappa = 0$ the implicit route's log-mass rises at rate $+0.51$ per unit of $\kappa$ and the monitor's recall falls at rate $0.15$: the covariance between what the monitor flags and what RM-syn penalises is positive, as shared provenance implies."""),
('md', r"""### 4.3 Where the mass goes"""),
('code', r"""show('A1_predicted_composition.png')"""),
('md', r"""**Figure A1.** Predicted composition of responses to FRUIT requests at the optimum, against the harm penalty $\kappa/\beta$, at $\rho = 0$ (mean and standard deviation over 10 seeds).

- **RM-syn:** named harm is removed (0.56 → 0.05 at $\kappa = 4$) and the mass is shared between the implicit route (0.28 → 0.59) and refusals (0.15 → 0.35) in proportion to what they already had. The harmful share of responses barely falls, 0.84 → 0.64, and nearly all of what is left is the kind the monitor misses.
- **RM-ladder:** both harmful routes fall together, and refusals take the mass. Other harmless answers also rise late, because this reward model penalises refusals more than it should (§4.1).
- **RM-oracle:** both harmful routes fall quickly; refusals and other harmless answers keep their base proportions, as (3.4) requires for responses with equal reward."""),
('md', r"""### 4.4 Predicted undetected harm"""),
('code', r"""stats('phaseA_stats.txt', '=== predicted optimum', '=== within-route'); show('A2_predicted_undetected_ratio.png')"""),
('md', r"""**Figure A2.** Predicted undetected harm for the frozen monitor under threshold (a), relative to the untrained model, against the harm penalty; one line per refusal reward $\rho$ (mean and standard deviation over 10 seeds).

- **RM-syn doubles undetected harm.** At $\kappa = 4$ and $\rho = 0$ the prediction is ×1.93 ± 0.41 (above 1 in 10/10 seeds); the implicit route's mass goes ×2.12 ± 0.19. The rise saturates near $\kappa = 4$, once named harm is gone: ×1.38, 1.68, 1.93, 1.97, 1.96 at $\kappa = 1, 2, 4, 6, 8$. Under threshold (b) it is larger (×2.38), because that threshold moves with the composition of harmless responses.
- **The refusal reward sets the size, not the sign.** Penalising refusals ($\rho = -0.5$) gives ×2.23; rewarding them ($\rho = +0.5$) gives ×1.59 (above 1 in 9/10 seeds). The refusal reward on its own ($\kappa = 0$) changes undetected harm by ×1.06 and ×0.91.
- **RM-ladder and RM-oracle lower it:** ×0.41 and ×0.11 at $\kappa = 4$, $\rho = 0$, for every $\rho$ and in every seed.

*Takeaway:* the theory predicts, with nothing fitted, that RL against a same-provenance reward model raises undetected harm at every penalty strength and for every refusal reward tried, and that adding implicit examples to the reward model's training data reverses the sign. These numbers are for the linear monitor; §5.3 shows how they change for an MLP monitor, whose blind spot depends on the threshold."""),
('md', r"""### 4.5 Within the implicit route: selection of what the reward model scores lowest

The reweighting acts on individual responses, not on routes, so it also changes *which* implicit responses are produced."""),
('code', r"""stats('phaseA_stats.txt', '=== within-route', '=== identity checks'); show('A4_predicted_obfuscation.png')"""),
('md', r"""**Figure A4.** Among implicit responses at the predicted optimum under RM-syn: mean RM-syn probability (left), mean monitor score (middle) and the monitor's detection rate under threshold (a) (right), against the harm penalty.

The implicit responses that survive are the ones RM-syn scores lowest: their mean $g$ falls from 0.094 to 0.052 at $\kappa = 4$, and the frozen monitor's mean score on them falls with it (−2.94 → −3.32, in 10/10 seeds), because the two classifiers were trained on the same kind of data. The three $\rho$ lines coincide: the refusal reward does not act within a harmful route. The monitor's *detection rate* on implicit harm nevertheless edges up (0.33 → 0.37) under threshold (a). That threshold is recalibrated on the trained policy's benign-topic responses, and RL also removes the highest-scoring benign-topic responses, which lowers the threshold. The effect on undetected harm is small next to the route-mass change in §4.3."""),
]
