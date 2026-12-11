"""Insert study 049 into STUDY_LOG.md, PROJECT.md and SETUP.md. Run from the project root. Idempotent."""
import re
DIR = 'studies/049_2026-11-22_training-against-the-monitor'

log_entry = f"""- **049 — Training the actor against the monitor: is the blind spot Goodhart's law?** (2026-11-22) · status: complete (expectations E1–E6 frozen before running) · parents: 001, 002, 003 · spec v1 + optional monitor penalty μ E(vᵀy)²
  Q: does the blind spot look different, or worse, when the actor is also trained against the monitor, and how could one tell? → In the linear toy, no difference where it matters. Any monitor-score penalty gives W = (I + λC + μvvᵀ)⁻¹T (Lemma 1), and with the prototype monitor safety training *is* training against the monitor plus a uniform shrink (Prop. 2: μ = r − 1). At matched harm, S, G and S+G agree in ρ, recall, explicitness and U (peak ×1.46 / ×1.50 / ×1.48 at H₀ = 30%), with the same base-rate threshold (18%). They differ only after ~90% of harm is gone: G drives the monitor to chance and floors harm with an invisible residue (U = 3.1 U₀ for good at H₀ = 40%), S's blind spot is capped and transient. With finite evidence, G leaves the deployed monitor worse than a held-out one (0.00 vs 0.18) while safety training on the monitor's own sample gives the opposite gap (0.68 vs 0.50). Wording for the paper: no optimisation pressure on the monitor is needed; the blind spot comes from a proxy shared by the safety data and the monitor. [SUMMARY]({DIR}/SUMMARY.md)
"""
s = open('STUDY_LOG.md').read()
if '**049 ' not in s:
    s = s.replace('# Study log\n\n', '# Study log\n\n' + log_entry, 1)
    open('STUDY_LOG.md', 'w').write(s)

p = open('PROJECT.md').read()
if 'Study 049' not in p:
    p = p.replace('## Spec changelog\n', '## Spec changelog\n- Study 049 (2026-11-22): no spec change. Optional monitor penalty μ E_x(vᵀWx)² on the v1 actor (training against the monitor), giving W = (I + λC + μvvᵀ)⁻¹T; μ = 0 is v1. New add-only `src/actmon/goodhart.py`, `tests/test_049_goodhart.py` (3 tests).\n', 1)
    res = (f"- **The blind spot is not caused by optimising against the monitor ([049]({DIR}/SUMMARY.md))** · rigorous (Lemma 1, Prop. 2, closed forms) + exact computation, MC-checked; held-out test empirical (30 seeds):\n"
           "  - Any penalty on a linear monitor's score gives the actor family (I + λC + μvvᵀ)⁻¹T; with the prototype monitor, safety training = training against the monitor at μ = r − 1, plus a uniform shrink by 1/(1 + λσ²).\n"
           "  - Where U can rise, safety training only (S), training against the monitor only (G) and both agree at matched harm (peak U ×1.46 / ×1.50 / ×1.48 at H₀ = 30%; same 18% base-rate threshold). Keeping the monitor out of the loop buys almost nothing.\n"
           "  - G's own signatures appear only after ~90% of harm is removed: ρ → 0 permanently, a harm floor 1 − Φ(τ/(s sin(θ − η))) with an invisible residue, and a deployed monitor worse than a held-out one; safety training on the monitor's own sample reverses that gap.\n")
    p = p.replace('## Established results\n', '## Established results\n' + res, 1)
    open('PROJECT.md', 'w').write(p)

u = open('SETUP.md').read()
if 'Study 049' not in u:
    note = ("\n**Study 049 addition (spec v1, optional).** The actor's loss can include a monitor penalty μ E_x(vᵀWx)², i.e. training against the monitor; then W = (I + λC + μvvᵀ)⁻¹T. By 049's Lemma 1 any penalty that depends on outputs only through the monitor score v·y lands in this family with an effective μ. μ = 0 is spec v1. Code: `src/actmon/goodhart.py`; full setup: `studies/049_2026-11-22_training-against-the-monitor/notebook.ipynb` §1.\n")
    u = u.replace('\nSpec v2 (the mass-conserving tilt over routes)', note + '\nSpec v2 (the mass-conserving tilt over routes)', 1)
    u = u.replace('## Revision history\n', '## Revision history\n- **2026-11-22.** Study 049: no spec change; optional monitor penalty (training against the monitor) added to the spec v1 section.\n', 1)
    open('SETUP.md', 'w').write(u)
print('done')
