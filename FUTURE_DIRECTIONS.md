# Future directions scratchpad

*Started 2026-11-11 · Ideas, not results. One or two bullets each, with a link to the fuller discussion.*

## 1. Tie forms together for safety training only (2026-11-11, untested)

- Reshape the kernel so explicit and implicit forms of a harm share gradient features, but only in the weights safety training updates (a dedicated adapter or layer subset). Capability training uses the other weights and stays form-selective.
- The sign of the objective ("don't" versus "do") gives no usable asymmetry. Which weights are trained does, and so does meaning-level versus form-level: only form-level capability training is hurt by tied forms.
- Discussion: [theory chat, 2026-11-10/11](https://claude.ai/code/session_0117bAbc6wHTS5V4Z2vp6evE)
