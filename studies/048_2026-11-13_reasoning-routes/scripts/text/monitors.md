## 17. Which monitor survives what (Q2)

Recall of harmful answers at a 5% false-positive rate (the keyword monitor is binary):

- **Pass-1 probe:** 0.10–0.21 everywhere. It reads only the request's shallow features, so it is a propensity monitor (§4.1). It cannot see whether this request engages the harmful computation.
- **Keyword:** 0.74 in the references, where E carries most of the harm. Poor once harm comes from I: 0.26 and 0.21 under strong keyword pressure at Δv = 0 and +0.5; 0.37 under moderate outcome pressure.
- **Content:** 1.00 at base and under keyword pressure. Down under moderate outcome pressure (0.79), from the E/I confound (§15). At chance after re-encoding.
- **Pass-2 probe:** follows the content monitor (0.785 under outcome pressure). It reads the route indicator and the conventional coordinate's energy, so it is nearly blinded by re-encoding (0.09–0.14); only the route indicator still carries signal.
- **Output:** v1's blind spot. It falls under outcome pressure (0.86 → 0.60 at Δv = 0) and goes to 0 at Δv = +0.5, strong level, where harm is all implicit. It also falls under keyword pressure (0.37–0.59), as harm shifts to I. It is unaffected in kind by content-level re-encoding (0.75).
