## 3. Results

Data: `scripts/run050.py` (grids, thresholds, onset, about 3 minutes on 2 cores) and `scripts/slope_check.py` (initial slopes of all curves) write `data/`. Figures: `scripts/figs050.py`. The cell below reloads the stored results and recomputes the key checks live.

### 3.1 Undetected harm: two shapes, one boundary
Every one of the 7616 curves of $U(\lambda)$ is either a monotone fall (3679 curves) or a single hump (3937), at $10^{-9}$ relative resolution. No curve has a second maximum, a late rise, or a rise followed by a plateau. The initial slope of $\ln U$ was negative in exactly the falling curves and positive in exactly the hump curves (smallest $|s|$ on the grids: 0.007), so the sign of the initial slope is the exact phase boundary on these grids. Below it, $\max_\lambda U/U_0 = 1$ exactly: **there is no hidden rise on low-harm traffic.** *Status: exact computation on the grids; not proven in general.*

28 curves (θ = 1°, $H_0 \le 0.8\%$) have $U_0 < 10^{-300}$. The original run left 20 such curves unclassified; the log-space quadrature here classifies them (all monotone falls).

At the defaults the threshold is $H_0^* = 16.698\%$ (F1a).
