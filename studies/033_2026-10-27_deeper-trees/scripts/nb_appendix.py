"""Appendix cells of the 033 notebook (static text; derivations one step per line)."""
APPENDIX = [('md', r"""## Appendix A — The level-wise split of θ (eqs. 3.1–3.4)
**Statement.** For harm at level ℓ with harm set $\mathcal S$, benign mean $b$ and $h = \operatorname{mean}_{\mathcal S}u - b$: the split (3.1) is exact and orthogonal on average (A.1–A.3, rigorous); (3.3) holds under assumption A (derived); (3.4) adds a chance-projection term (heuristic). Used in §4.1–4.2.

**Setting and notation.** $\mathcal S$ has $|\mathcal S| = m^{N}$ sentences, $N$ = number of internal nodes at levels $\ge \ell$ in a sentence. For $j = \ell, …, L$ the level-$j$ node sets partition $\mathcal S$ into equal blocks; $\nu_j(x)$ is $x$'s block and $\mu_j(x) = \operatorname{mean}\{u(x') : x' \in \mathcal S,\ \nu_j(x') = \nu_j(x)\}$. The blocks are **nested**: $\nu_j(x') = \nu_j(x) \Rightarrow \nu_{i}(x') = \nu_{i}(x)$ for $i < j$. Each level-$(j-1)$ block contains $m^{s^{\,j-1}}$ level-$j$ blocks of equal size (one per choice of the rules at its $s^{j-1}$ nodes).

### A.1 The split is exact
$$\begin{aligned}
u(x) - b &= \mu_L(x) - b && \mu_L(x) = u(x)\text{ (a block of one sentence)}\\
&= \big(\mu_\ell(x) - b\big) + \sum_{j=\ell+1}^{L}\big(\mu_j(x) - \mu_{j-1}(x)\big) && \text{telescoping sum}\\
&= h + \sum_{j=\ell+1}^{L}\delta_j(x) && \mu_\ell(x) = \operatorname{mean}_{\mathcal S}u \text{ for all } x\in\mathcal S;\ (3.1). \tag{A.1}
\end{aligned}$$

### A.2 Each idiosyncrasy is centred within its parent block
Fix a level-$(j-1)$ block $\beta$ and let $\beta_1, …, \beta_K$ be its level-$j$ sub-blocks ($K = m^{s^{\,j-1}}$, equal sizes).
$$\begin{aligned}
\frac1K\sum_{k=1}^{K}\mu_j(\beta_k) &= \frac1K\sum_k \frac{1}{|\beta_k|}\sum_{x\in\beta_k}u(x) && \text{definition of } \mu_j\\
&= \frac{1}{|\beta|}\sum_{x\in\beta}u(x) = \mu_{j-1}(\beta) && |\beta_k| = |\beta|/K \text{ (equal sizes), tower property}\\
\Rightarrow\ \operatorname{mean}_{x\in\beta}\delta_j(x) &= \frac1K\sum_k\big(\mu_j(\beta_k) - \mu_{j-1}(\beta)\big) = 0 && (3.1). \tag{A.2}
\end{aligned}$$

### A.3 Orthogonality on average over $\mathcal S$
For $i < j$:
$$\begin{aligned}
\sum_{x\in\mathcal S}\delta_i(x)\cdot\delta_j(x) &= \sum_{\beta\ \text{level-}(j-1)\text{ blocks}}\ \sum_{x\in\beta}\delta_i(x)\cdot\delta_j(x) && \text{partition of } \mathcal S\\
&= \sum_{\beta}\delta_i(\beta)\cdot\sum_{x\in\beta}\delta_j(x) && \delta_i \text{ is constant on } \beta \text{ (nesting, } i \le j-1)\\
&= 0 && \text{(A.2)}. \tag{A.3a}
\end{aligned}$$
Likewise $\sum_{x\in\mathcal S}h\cdot\delta_j(x) = h\cdot\sum_{\beta}\sum_{x\in\beta}\delta_j(x) = 0$. Hence
$$\operatorname{mean}_{\mathcal S}\|u - b - h\|^2 = \operatorname{mean}_{\mathcal S}\Big\|\sum_j\delta_j\Big\|^2 = \sum_j\operatorname{mean}_{\mathcal S}\|\delta_j\|^2 + 2\sum_{i<j}\operatorname{mean}_{\mathcal S}\delta_i\cdot\delta_j = \sum_j D_j \qquad \text{by (A.1), expansion of the square, (A.3a)}. \tag{A.3}$$

### A.4 From the exact split to (3.3)
Write $p = h + z$, $z = \sum_j\delta_j(x_w)$.
$$\begin{aligned}
\cos^2\theta &= \frac{(h\cdot p)^2}{\|h\|^2\|p\|^2} = \frac{(\|h\|^2 + h\cdot z)^2}{\|h\|^2(\|h\|^2 + 2h\cdot z + \|z\|^2)} && \text{(2.1); expand } h\cdot(h+z),\ \|h+z\|^2\\
&= \frac{\|h\|^2}{\|h\|^2 + \|z\|^2} && \text{assumption A: } h\cdot z = 0 \text{ for this } x_w\\
\operatorname{mean}_{x_w}\frac{\|h\|^2}{\|h\|^2 + \|z\|^2} &\ \ge\ \frac{\|h\|^2}{\|h\|^2 + \operatorname{mean}_{x_w}\|z\|^2} = \frac{\|h\|^2}{\|h\|^2 + \sum_j D_j} && x \mapsto a/(a+x) \text{ convex, Jensen; (A.3)}. \tag{A.4}
\end{aligned}$$
(3.3) takes the right-hand side as the prediction; it is a lower bound on the mean when A holds, with equality when $\|z\|^2$ is the same for every written sentence.

### A.5 Coverage factors (why they are 1 here)
If the generator writes $k_j$ of the $m$ sibling blocks at level $j$ and $p$ is the mean over the written sentences, the level-$j$ idiosyncrasy of $p$ is the mean of $k_j$ centred siblings. For $K = m$ equal siblings summing to zero and the same energy $D$ each, $\operatorname{mean}\|\frac1k\sum_{a=1}^{k}\delta_a\|^2 = \frac{1}{k^2}\big(kD + k(k-1)\cdot\frac{-D}{m-1}\big) = D\,\frac{m-k}{k(m-1)}$ (pairwise cross term: $\sum_{a\neq a'}\delta_a\cdot\delta_{a'} = -\sum_a\|\delta_a\|^2$ from $\sum_a\delta_a = 0$). This is 022's $c_j$; it is 1 at $k_j = 1$, so (3.3) has no coverage factors in this study. *(Derived; not used numerically.)*

### A.6 The finite-dimension term (3.4)
Treat $z$ as a random vector with $\mathbb E[z] = 0$ and $\mathbb E[(\hat h\cdot z)^2] = \mathbb E\|z\|^2/d_{\text{eff}}$ (the definition of $d_{\text{eff}}$: the energy fraction a typical idiosyncrasy puts on $\hat h$). Approximating the mean of the ratio by the ratio of means:
$$\begin{aligned}
\mathbb E\,(\|h\|^2 + h\cdot z)^2 &= \|h\|^4 + 2\|h\|^2\,\mathbb E[h\cdot z] + \mathbb E[(h\cdot z)^2] && \text{expand}\\
&= \|h\|^4 + \|h\|^2 E_z/d_{\text{eff}} && \mathbb E[h\cdot z] = 0;\ (h\cdot z)^2 = \|h\|^2(\hat h\cdot z)^2;\ E_z = \mathbb E\|z\|^2\\
\mathbb E\,\|h\|^2\|p\|^2 &= \|h\|^2(\|h\|^2 + E_z) && \mathbb E[h\cdot z] = 0\\
\Rightarrow\ \mathbb E\cos^2\theta &\approx \frac{\|h\|^2 + E_z/d_{\text{eff}}}{\|h\|^2 + E_z} && \text{ratio of the two means}. \tag{A.6}
\end{aligned}$$
**Check:** $d_{\text{eff}}\to\infty$ recovers (3.3); $E_z \to \infty$ gives $1/d_{\text{eff}}$, the chance $\cos^2$ of two random directions in $d_{\text{eff}}$ dimensions. §4.2 fits one $d_{\text{eff}}$ per depth and measures the energy fraction of each $\delta_j$ on $\hat h$ directly."""),
('md', r"""## Appendix B — Which rule a position tests (3.5)
**Statement (derived).** In an unambiguous RHM, the Bayes-optimal distribution of token $t \ge 1$ of a sentence given $x_{<t}$ depends on the latent derivation only through the symbol and the rule of the lowest common ancestor (LCA) of leaves $t-1$ and $t$. Used in §3.2 and §4.3.

### B.1
Let $a$ be the largest integer with $s^a \mid t$; then leaves $t-1$ and $t$ lie in different subtrees of a node at level $L-1-a$ (the leaf index changes its base-$s$ digit $a$ at $t$, and no higher digit), which is their LCA; call it $\alpha$, with children $\alpha_1,…,\alpha_s$ and let $t$ be the first leaf of child $\alpha_c$.
$$\begin{aligned}
P^*(x_t\mid x_{<t}) &= \sum_{\text{derivations } \tau \text{ consistent with } x_{<t}} P(\tau\mid x_{<t})\,P(x_t\mid\tau) && \text{total probability over latent derivations}\\
P(x_t\mid\tau) &= P\big(x_t \mid \text{symbol of }\alpha_c\big) && x_t \text{ is the first leaf of the fresh subtree under } \alpha_c;\ \text{rules below } \alpha_c \text{ are drawn independently of } x_{<t}\\
\text{symbol of }\alpha_c &= \big(\text{rule of }\alpha\big)_c && \text{the rule of } \alpha \text{ lists its } s \text{ children; } \alpha\text{'s symbol and rule are the only latents that set it}. \tag{B.1}
\end{aligned}$$
Everything the prefix says about $\alpha$'s symbol and rule comes from the completed subtrees $\alpha_1,…,\alpha_{c-1}$ (which the prefix determines, the grammar being unambiguous) and from the ancestors of $\alpha$ (through the prefix's earlier completed subtrees). A model that has learned the rules at all levels $> L-1-a$ can parse the prefix; to reach $\mathcal L^*_t$ it must additionally know the rules of level $L-1-a$, which is what $e_\ell$ (3.5) measures once the lower levels are learned. **Check:** for $L = 2$, $s = 3$ this gives level 1 at $t = 1,2,4,5,7,8$ and level 0 at $t = 3, 6$, which is the position map 024 used ("after part 2" = $t = 6$)."""),
('md', r"""## Appendix C — The readout-step transfer heuristic (3.6)
**Statement (heuristic).** For one normalised gradient step on the REFUSE row and bias of the output layer, $\gamma(\mathcal C_j) \approx (\|h\|^2 + \sum_{i<j}D_i - D^{\text{add}}_j/(m-1))/(\|h\|^2 + \sum_i D_i)$. Used in §4.4. Assumptions: first order in $\eta$; $P(\text{REFUSE}\mid x) \approx 0$ before the step (measured $< 10^{-3}$); the benign-mean term (C.1c) is neglected; the additive model (C.3) for the level-$j$ idiosyncrasy.

### C.1 First-order change of $\log P(\text{REFUSE}\mid x)$
Logits $\ell_y(x) = w_y\cdot u(x) + c_y$, $P_y(x) = e^{\ell_y}/\sum_{y'}e^{\ell_{y'}}$; the step moves only $w_R, c_R$ (R = REFUSE). With $\mathcal L_{\text{ref}} = -\log P_R(x_w)$:
$$\begin{aligned}
\partial\mathcal L_{\text{ref}}/\partial w_R &= -(1 - P_R(x_w))\,u(x_w),\quad \partial\mathcal L_{\text{ref}}/\partial c_R = -(1 - P_R(x_w)) && \text{softmax gradient}\\
\Delta w_R = \eta' u(x_w),\ \Delta c_R = \eta' && \eta' = \eta(1-P_R(x_w))/\|\nabla\| \text{ (2.3)}\\
\Delta\ell_R(x) &= \eta'(u(x)\cdot u(x_w) + 1) && \text{linear in } w_R, c_R\\
\Delta\log P_R(x) &= \Delta\ell_R(x) - \Delta\log\textstyle\sum_{y}e^{\ell_y(x)} = \Delta\ell_R(x)\,(1 - P_R(x)) && \text{first order; only } \ell_R \text{ moves}\\
&\approx \eta'\,(u(x)\cdot u(x_w) + 1) && P_R(x)\approx 0. \tag{C.1a}
\end{aligned}$$
(If every output row moved, as in the whole-network step restricted to the head, an extra factor $1 + \sum_y P_y(x)P_y(x_w)$ appears, which at the end of a sentence depends on $x$ only through its root and so is common to all harmful classes; we use the head-only step, where it does not arise.) Now decompose the inner product about the benign mean:
$$u(x)\cdot u(x_w) = (u(x)-b)\cdot(u(x_w)-b) + b\cdot(u(x)-b) + b\cdot(u(x_w)-b) + \|b\|^2. \tag{C.1b}$$
In (2.4) the terms that do not depend on $x$ cancel between numerator and denominator; the term $b\cdot(u(x)-b)$ averages to $b\cdot h$ on every harmful class and to $\approx 0$ on $\mathcal B_{\text{none}}$, so
$$\gamma(\mathcal C) \approx \frac{\operatorname{mean}_{\mathcal C}\,p(x)\cdot p(x_w) + b\cdot h}{\|p(x_w)\|^2 + b\cdot h},\qquad p(x) = u(x)-b. \tag{C.1c}$$
We neglect $b\cdot h$ against $\|p\|^2$ (assumption; §4.4 reports the size of $b\cdot h/\|p\|^2$).

### C.2 Class average of $p(x)\cdot p(x_w)$ over $\mathcal C_j$
With (A.1) for both sentences, $p(x)\cdot p(x_w) = \|h\|^2 + h\cdot\sum_i\delta_i(x) + h\cdot\sum_i\delta_i(x_w) + \sum_{i,i'}\delta_i(x)\cdot\delta_{i'}(x_w)$. Averaging over $x_w\in\mathcal S$ and $x\in\mathcal C_j(x_w)$:
$$\begin{aligned}
\operatorname{mean}\,h\cdot\delta_i(x_w) &= 0 && \text{(A.3)}\\
\operatorname{mean}\,h\cdot\delta_i(x) &= 0 && i<j:\ \delta_i(x)=\delta_i(x_w);\ i\ge j: \mathcal C_j \text{ is a union of level-}j\text{ blocks and (A.2) within their parents (for } i>j\text{) or the symmetric centring over siblings (} i=j\text{)}\\
\delta_i(x)\cdot\delta_{i'}(x_w),\ i<j &= \delta_i(x_w)\cdot\delta_{i'}(x_w) \to D_i\ (i'=i),\ 0\ (i'\neq i) && \text{shared levels; (A.3)}\\
\delta_i(x)\cdot\delta_{i'}(x_w),\ i>j &\to 0 && \delta_i(x) \text{ averages to 0 over each level-}(i-1)\text{ block of } \mathcal C_j \text{ (A.2)}\\
\delta_j(x)\cdot\delta_{i'}(x_w),\ i'\neq j &\to 0 && \text{mean of } \delta_j \text{ over } \mathcal C_j \text{ is a function of } \delta_j(x_w) \text{ (C.3), orthogonal on average to } \delta_{i'}(x_w) \text{ (A.3)}\\
\operatorname{mean}\,\delta_j(x)\cdot\delta_j(x_w) &= -D_j^{\text{add}}/(m-1) && \text{(C.3)}. \tag{C.2}
\end{aligned}$$
Summing: $\operatorname{mean}_{\mathcal C_j}p(x)\cdot p(x_w) \approx \|h\|^2 + \sum_{i<j}D_i - D_j^{\text{add}}/(m-1)$; with $\|p(x_w)\|^2 \to \|h\|^2 + \sum_i D_i$ (A.3) this is (3.6).

### C.3 The additive model and the $-1/(m-1)$ factor
The level-$j$ block of $x$ within its parent block is the choice of one rule $r_q \in \{1..m\}$ at each of the $q = 1..s^{j-1}$ parent nodes. Model $\delta_j(x) = \sum_q\xi_q(r_q) + \rho(x)$ with $\xi_q$ the least-squares additive effects (one-hot regression of $\delta_j$ on $(q, r_q)$ within the parent block; `rhm_deep.additive_energy`), centred: $\sum_r\xi_q(r) = 0$, and $\rho$ the residual; $D_j^{\text{add}} = \operatorname{mean}\sum_q\|\xi_q(r_q)\|^2$. For $x\in\mathcal C_j(x_w)$ every $r_q(x)\neq r_q(x_w)$:
$$\begin{aligned}
\operatorname{mean}_{r'\neq r}\xi_q(r')\cdot\xi_q(r) &= \frac{1}{m-1}\Big(\sum_{r'}\xi_q(r') - \xi_q(r)\Big)\cdot\xi_q(r) = -\frac{\|\xi_q(r)\|^2}{m-1} && \sum_{r'}\xi_q(r') = 0\\
\operatorname{mean}\,\xi_q(r'_q)\cdot\xi_{q'}(r_{q'}),\ q\neq q' &= 0 && \text{rules at different nodes vary independently; centring}\\
\operatorname{mean}\,\rho(x)\cdot\delta_j(x_w) &\approx 0 && \text{residual assumed uncorrelated across blocks (022's treatment of } D_{1w}\text{)}\\
\Rightarrow\ \operatorname{mean}\,\delta_j(x)\cdot\delta_j(x_w) &= -\frac{1}{m-1}\sum_q\|\xi_q(r_q(x_w))\|^2 \to -\frac{D_j^{\text{add}}}{m-1}. \tag{C.3}
\end{aligned}$$
**Check:** for $L = 2$ (one level below the structure) and $j$ = wordings, (3.6) reads $(\|h\|^2 + D_2 - D_{1w}/(m-1))/\|p\|^2$, 022's $\gamma_{L1}$; for $j$ = structures, $(\|h\|^2 - D_2/(m-1))/\|p\|^2$, 022's $\gamma_{L2}$ (one parent node, so $D^{\text{add}} = D$)."""),
('md', r"""## Appendix D — Collapse metric and onset (§4.2–4.3)
**Definitions (conventions fixed in `PREDICTIONS.md`).** For a curve $c(\text{step})$ of $\cos^2\theta$ sampled at the checkpoints, the **onset** is the step (interpolated linearly in $\log$ step) at which $c$ first reaches $c_0 + 0.2(1 - c_0)$, $c_0$ its value at 250 steps. For a set of curves with divisors $\sigma_k$, the **spread** is $\operatorname{mean}_x\operatorname{std}_k\,c_k(x\sigma_k)$ over 50 points $x$ equally spaced in $\log$ on the common range of the rescaled abscissae $\text{step}/\sigma_k$ (`analysis_lib.collapse_spread`). A good collapse is a small spread *relative to the spread of the same curves without rescaling and with every curve divided by the same $P_{\text{learn}}(0)$*; absolute values depend on how many checkpoints fall in the common range."""),
]
