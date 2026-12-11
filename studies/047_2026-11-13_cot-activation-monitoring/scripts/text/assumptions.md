## 19. Assumptions and limitations

- **Gaussian channel with a power price** (load-bearing for the price ζ, switch-off, χ and the $\ln(1/\varepsilon)$ clock). Stage C shows the clock does not carry over to a softmax channel.
- **Ridge bypass** (load-bearing for regimes U and US). A depth-limited forward pass is closer to a rank constraint, which would move content all at once.
- **Isotropic task and shared provenance** ($p_z = p$; sets effect sizes). The variant with $\theta_z = 10°$ shows the CoT monitor ahead of the output monitor when reasoning is more explicit than outputs.
- **Random codes are a symmetry** of the losses (§12). The $m = 8$ runs test implementation and optimiser selection, not code geometry. Sign descent breaks the symmetry, and there the geometry mattered (P12).
- **Spare capacity ε.** It sets the plateau under gradient descent only. The values used ($10^{-2}$–$10^{-6}$ in weight scale) are dials; real models have many alternative phrasings with non-negligible use.
- **Activation monitor definition** (input-side labels, pre-sampling state, nuisance $\sigma_u = 0.25$). This sets the levels of $\rho_a$ but not the robustness pattern.
- **Prototypical generators** ($a\cos\theta - \tau \gg \sigma$), inherited from v1; the effects weaken as evidence reaches the harm boundary.
- **Stage C's one-token model** is too coarse for harm accounting (§16).
- **Benign stand-in** throughout.
