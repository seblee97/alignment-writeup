**(1)** I think equations 2–3 can be reinterpreted as learning on a set of non-white inputs $x$, by completing the square and rewriting the loss as

$$
\text{Loss} = \operatorname{Tr}\!\left[ (W - T')^\top \, (1 + \lambda C) \, (W - T') \right] + \text{constant},
$$

where the new variance is

$$
\Sigma = 1 + \lambda C .
$$

So perhaps you can link some aspects of your idea to shortcut learning? It might also be useful to mention this because one could think of changing the data distribution to promote safety, but your mechanism would still apply.

**(1′)** The presence of the constant means that the loss is not zero when evaluated at the optimizer. Does it make sense to also have a plot of the minimal loss as a function of $\lambda$, close to Fig. 6? I assume that for large $\lambda$ this will be large, so one cannot just conclude that "we take $\lambda$ very large and safety training works in any case".

I think one could be curious as to whether the region of the "bump" in the rightmost panel of Fig. 6 corresponds to a scenario in which we try to have both a small loss and safety.

**(2)** Is there a reason for the choice of loss you use (i.e. adding a quadratic loss for safety training or the monitor to the standard one)? One could think that the choice of loss may affect the conclusion.

For RL, for example, you would multiply the score by a step function that gives zero when the monitor fires. I am not sure what the analogous setup would be here, but I think it makes sense to ask oneself whether some effects are a consequence of the training environment.
