## General 
- I think it would be very interesting to give the toy model a refusal option. see my note in Section 6 nitpicks. In this setting, would DPO and RL modify the toy model differently?
- I think in general maybe Figure 1 could be improved to help delineate all the different models and datasets? Like in Section 3.4, what is the reference dataset? That is just the helpful only model, no? In general, as I read, I had a hard time keeping all the datasets and sources straight in my head. 
- maybe it would be interesting to put the language model first in the paper narrative? Show figure 7, and show the reader that implicit harm can rise as safety pressure increases, and then introduce the toy model of it? I think the paper is fine as is, I am just spitballing. 

## Comments
- **Section 3.1** 
	- "Although this may seem abstract, it mirrors approaches of recent theoretical work on synthetic models of sequences (Patel et al., 2025;Cagnetta et al., 2024)." Im not sure I understand the connection from a linear model to the RHM model. I dont think theres a need to defend the linear model so heavily! I would perhaps take this sentence out.  
- **Section 3**
	- For the purposes of your paper I think the way you introduced the harmful half plane is great. I'll just mention again tho, I think there is more general way to introduce it as a superlevel set. For example: "suppose that $h({\bf y})\geq 0$ measures the harm of each output. Then, for some harm tolerance $\tau$, we define $\mathcal{H}_\tau = \{{\bf y} \mid h({\bf y})>\tau\}$ as the harmful region, containing all outputs that are too harmful to be tolerated. In this work, we suppose that $h({\bf y}) = {\bf h}^\top {\bf y}$ is the component of the output along a  harm axis, ${\bf h}$." This, to me, makes it more clear that harm might not be simply connected, for example. 
	- typo: "directions orthogonal to $pb$" needs a backslash
- **Figure 3** 
	- Perhaps this figure might benefit from a fourth panel: $\lambda$ vs $||W-T||$ and $\lambda$ vs fraction of harmful outputs remaining, superimposed. I would help the reader understand the natural range of $\lambda$. 
- **Section 3.4** 
	- the wording of the first paragraph is a bit confusing. There a lot of datasets and actors going on and I have a really hard time keeping it all clear in my head. 
- **Evaluating the Monitor**
	- I am not sure I fully understand the point of this subsection. It introduces the Cor(S,Z), which I dont think is ever used again, the appendix's short section introducing $\rho$ seems to improve upon what it is here in the main text. Perhaps simply say that performance can be described entirely by a single correlation statistic and cite the appendix?
- **Section 5**
	- I dont think you ever describe your transformer architecture or size. It it single layer, etc? Also, what was the monitor architecture? What is a linear classifier? 
	- Its quite interesting the two different mechanisms RL vs DPO add: one moves harmful outputs to benign, while the other moves them to refusal. Would it be interesting to add refusal to the toy model? For instance, an output dim could be added the indicates refusal and $y_{n+1}>r$ could be marked as an explicit refusal. 
	- Is there anyway to plot the output space of the transformer, maybe using the residual stream as a surrogate, or perhaps a sentence embedding model, and then color it by harm? This might help visually bridge this experiment even further with the toy model.
## Jargon
There a a few terms that I found confusing as labelled. 
- Helpful-only model. I think compliant-model, or unaligned model, would be better here?
- Graded vs filtered data confused me a little bit. are they the same or not? I would use filtered throughout, personally.  
- Actor also confused me. Perhaps say deployed model?
- Dashboard divergence was never defined. perhaps this is a commonplace term but it was new to me! Perhaps could be defined where first used?