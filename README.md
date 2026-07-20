# Determining the set of significant genes in mice uveitis models using the Generalized Permutation Framework
This repository contains a machine learning approach to determining the most significant genes for biological events, especially in cases when covariates far outnumber sample size. The method was applied *in silico* to predicting the most significant genes for stages of primed mycobacterial uveitis (PMU) in mice models.

**[Official abstract](https://iovs.arvojournals.org/article.aspx?articleid=2813062)**

## Existing concerns
When there are far more covariates than number of samples, the curse of dimensionality presents itself, the phenomenon in which model effectiveness deteriorates due to high dimensional data. Classification models can be used in high dimensional data, however they do not provide reliable confidence intervals, calling for the need of statistical approaches to validating feature importance.

Common approaches include [Model-X Knockoffs for High-dimensional Controlled Variable Selection](https://arxiv.org/abs/1610.02351), however this Knockoff approach relies on knowing the distribution of the covariates, which is an extreme assumption.

## [The Generalized Permutation Framework](https://arxiv.org/abs/2105.13952)
The Generalized Permutation Framework (GPF) overcomes the existing concerns by determining confidence intervals using the permutation plug-in distribution. Summarized, GPF is a statistical method to construct the null distribution by randomly permuting covariates so as to break relationships between covariates and labels. If genes were truly predictive and significant, the null distribution would be rejected. An additional advantage to GPF is that any model can be bootstrapped.

## Experimental set-up
1. Classification model was run to predict the different stages of uveitis and provide baseline genes.
2. The top N genes from the baseline classification model were each permuted R times, and the difference in predictive accuracy was computed for each permutation (see figure below).
3. Genes were organized by highest difference in predictive accuracy, where significant genes are those where their permutation plug-in distribution does not contain zero.
<img width="673" height="489" alt="image" src="https://github.com/user-attachments/assets/2b1868a3-22f9-430f-86aa-9059d594a68e" />



## Biological background
Uveitis is an eye disease characterized by episodes of acute inflammation of the uvea, termed a "flare". The causes for uveitis are not always known, yet it starts immediately with symptoms (redness, light sensitivity, blurry vision) lasting for weeks. If not treated, uveitis can damage eye tissue, possibly leading to permanent vision loss.

Through the PMU mouse model, methodologies for determining significant genes in biological events can be validated, and applied to other biological events/conditions outside of just mouse models.
