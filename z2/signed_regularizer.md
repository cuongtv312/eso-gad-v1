# The signed operator as a regularizer of BWGNN: theory and test

Dec 2, 2026 · branch `Z2` · asked for by the author: use the signed operator built from edge heterophily as a regularization mechanism, with a clean theory and supporting results; test on Questions and Tolokers · status: eight statements with proofs and CPU checks; runs on Questions, Tolokers and, as a held-out test, Reddit and YelpChi done (10 splits, three reruns): **the heterophily scores are not a better regularizer than uninformed ones, and the loss landscape is not smoother**; a generic consistency loss helps on Questions and Reddit, is neutral on YelpChi and hurts on Tolokers, the order R6 predicts · code: `wsdm-2026/BWGNN_codebase/run_signed_regularizer.py` (`--check theory`: 7 of 7 on CPU) · notation, Z1–Z6: `z2_theory.md`; L1–L5: `lp_warmup.md`

## The idea, stated so that it can fail

BWGNN stays the prediction model: every regularized model is scored with the unsigned operator. The heterophily scores $q_{uv}\in[0,1]$ (warm-up + label propagation, XOR rule) enter the training loss only, in one of two ways:

- **Random strength.** Each epoch draws $\eta\sim U(0,1)$ and trains through $W(\eta)=1-2\eta q$.
- **Consistency.** The loss is $\tfrac12(\mathrm{CE}_{\text{unsigned}}+\mathrm{CE}_{\text{view}})+\lambda\cdot$ symmetric KL between the two predictions, over all nodes, the view being the signed operator at a random $\eta$.

The claim to test is not "regularization helps" but "the heterophily scores make a better regularizer than an uninformed one". The controls are therefore the same scheme with the scores given to other nodes (permuted), with a DropEdge graph as the view, and BWGNN with every edge shrunk by the mean score.

## Setting

Self-loop of weight 1 at every node, $q_{uu}=0$. $W(\eta)=1-2\eta q$ on the edges, $D_u(\eta)=\sum_v|W_{uv}(\eta)|$, $P(\eta)=D(\eta)^{-1}W(\eta)$ and $S(\eta)=D(\eta)^{-1/2}W(\eta)D(\eta)^{-1/2}$, $L(\eta)=I-S(\eta)$ (the model's operator; $P$ and $S$ are similar matrices while $W\ge0$). $P=P(0)$, and for a function on the closed neighbourhood of $u$

$$\mathbb E_u[f]=\sum_vP_{uv}f(v),\qquad\rho_u=\mathbb E_u[q_{u\cdot}],\qquad\mathrm{Cov}_u(q,g)=\mathbb E_u[q_{u\cdot}\,g]-\rho_u\,\mathbb E_u[g].$$

$\rho_u$ is the mean score of the edges at $u$, the self-loop counted with score 0.

## Statements

**R1 (which way the operator moves).** While all weights are non-negative ($2\eta\max q\le1$),

$$\frac{d}{d\eta}P(\eta)\Big|_{0}=2\,P\circ(\rho_u-q_{uv}),\qquad\frac{d}{d\eta}S(\eta)\Big|_{0}=S\circ(\rho_u+\rho_v-2q_{uv}),$$

the rows of the first sum to zero, and the self-loop gains $2\rho_u$ in both.

*Proof.* $D_u(\eta)=D_u(1-2\eta\rho_u)$, so $P_{uv}(\eta)=P_{uv}(1-2\eta q_{uv})/(1-2\eta\rho_u)$ and $S_{uv}(\eta)=S_{uv}(1-2\eta q_{uv})/\sqrt{(1-2\eta\rho_u)(1-2\eta\rho_v)}$. Differentiate at 0; $\sum_vP_{uv}(\rho_u-q_{uv})=0$. ∎

An edge loses weight exactly when its score is above the mean score at its node. For constant scores $q\equiv c$ one has $\rho_u=c(1-1/D_u)$: every edge changes by the factor $-2c/D_u$ and the self-loop gains the rest. **Shrinking all edges alike is absorbed by the normalization up to a term of order $1/\text{degree}$.**

**R2 (exact one-hop identity).** For every signal $g$ and every $\eta$ in the non-negative regime,

$$\bigl(P(\eta)g\bigr)_u-\bigl(Pg\bigr)_u=-\,\frac{2\eta}{1-2\eta\rho_u}\;\mathrm{Cov}_u(q,g),$$

and for any $\eta$ (signs included) $\bigl(P(\eta)g\bigr)_u=\bigl(\mathbb E_u[g]-2\eta\,\mathbb E_u[qg]\bigr)/\mathbb E_u|1-2\eta q|$.

*Proof.* $\sum_vP_{uv}(1-2\eta q_{uv})g_v/(1-2\eta\rho_u)-\mathbb E_u[g]=-2\eta(\mathbb E_u[qg]-\rho_u\mathbb E_u[g])/(1-2\eta\rho_u)$. ∎

Moving along $\eta$ changes what a node receives by the covariance, over its own neighbourhood, between how heterophilic an edge is believed to be and the message that edge carries.

**R3 (random strength is a penalty; consistency is its label-free form).** Let $z_u(\eta)$ be the logits under $L(\eta)$, $p_u$ the predicted distribution, $H_u=\mathrm{diag}(p_u)-p_up_u^\top$ and $\dot z_u=dz_u/d\eta$.

(a) For $\eta$ random with mean $\bar\eta$ and variance $\sigma^2$, $\ \mathbb E\,\mathrm{CE}_u(\eta)=\mathrm{CE}_u(\bar\eta)+\tfrac{\sigma^2}{2}\bigl[\dot z_u^\top H_u\dot z_u+(p_u-y_u)^\top\ddot z_u\bigr]+O(\mathbb E|\eta-\bar\eta|^3)$. The first bracket term is non-negative: the squared sensitivity of the logits to $\eta$ in the Fisher metric. The second has mean zero where the model is calibrated. The sum runs over the **labeled** nodes.

(b) $\tfrac12\bigl[\mathrm{KL}(p_u(0)\,\|\,p_u(\eta))+\mathrm{KL}(p_u(\eta)\,\|\,p_u(0))\bigr]=\tfrac{\eta^2}{2}\,\dot z_u^\top H_u\dot z_u+O(\eta^3)$. The consistency loss is the same quadratic form, averaged over **all** nodes, and needs no label.

(c) In the one-hop logistic model $z_u=\beta\,(P(\eta)g)_u$, by R2, $\dot z_u=-2\beta\,\mathrm{Cov}_u(q,g)$ and the penalty at $u$ is $4\beta^2p_u(1-p_u)\,\mathrm{Cov}_u(q,g)^2$.

*Proof.* (a) Second-order expansion of the cross-entropy in $\eta$; $\nabla_z\mathrm{CE}=p-y$, $\nabla_z^2\mathrm{CE}=H$ (the argument of Bishop, 1995, with the noise on the operator). (b) The Hessian of the KL divergence between softmax distributions in the logits is $H$. (c) R2. ∎

**R4 (targeted against generic).**

(a) $\mathrm{Cov}_u(q,g)^2\le\mathrm{Var}_u(q)\,\mathrm{Var}_u(g)$, with equality only when $g$ is an affine function of the scores on the neighbourhood of $u$. The penalty constrains one pattern of messages per node, the one that follows the scores, and leaves the other $d_u-1$ free.

(b) DropEdge at rate $p$ with renormalization gives $\mathrm{Var}\bigl[(\tilde Pg)_u\bigr]=\frac{p}{1-p}\,\frac{\mathrm{Var}_u(g)}{d_u}\,(1+O(1/d_u))$: it penalizes every variation of the messages inside a neighbourhood. It is the smoothness prior.

So the heterophily-directed penalty is the restriction of the DropEdge penalty to one direction per node. It is the weaker constraint, and it differs from DropEdge only where the messages vary inside a neighbourhood in a way that is unrelated to the scores.

**R5 (scores from node beliefs regularize through node quantities: Z2 again).** For XOR scores $q_{uv}=a_u+a_v-2a_ua_v$,

$$\mathrm{Cov}_u(q,g)=(1-2a_u)\,\mathrm{Cov}_u(a,g)+P_{uu}\,2a_u(1-a_u)\bigl((Pg)_u-g_u\bigr).$$

*Proof.* Off the diagonal $q_{uv}=a_u+(1-2a_u)a_v$, an affine function of the neighbour's belief; the self-loop has score 0 where the XOR rule would give $2a_u(1-a_u)$, which adds the second term. ∎

The penalty at $u$ is the squared covariance between its neighbours' **beliefs** and their messages, scaled by the confidence $(1-2a_u)^2$ of its own belief, plus an ego term of relative size $1/D_u$. Nothing in it is specific to a pair. Where the beliefs are constant on a neighbourhood only the ego term is left, which is the uniform shrink of R1.

**R6 (what the neighbourhood is worth: when invariance is free).** Two balanced classes, an ego feature $e_u=m\,y_u+\varepsilon_u$ with $\varepsilon\sim N(0,1)$, $d$ neighbours whose classes are independent with $\Pr(y_v=y_u)=(1+r)/2$. The error of the best rule on the ego feature is $\Phi(-m)$; with the mean of the neighbours' ego features added it is, for large $d$,

$$\Phi\!\Bigl(-m\sqrt{1+\tfrac{r^2d}{1+m^2(1-r^2)}}\Bigr).$$

*Proof.* Given $y_u$ the neighbourhood mean has expectation $rm\,y_u$ and variance $(1+m^2(1-r^2))/d$ and is independent of $\varepsilon_u$; add the squared signal-to-noise ratios of the two coordinates. ∎

What a model can lose by being made invariant to the neighbourhood's class composition is governed by $r^2d$. **A penalty on that dependence is free when $r\sqrt d\ll1$ and costly when $r\sqrt d\gg1$**, the same quantity as in L1 and Z3. With the audit's values: Questions 0.05, Reddit 0.1, YelpChi 0.7, Tolokers 0.9, Amazon 1.8, Weibo 7.1.

**R7 (a balanced signature does not contract).** On a connected graph $\lambda_{\min}(L_W)=0$ exactly when the signature is balanced, and then the low-pass channel $(I-L_W/2)^k$ has norm one for every $k$, as BWGNN's has. An unbalanced signature has $\lambda_{\min}>0$ and contracts every direction at rate $(1-\lambda_{\min}/2)^k$. Scores from node beliefs give a balanced signature at $\eta=1$ (Z2), so they cannot regularize by spectral shrinkage; only a signature with pair-specific content can. (Harary, 1953; the signed-Laplacian literature. Stated here for its consequence.)

**R8 (containment).** Every regularized model predicts with the unsigned operator, so its hypothesis class is BWGNN's, and with $\lambda=0$ or a degenerate $\eta$ distribution the training is BWGNN's. Checked: the training loop reproduces `main_gadbench`'s BWGNN to the last digit.

## Checks (CPU, `--check theory`)

R1 to $2\cdot10^{-11}$ by finite differences; R2 to $3\cdot10^{-16}$ at $\eta=0.1,0.3,0.5$ and in the signed form at $\eta=1$; R3: the KL divergence equals 1.04 times the quadratic form at $\eta=0.02$; R4: the inequality at every node, and the simulated DropEdge variance is 1.05 times the formula; R5 to $10^{-16}$; R6: simulated errors within 0.01 of the formula at $r\sqrt d$ from 0.35 to 5.7 (for example 0.160 → 0.151 at $r\sqrt d=0.35$, 0.160 → 0.033 at 2.1); R7: $\lambda_{\min}=-2\cdot10^{-15}$ for a balanced signature, 0.293 with 20% of the edges flipped.

## Predictions, written before the run

1. **Uniform shrink equals BWGNN on Tolokers** (mean degree 88) and can differ on Questions (mean degree 6), by R1.
2. **If a regularizer helps, it helps on Questions more than on Tolokers** ($r\sqrt d$ = 0.05 against 0.9), by R6.
3. **The content of the scores matters little on both graphs.** By R5 the penalty acts through the neighbours' beliefs, which are weak here (node AUROC 0.62 to 0.65). Real and permuted scores should be close, and the DropEdge view should do about as well.
4. **The mechanism is visible**: models trained with a random $\eta$ or the consistency loss are less sensitive to the signed operator than BWGNN (R3).
5. No prediction for the sharpness: none of the statements is about the loss landscape in the weights.

Prediction 3 says the test is likely to come out against the claim that heterophily scores make a better regularizer. It is stated here so that the result cannot be read either way afterwards.

## Results (Dec 2)

`run_signed_regularizer.py --datasets questions,tolokers`, 10 shipped splits, three reruns as separate processes averaged per split, paired Wilcoxon over the splits. The training loop reproduces `main_gadbench`'s BWGNN to $5\cdot10^{-6}$. Output: `output/z2/signed_regularizer/`. 10 minutes, 0.17 GPU-hours, peak under 1 GB.

### Detection: difference to BWGNN (wins / losses of 10 splits, p)

| Method | Questions AUPRC | Questions AUROC | Tolokers AUPRC | Tolokers AUROC |
| --- | --- | --- | --- | --- |
| BWGNN | 6.96 | 62.11 | 38.66 | 70.50 |
| warm-up + LP, learned $\eta$ (the operator itself) | +0.62 (8 / 2, 0.049) | +0.24 (7 / 3, 0.32) | −0.21 (5 / 5, 0.92) | −0.34 (5 / 5, 0.70) |
| uniform shrink | +0.11 (8 / 2, 0.32) | +0.07 (5 / 5, 1.00) | −0.84 (4 / 6, 0.19) | −0.69 (4 / 6, 0.28) |
| DropEdge | +0.25 (5 / 5, 0.85) | −0.94 (4 / 6, 0.49) | −0.47 (3 / 7, 0.28) | −0.35 (4 / 6, 0.49) |
| **random $\eta$, LP scores (primary)** | **−0.04 (5 / 5, 0.77)** | +0.02 (4 / 6, 1.00) | **−0.91 (1 / 9, 0.020)** | −1.01 (1 / 9, 0.020) |
| random $\eta$, permuted scores | +0.42 (8 / 2, 0.13) | +0.27 (5 / 5, 0.63) | −1.14 (1 / 9, 0.014) | −0.98 (1 / 9, 0.004) |
| consistency $\lambda=1$, LP scores | +0.40 (9 / 1, 0.049) | +0.51 (6 / 4, 0.28) | −0.62 (4 / 6, 0.13) | −0.42 (3 / 7, 0.064) |
| consistency $\lambda=1$, permuted scores | +0.51 (9 / 1, 0.020) | +0.10 (7 / 3, 0.49) | −0.98 (3 / 7, 0.037) | −0.41 (3 / 7, 0.19) |
| consistency $\lambda=1$, DropEdge view | +0.32 (7 / 3, 0.49) | +0.52 (5 / 5, 0.77) | −0.70 (3 / 7, 0.16) | −0.63 (4 / 6, 0.23) |
| consistency $\lambda=10$, LP scores | +0.74 (8 / 2, 0.027) | +0.92 (7 / 3, 0.13) | −1.67 (1 / 9, 0.004) | −1.25 (0 / 10, 0.002) |
| consistency $\lambda=10$, permuted scores | +0.61 (9 / 1, 0.049) | +0.84 (8 / 2, 0.037) | −0.94 (2 / 8, 0.014) | −0.34 (3 / 7, 0.43) |
| consistency $\lambda=10$, DropEdge view | +0.58 (6 / 4, 0.38) | +0.36 (5 / 5, 0.77) | −0.38 (3 / 7, 0.63) | −0.00 (5 / 5, 1.00) |

### Does the content of the scores matter? (AUPRC, real scores minus the control)

| Comparison | Questions | Tolokers |
| --- | --- | --- |
| random $\eta$: LP minus permuted | −0.46 (3 / 7, 0.105) | +0.23 (6 / 4, 0.77) |
| random $\eta$: LP minus DropEdge | −0.29 (3 / 7, 0.13) | −0.44 (2 / 8, 0.105) |
| random $\eta$: LP minus uniform shrink | −0.15 (2 / 8, 0.13) | −0.08 (3 / 7, 0.56) |
| consistency $\lambda=1$: LP minus permuted | −0.11 (5 / 5, 0.92) | +0.36 (5 / 5, 0.56) |
| consistency $\lambda=1$: LP minus DropEdge view | +0.08 (5 / 5, 1.00) | +0.08 (7 / 3, 0.49) |
| consistency $\lambda=10$: LP minus permuted | +0.13 (5 / 5, 0.92) | −0.74 (2 / 8, 0.049) |
| consistency $\lambda=10$: LP minus DropEdge view | +0.16 (5 / 5, 0.85) | −1.30 (2 / 8, 0.084) |

### The selected models, all read under the unsigned operator

| Method | Questions: epoch, CE val − CE train, sharpness, sensitivity to the signed operator | Tolokers: the same |
| --- | --- | --- |
| BWGNN | 7.8, 0.742, 0.009, 4.2e-3 | 12.7, 0.185, 0.065, 4.1e-3 |
| uniform shrink | 6.3, 0.585, 0.007, 2.4e-3 | 24.5, 0.771, 0.405, 5.6e-3 |
| DropEdge | 9.7, 0.986, 0.004, 2.0e-3 | 14.0, 0.179, 0.038, 3.2e-3 |
| random $\eta$, LP scores | 11.8, 0.879, 0.004, 3.2e-3 | 17.8, 0.406, 0.173, 3.8e-3 |
| consistency $\lambda=1$, LP scores | 6.9, 0.609, 0.010, 2.6e-3 | 16.2, 0.405, 0.095, 2.8e-3 |
| consistency $\lambda=10$, LP scores | 7.0, 0.560, 0.008, 1.1e-3 | 22.7, 0.804, 0.159, 1.1e-3 |
| consistency $\lambda=10$, permuted scores | 6.8, 0.521, 0.010, 1.1e-3 | 17.0, 0.499, 0.072, 1.0e-3 |
| consistency $\lambda=10$, DropEdge view | 6.2, 0.380, 0.008, 2.5e-4 | 12.6, 0.120, 0.030, 9.2e-4 |

Sharpness is the rise of the training cross-entropy under multiplicative Gaussian weight noise ($\sigma=0.5$, 10 draws); sensitivity is the mean squared change of the anomaly probability on the test nodes between $\eta=0$ and $\eta=1$ with the LP scores.

### Predictions against outcomes

| Prediction | Outcome |
| --- | --- |
| 1. Uniform shrink equals BWGNN on Tolokers and can differ on Questions | **Not supported.** Questions +0.11, Tolokers −0.84 (neither significant; the reruns on Tolokers are 0.67 apart). On Tolokers the selected epoch moves from 12.7 to 24.5, so the shrink does change the training. The degree is 30 at the median, not 88: the mean degree was the wrong number to use |
| 2. If a regularizer helps, more on Questions than on Tolokers | **Supported.** All six consistency rows are positive on Questions (+0.32 to +0.74 AUPRC, four of them with p below 0.05) and all six negative on Tolokers (−0.38 to −1.67) |
| 3. The content of the scores matters little | **Supported.** On Questions real minus permuted is −0.46, −0.11, +0.13 and real minus the DropEdge view +0.08, +0.16, none significant. On Tolokers the real scores are, if anything, worse at $\lambda=10$ (−0.74 against permuted, p = 0.049; −1.30 against the DropEdge view) |
| 4. The mechanism is visible | **Supported.** Sensitivity to the signed operator falls from 4.2e-3 to 3.2e-3 (random $\eta$), 2.6e-3 ($\lambda=1$) and 1.1e-3 ($\lambda=10$) on Questions, and likewise on Tolokers. Permuted scores lower it as much as the real ones (1.1e-3 against 1.1e-3; 1.0e-3 against 1.1e-3), which is R5 at work: the penalty is not specific to the score pattern |
| 5. No prediction for the sharpness | The signed-view rows are **not flatter**: equal to BWGNN on Questions (0.004 to 0.011 against 0.009) and sharper on Tolokers (0.095 to 0.236 against 0.065). Only the DropEdge rows are flatter (0.030 to 0.038 on Tolokers) |

### Findings

1. **The primary comparison is negative.** Training through the signed operator at a random $\eta$ with the LP scores is −0.04 against BWGNN on Questions and −0.91 on Tolokers (1 win of 10, p = 0.020), and it is not better than any of its three controls on either graph.
2. **A consistency loss between two operator views helps on Questions**: +0.74 AUPRC with the LP scores at $\lambda=10$ (8 wins of 10, p = 0.027; 6.96 → 7.70) and +0.92 AUROC. That is the largest gain over BWGNN measured on a real graph in this project, and the reruns agree to two decimals on Questions.
3. **The gain does not come from the heterophily scores.** Permuted scores give +0.61 (9 wins of 10, p = 0.049) and a DropEdge view +0.58; the differences between the three are 0.13 to 0.16 with 5 wins of 10. What helps is the consistency loss on the unlabeled nodes, with any second view of the operator.
4. **The same loss hurts on Tolokers**, most with the real scores (−1.67, 1 win of 10, p = 0.004; AUROC −1.25, 0 wins of 10), least with the DropEdge view (−0.38).
5. **"A smoother loss landscape" is not supported.** The signed-view regularizers do not lower the sharpness on Questions and raise it on Tolokers, where they also select later epochs and widen the gap between validation and training loss. The effect that is measured is invariance of the predictions to the operator (finding 4 of the predictions table), not flatness in the weights.
6. **The direction between the two graphs is the one R6 gives**: gain where $r\sqrt d=0.05$, loss where it is 0.9. Two graphs do not establish a law; the prediction for the other four is written below.

### Limits

- Two graphs, chosen by the author; 44 comparisons with BWGNN (11 rows, two graphs, two metrics), six of them below p = 0.05 on Questions (all gains) and eight on Tolokers (all losses), not corrected.
- The gain on Questions is 0.6 to 0.7 AUPRC at a base of 7.0; Questions has an anomaly rate of 3.0% and BWGNN an AUROC of 62.
- $\lambda$ was fixed at 1 and 10 before the run and not tuned; the rate of the DropEdge controls is the mean score (0.32 on both graphs).
- The sharpness is one measure at one noise level, read on 100 training nodes.
- R6 is a statement about class composition in a block model. BWGNN also uses its neighbourhood through the difference between a node and its neighbours, which R6 does not model.

## Held-out test: Reddit and YelpChi (Dec 2, second run)

Asked for by the author after the first run. The predictions were on record before it: the consistency loss should help on Reddit ($r\sqrt d=0.1$) as on Questions, be neutral or negative on YelpChi (0.7), and the real scores should be no better than permuted scores or a DropEdge view. Same script and settings, 10 splits, three reruns. 15 minutes, 0.25 GPU-hours, peak 0.9 GB. On YelpChi the runs are not deterministic: BWGNN in this loop and in `main_gadbench` differ by up to 0.7 AUPRC in one split, and the reruns of most rows are 0.4 to 0.85 apart in the mean.

| Method | Reddit AUPRC (BWGNN 4.20) | Reddit AUROC (57.87) | YelpChi AUPRC (24.43) | YelpChi AUROC (64.80) |
| --- | --- | --- | --- | --- |
| warm-up + LP, learned $\eta$ | +0.20 (6 / 4, 0.43) | +0.61 (5 / 5, 0.70) | −0.08 (4 / 6, 0.77) | −0.01 (5 / 5, 1.00) |
| uniform shrink | +0.39 (6 / 4, 0.28) | +1.88 (9 / 1, 0.049) | +0.14 (4 / 6, 1.00) | +0.15 (5 / 5, 0.63) |
| DropEdge | +0.44 (7 / 3, 0.19) | +1.17 (6 / 4, 0.49) | +0.35 (5 / 5, 0.63) | +0.49 (5 / 5, 0.56) |
| random $\eta$, LP scores (primary) | +0.12 (4 / 6, 0.92) | −0.69 (4 / 6, 0.56) | −0.10 (3 / 7, 0.32) | −0.16 (4 / 6, 0.63) |
| random $\eta$, permuted scores | +0.18 (6 / 4, 0.56) | +0.08 (3 / 7, 0.49) | +0.09 (6 / 4, 0.63) | +0.02 (6 / 4, 0.70) |
| consistency $\lambda=1$, LP scores | +0.16 (5 / 5, 0.85) | −0.02 (4 / 6, 0.70) | −0.09 (3 / 7, 0.63) | −0.25 (2 / 8, 0.32) |
| consistency $\lambda=1$, permuted scores | +0.23 (7 / 3, 0.16) | +0.39 (4 / 6, 0.85) | +0.21 (4 / 6, 0.77) | +0.16 (5 / 5, 0.70) |
| consistency $\lambda=1$, DropEdge view | +0.53 (8 / 2, 0.049) | +2.38 (7 / 3, 0.13) | +0.02 (4 / 6, 0.63) | −0.24 (4 / 6, 0.85) |
| consistency $\lambda=10$, LP scores | +0.43 (8 / 2, 0.084) | +1.71 (6 / 4, 0.38) | −0.54 (2 / 8, 0.16) | −0.28 (3 / 7, 0.38) |
| consistency $\lambda=10$, permuted scores | +0.17 (5 / 5, 0.63) | +0.52 (5 / 5, 0.70) | +0.11 (5 / 5, 0.77) | −0.09 (5 / 5, 0.92) |
| consistency $\lambda=10$, DropEdge view | **+0.65 (8 / 2, 0.027)** | **+3.34 (7 / 3, 0.037)** | +0.71 (6 / 4, 0.38) | +0.62 (5 / 5, 0.70) |

Real scores minus the control (AUPRC). Reddit: against permuted −0.06, −0.07, +0.26 (9 / 1, p = 0.064); against the DropEdge view −0.37 (1 / 9, p = 0.037), −0.22. YelpChi: against permuted −0.18, −0.29, −0.66; against the DropEdge view −0.10, −1.25 (3 / 7, p = 0.064).

**The three predictions held.**

- **Reddit:** all six consistency rows are above BWGNN (+0.16 to +0.65 AUPRC), the best one +0.65 AUPRC and +3.3 AUROC.
- **YelpChi:** the six rows scatter around zero (−0.54 to +0.71), none significant, inside the rerun noise.
- **Content:** the real scores are never better than a DropEdge view and are significantly worse than it once on Reddit; against permuted scores one comparison of six favours them (p = 0.064).

### The four graphs together

Mean difference to BWGNN of the six consistency rows, in the order R6 gives:

| Graph | $r\sqrt d$ | Δ AUPRC | relative to BWGNN | Δ AUROC | rows above BWGNN |
| --- | --- | --- | --- | --- | --- |
| Questions | 0.05 | +0.53 | +7.6% | +0.54 | 6 of 6 |
| Reddit | 0.1 | +0.36 | +8.6% | +1.39 | 6 of 6 |
| YelpChi | 0.7 | +0.07 | +0.3% | −0.01 | 4 of 6 |
| Tolokers | 0.9 | −0.88 | −2.3% | −0.51 | 0 of 6 |

The effect falls monotonically with $r\sqrt d$ over the four graphs, as R6 says it should. Four points, two of them (0.7 and 0.9) close together: this supports the direction and does not fix a threshold. Amazon (1.8) and Weibo (7.1), where R6 predicts a loss, are not run.

Per method over the four graphs (AUPRC):

| Method | Questions | Reddit | YelpChi | Tolokers | graphs above BWGNN | mean Δ | splits won / lost of 40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| consistency $\lambda=10$, DropEdge view | +0.58 | +0.65 | +0.71 | −0.38 | 3 of 4 | **+0.39** | 23 / 17 (p = 0.064) |
| DropEdge | +0.25 | +0.44 | +0.35 | −0.47 | 3 of 4 | +0.14 | 20 / 20 |
| warm-up + LP, learned $\eta$ | +0.62 | +0.20 | −0.08 | −0.21 | 2 of 4 | +0.13 | 23 / 17 |
| consistency $\lambda=10$, permuted scores | +0.61 | +0.17 | +0.11 | −0.94 | 3 of 4 | −0.01 | 21 / 19 |
| consistency $\lambda=10$, LP scores | +0.74 | +0.43 | −0.54 | −1.67 | 2 of 4 | −0.26 | 19 / 21 |
| random $\eta$, LP scores (primary) | −0.04 | +0.12 | −0.10 | −0.91 | 1 of 4 | −0.23 | 13 / 27 (p = 0.038) |

- **The best regularizer of the four graphs is the generic one**: the consistency loss with a DropEdge view, above BWGNN on three graphs, +0.39 AUPRC and +1.08 AUROC on average. It uses no heterophily score. Pooled over the four graphs it is not significant (p = 0.064).
- **The heterophily scores make it worse, not better**: the same loss with the LP scores is at −0.26, and the primary scheme loses to BWGNN in 27 of 40 splits.
- **Sharpness** (BWGNN / signed-view rows / DropEdge rows): Questions 0.009 / 0.008 / 0.007, Reddit 0.003 / 0.002 / 0.002, YelpChi 0.096 / 0.146 / 0.187, Tolokers 0.065 / 0.134 / 0.035. No regularizer flattens the minimum on the two graphs where it helps.

## What this gives the paper, and what it does not

**Theory available now** (proved here or in the two earlier notes, all checked numerically):

| Block | Statements | Content | New or known |
| --- | --- | --- | --- |
| The signed operator as a filter | Z1, Z2, Z3–Z5, Z6 and its general form | true signs put the labels in the kernel; node-derived signs are a gauge; independent errors are averaged at rate $1/\sqrt d$; $L_Wt=\mathrm{diag}(2f_u)t$ for any signature | Z1 known (balance, switching); Z3–Z4 are synchronization results transferred; Z2 as an exact operator identity for soft beliefs, Z5 and Z6 I have not found stated, but the literature check of `z2_theory.md` is incomplete |
| Label propagation as the source of signs | L1–L5 | contrast decays at rate $r$ per hop; the signature is of product form; iterating changes nothing; a propagation loss identifies the signature only up to the unlabeled nodes | L1 is the compatibility-matrix view; L3, L4 follow from balance theory; not checked against the literature |
| The signed operator as a regularizer | R1–R8 | the operator moves along $\rho_u-q_{uv}$; the one-hop change is exactly a neighbourhood covariance; random strength and consistency are the same Fisher-metric penalty, on labeled and on all nodes; it is the rank-one restriction of DropEdge; with belief scores it acts through node beliefs; its cost is governed by $r^2d$ | R3 is Bishop's argument applied to the operator; R7 known; R1, R2, R4, R5 are elementary and I have not seen them stated; not checked against the literature |

**One quantity runs through all three blocks**: $r\sqrt d$, or $(1-2\epsilon)\sqrt d$ for a signature with independent errors. It says when propagation transmits class information (L1), when sign errors are averaged out (Z3, Z6), and when invariance to the neighbourhood is free (R6). That is the clean story the theory supports.

**What the experiments support**: every negative result of the branch is explained by Z2, Z5, L2 or R5 (a signature computed from node quantities gives the operator nothing pair-specific), and the oracle and independent-error runs show the operator does use pair evidence when it exists. They do not support a method claim: no signature built from the benchmark data, as an operator or as a regularizer, beats BWGNN reliably, and the one gain found (Questions and Reddit) is a generic consistency loss that does not need the heterophily scores and does better without them.

**Honest position for ICML.** This is the material of a characterization paper (when a signed spectral operator can and cannot help, with one governing quantity and a certificate), not of a method paper. Its weak point is the same as before: a positive result on real data that is specific to signs needs pair evidence, which only YelpChi's same-user relation offers among the six graphs.

**The test that would make R6 a result.** R6 orders the six graphs: a consistency regularizer should help on Questions (0.05) and Reddit (0.1), be about neutral or negative on YelpChi (0.7) and Tolokers (0.9), and hurt on Amazon (1.8) and Weibo (7.1). Questions and Tolokers came first; Reddit and YelpChi were then run as a held-out test and came out as predicted (section above). Amazon and Weibo, the two graphs where a loss is predicted, are left; about 25 minutes, needs a go-ahead.
