# The signed operator as a Z₂ synchronization filter

Nov 26, 2026 · branch `Z2` (from `open-loop-eso`) · checks: `wsdm-2026/BWGNN_codebase/z2_sync_check.py` (CPU, 40 s, 19 of 19 pass) and `z2_real_check.py` (Amazon; 10 of 10 spectral checks, trained runs on 10 splits) · status: Z1–Z6 proved; checked on synthetic graphs and on Amazon. Z6 was added after the Amazon test, which showed that Z4 does not describe a graph with low-degree nodes · updated Nov 30: the general form of Z6 for any real signature, and the results on the benchmark graphs (section "On the benchmark graphs"; details in `todo_z2.md` §8 and §9)

## Why this branch

Every measurement so far says the same two things. The signed operator turns good signs into large gains (Amazon: +9.5 AUPRC with signs that are right 60% of the time, errors independent). And every sign source built from the two endpoints' node beliefs gives nothing (ver01, ver02, the three-class head, local calibration, the XOR of teacher posteriors). This note states both as theorems about one object, so that the paper's story is: *the signed wavelet bank is a synchronization filter; it recovers the label vector from pairwise signs exactly when the sign errors are not shared by the edges of a node.*

## Setting

Undirected graph with adjacency $A$ (off-diagonal) and a self-loop of weight 1 at every node. Labels $y\in\{0,1\}^n$, spins $\bar y=2y-1$, $S=\mathrm{diag}(\bar y)$. A signature is a symmetric $W$ supported on the edges, with $W_{uu}=1$. As in the paper,

$$D_u=\sum_v|W_{uv}|,\qquad L_W=I-D^{-1/2}WD^{-1/2}.$$

$L$ is the unsigned operator ($W=A+I$), $d_u=D_u$ its degrees, $d_{\min}$ the smallest, $\lambda_2$ its second-smallest eigenvalue. BWGNN's filters are polynomials $p(L_W)$.

## Statements

**Z1 (oracle signs: the labels are the zero mode).** For $W_{uv}=\bar y_u\bar y_vA_{uv}$: $L_W=SLS$. Hence $L_W$ has the spectrum of $L$, its kernel is spanned by $D^{1/2}\bar y$, and $p(L_W)x=S\,p(L)\,Sx$.

*Proof.* $W=S(A+I)S$ because $\bar y_u^2=1$, and $|W|=A+I$, so the degrees are those of $L$; $S$ commutes with $D$. $L$ has kernel $D^{1/2}\mathbf 1$ on a connected graph, and $SD^{1/2}\mathbf 1=D^{1/2}\bar y$. ∎

This is Theorem 1 of the paper (`thm:gauge`) read as a statement about the kernel.

**Z2 (node-derived signs are a gauge of a non-negative graph).** Let $b\in[-1,1]^n$ be any node quantity with no zero entry and $W_{uv}=b_ub_vA_{uv}$ off the diagonal. Then with $T=\mathrm{diag}(\mathrm{sign}\,b)$ and $L_{|b|}$ the operator of the non-negative weights $|b_u||b_v|A_{uv}$,

$$L_W=T\,L_{|b|}\,T,\qquad p(L_W)\,x=T\,p(L_{|b|})\,T\,x\quad\text{for every polynomial }p.$$

*Proof.* Off the diagonal $W_{uv}=\mathrm{sign}(b_u)\,|b_u||b_v|A_{uv}\,\mathrm{sign}(b_v)$; on the diagonal $1=\mathrm{sign}(b_u)^2$. So $W=T|W|T$, the degrees of $W$ and $|W|$ coincide, and $T$ commutes with $D$. $T^2=I$ gives the polynomial identity. ∎

*Corollary (the XOR score).* For node posteriors $a_u$ and $q_{uv}=a_u(1-a_v)+a_v(1-a_u)$: $1-2q_{uv}=(1-2a_u)(1-2a_v)$. So the operator built from the XOR of any node posteriors is Z2 with $b=1-2a$: the output is an unsigned, node-reweighted BWGNN applied to features whose sign was flipped at the nodes the posterior already calls anomalous, flipped back afterwards. No neighbour contributes anything about a node that the node's own belief did not put there. This is N4 (echo) in operator form, and it is exact.

**Z3 (independent sign errors: the noise is linear and the degrees do not move).** Let $W$ be the oracle signature with every unordered pair flipped independently with probability $\epsilon<1/2$. Then $D$ is that of $L$ for every realization,

$$\mathbb E[L_W]=(1-2\epsilon)\,SLS+2\epsilon\,(I-D^{-1}),$$

and with probability at least $1-\delta$

$$\|L_W-\mathbb E L_W\|\le\sqrt{\frac{8\epsilon(1-\epsilon)}{d_{\min}}\log\frac{2n}{\delta}}+\frac{4}{3d_{\min}}\log\frac{2n}{\delta}.$$

*Proof.* $|W_{uv}|=A_{uv}$ whatever the flips, so $D$ is deterministic: the absolute-degree normalization is what makes the noise enter linearly. $\mathbb E W_{uv}=(1-2\epsilon)\bar y_u\bar y_vA_{uv}$ off the diagonal and 1 on it, so $\mathbb E[D^{-1/2}WD^{-1/2}]=(1-2\epsilon)(I-SLS)+2\epsilon D^{-1}$. For the deviation write $L_W-\mathbb EL_W=-\sum_{\{u,v\}}X_{uv}$, $X_{uv}=(W_{uv}-\mathbb EW_{uv})(E_{uv}+E_{vu})/\sqrt{d_ud_v}$, independent, mean zero, $\|X_{uv}\|\le2/d_{\min}$, $\|\sum\mathbb EX_{uv}^2\|=\max_u\sum_v4\epsilon(1-\epsilon)A_{uv}/(d_ud_v)\le4\epsilon(1-\epsilon)/d_{\min}$. Matrix Bernstein. ∎

**Z4 (the label mode is recovered when the degree is large).** In the setting of Z3 let $\Delta=L_W-\mathbb EL_W$ and $\rho=\|\Delta\|+2\epsilon/d_{\min}$. Then the smallest eigenvalue of $L_W$ is within $\rho$ of $2\epsilon$, and the angle $\theta$ between its eigenvector and $D^{1/2}\bar y$ satisfies

$$\sin\theta\le\frac{2\rho}{(1-2\epsilon)\lambda_2}.$$

So the label vector is the slowest mode of the noisy operator once $(1-2\epsilon)^2\lambda_2^2\,d_{\min}\gtrsim\epsilon(1-\epsilon)\log n$.

*Proof.* $M=(1-2\epsilon)SLS+2\epsilon I$ has smallest eigenvalue $2\epsilon$ with eigenvector $D^{1/2}\bar y$ (Z1) and gap $(1-2\epsilon)\lambda_2$ to the next one. $L_W=M+\Delta-2\epsilon D^{-1}$ and $\|2\epsilon D^{-1}\|\le2\epsilon/d_{\min}$. Weyl for the eigenvalue; the Davis–Kahan theorem in the form of Yu, Wang and Samworth (2015) for the angle. ∎

**Z5 (node-driven errors are not reduced by the degree).** Let $b=\pm\bar y$ be node beliefs, wrong on a set $E$, and $W_{uv}=b_ub_vA_{uv}$. Then $L_W$ has eigenvalue 0 with eigenvector $D^{1/2}b$ for every graph, and

$$\cos^2\angle\bigl(D^{1/2}b,D^{1/2}\bar y\bigr)=\Bigl(1-\frac{2\sum_{u\in E}d_u}{\sum_ud_u}\Bigr)^2,$$

which does not depend on how many edges a node has. Low-pass filtering with $L_W$ returns the belief.

*Proof.* Z1 with $b$ in place of $\bar y$; $\langle D^{1/2}b,D^{1/2}\bar y\rangle=\sum_ud_ub_u\bar y_u$. ∎

Z4 and Z5 together are the dichotomy: at the same edge-level accuracy, errors that are independent across the edges of a node are averaged out by the operator at rate $1/\sqrt d$, and errors that come from the nodes are returned unchanged.

**Z6 (the label vector is an approximate eigenvector at $2\epsilon$; the mean degree governs).** In the setting of Z3 let $t=D^{1/2}\bar y$ and $N_u$ the number of flipped edges at $u$. Then, exactly,

$$L_W\,t=\mathrm{diag}\Bigl(\frac{2N_u}{d_u}\Bigr)\,t.$$

Consequently, with $\theta_0=2\epsilon\,(1-n/\sum_ud_u)$,

$$\frac{\mathbb E[t^\top L_Wt]}{\|t\|^2}=\theta_0,\qquad r^2:=\frac{\mathbb E\|(L_W-\theta_0)t\|^2}{\|t\|^2}=\frac{4\epsilon(1-\epsilon)\sum_u(1-\tfrac1{d_u})+4\epsilon^2\sum_ud_u\bigl(\tfrac1{d_u}-\tfrac n{\sum d}\bigr)^2}{\sum_ud_u}\le\frac{4\epsilon(1-\epsilon)}{\bar d}+\frac{4\epsilon^2}{d_{\min}\bar d},$$

and for every realization with residual $\hat r$ around its Rayleigh quotient $\hat\theta$, the share of $\|t\|^2$ carried by eigenvectors with $|\lambda-\hat\theta|>a$ is at most $\hat r^2/a^2$.

*Proof.* $(L_Wt)_u=\sqrt{d_u}\bar y_u-d_u^{-1/2}\sum_vW_{uv}\bar y_v$. The self-loop contributes $\bar y_u$, an unflipped edge $\bar y_u\bar y_v\cdot\bar y_v=\bar y_u$ and a flipped one $-\bar y_u$, so the sum is $\bar y_u(d_u-2N_u)$ and $(L_Wt)_u=2N_u\bar y_u/\sqrt{d_u}$. $N_u\sim\mathrm{Bin}(d_u-1,\epsilon)$ gives the mean and, summing $d_u\,\mathbb E(2N_u/d_u-\theta_0)^2$, the residual; $\sum_ud_u(1/d_u-1/\bar d)^2=\sum_u1/d_u-n/\bar d\le n/d_{\min}$. The last claim is Chebyshev's inequality for the spectral measure of $t$: $\sum_i(\lambda_i-\hat\theta)^2c_i^2=\hat r^2\|t\|^2$. ∎

Z6 needs no spectral gap and no minimum degree: a node with few edges has a noisy flip fraction but carries weight $d_u$ in $t$. It replaces "the label vector is the slowest mode" by "the label vector sits in a band of width about $2\sqrt{\epsilon(1-\epsilon)/\bar d}$ around $2\epsilon$", which is what a band-pass filter needs.

**Z6, general form (any real signature; added Nov 30).** Let $W$ be any symmetric real signature on the edges with $W_{uu}=1$, $D_u=\sum_v|W_{uv}|$, $t=D^{1/2}\bar y$, and

$$f_u=\frac1{D_u}\sum_{v:\ \mathrm{sign}(W_{uv})\neq\bar y_u\bar y_v}|W_{uv}|$$

the share of the absolute edge weight at $u$ whose sign disagrees with the truth (the self-loop always agrees; an edge of weight zero counts on neither side). Then, exactly,

$$L_W\,t=\mathrm{diag}(2f_u)\,t,\qquad\frac{t^\top L_Wt}{\|t\|^2}=\hat\theta:=\frac{\sum_uD_u\,2f_u}{\sum_uD_u},\qquad\frac{\|(L_W-\hat\theta)t\|^2}{\|t\|^2}=\frac{\sum_uD_u\,(2f_u-\hat\theta)^2}{\sum_uD_u}.$$

*Proof.* $W_{uv}\bar y_v=\bar y_u\cdot W_{uv}\bar y_u\bar y_v$, and $W_{uv}\bar y_u\bar y_v$ is $|W_{uv}|$ when the sign agrees with the truth and $-|W_{uv}|$ otherwise. Hence $\sum_vW_{uv}\bar y_v=\bar y_uD_u(1-2f_u)$ and $(L_Wt)_u=\sqrt{D_u}\,\bar y_u-\sqrt{D_u}\,\bar y_u(1-2f_u)=2f_ut_u$. The other two expressions follow by taking the inner product with $t$ and the norm. ∎

So the residual of the label vector is the degree-weighted spread of $2f_u$ over the nodes, with no probabilistic assumption. Three readings:

- **Z6 above is the case $f_u=N_u/d_u$** with independent flips; **Z1 is $f\equiv0$.**
- **On the unsigned graph $f_u$ is the heterophily of the node.** If it is $f_A$ at every anomaly and $f_N$ at every normal node, the residual is $2|f_A-f_N|\sqrt{\pi(1-\pi)}$ with $\pi$ the anomalies' share of the total degree. On Amazon $f_A=0.914$ and $f_N\approx0.05$ (shares over the edges; the self-loop is negligible at a mean degree of 764). **What a signature has to do is close the gap between $f_A$ and $f_N$; pooled edge accuracy does not measure that.**
- **Node-driven errors** give $f_u\approx\epsilon$ at a correctly believed node and $\approx1-\epsilon$ at a wrong one, so the residual is about $2(1-2\epsilon)\sqrt{\epsilon(1-\epsilon)}$ at every degree: the mean degree does not help, which is Z5 seen from this side.

Checked on Nov 30 on a random graph with Gaussian edge weights ($n=400$): the identity to $3\cdot10^{-15}$, Rayleigh quotient and residual to all printed digits. It is not among the 19 checks of `z2_sync_check.py`. Caveat found by the audit (`todo_z2.md` §8, reading 6): the self-loop is part of $D_u$, so shrinking all edge weights lowers every $f_u$ and the residual without any information (Questions: 0.463 to 0.137). As a diagnostic use the share over the edges only; as an objective the identity needs a normalization first.

## Checks (synthetic camouflage graphs, n = 1500, 3 graphs per row)

Exact identities: Z1 gauge and kernel to $2\cdot10^{-16}$; Z2 operator and filter identities (order-2 Beta bank) and the XOR corollary to $4\cdot10^{-16}$; Z3 degrees identical in 200 draws and the expectation within 6 standard errors; the Bernstein, Weyl and Davis–Kahan bounds hold in all 60 configurations; Z5 kernel and alignment formula to $10^{-8}$. Z6 (added after the Amazon test): Rayleigh quotient within 0.014 of $\theta_0$, residual between 0.95 and 1.07 times its expectation, and at least 92% of the label energy within two residuals of the quotient, in all 60 configurations.

Alignment $\cos^2$ of the slowest mode with $D^{1/2}\bar y$, and AUROC of that mode as an anomaly score (oriented without labels: the majority is normal):

| mean degree | $\epsilon$ | $\|\Delta\|$ | $4\sqrt{\epsilon(1-\epsilon)/\bar d}$ | Bernstein bound | independent flips: alignment / AUROC | node-driven: alignment / AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.2 | 0.569 | 0.534 | 5.86 | 0.718 / 0.973 | 0.346 / 0.789 |
| 8 | 0.3 | 0.572 | 0.612 | 6.14 | 0.095 / 0.667 | 0.163 / 0.698 |
| 16 | 0.3 | 0.436 | 0.446 | 3.40 | 0.611 / 0.943 | 0.163 / 0.701 |
| 32 | 0.3 | 0.317 | 0.321 | 2.08 | 0.828 / 0.995 | 0.163 / 0.702 |
| 63 | 0.3 | 0.228 | 0.230 | 1.27 | 0.915 / 1.000 | 0.164 / 0.702 |
| 122 | 0.3 | 0.165 | 0.165 | 0.78 | 0.958 / 1.000 | 0.165 / 0.702 |
| 122 | 0.4 | 0.177 | 0.176 | 0.81 | 0.805 / 0.995 | 0.044 / 0.602 |
| 16 | 0.4 | 0.450 | 0.477 | 3.51 | 0.003 / 0.483 | 0.043 / 0.603 |

(All 20 rows are printed by the script and saved in `output/z2/sync_check.json`.)

- **The dichotomy is as stated.** With independent flips the alignment goes to 1 with the degree (0.095 → 0.958 at $\epsilon=0.3$); with node-driven errors it stays at $(1-2\epsilon)^2$ (0.163 to 0.165) and the AUROC at $1-\epsilon$.
- **There is a threshold.** Below it (mean degree 8 at $\epsilon=0.3$, 16 at $\epsilon=0.4$) independent flips are worse than node-driven errors of the same rate: the slowest mode is noise.
- **The bounds hold and are loose.** Bernstein is 5 to 10 times the measured norm and is vacuous at small degree. The heuristic $4\sqrt{\epsilon(1-\epsilon)/\bar d}$ tracks the measured norm, within about 15% from mean degree 16 on. The paper should state the bound and report the heuristic as the observed rate.

## Test on Amazon (Nov 26)

`z2_real_check.py`; output in `output/z2/amazon/` (`summary.md` has every table). All sign patterns are built from the true labels with controlled errors, so this tests the operator and is not a semi-supervised result; the one exception is the signature from the cross-fitted node posterior. 85 s for the spectral part (peak 6.7 GB), 34 s per split for the trained part; 0.17 GPU-hours in all, three runs of the spectral part included.

**Graph.** 8,639 nodes with a label, one connected component, anomaly rate 0.095. Degree: mean 764, median 435, minimum 2. $\lambda_2=0.083$.

**Exact statements.** Z1 (gauge, kernel, spectrum), Z2 with the real cross-fitted posterior of split 0, Z3's degree invariance and Z5's closed form hold to machine precision. The Bernstein, Weyl and Davis–Kahan bounds hold and are vacuous here (Bernstein 8 to 9 because the minimum degree is 2; Davis–Kahan 7 to 124 because $\lambda_2$ is small).

**Independent flips, spectral.**

| $\epsilon$ | Rayleigh quotient of $t$: measured / Z6 | residual: measured / Z6 | energy of $t$ within 0.1 of it | best-aligned mode: eigenvalue, alignment | modes below it | slowest mode: alignment with $t$ |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 0.1999 / 0.1997 | 0.0217 / 0.0216 | 0.999 | 0.199, 0.999 | 0 | 0.999 |
| 0.2 | 0.4001 / 0.3995 | 0.0292 / 0.0289 | 0.998 | 0.399, 0.997 | 0 | 0.997 |
| 0.3 | 0.6000 / 0.5992 | 0.0328 / 0.0331 | 0.993 | 0.597, 0.993 | 1 | 0.000 |
| 0.4 | 0.7988 / 0.7990 | 0.0354 / 0.0354 | 0.969 | 0.792, 0.830 | 12 | 0.000 |
| 0.45 | 0.8991 / 0.8988 | 0.0358 / 0.0359 | 0.958 | 0.889, 0.071 | 179 | 0.000 |

- **Z6 holds to three digits.** The label vector sits at $2\epsilon$ with the predicted residual at every error rate, and at least 96% of its energy lies within 0.1 of that value.
- **Z4's reading fails from $\epsilon=0.3$.** The slowest mode is then a mode at eigenvalue 0.498 carried by 0.02% of the nodes (about two), which does not move with $\epsilon$. Sparse, tree-like parts of the graph have no cycles to frustrate, so flips do not shift their eigenvalues by $2\epsilon$; the unsigned operator has 5 eigenvalues below 0.5 and 55 below 0.8, and the label mode rises past them.
- **At $\epsilon=0.45$ there is no single label eigenvector** (best alignment 0.07), yet 96% of the label energy is inside the band. A band-pass filter can still use it; an eigenvector method cannot.

**Trained model** (GADBench protocol, 10 shipped splits, Beta order 2, $\eta=1$; test AUPRC in percent, paired Wilcoxon against the unsigned model at 81.67):

| Signs | edge sign accuracy | AUPRC | Δ (wins / losses, p) |
| --- | --- | --- | --- |
| true | 1.00 | 98.00 ± 2.07 | +16.33 (10 / 0, 0.002) |
| independent flips, $\epsilon=0.1$ | 0.90 | 98.20 ± 1.76 | +16.53 (10 / 0, 0.002) |
| independent flips, 0.2 | 0.80 | 96.52 ± 5.04 | +14.85 (9 / 1, 0.004) |
| independent flips, 0.3 | 0.70 | 95.62 ± 2.64 | +13.95 (10 / 0, 0.002) |
| independent flips, 0.4 | 0.60 | 92.46 ± 3.34 | +10.78 (10 / 0, 0.002) |
| independent flips, 0.45 | 0.55 | 86.51 ± 2.14 | +4.84 (10 / 0, 0.002) |
| node-driven, 5% of the nodes wrong | 0.91 | 88.77 ± 6.18 | +7.10 (8 / 2, 0.020) |
| node-driven, 10% | 0.82 | 82.66 ± 11.46 | +0.99 (8 / 2, 0.38) |
| node-driven, 20% | 0.68 | 83.76 ± 1.88 | +2.09 (8 / 2, 0.049) |
| node-driven, 30% | 0.58 | 81.36 ± 2.39 | −0.31 (4 / 6, 0.49) |
| node-driven, 40% | 0.52 | 81.98 ± 1.65 | +0.31 (5 / 5, 1.00) |
| cross-fitted node posterior, XOR | 0.94 | 82.66 ± 1.33 | +0.99 (6 / 4, 0.56) |
| the same, magnitudes only (no signs) | | 81.67 ± 1.78 | +0.00 (5 / 5, 1.00) |

- **Independent sign evidence helps at every rate tested**, down to signs that are right 55% of the time (+4.8, 10 of 10 splits). This agrees with the Nov 26 run on `open-loop-eso` (+9.5 at 60%, +14.0 at 70%).
- **The dichotomy at matched edge accuracy holds.** Independent flips at 0.70 against node-driven at 0.68: +11.9 (10 / 0, p = 0.002). At 0.60 against 0.58: +11.1 (10 / 0, p = 0.002).
- **Edge sign accuracy does not rank the signatures.** Calling every edge positive is right on 95% of Amazon's edges. Independent flips at 55% gain 4.8; the posterior signature at 94% gains nothing, and does not differ from its own magnitudes without signs (+0.99, p = 0.28), as Z2 says.
- **Node-driven signs are not worthless when the beliefs are accurate and independent of the features.** With 5% of the nodes wrong the gain is +7.1. These beliefs are noisy copies of the true labels, so they are new information; Z5 says the operator passes the beliefs on and does not improve them, not that it passes nothing. A learned node posterior is different: it is computed from the features the model already has.
- **Not usable from this run:** the rows that give the belief as an input feature to the unsigned model (−0.2 to +1.2). Amazon's raw features have standard deviations up to 733, so one standardized column is hardly used; the same confound was found on `dtu`. Z5's reading "a node-driven signature is the belief and nothing else" is therefore not tested here.

**What the test changes in the theory.**

1. Z4 (slowest mode, Davis–Kahan) stays as a statement for graphs with a large minimum degree; it is not the statement for real graphs.
2. Z6 is the statement to lead with: exact identity, no gap or minimum-degree condition, verified to three digits on Amazon.
3. The filter that the theory calls for is a band around $2\epsilon$, not the lowest frequencies. For a calibrated soft score the centre of the band is where the Beta bank should have a channel; this links the result to the wavelet bank and is not yet proved for a polynomial of finite order.
4. The mean-degree heuristic for $\|\Delta\|$ in the synthetic checks does not transfer; it should not appear in the paper as a general rate.

## What this means for the method

1. **What Phase 1 must deliver is a signature whose errors are not a function of the endpoints.** Edge-level accuracy, AUROC or Brier score do not measure that. Z2 says a calibrator can have any pooled accuracy and still add nothing.
2. **The mean degree is the amplifier, through Z6.** The label vector's bandwidth around $2\epsilon$ is $2\sqrt{\epsilon(1-\epsilon)/\bar d}$: 0.02 to 0.04 on Amazon ($\bar d=764$), measured to three digits. The operator-norm route (Z3, Z4) is the wrong tool for a real graph: on Amazon $\|\Delta\|$ is 0.18 to 0.22, three to four times the mean-degree heuristic, because low-degree nodes dominate it, and from $\epsilon=0.3$ the slowest mode is a localized one.
3. **Sources that can satisfy it are observations of the pair**: a relation type, a rating or trust value, a timestamp. Anything computed from $x_u$, $x_v$ and node posteriors falls under Z2 to the extent that it factorizes.
4. **A measurable quantity follows.** Split a signature into its best product-form approximation $b_ub_v$ and the rest; only the rest can help. `edge_structure_probe.py` and the node-part / residual diagnostics on `dtu` already estimate this.

## On the benchmark graphs (Nov 29–30)

Two questions followed from the Amazon test: do the benchmark files record anything about a pair that is not a function of its endpoints, and can the paper's calibrator be given such a source. Both were tested; the plan, the tables and the checks are in `todo_z2.md` (§8 the audit, §9 ESO-GAD-C). Summary of what was found.

**1. The edges of most benchmark graphs are label-neutral** (`z2_audit.py`, all labels, no training, 64 s). On four graphs the share of heterophilic edges equals what the degrees alone give: Amazon 0.051 against 0.054, YelpChi 0.227 against 0.239, Questions 0.160 against 0.164, Reddit 0.053 against 0.052. Tolokers is slightly assortative (0.405 against 0.447) and Weibo strongly (0.023 against 0.093). In the terms of Z6's general form, with the gate "an anomaly's wrong-sign share of the edge weight below 1/2, with coverage":

| Graph | $f$ at an anomaly, unsigned | best single covariate value | anomalies it reaches | gate |
| --- | --- | --- | --- | --- |
| Amazon | 0.914 | 0.590 (relations U-P-U and U-V-U together) | 9.5% | fail |
| YelpChi | 0.816 | **0.091** (same user, R-U-R; 1.28% of the edges) | 18.2% | pass for the covered nodes only |
| Weibo | 0.240 | 0.064 (highest overlap quintile) | 96.5% | already below 1/2; little room |
| Tolokers | 0.602 | 0.546 (overlap) | 56.0% | fail |
| Questions | 0.891 | 0.837 (overlap) | 27.8% | fail |
| Reddit | 1.000 | none (bipartite: no anomaly is adjacent to an anomaly) | | fail |

One covariate is real pair evidence: a same-user edge of YelpChi joins two reviews of the same class 91% of the time at an anomaly and 99.8% at a normal review. Pooled into one weight over all edges it is drowned (R-S-R has 65 times its volume); it has to be its own channel. This audit measures evidence, not detection: no model has been trained on it. No graph offers evidence for negative signs; the YelpChi evidence is for an unsigned, relation-specific weight.

**2. Off-manifold edge columns in the paper's calibrator change nothing** (ESO-GAD-C: `offmanifold.py`, `run_esogad_c.py`; the paper's calibrator, target and learned $\eta$, plus eight symmetric columns from label-free local charts and the displacement of the labeled anomalies; test AUPRC, 10 splits).

| Graph, labels | BWGNN | ESO-GAD | ESO-GAD-C | C − ESO-GAD | permuted control − ESO-GAD |
| --- | --- | --- | --- | --- | --- |
| Reddit, 100 | 4.20 | 4.25 | 4.07 | −0.18 (p = 0.28) | −0.00 |
| Weibo, 100 | 89.57 | 88.28 | 88.53 | +0.25 (p = 0.28) | +0.37 |
| Tolokers, 100 (four runs) | 38.7 to 39.0 | 37.6 to 38.0 | 36.9 to 37.9 | −0.83, −0.04, −0.65, −0.56 | |
| Tolokers, 300 (three chart sizes) | 41.5 to 41.6 | 41.2 to 41.4 | 41.3 to 41.6 | −0.13, +0.41, +0.23 | |
| Tolokers, 1,000 (three chart sizes) | 44.4 to 44.6 | 43.8 to 44.1 | 43.5 to 44.9 | −0.57, +0.37, +1.18 | |
| Tolokers, 1,000, 4 directions, mean of three runs | 44.60 | 43.92 | 44.43 | +0.51 (5 wins of 10, p = 0.77) | −0.19 |

- **No reproducible difference from ESO-GAD on any graph or label budget**, and ESO-GAD-C never beats BWGNN reliably. Two single-run results with p below 0.05 (−0.83 on Tolokers at 100 labels; +1.21 against the control at 1,000 labels) both failed to reproduce.
- **The evidence does not sharpen with labels.** As a node score it has AUROC 0.59 to 0.60 with 20 labeled anomalies and 0.56 to 0.58 with 60 or 200, at every chart size. The limit is its model (one displacement of the anomalies), not the number of labels.
- **The columns are functions of the two endpoints**, so Z2 and Z5 predicted this outcome to the extent that they factorize; the edge AUROC of the calibrator is unchanged by them on all three graphs.
- **ESO-GAD does not beat BWGNN on Tolokers at any budget** (−1.4 to −0.0, none significant); more labels help every method equally (BWGNN 39.0, 41.5, 44.5).
- **On Weibo the calibrator hurts**: it raises an anomaly's wrong-sign share from 0.24 (unsigned) to 0.67, because the paper's target takes the unlabeled endpoint of a singly-labeled edge as normal and 76% of an anomaly's neighbours are anomalies. The calibrator (edge AUROC 0.659) is worse than one of its input columns alone (0.70).

**3. Three facts about the measurement itself.**

- **Phase 1 is not deterministic on the GPU.** Over three identical runs the 10-split mean moves by 0.30 AUPRC for ESO-GAD, 0.29 for BWGNN at that budget, and 1.11 for ESO-GAD-C. A paired test over the splits of one run ignores this. Differences below about one point need reruns averaged per split or a deterministic Phase 1; this applies to the paper's tables as well.
- **Weibo is evaluated after one gradient step** under the GADBench protocol (unnormalized features with entries up to 1,250; the model is selected at epoch 0 in 8 or 9 of 10 splits and collapses afterwards).
- **Reddit is at chance** (AUPRC 4.2% at an anomaly rate of 3.3%).

**What this means for the claim.** The theory stands and is sharper: the oracle and independent-error results on Amazon show what the operator does with pair evidence, and Z2, Z5 and the general form of Z6 explain every null result so far. What is missing is a benchmark source of pair evidence: on these six graphs the only one is YelpChi's same-user relation, which reaches 18% of the anomalies. A paper whose positive claim rests on signs needs at least one benchmark that records per-edge evidence (edge types and timestamps, ratings or trust values, direction of payment), or it should be framed as a characterization: when a signed operator can help, with a certificate, and why it cannot on the standard graphs. Cost of the work in this section: 0.58 GPU-hours.

## Relation to the existing results

| Here | Earlier | Change |
| --- | --- | --- |
| Z1 | Theorem 1 of the paper (`thm:gauge`) | restated for the kernel |
| Z2 | N4 (endpoint-only signs carry no neighbour information), N3 | exact operator identity, soft beliefs included; the XOR corollary |
| Z3, Z4 | N17 (candidate) | proved, with the exact expectation (the $2\epsilon D^{-1}$ term) and an explicit bound; the candidate's "$(1-2\epsilon)\sqrt d$ exceeds a constant" is the heuristic rate |
| Z5 | N17 (candidate), second half | proved; alignment in closed form |
| Z6 | none | new: exact identity $L_Wt=\mathrm{diag}(2N_u/d_u)t$; band statement without a gap condition; general form $L_Wt=\mathrm{diag}(2f_u)t$ for any real signature |

## Related work the statements build on

Grouped by the statement each line of work supports. For every group: what is already known, and what the statement here adds. Numbers in brackets refer to the list at the end of the section.

### Balance, switching and the signed Laplacian (Z1)

- **Structural balance.** A signed graph is balanced when its nodes split into two sets with positive edges inside and negative edges across [1, 2]. The oracle signature $\bar y_u\bar y_v$ is balanced by construction, with the two classes as the two sets.
- **Switching.** Flipping the sign of every edge at a chosen set of nodes is a similarity transform by a diagonal $\pm1$ matrix and preserves the spectrum; a signed graph is balanced exactly when it switches to the all-positive one [3]. Z1 is this statement for the normalized operator with self-loops.
- **The signed Laplacian with absolute degrees.** $D_u=\sum_v|W_{uv}|$ makes the signed Laplacian positive semidefinite, and its smallest eigenvalue is 0 exactly when the graph is balanced [4, 5]. This is the operator of ESO-GAD and the reason $D$ does not move in Z3.
- **Smallest eigenvalue as a measure of imbalance.** Cheeger-type inequalities bound the smallest eigenvalue of the signed Laplacian by how far the graph is from balanced [5, 6]. The shift of the label mode to $2\epsilon$ in Z4 is the random-noise instance.
- **The same fact in physics.** In the Mattis model the couplings are $J_{ij}=\xi_i\xi_j$ and the disorder is removed by a gauge transformation; a signature that cannot be gauged away is frustrated [7, 8]. Z1 and Z2 are Mattis-type statements; Z3 is the frustrated case.

*Added here:* nothing new in Z1 itself (it is Theorem 1 of the paper). The reading that matters for the method is that the label vector is the kernel, so a low-pass filter on the signed operator is a label estimator.

### Node-derived signs carry no neighbour information (Z2, Z5)

- **Switching again.** Z2 is switching applied to a signature that factorizes over the nodes, extended to soft values $b\in[-1,1]$: the sign part is a gauge, the magnitude part is a non-negative reweighting.
- **Echo cancellation in belief propagation.** A BP message to a node excludes what that node sent, so a node's own belief is not returned to it as evidence; linearized BP keeps this as an explicit echo-cancellation term [9]. Z2 says a product-form signature in a spectral filter has no such correction and returns exactly the belief (Z5).
- **Signed propagation for fraud and heterophily.** Signed belief propagation on review graphs uses observed edge signs [10]. Signed or negative message passing for heterophily learns the sign from the two endpoints' representations [11, 12, 13], and its limits have been analysed for multi-hop neighbours and oversmoothing [14]. In graph anomaly detection, edges judged heterophilic from node-level predictions are pruned or handled separately [15, 16, 17]; BWGNN is the unsigned spectral baseline [18].
- **Compatibility.** Models with a class-compatibility matrix propagate beliefs through $H$ [19]; with two classes and node posteriors this produces the XOR form of the corollary.

*Added here:* the exact operator identity for soft node-derived signs, the XOR corollary, and Z5's closed form. I have not found Z2 stated as an impossibility result for learned signed operators; [14] criticizes signed message passing on different grounds (multi-hop updates and oversmoothing).

### Synchronization and recovery from noisy pairwise signs (Z3, Z4)

- **Group synchronization.** Recovering group elements from noisy pairwise ratios by the top eigenvector of the measurement matrix [20], and its $\mathbb Z_2$ case with an analysis of the eigenvector method under random sign noise and of the link to signed community detection [21]. Z3–Z4 are $\mathbb Z_2$ synchronization on a fixed graph with the normalized operator.
- **Information-theoretic threshold.** For labels observed through edges of an Erdős–Rényi graph with average degree $\alpha\log n$ and each sign flipped with probability $\epsilon$, exact recovery is possible if and only if $\alpha>2/(1-2\epsilon)^2$ (asymptotically, for $\epsilon$ near 1/2), and a semidefinite program attains it up to a factor 2; for a fixed graph the condition involves the minimum degree and the spectral gap [22]. This is the scaling of Z4, $(1-2\epsilon)^2d\gtrsim\log n$, and gives the constant that Davis–Kahan does not.
- **Correlation clustering.** The same recovery problem as a combinatorial objective, with guarantees under independent sign noise [23].
- **Sharp transitions.** Below a threshold the top eigenvector of a low-rank signal plus noise is uncorrelated with the signal [24, 25]; for $\mathbb Z_2$ synchronization the thresholds of spectral and semidefinite methods are known [26]. This is the transition seen in the table (mean degree 8 at $\epsilon=0.3$).
- **Spectral clustering of signed graphs under a signed block model** [27, 28]: consistency of signed Laplacians when signs are noisy and edges sparse.
- **Tools.** Matrix Bernstein [29]; concentration of the normalized Laplacian of random graphs with independent edges, in terms of the minimum degree [30, 31]; Davis–Kahan and its variant with the population gap [32, 33]; Weyl's inequality.

*Added here:* the exact expectation for the absolute-degree operator with self-loops (the $2\epsilon(I-D^{-1})$ term), the observation that this normalization keeps $D$ deterministic, and the pairing with Z5. The recovery result itself is known; Z3–Z4 adapt it to the operator BWGNN filters with. As an illustration only: with $n=11{,}944$ and $\epsilon=0.4$ the threshold of [22] is a degree of about 470, and Amazon's mean degree is about 740; Amazon is not an Erdős–Rényi graph.

### Signed and sheaf operators in graph neural networks (context for the method)

- **Signed GNNs** build on balance theory for link-sign prediction and embedding [34], and spectral GNNs for signed graphs use signed or magnetic signed Laplacians [35, 36]. They take the signs as given.
- **Sheaf diffusion.** A graph with signed edges is the simplest non-trivial cellular sheaf (one-dimensional stalks, restriction maps $\pm1$). Neural sheaf diffusion argues that the right sheaf lets diffusion separate the classes under heterophily where the trivial sheaf cannot, and learns the restriction maps from the endpoints' features [37, 38]. Z1 is the two-class instance of the positive result.

*Added here, relative to sheaf diffusion:* what happens when the maps are estimated. Z3–Z4 give the noise level a $\pm1$ sheaf tolerates as a function of the degree; Z2 and Z5 show that maps which factorize over the endpoints add nothing. A reviewer will raise [37], and the paper should state this difference.

### What is new, in one paragraph

None of the mathematics is new in isolation: balance and switching are from the 1950s–80s, synchronization and its thresholds from the 2010s. The contribution is the combination, for spectral anomaly detection: (i) the signed wavelet bank is a synchronization filter whose target is the label vector; (ii) a dichotomy, at equal edge-level accuracy, between sign errors that are independent across a node's edges (averaged out at rate $1/\sqrt d$) and errors that come from the nodes (returned unchanged); (iii) the consequence that edge-level accuracy, AUROC and calibration of a learned sign predictor do not predict its value to the operator, with the negative results on ver01, ver02 and their variants as evidence.

### References

1. F. Harary. On the notion of balance of a signed graph. *Michigan Mathematical Journal* 2(2), 1953.
2. D. Cartwright, F. Harary. Structural balance: a generalization of Heider's theory. *Psychological Review* 63(5), 1956.
3. T. Zaslavsky. Signed graphs. *Discrete Applied Mathematics* 4(1), 1982.
4. J. Kunegis, S. Schmidt, A. Lommatzsch, J. Lerner, E. W. De Luca, S. Albayrak. Spectral analysis of signed graphs for clustering, prediction and visualization. *SDM* 2010.
5. Y. P. Hou. Bounds for the least Laplacian eigenvalue of a signed graph. *Acta Mathematica Sinica* 21(4), 2005.
6. F. M. Atay, S. Liu. Cheeger constants, structural balance, and spectral clustering analysis for signed graphs. *Discrete Mathematics* 343(1), 2020 (arXiv:1411.3530).
7. D. C. Mattis. Solvable spin systems with random interactions. *Physics Letters A* 56(5), 1976.
8. G. Toulouse. Theory of the frustration effect in spin glasses: I. *Communications on Physics* 2, 1977.
9. W. Gatterbauer, S. Günnemann, D. Koutra, C. Faloutsos. Linearized and single-pass belief propagation. *PVLDB* 8(5), 2015 (arXiv:1406.7288).
10. L. Akoglu, R. Chandy, C. Faloutsos. Opinion fraud detection in online reviews by network effects. *ICWSM* 2013.
11. D. Bo, X. Wang, C. Shi, H. Shen. Beyond low-frequency information in graph convolutional networks. *AAAI* 2021.
12. E. Chien, J. Peng, P. Li, O. Milenkovic. Adaptive universal generalized PageRank graph neural network. *ICLR* 2021.
13. Y. Yan, M. Hashemi, K. Swersky, Y. Yang, D. Koutra. Two sides of the same coin: heterophily and oversmoothing in graph convolutional neural networks. *ICDM* 2022 (arXiv:2102.06462).
14. L. Liang, S. Kim, K. Shin, Z. Xu, S. Pan, Y. Qi. Sign is not a remedy: multiset-to-multiset message passing for learning on heterophilic graphs. *ICML* 2024.
15. Y. Dou, Z. Liu, L. Sun, Y. Deng, H. Peng, P. S. Yu. Enhancing graph neural network-based fraud detectors against camouflaged fraudsters. *CIKM* 2020.
16. F. Shi, Y. Cao, Y. Shang, Y. Zhou, C. Zhou, J. Wu. H2-FDetector: a GNN-based fraud detector with homophilic and heterophilic connections. *WWW* 2022.
17. Y. Gao, X. Wang, X. He, Z. Liu, H. Feng, Y. Zhang. Addressing heterophily in graph anomaly detection: a perspective of graph spectrum. *WWW* 2023.
18. J. Tang, J. Li, Z. Gao, J. Li. Rethinking graph neural networks for anomaly detection. *ICML* 2022.
19. J. Zhu, R. A. Rossi, A. Rao, T. Mai, N. Lipka, N. K. Ahmed, D. Koutra. Graph neural networks with heterophily. *AAAI* 2021.
20. A. Singer. Angular synchronization by eigenvectors and semidefinite programming. *Applied and Computational Harmonic Analysis* 30(1), 2011.
21. M. Cucuringu. Synchronization over Z₂ and community detection in signed multiplex networks with constraints. *Journal of Complex Networks* 3(3), 2015 (arXiv:1504.04061).
22. E. Abbe, A. S. Bandeira, A. Bracher, A. Singer. Decoding binary node labels from censored edge measurements: phase transition and efficient recovery. *IEEE Transactions on Network Science and Engineering* 1(1), 2014 (arXiv:1404.4749).
23. N. Bansal, A. Blum, S. Chawla. Correlation clustering. *Machine Learning* 56, 2004.
24. J. Baik, G. Ben Arous, S. Péché. Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices. *Annals of Probability* 33(5), 2005.
25. F. Benaych-Georges, R. R. Nadakuditi. The eigenvalues and eigenvectors of finite, low rank perturbations of large random matrices. *Advances in Mathematics* 227(1), 2011.
26. A. Javanmard, A. Montanari, F. Ricci-Tersenghi. Phase transitions in semidefinite relaxations. *PNAS* 113(16), 2016.
27. M. Cucuringu, P. Davies, A. Glielmo, H. Tyagi. SPONGE: a generalized eigenproblem for clustering signed networks. *AISTATS* 2019.
28. P. Mercado, F. Tudisco, M. Hein. Clustering signed networks with the geometric mean of Laplacians. *NeurIPS* 2016.
29. J. A. Tropp. User-friendly tail bounds for sums of random matrices. *Foundations of Computational Mathematics* 12, 2012.
30. F. Chung, M. Radcliffe. On the spectra of general random graphs. *Electronic Journal of Combinatorics* 18(1), 2011.
31. R. I. Oliveira. Concentration of the adjacency matrix and of the Laplacian in random graphs with independent edges. arXiv:0911.0600, 2009.
32. C. Davis, W. M. Kahan. The rotation of eigenvectors by a perturbation. III. *SIAM Journal on Numerical Analysis* 7(1), 1970.
33. Y. Yu, T. Wang, R. J. Samworth. A useful variant of the Davis–Kahan theorem for statisticians. *Biometrika* 102(2), 2015.
34. T. Derr, Y. Ma, J. Tang. Signed graph convolutional networks. *ICDM* 2018.
35. R. Singh, Y. Chen. Signed graph neural networks: a frequency perspective. arXiv:2208.07323, 2022.
36. Y. He, M. Perlmutter, G. Reinert, M. Cucuringu. MSGNN: a spectral graph neural network based on a novel magnetic signed Laplacian. *Learning on Graphs* 2022.
37. C. Bodnar, F. Di Giovanni, B. P. Chamberlain, P. Liò, M. M. Bronstein. Neural sheaf diffusion: a topological perspective on heterophily and oversmoothing in GNNs. *NeurIPS* 2022.
38. J. Hansen, T. Gebhart. Sheaf neural networks. NeurIPS Workshop on Topological Data Analysis and Beyond, 2020.

### Checked and not checked

- Checked by search on Nov 26: authors, venue and year of 6, 9 (the arXiv record; the PVLDB volume is from memory), 13, 14, 21, 22, 35, 36, 37; journal and volume of 7; the threshold $\alpha>2/(1-2\epsilon)^2$ of [22] as quoted in its abstract.
- From memory, not re-checked: the remaining entries, including page-level details; the title and journal of [8]; the exact propositions of [37] on which sheaves separate two classes (I describe the result, not a numbered statement); what [13] proves about signed messages beyond its abstract. These should be read before they are cited in the paper.
- The paper already cites [1], [3] and [4] for Theorem 1.

## Open

- **Soft scores and asymmetric errors.** Z3 assumes hard flips with one rate. For $W=1-2q$ with different error rates on homophilic and heterophilic edges, $\mathbb EW$ is no longer a multiple of the oracle signature and $D$ becomes random. Needed before Z3–Z4 are claimed for a real calibrator or for relation-conditional signs.
- **Mixed errors.** A real signature is part product form, part independent. The statement to prove: the recovered mode is the label vector to the extent that the independent part's advantage times $\sqrt d$ exceeds the node part's bias.
- **From the slowest mode to the trained model.** Z4 is about an eigenvector; Phase 2 is a trained wavelet bank on features with 100 labels. The link is the low-pass channel $(I-L/2)^P$; a statement for finite $P$ (the radius) is missing.
- **Imbalance.** $D^{1/2}\bar y$ is dominated by the normal class; the AUROC is unaffected, the alignment is not a per-class quantity.
- **Sharp threshold.** The observed transition is earlier than Davis–Kahan gives. The constant is known for Erdős–Rényi observation graphs [22] and for spiked models [24–26]; a statement for a fixed graph with the normalized operator would give it here.

## Next (each needs a go-ahead for real data)

1. **YelpChi's same-user relation as its own channel** against BWGNN and ESO-GAD, with Weibo (overlap-weighted) as a ceiling check and Amazon as the case where the theory predicts no gain (`todo_z2.md`, step 2). This replaces the earlier item on relation-conditional signs: the audit showed which relation carries evidence.
2. **Scope decision**: one or two benchmarks that record per-edge evidence (DGraph-Fin, a signed fraud graph with ratings or trust values, Elliptic with the direction of payment), or the characterization framing.
3. **Reruns averaged per split, or a deterministic Phase 1**, before any comparison below one AUPRC point is reported.
4. The two error models of the Amazon test on the other GADBench graphs, with the Z6 quantities: does the mean degree predict where independent signs help? The sparse graphs are the test, since Z6's bandwidth grows as $1/\sqrt{\bar d}$.
5. The general form of Z6 as a check in `z2_sync_check.py` (CPU), and its normalized version as an objective.
