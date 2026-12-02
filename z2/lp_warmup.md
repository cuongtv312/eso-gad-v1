# Label propagation as the warm-up Phase 1 (ESO-LP): theory and test

Dec 1, 2026 · branch `Z2` · asked for by the author: a two-phase method whose first phase is a warm-up label propagation that extracts the edge heterophily · status: theory written and checked on CPU; tested on Reddit, Weibo, Tolokers and Questions; **the run was stopped by the author before Amazon and YelpChi**; no reliable detection gain on the four graphs · code: `wsdm-2026/BWGNN_codebase/lp_warmup.py`, `run_lp_warmup.py` (`--check theory`: 5 of 5 on CPU) · notation and Z1–Z6: `z2_theory.md`

## The method tested

**Phase 1 (warm-up).** A belief $a_u\in[0,1]$ per node from the 100 training labels, then the edge heterophily of the XOR rule,

$$q_{uv}=a_u(1-a_v)+a_v(1-a_u),\qquad\text{so that}\qquad 1-2q_{uv}=(1-2a_u)(1-2a_v)=b_ub_v .$$

Two warm-ups:

- **LP**: label spreading $F\leftarrow\alpha PF+(1-\alpha)Y$ from the labeled nodes only ($P$ the mean over the closed neighbourhood, $Y$ one-hot at the seeds, 20 rounds), $a=F_1/(F_0+F_1)$.
- **Warm-up + LP**: every unlabeled node starts from the posterior of a warm-up node model (the cross-fitted feature posterior the code base already has), the seeds from their labels, and the same recursion smooths it ("predict, then propagate").

Three details that give the idea its best chance and keep it clean:

- **Cross-fitting** on the calibrator's five folds: a labeled node's belief comes from the run that did not see its label. Flipping every label outside the training set leaves the beliefs bit-identical.
- **Recalibration**: smoothed beliefs sit near the seeds' base rate and almost never cross 1/2, so the raw rule gives no negative edge at all. A two-parameter logistic map is fitted on the out-of-fold beliefs of the training nodes. Its slope is free, so a graph on which anomalies avoid each other can turn the belief around.
- **$\alpha$ chosen per split** from 0.5, 0.9, 0.99 by the validation AUPRC of the belief.

**Phase 2** is the paper's: $W=1-2\eta q$, absolute-degree normalization, the Beta-wavelet bank. Three readings of the same beliefs are trained: the learned $\eta$ of the paper (from 0.5), $\eta=1$ (the full product-form signature), and hard signs from the pseudo-labels ($a_u>1/2$).

## Theory: five statements

$\mathcal L$ is the labeled set, $\bar y$ the spins, $h_c$ the probability that a neighbour of a class-$c$ node is anomalous, and $r=h_A-h_N$ the assortativity (the quantity of the audit, `todo_z2.md` §8).

**L1 (propagation carries the class contrast at rate $r$ per hop).** Assume the class of a neighbour depends on the node only through its class (a two-class block model). Then for every $k\ge1$

$$\mathbb E[(P^ky)_u\mid y_u=1]-\mathbb E[(P^ky)_u\mid y_u=0]=r^k .$$

Consequently the contrast of a spread belief at a node that is not a seed is at most $|r|$ for every $\alpha$ and every number of rounds, and smoothing a warm-up posterior of contrast $\Delta$ leaves $\Delta(1-\alpha)/(1-\alpha r)\le\Delta$.

*Proof.* $(P^ky)_u$ is the probability that a $k$-step random walk from $u$ ends at an anomaly. Under the assumption the classes along the walk form a Markov chain with transition matrix $H=\begin{pmatrix}1-h_N&h_N\\1-h_A&h_A\end{pmatrix}$, whose eigenvalues are 1 and $r$; the difference of the two rows of $H^k$ is $r^k(-1,1)$. The spread belief is $\sum_{k\ge1}w_kP^k$ applied to the labels with $w_k\ge0$, $\sum w_k=1$, so its contrast is $\sum_kw_kr^k$, at most $|r|$; with the warm-up kept at weight $1-\alpha$ the sum is $\Delta(1-\alpha)\sum_{k\ge0}(\alpha r)^k$. ∎

What smoothing buys is noise reduction: a mean over $d$ neighbours with independent errors has $1/\sqrt d$ of the noise. So one hop multiplies the signal-to-noise ratio of a belief by about $r\sqrt d$. **Propagation improves a warm-up only where $r\sqrt{\bar d}$ exceeds 1** (a heuristic: neighbours' errors are not independent). This is the same amplifier as in Z3 and Z6, with $r$ in the place of $1-2\epsilon$: label propagation is the unsigned operator used as a synchronization filter, and the unsigned graph is a signature whose error rate is the heterophily.

**L2 (the signature is of product form: Z2 applies exactly).** For any beliefs, $W=1-2q$ equals $b_ub_v$ on the edges. With $T=\mathrm{diag}(\mathrm{sign}\,b_u)$,

$$L_W=T\,L_{|W|}\,T,\qquad p(L_W)=T\,p(L_{|W|})\,T\quad\text{for every polynomial }p .$$

The signs of the warm-up enter Phase 2 only as the pseudo-labels $T$, the rest is a non-negative reweighting by $|b_ub_v|$. Nothing about a pair is used that is not already a statement about its two nodes. (Z2 of `z2_theory.md`; here checked on the propagated beliefs to machine precision.)

**L3 (repeating the warm-up on the signed graph changes nothing).** Let $s\in\{\pm1\}^n$ agree with the labels on $\mathcal L$ and $W=(ss^\top)\circ A$. Then $D^{-1}W=SPS$, so propagating the seeds' spins $x_0=\bar y\circ1_{\mathcal L}$ on the signed graph gives

$$(D^{-1}W)^kx_0=s\circ P^k1_{\mathcal L},$$

whose sign is $s_u$ at every node the seeds reach. Every pseudo-labeling is therefore a fixed point of "propagate on the signed graph, re-read the pseudo-labels, rebuild the signs": a second round returns the first round's pseudo-labels, right or wrong.

**L4 (what a propagation loss can identify).** Call a signature $\sigma\in\{\pm1\}^E$ on a connected graph *propagation-consistent* if along every walk between two labeled nodes $u,v$ the product of the signs is $\bar y_u\bar y_v$. Then

$$\sigma\ \text{is propagation-consistent}\iff\sigma_{uv}=s_us_v\ \text{for some}\ s\in\{\pm1\}^n\ \text{with}\ s=\bar y\ \text{on}\ \mathcal L .$$

*Proof.* ($\Leftarrow$) The product along a walk telescopes to $s_us_v$. ($\Rightarrow$) Take a cycle $C$ and a walk $Q$ from a labeled node $u$ to it; the closed walk $Q\,C\,Q^{-1}$ has sign product $\sigma(C)=\bar y_u^2=1$, so every cycle is positive and $\sigma$ is balanced (Harary): $\sigma_{uv}=s_us_v$. Fix the global sign by $s_u=\bar y_u$ at one labeled node; consistency along walks to the others gives $s=\bar y$ on $\mathcal L$. ∎

So a signature *trained* to make signed propagation reproduce held-out training labels (the GCN-LPA construction applied to signs) has $2^{\,n-|\mathcal L|}$ exact minimizers, one per labeling of the unlabeled nodes, the true signature among them. All are product forms (L2), and the loss is silent on which is right. Supervising through propagation does not create edge-level information; it restates the node labels.

**L5 (who gains and who loses).** By the general form of Z6, with hard pseudo-labels the wrong-sign share at $u$ is the share of its neighbours whose pseudo-label is right when $u$'s is wrong, or wrong when $u$'s is right. Three cases on a graph where most neighbours are normal and correctly labeled:

| node | its pseudo-label | $f_u$ on the unsigned graph | $f_u$ with the warm-up signs |
| --- | --- | --- | --- |
| anomaly | anomalous (found) | its heterophily, near 1 | share of mislabeled neighbours, near 0 |
| anomaly | normal (missed) | near 1 | near 1: nothing changes |
| normal | anomalous (false alarm) | near 0 | near 1: cut off from its own class |

The gain is proportional to the recall of the pseudo-labels on the anomalies and the loss to their false-alarm rate, and a missed anomaly is exactly a camouflaged one, since label propagation gives a node its neighbours' label. **A warm-up accurate enough to pay for its false alarms is already a good detector by itself.**

## What the theory predicts for the six graphs

| Graph | $r$ (audit) | mean degree | $r\sqrt{\bar d}$ | prediction |
| --- | --- | --- | --- | --- |
| Weibo | +0.748 | 90 | 7.1 | propagation works; accurate pseudo-labels; a gain is possible (L5, first row) |
| Amazon | +0.060 | 878 | 1.8 | propagation slightly useful for the belief; pseudo-labels too weak for signs |
| Tolokers | +0.092 | 88 | 0.9 | borderline: no gain |
| YelpChi | +0.052 | 167 | 0.7 | no gain |
| Reddit | −0.027 | 14 | 0.1 | nothing to propagate |
| Questions | +0.021 | 6 | 0.05 | nothing to propagate |

In every case L2 says the outcome equals that of the pseudo-labels plus a reweighting, so the two controls (the same beliefs given to other nodes; magnitudes without signs) tell which part acts.

## Results (Dec 1)

`run_lp_warmup.py --datasets reddit,weibo,tolokers,questions,amazon,yelp --repeats 3`, stopped by the author after the fourth graph. GADBench semi-supervised protocol, 10 shipped splits, each run repeated with identical seeds and averaged per split before the paired Wilcoxon test. Reddit, Weibo and Tolokers: 3 repeats. Questions: the 2 complete repeats (the third was stopped at 8 of 10 splits). **Amazon and YelpChi were not run.** Output: `output/z2/lp_warmup/` (`summary.md`, one JSONL per graph).

### Detection: test AUPRC, difference to BWGNN (wins / losses of 10 splits, p)

| Method | Reddit | Weibo | Tolokers | Questions |
| --- | --- | --- | --- | --- |
| BWGNN | 4.20 | 89.57 | 38.66 | 6.96 |
| ESO-GAD (paper calibrator, learned $\eta$) | +0.05 (5 / 5, 0.85) | −1.29 (1 / 9, 0.084) | −0.98 (5 / 5, 0.28) | −0.14 (5 / 5, 0.85) |
| LP, learned $\eta$ | +0.05 (6 / 4, 1.00) | +0.72 (7 / 3, 0.105) | −1.03 (4 / 6, 0.084) | +0.23 (5 / 5, 0.70) |
| LP, $\eta=1$ | −0.01 (3 / 7, 0.92) | −0.41 (1 / 9, 0.084) | −1.58 (2 / 8, 0.037) | −0.15 (5 / 5, 1.00) |
| LP, hard signs | −0.06 (3 / 6, 0.066) | −0.98 (1 / 9, 0.084) | −0.47 (5 / 5, 0.56) | −0.16 (6 / 2, 0.63) |
| warm-up + LP, learned $\eta$ | +0.20 (6 / 4, 0.43) | +0.15 (7 / 3, 0.49) | −0.20 (5 / 5, 1.00) | +0.62 (8 / 2, 0.049) |
| warm-up + LP, $\eta=1$ | −0.12 (3 / 7, 0.28) | −2.55 (1 / 9, 0.006) | −0.99 (3 / 7, 0.23) | −0.28 (6 / 4, 0.77) |
| warm-up + LP, hard signs | −0.02 (2 / 7, 0.21) | −2.82 (1 / 9, 0.004) | −0.14 (8 / 2, 0.28) | +0.11 (5 / 5, 0.85) |
| warm-up only (no propagation), $\eta=1$ | −0.11 (4 / 6, 0.56) | −9.51 (1 / 9, 0.004) | −3.73 (0 / 10, 0.002) | −0.46 (3 / 7, 0.105) |
| LP, beliefs permuted, $\eta=1$ (control) | +0.49 (7 / 3, 0.037) | −5.18 (1 / 9, 0.004) | −0.72 (5 / 5, 0.43) | +0.27 (8 / 2, 0.28) |
| LP, magnitudes only (control) | −0.03 (3 / 7, 0.85) | +1.06 (4 / 6, 0.77) | −1.13 (1 / 9, 0.027) | −0.17 (5 / 5, 1.00) |
| warm-up + LP, magnitudes only (control) | −0.10 (3 / 7, 0.28) | +0.07 (2 / 8, 0.23) | −1.10 (3 / 7, 0.23) | −0.22 (6 / 4, 0.85) |
| true signs (oracle; not a method) | +95.80 (10 / 0) | +2.20 (7 / 3, 0.027) | +54.67 (10 / 0) | +86.97 (10 / 0) |

### What the warm-up extracts

| | Reddit | Weibo | Tolokers | Questions |
| --- | --- | --- | --- | --- |
| LP belief as a detector, test AUROC / AUPRC | 0.611 / 4.4 | **0.992 / 95.0** | 0.629 / 29.7 | 0.530 / 3.7 |
| warm-up posterior alone | 0.584 / 4.4 | 0.905 / 66.5 | 0.650 / 30.1 | 0.616 / 7.1 |
| warm-up + LP | 0.618 / 4.4 | 0.989 / 93.3 | 0.646 / 31.4 | 0.624 / 5.4 |
| trained BWGNN, for comparison | 0.579 / 4.2 | 0.979 / 89.6 | 0.705 / 38.7 | 0.621 / 7.0 |
| test nodes believed anomalous by LP (belief above 1/2) | 0.0% | 11.4% (82% of them anomalous; recall 93%) | 0.0% | 0.1% |
| negative edges under the LP signature | 0.06% | 1.56% | 0.01% | 0.04% |
| splits with a negative calibration slope (LP) | 0 | 0 | 2 | 3 |
| edge AUROC of $q$ on held-out edges: ESO-GAD / LP | 0.504 / 0.550 | 0.650 / **0.948** | 0.588 / 0.591 | 0.556 / 0.514 |
| wrong-sign share at an anomaly: unsigned / ESO-GAD / LP | 1.000 / 0.988 / 1.000 | 0.240 / 0.665 / **0.163** | 0.602 / 0.603 / 0.609 | 0.891 / 0.648 / 0.892 |
| test nodes with a labeled neighbour | 8.5% | 55.8% | 34.7% | 1.1% |

### Findings

1. **No reliable detection gain on any of the four graphs.** The two nominally positive cells are Weibo with LP and the learned $\eta$ (+0.72, 7 wins of 10, p = 0.105) and Questions with warm-up + LP and the learned $\eta$ (+0.62, 8 of 10, p = 0.049). The table holds about fifty comparisons, and one control (permuted beliefs on Reddit) reaches the same p-value, so neither is evidence.
2. **Outside Weibo the warm-up extracts no heterophily at all.** After calibration almost no node is believed anomalous (0.0 to 0.1% of the test nodes), so 0.01 to 0.06% of the edges become negative, and the "signed" operator is a mild reweighting of BWGNN's. This is the honest reading of beliefs with AUROC 0.53 to 0.63: no pair can be called heterophilic with confidence. The propagated belief is at chance on Questions (0.530) and its direction is unstable (negative calibration slope in 2 or 3 of 10 splits on Tolokers and Questions).
3. **Weibo is the one graph where propagation works, and there it works better without Phase 2.** The propagated belief alone has AUPRC 95.0 on the test nodes: 5.4 above the trained BWGNN and 3.2 above the trained model with the true signs. Its edge scores are far better than the calibrator's (edge AUROC 0.948 against 0.650; the wrong-sign share at an anomaly goes down to 0.163, where ESO-GAD pushes it up to 0.665). Still the signed operator gains nothing from them.
4. **Signs of a product form act as predicted by L2: they add nothing to the magnitudes, and on Weibo they cost.** Full signs minus the same weights without signs: −1.47 on Weibo for LP (0 wins of 10, p = 0.002) and −2.62 for warm-up + LP (0 of 10, p = 0.002); +0.02 on Reddit, −0.45 on Tolokers, +0.03 on Questions (none significant, and there are almost no signs there).
5. **Propagation does protect a warm-up from its own errors.** The raw warm-up posterior as a signature (20 to 37% negative edges) loses 9.51 on Weibo and 3.73 on Tolokers (0 wins of 10); after smoothing and recalibration the loss is gone because the signs are gone. That is a repair of a damaging signature, not a gain over BWGNN.
6. **The ceiling shows where the limit is.** True signs give +95.8 on Reddit, +87.0 on Questions and +54.7 on Tolokers: the operator can use pair evidence on every graph. On Weibo, the only graph where label propagation supplies good signs, true signs give +2.2. Label propagation is informative exactly where the unsigned graph already is, and there the signed operator has little left to add.

### Ranking over the four graphs (added after the author's reading of the table)

Mean difference to BWGNN over the four graphs, graphs above BWGNN, and the 40 split pairs pooled (sign test; Wilcoxon on differences standardized per graph). Computed from the saved results, no new run.

| Method | mean Δ AUPRC | graphs above BWGNN | wins / losses of 40 | p (sign / Wilcoxon) |
| --- | --- | --- | --- | --- |
| warm-up + LP, learned $\eta$ | **+0.19** | 3 of 4 | 26 / 14 | 0.081 / 0.044 |
| BWGNN | 0 | | | |
| LP, learned $\eta$ | −0.01 | 3 of 4 | 22 / 18 | 0.64 / 0.67 |
| LP, magnitudes only | −0.07 | 1 of 4 | 13 / 27 | 0.038 / 0.19 |
| LP, $\eta=1$ | −0.54 | 0 of 4 | 11 / 29 | 0.006 / 0.050 |
| ESO-GAD | −0.59 | 1 of 4 | 16 / 24 | 0.27 / 0.077 |
| warm-up + LP, $\eta=1$ | −0.98 | 0 of 4 | 13 / 27 | 0.038 / 0.003 |

- **Warm-up + LP with the learned $\eta$ is the best variant**, and it is above ESO-GAD on all four graphs (+0.14, +1.44, +0.78, +0.77; pooled 27 / 13, p = 0.038 and 0.005).
- **ESO-GAD is not second.** It is below BWGNN on three of the four graphs and below both learned-$\eta$ warm-ups.
- **Half strength beats full strength with the same beliefs**: learned $\eta$ minus the same weights at $\eta=1$ is +0.29, +0.07, +0.90, +0.84 (30 / 10, p = 0.002).
- Three reasons not to claim it yet. It was picked as the best of twelve variants after seeing the results, and the pooled p-values are not corrected for that. Its size, +0.19 AUPRC, is below the rerun noise between processes measured on Nov 30 (about 0.3). And it is not a signed operator: the learned $\eta$ stays at 0.45 to 0.50 and no edge is negative on any graph, so it is a mild reweighting; the control that would show whether the beliefs matter (the same beliefs permuted, at the learned $\eta$) was not run.
- **The clean test is available**: Amazon and YelpChi were not run, so the single comparison "warm-up + LP, learned $\eta$ against BWGNN and against ESO-GAD, with the permuted control" can be made there as a held-out prediction.

### Against the paper's main tables: graphs above BWGNN and average rank (Dec 1, the author's criteria)

Computed from the saved results and from `auroc.tex` (Table 2) and `auprc.tex` (Table 3), on the four graphs that were run (Reddit, Weibo, Tolokers, Questions). The rank is the position among the 12 baselines of the table plus the method itself (13 entries; PCGNN and ConsisGAD have no AUROC on Questions).

The rebuilt code does not give the tables' numbers: it symmetrizes Weibo, Tolokers and Questions, so the rebuilt BWGNN is at 97.90 AUROC / 89.57 AUPRC on Weibo against 93.65 / 80.56 in the table, and 70.50 / 38.66 on Tolokers against 68.42 / 35.28. Inserted as they are, every rebuilt method, BWGNN included, ranks first on Weibo and Tolokers. The rank is therefore computed on **the table's BWGNN plus the method's difference to the rebuilt BWGNN**.

| Method | AUROC: graphs above BWGNN | AUROC: average rank | AUPRC: graphs above BWGNN | AUPRC: average rank |
| --- | --- | --- | --- | --- |
| warm-up + LP, learned $\eta$ | 2 of 4 | 5.50 | 3 of 4 | **3.00** |
| LP, learned $\eta$ | 0 of 4 | 6.25 | 3 of 4 | 4.00 |
| BWGNN | | 5.25 | | 4.62 |
| ESO-GAD (rebuilt, learned $\eta$) | 3 of 4 | 5.50 | 1 of 4 | 6.00 |
| warm-up + LP, hard signs | 0 of 4 | 6.75 | 1 of 4 | 5.50 |
| LP, hard signs | 0 of 4 | 7.50 | 0 of 4 | 6.50 |
| LP, $\eta=1$ | 0 of 4 | 8.25 | 0 of 4 | 6.75 |
| warm-up + LP, $\eta=1$ | 1 of 4 | 8.50 | 0 of 4 | 7.50 |
| best baseline of the table on these four graphs | | GAT 3.25 | | BWGNN 4.12 (among the 12) |
| ESO-GAD as printed in the table (WSDM runs) | 4 of 4 | 1.00 | 4 of 4 | 1.00 |

Per graph, difference to the rebuilt BWGNN (Reddit, Weibo, Tolokers, Questions):

| Method | AUROC | AUPRC |
| --- | --- | --- |
| warm-up + LP, learned $\eta$ | +0.61, −0.31, −0.32, +0.24 | +0.20, +0.15, −0.20, +0.62 |
| LP, learned $\eta$ | −0.03, −0.23, −0.46, −0.07 | +0.05, +0.72, −1.03, +0.23 |
| ESO-GAD (rebuilt) | +0.06, +0.01, −0.96, +0.49 | +0.05, −1.29, −0.98, −0.14 |

- **On AUPRC, warm-up + LP with the learned $\eta$ is first by both criteria**: above BWGNN on 3 of 4 graphs and average rank 3.00, ahead of BWGNN (4.62) and of every baseline of the table. The rebuilt ESO-GAD is at 6.00, above BWGNN on 1 graph.
- **On AUROC (Table 2) it has no advantage**: above BWGNN on 2 of 4 graphs, average rank 5.50, equal to the rebuilt ESO-GAD, behind BWGNN (5.25) and GAT (3.25). The rebuilt ESO-GAD is above BWGNN on 3 graphs there, by 0.06, 0.01 and 0.49 points.
- **The counts rest on small margins.** Most of the differences behind them are below half a point and none is significant per graph; a count treats +0.01 and +1.44 alike.
- **The table's ESO-GAD row is not reproduced by the rebuilt code**: 66.12 AUROC on Reddit and 9.78 AUPRC on Questions in the table, 57.93 and 6.82 here. The rebuilt row, not the printed one, is what the warm-up is compared with.
- Four graphs only: Amazon and YelpChi were not run, T-Finance is excluded.

### Learned $\eta$ and grid $\eta$, with ESO-GAD and ESO-GAD-C, against BWGNN only (Dec 1, second run)

Asked for by the author: BWGNN is the only reference, the $\eta$ grid is added, and ESO-GAD and ESO-GAD-C are compared in the same run. `run_eta_compare.py`: four Phase 1 sources (ESO-GAD, ESO-GAD-C, LP, warm-up + LP), each with the learned $\eta$ (from 0.5) and with the grid $\eta$ (fixed $\eta$ from 0, 0.25, 0.5, 0.75, 1 by validation AUPRC, ties to the smaller value; `main_gadbench.select_eta`). Reddit, Weibo, Tolokers, Questions; 10 shipped splits; **three reruns as separate processes**, averaged per split. Output: `output/z2/eta_compare/`. 33 minutes, 0.55 GPU-hours, peak 7.3 GB.

**AUPRC**: difference to BWGNN, ordered by the average rank among the nine methods.

| Method | Questions | Reddit | Tolokers | Weibo | graphs above BWGNN | mean Δ | average rank | splits won / lost of 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| warm-up + LP, learned $\eta$ | +0.62 | +0.20 | −0.26 | +0.15 | 3 of 4 | +0.18 | **2.00** | 26 / 14 |
| LP, learned $\eta$ | +0.23 | +0.05 | −1.03 | +0.72 | 3 of 4 | −0.01 | 3.50 | 22 / 18 |
| warm-up + LP, grid $\eta$ | −0.15 | +0.22 | −0.45 | −0.05 | 1 of 4 | −0.11 | 3.50 | 21 / 16 |
| BWGNN | 6.96 | 4.20 | 38.66 | 89.57 | | | 4.00 | |
| LP, grid $\eta$ | −0.33 | +0.11 | −1.50 | +0.46 | 2 of 4 | −0.32 | 5.25 | 16 / 20 |
| ESO-GAD, learned $\eta$ | −0.14 | +0.06 | −0.95 | −1.29 | 1 of 4 | −0.58 | 5.50 | 16 / 24 |
| ESO-GAD, grid $\eta$ | −0.20 | +0.01 | −0.93 | −0.74 | 1 of 4 | −0.47 | 6.00 | 14 / 22 |
| ESO-GAD-C, grid $\eta$ | −0.28 | +0.01 | −1.03 | −0.58 | 1 of 4 | −0.47 | 6.50 | 12 / 27 |
| ESO-GAD-C, learned $\eta$ | −0.37 | −0.13 | −1.55 | −1.02 | 0 of 4 | −0.77 | 8.75 | 10 / 30 |

**AUROC**, same layout.

| Method | Questions | Reddit | Tolokers | Weibo | graphs above BWGNN | mean Δ | average rank | splits won / lost of 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| warm-up + LP, grid $\eta$ | +0.69 | +0.80 | −0.25 | −0.31 | 2 of 4 | +0.23 | **3.00** | 18 / 18 |
| BWGNN | 62.11 | 57.87 | 70.50 | 97.90 | | | 3.25 | |
| warm-up + LP, learned $\eta$ | +0.24 | +0.61 | −0.36 | −0.31 | 2 of 4 | +0.05 | 3.75 | 18 / 22 |
| ESO-GAD, learned $\eta$ | +0.49 | +0.10 | −0.98 | +0.01 | 3 of 4 | −0.10 | 4.00 | 15 / 25 |
| LP, learned $\eta$ | −0.07 | −0.02 | −0.46 | −0.24 | 0 of 4 | −0.20 | 5.25 | 17 / 23 |
| LP, grid $\eta$ | −0.29 | +0.60 | −0.94 | −0.17 | 1 of 4 | −0.20 | 5.50 | 18 / 19 |
| ESO-GAD-C, grid $\eta$ | +0.73 | −0.78 | −0.72 | −0.40 | 1 of 4 | −0.29 | 5.75 | 12 / 25 |
| ESO-GAD, grid $\eta$ | −0.20 | −0.51 | −0.67 | −0.41 | 0 of 4 | −0.45 | 7.25 | 15 / 21 |
| ESO-GAD-C, learned $\eta$ | −0.09 | −1.60 | −1.23 | −0.19 | 0 of 4 | −0.78 | 7.25 | 9 / 31 |

**Fixed $\eta$, test AUPRC** (mean over splits and reruns), and how often the grid chose each value (of 30 runs: 0 / 0.25 / 0.5 / 0.75 / 1).

| Graph, source | $\eta=0$ | 0.25 | 0.5 | 0.75 | 1 | chosen |
| --- | --- | --- | --- | --- | --- | --- |
| Questions, ESO-GAD | 6.96 | 6.81 | 6.62 | 6.83 | 7.02 | 3 / 0 / 12 / 3 / 12 |
| Questions, ESO-GAD-C | 6.96 | 6.95 | 6.58 | 7.08 | 6.75 | 9 / 5 / 8 / 5 / 3 |
| Questions, LP | 6.96 | 7.35 | 7.18 | 7.06 | 6.82 | 6 / 3 / 6 / 6 / 9 |
| Questions, warm-up + LP | 6.96 | 7.09 | 7.41 | 7.38 | 6.68 | 3 / 0 / 6 / 12 / 9 |
| Reddit, ESO-GAD | 4.20 | 4.24 | 4.27 | 4.16 | 4.13 | 9 / 0 / 6 / 6 / 9 |
| Reddit, ESO-GAD-C | 4.20 | 4.17 | 4.05 | 3.97 | 3.97 | 8 / 7 / 7 / 6 / 2 |
| Reddit, LP | 4.20 | 4.39 | 4.23 | 4.31 | 4.19 | 7 / 2 / 9 / 3 / 9 |
| Reddit, warm-up + LP | 4.20 | 4.15 | 4.44 | 4.48 | 4.08 | 6 / 9 / 0 / 12 / 3 |
| Tolokers, ESO-GAD | 38.66 | 37.77 | 37.07 | 35.62 | 35.90 | 10 / 5 / 3 / 6 / 6 |
| Tolokers, ESO-GAD-C | 38.66 | 36.83 | 37.25 | 35.68 | 35.09 | 11 / 4 / 7 / 2 / 6 |
| Tolokers, LP | 38.66 | 37.77 | 38.02 | 37.95 | 37.02 | 8 / 1 / 6 / 0 / 15 |
| Tolokers, warm-up + LP | 38.66 | 38.34 | 37.94 | 37.78 | 37.61 | 6 / 5 / 16 / 0 / 3 |
| Weibo, ESO-GAD | 89.57 | 90.46 | 88.38 | 77.88 | 79.56 | 15 / 3 / 9 / 0 / 3 |
| Weibo, ESO-GAD-C | 89.57 | 90.07 | 88.50 | 80.78 | 81.32 | 14 / 6 / 7 / 0 / 3 |
| Weibo, LP | 89.57 | 89.80 | 90.29 | 90.10 | 89.16 | 12 / 6 / 9 / 0 / 3 |
| Weibo, warm-up + LP | 89.57 | 89.71 | 89.72 | 89.40 | 87.02 | 15 / 6 / 6 / 0 / 3 |

Findings.

1. **Warm-up + LP is the only source at or above BWGNN's level.** With the learned $\eta$ it is first in AUPRC (3 of 4 graphs, average rank 2.00, BWGNN 4.00); with the grid $\eta$ it is first in AUROC (2 of 4 graphs, rank 3.00, BWGNN 3.25). Per graph nothing is significant except Questions AUPRC (+0.62, 8 wins of 10, p = 0.049), one of 64 comparisons in the two tables.
2. **The $\eta$ grid does not help.** For LP and warm-up + LP the grid is worse than the learned $\eta$ on AUPRC (mean Δ −0.32 against −0.01, and −0.11 against +0.18). For ESO-GAD and ESO-GAD-C it is slightly less bad than the learned $\eta$ (−0.47 against −0.58 and −0.77) because it falls back to $\eta=0$, which is BWGNN, in 37 and 42 of 120 runs. This repeats the result of Nov 25 for ESO-GAD and extends it to the three other sources.
3. **The grid's choice is noise.** On every graph and source the chosen value is spread over the whole grid, and the value with the best mean test score is seldom the one chosen most often (warm-up + LP on Tolokers: $\eta=0.5$ is chosen 16 times of 30 and is 0.72 below $\eta=0$). A hundred validation nodes cannot rank five operators that differ by less than a point.
4. **ESO-GAD and ESO-GAD-C are below BWGNN under both rules**: in AUPRC on three graphs (ESO-GAD) or on three to four (ESO-GAD-C), with a mean of −0.47 to −0.77; ESO-GAD-C with the learned $\eta$ is last. On Tolokers ESO-GAD-C with the grid is 1.03 below BWGNN (1 win of 10, p = 0.006), ESO-GAD with the grid 0.93 below (p = 0.049).
5. **Large $\eta$ is harmful for the calibrator and harmless for label propagation.** At fixed $\eta=0.75$ and 1 ESO-GAD drops to 77.9 and 79.6 AUPRC on Weibo (BWGNN 89.57) and to 35.6 and 35.9 on Tolokers (38.66); the LP signature stays within 2.6 points of BWGNN at every $\eta$ on every graph, because it has almost no negative edges outside Weibo and accurate ones on Weibo.
6. **A fixed small $\eta$ would have done as well as either rule.** $\eta=0.5$ with warm-up + LP gives +0.45, +0.24, −0.72, +0.15 against BWGNN, the learned $\eta$ (which stays at 0.45 to 0.50) +0.62, +0.20, −0.26, +0.15.
7. **Rerun noise between processes**: range of the 10-split mean AUPRC over the three reruns 0.00 for BWGNN, up to 0.20 for ESO-GAD, 0.91 for ESO-GAD-C (Tolokers, learned $\eta$), 0.65 for LP with the grid, 0.41 for warm-up + LP with the grid, 0.14 for warm-up + LP with the learned $\eta$. The lead of warm-up + LP with the learned $\eta$ over BWGNN (+0.18 on average) is of the size of this noise.

Reading. The ordering the author saw is confirmed with three reruns and the grid added: warm-up + LP, then BWGNN, then ESO-GAD, then ESO-GAD-C. What separates the first two is 0.18 AUPRC points on average and no significant difference on any graph, so the supported statement is "label propagation as Phase 1 does not hurt where the calibrator does", not "it improves on BWGNN". Amazon and YelpChi are still not run.

### Learned-grid $\eta$: $\eta$ learned from several starts (Dec 1–2, third run)

Asked for by the author for LP and warm-up + LP: start from a grid of 3 or 5 values, train $\eta$ with the signed operator from each, report the run with the best validation AUPRC (ties to the smaller start). `run_eta_compare.py --sources "LP,warm-up + LP" --starts 0.1,0.25,0.5,0.75,0.9`. The 3-start rule uses 0.25, 0.5, 0.75 of the same runs; a third version adds BWGNN as a sixth member. The ends are 0.1 and 0.9 because $\eta=\mathrm{sigmoid}(\cdot)$ has no gradient at 0 and 1. BWGNN, the learned $\eta$ from 0.5 and the fixed grid are run in the same process. **Stopped by the author during the third rerun**: Reddit, Weibo and Tolokers have three reruns, Questions two (the third was cut at 6 of 10 splits and is left out). Output: `output/z2/learned_grid/`. About 24 minutes, 0.4 GPU-hours, peak 0.2 GB.

**AUPRC**: difference to BWGNN, ordered by the average rank among the eleven methods.

| Method | Questions | Reddit | Tolokers | Weibo | graphs above BWGNN | mean Δ | average rank | splits won / lost of 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LP, learned from 5 starts or BWGNN | +0.04 | +0.27 | −0.41 | +0.61 | 3 of 4 | +0.13 | 3.50 | 19 / 12 |
| LP, learned from 5 starts | +0.07 | +0.27 | −0.61 | +0.64 | 3 of 4 | +0.09 | 3.75 | 24 / 16 |
| warm-up + LP, learned $\eta$ (from 0.5) | +0.62 | +0.20 | −0.26 | +0.15 | 3 of 4 | **+0.18** | 4.00 | 26 / 14 |
| warm-up + LP, learned from 3 starts | +0.25 | +0.23 | −0.61 | +0.20 | 3 of 4 | +0.02 | 4.50 | 26 / 14 |
| LP, learned $\eta$ (from 0.5) | +0.23 | +0.08 | −0.99 | +0.72 | 3 of 4 | +0.01 | 5.75 | 22 / 18 |
| LP, learned from 3 starts | +0.14 | +0.13 | −1.08 | +0.64 | 3 of 4 | −0.04 | 6.25 | 20 / 20 |
| BWGNN | 6.96 | 4.20 | 38.66 | 89.57 | | | 6.75 | |
| warm-up + LP, learned from 5 starts | −0.02 | +0.25 | −0.71 | −1.55 | 1 of 4 | −0.51 | 7.38 | 24 / 16 |
| warm-up + LP, grid $\eta$ (fixed) | −0.15 | +0.19 | −0.49 | −0.05 | 1 of 4 | −0.12 | 7.50 | 23 / 14 |
| warm-up + LP, learned from 5 starts or BWGNN | −0.02 | +0.25 | −0.81 | −1.56 | 1 of 4 | −0.53 | 7.62 | 21 / 14 |
| LP, grid $\eta$ (fixed) | −0.33 | +0.10 | −1.45 | +0.46 | 2 of 4 | −0.31 | 9.00 | 18 / 18 |

**AUROC**: only two variants rank above BWGNN (4.00): LP from 5 starts or BWGNN (2.75; −0.06, +0.86, −0.26, −0.04) and warm-up + LP from 3 starts (3.75; −0.04, +0.74, −0.27, −0.12), each above BWGNN on one graph of four.

**Each start by itself**: test AUPRC, the $\eta$ at the selected epoch, and how often the 5-start rule chose it.

| Graph, source | start 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | chosen |
| --- | --- | --- | --- | --- | --- | --- |
| Questions, LP | 6.77 (η 0.10) | 6.86 (0.25) | 7.20 (0.50) | 7.25 (0.75) | 6.91 (0.90) | 2 / 2 / 4 / 4 / 8 of 20 |
| Questions, warm-up + LP | 6.95 (0.10) | 7.01 (0.25) | 7.59 (0.50) | 7.38 (0.75) | 7.10 (0.90) | 2 / 0 / 4 / 4 / 10 of 20 |
| Reddit, LP | 4.25 (0.09) | 4.23 (0.23) | 4.27 (0.45) | 4.17 (0.72) | 4.11 (0.89) | 11 / 4 / 4 / 6 / 5 of 30 |
| Reddit, warm-up + LP | 4.26 (0.09) | 4.28 (0.22) | 4.39 (0.45) | 4.40 (0.73) | 4.41 (0.89) | 9 / 6 / 3 / 6 / 6 of 30 |
| Tolokers, LP | 38.79 (0.09) | 37.47 (0.24) | 37.60 (0.48) | 37.90 (0.73) | 37.68 (0.90) | 12 / 9 / 0 / 6 / 3 of 30 |
| Tolokers, warm-up + LP | 38.36 (0.10) | 37.68 (0.23) | 38.41 (0.49) | 37.96 (0.74) | 37.50 (0.90) | 3 / 12 / 14 / 0 / 1 of 30 |
| Weibo, LP | 89.57 (0.10) | 89.80 (0.25) | 90.29 (0.50) | 90.11 (0.75) | 89.07 (0.90) | 12 / 6 / 9 / 3 / 0 of 30 |
| Weibo, warm-up + LP | 87.83 (0.10) | 89.71 (0.25) | 89.72 (0.50) | 89.40 (0.75) | 89.26 (0.90) | 17 / 4 / 9 / 0 / 0 of 30 |

Findings.

1. **The learned $\eta$ does not leave its start.** From 0.1, 0.25, 0.5, 0.75, 0.9 it ends at 0.09–0.10, 0.22–0.25, 0.45–0.50, 0.72–0.75, 0.89–0.90 on every graph and source. The learned-grid is the fixed grid without its end points, with the choice among the members again made on 100 validation nodes. This is the finding of `learn_eta_vs_fixed_eta.md` §8, now for the LP sources.
2. **It is better than the fixed grid and not better than one start at 0.5.** Mean difference to BWGNN in AUPRC, warm-up + LP: +0.18 (one start), +0.02 (3 starts), −0.51 (5 starts), −0.12 (fixed grid). LP: +0.01, −0.04, +0.09, −0.31. The gain over the fixed grid comes from dropping $\eta=1$, which the fixed grid picks often and which is the worst value for both sources (finding 5 of the second run).
3. **The chosen start is spread over the grid, and more members means more selection noise.** With warm-up + LP on Weibo the 0.1 start is chosen in 17 of 30 runs and is the worst one (87.83 against 89.57 for BWGNN): the 5-start rule ends at −1.55 with the three reruns 2.55 apart, where 3 starts give +0.20.
4. **One nominally significant cell:** LP on Weibo from 3 or 5 starts, +0.64 (8 wins of 10, p = 0.027), next to +0.72 (7 of 10, p = 0.105) from the single start. One of 80 comparisons, on the graph whose models are selected after one gradient step.
5. **Tolokers is below BWGNN for every variant** (LP from 3 starts −1.08, 2 wins of 10, p = 0.010).
6. **Nothing is reliably above BWGNN.** The best mean difference of a learned-grid rule is +0.13 AUPRC. The six rules that rank above BWGNN in AUPRC do so by +0.18 at most.

Reading. A grid of starts does not make $\eta$ learnable: the optimizer leaves $\eta$ where it is put, so every start-based rule is a selection among fixed operators, and the selection is the noisy part. The simplest rule, one start at 0.5, remains the best for warm-up + LP.

### Predictions against outcomes

| Graph | $r\sqrt{\bar d}$ | predicted | observed |
| --- | --- | --- | --- |
| Weibo | 7.1 | propagation works; a gain is possible | belief AUROC 0.992, smoothing lifts the warm-up from 0.905 to 0.989: **as predicted**. Detection through the signs: no gain, signs cost 1.5: **the possible gain did not appear** |
| Tolokers | 0.9 | borderline, no gain | LP 0.629, smoothing leaves the warm-up at 0.650 → 0.646; no gain: **as predicted** |
| Reddit | 0.1 | nothing to propagate | LP 0.611 (the trained BWGNN: 0.579, all at chance level in AUPRC); no gain: **as predicted** for detection |
| Questions | 0.05 | nothing to propagate | LP 0.530; smoothing lowers the warm-up's AUPRC from 7.1 to 5.4; no gain: **as predicted** |
| Amazon, YelpChi | 1.8, 0.7 | belief slightly better on Amazon; no gain | **not run** |

### Limits of this test

- **L1's block-model assumption does not hold on these graphs.** Propagating the true labels, the measured contrast after two hops is not $c_1^2$ but about $c_1$ or more (Tolokers 0.155, 0.154, 0.109 for one to three hops; Weibo 0.835, 0.762, 0.702; Questions 0.033, 0.148, 0.023). Two-hop walks return to their start, which carries the node's own label; an unlabeled node has no such label, so these numbers overstate what it receives. A diagnostic without returning walks was not run. L1 is a statement about the block model and its use for the real graphs is the heuristic $r\sqrt{\bar d}$, which ranked the four graphs correctly.
- **The assortativity here is a mean over nodes** (Weibo 0.835, Tolokers 0.155, Questions 0.033, Reddit −0.006); the audit's is a mean over edges (0.748, 0.092, 0.021, −0.027). The prediction table uses the audit's.
- **Weibo is selected after one gradient step** in 7 of 10 splits; its Phase 2 differences describe a network at initialization (`todo_z2.md` §9.1).
- **The repeats were run inside one process and are nearly identical** (range of the 10-split mean 0.00 for most methods, at most 0.15, one control 0.61). The larger rerun noise seen on Nov 30 was between separate processes and is not measured here.
- **L3 and L4 were checked on the synthetic graph only**; no trained propagation-loss signature and no second warm-up round was run on real data, because both are fixed by the statements.
- $\alpha$ was chosen on the validation labels from three values and the calibration fitted on 100 training nodes; no other setting was tried.

### Assessment

The theory background is sound and simple: the signature that label propagation extracts is a product form (L2), so the signed operator receives pseudo-labels and a reweighting, and the quality of the pseudo-labels is governed by the assortativity of the unsigned graph (L1). Iterating the warm-up (L3) or training the signature through a propagation loss (L4) cannot change this. The four graphs behave accordingly: no heterophily is extracted where the graph is label-neutral, and where the graph is assortative the propagated belief is a better detector than anything Phase 2 makes of it.

As a method for the paper, ESO-LP does not work: it does not beat BWGNN on any of the four graphs. Two things are worth keeping. The propagated belief on Weibo (AUPRC 95.0 against 89.6) says that Weibo's result in the main table is limited by the training protocol, not by the operator. And the oracle rows complete the Amazon picture of `z2_theory.md`: true signs are worth 55 to 96 AUPRC points on Tolokers, Questions and Reddit, so the missing piece everywhere is a source of pair evidence, which label propagation is not.

Cost: 19.4 minutes of timed work, about 0.35 GPU-hours, peak 2.5 GB.

## Related work the statements build on

From memory, not re-checked for this note; to be read before any of it is cited.

- Label propagation as a smoothness (homophily) prior: Zhu, Ghahramani and Lafferty (ICML 2003), harmonic functions and class mass normalization; Zhou et al. (NeurIPS 2003), local and global consistency. L1 quantifies the prior: the rate is $r$.
- Predict, then propagate: Gasteiger et al. (APPNP, ICLR 2019); Huang et al. (Correct and Smooth, ICLR 2021). The "warm-up + LP" variant is of this kind.
- Label propagation to learn edge weights: Wang and Leskovec (GCN-LPA, 2020) train edge weights so that propagated labels fit, which raises intra-class weights. L4 is the signed version of the question of what such a loss identifies.
- Propagation with a compatibility matrix on heterophilic graphs: Gatterbauer et al. (LinBP, VLDB 2015); Zhu et al. (CPGNN, AAAI 2021). $H$ of L1 is that matrix; when its second eigenvalue $r$ is near 0 it carries no information either way.
- Predicted labels used to treat edges in graph anomaly detection: H2-FDetector (Shi et al., WWW 2022), GHRN (Gao et al., WWW 2023), pseudo-label edge handling in ConsisGAD (ICLR 2024). All derive the edge decision from the two endpoints' predictions, the case of L2.
- Balance and switching: Harary (1953); the references of `z2_theory.md` for synchronization.
