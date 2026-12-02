# Z2 branch: plan for a working method on the benchmark graphs

Nov 29, 2026 · branch `Z2` · follows `z2_theory.md` (Z1–Z6 and the Amazon test) · status (Nov 30): step 0 (the audit) run, results in §8; ESO-GAD-C (off-manifold columns, asked for by the author) tested on Reddit, Weibo and Tolokers, no reproducible effect, §9; steps 1–5 not started; summary in §10

## 1. What the theory fixes

1. **Signs computed from the two endpoints' node beliefs add nothing** (Z2). ESO-GAD's calibrator, ver02 and their variants are of this kind, and none differed from $\eta=0$.
2. **The operator needs evidence about the pair whose errors are not shared by all edges of a node** (Z5, Z6). Independent evidence that is right 55% of the time was worth +4.8 AUPRC on Amazon.
3. **Information cannot be created**: no reweighting, sampling or post-processing of node beliefs turns them into pair evidence. The method therefore has to read something the benchmark records about a pair.
4. **Design criterion (generalizes Z6; in the note since Nov 30 as "Z6, general form", with its proof and a numerical check).** For any real signature $W$, with $t=D^{1/2}\bar y$ and $f_u$ the share of the absolute edge weight at $u$ whose sign disagrees with the truth,
   $$L_W\,t=\mathrm{diag}(2f_u)\,t.$$
   The label vector is close to an eigenvector when $f_u$ is small and about equal over the nodes, in particular **equal for anomalies and normal nodes**. On the unsigned graphs $f_u$ is the heterophily of the node: about 0.9 for an anomaly and 0.05 for a normal node on Amazon. That gap, not edge accuracy, is what a signature has to close.

## 2. What the benchmark files contain about a pair (inspected Nov 29, no labels, no training)

| Graph | Mean degree | Pair-level observations available |
| --- | --- | --- |
| Amazon | 740 | three relations; DGL's multi-relation file is node-aligned with the GADBench file (features and labels equal, union of relations = the GADBench pairs); 7 relation patterns |
| YelpChi | 167 | three relations, node-aligned in the same way; 4 patterns |
| Weibo | 49 | direction: 15% of the edges are reciprocated |
| Tolokers | 44 | stored one-way (reciprocity 0): direction carries nothing |
| Questions | 3 | stored one-way |
| Reddit | 14 | none found yet |
| T-Finance | 1,079 | none found yet (excluded from runs, author, Nov 24) |
| all | | an edge attribute `count` in every file, not yet examined |

Label-free structural statistics (overlap, curvature, diffusion distance) were measured on Amazon only and carried no pair-specific signal there.

## 3. Method: a signature from observed pair covariates

Working name: Z2-BWGNN. Phase 2 (the Beta-wavelet bank on the signed operator, absolute-degree normalization, self-loops 1) is unchanged; only the signature changes, and no node belief enters it.

1. **Pair covariate** $c(u,v)$: a symmetric, label-free, discrete observation of the pair (relation pattern; reciprocated or not; a bucket of `count`).
2. **Label assortativity of each covariate value**, from training labels only: $r_c=H_c[1]-H_c[0]$, with $H_c[i]$ the probability that the other endpoint of a $c$-edge is an anomaly when this endpoint has class $i$. Estimated from the edges that start at the 100 labeled nodes, the other endpoint's class taken from its label if it has one and from the cross-fitted node posterior otherwise. $r_c>0$: endpoints agree more than chance; $r_c\approx0$: the edge says nothing about the labels (camouflage); $r_c<0$: they agree less than chance.
3. **Signature** $W_{uv}=r_{c(u,v)}$. Uninformative edge types are switched off, anti-assortative ones get a negative weight. Variants for the ablation: $\tanh^{-1}r_c$ (log-likelihood weight), and the weights that minimize the estimated spread of $f_u$ between the classes (the criterion of §1.4).
4. **Certificate.** Bootstrap over the labeled nodes. If no covariate value has an assortativity that differs from the pooled one with confidence, the method is BWGNN ($W=1$). Model selection between the signature and $W=1$ on validation AUPRC is the second safeguard (ties to BWGNN).
5. **Slot for per-edge signed observations** (a rating, a trust value): enters as $W_{uv}=\pm$ with its estimated reliability, the setting of Z3 and Z6. No GADBench graph has one.

What this is not: a learned edge classifier. It has at most a handful of parameters per graph, each an average over thousands of edges.

## 4. Steps, gates and cost

| Step | Content | Gate / stop rule | Cost |
| --- | --- | --- | --- |
| 0 | **Audit** (all labels, no training). Per graph and covariate value: size, true $H_c$ and $r_c$, and for the unsigned and the candidate signatures the error mass $f$ of anomalies and of normal nodes and the residual of the label vector | A graph goes on only if a signature brings the anomalies' $f$ below 1/2 or cuts the residual clearly. Otherwise the method's answer for that graph is BWGNN, and that is reported | minutes, CPU / one GPU pass |
| 1 | **Estimator from 100 labels**: `pair_signature.py` (covariates, $H_c$, $r_c$, bootstrap, certificate), a synthetic multi-relation graph for the CPU check, the leak check, and the general identity of §1.4 added to `z2_sync_check.py` | Estimated $r_c$ against the true one over the 10 splits: right sign and order for the values that matter | half a day; seconds per split |
| 2 | **Detection on Amazon and YelpChi**, 10 shipped splits, against the baselines and controls of §5 | Reliable gain over BWGNN (paired test over splits) on at least one graph, and not explained by the controls | under 0.5 GPU-hours |
| 3 | **The other graphs**: Weibo (direction), `count` where it is informative; fallback elsewhere | Never significantly worse than BWGNN | under 0.5 GPU-hours |
| 4 | **Ablations**: weight form, certificate off, true $r_c$ as a reference, Beta order 2 and 4 (the band of Z6) | | under 0.5 GPU-hours |
| 5 | **Theory**: the general identity with proof; the statement for soft, class-dependent error mass; tables and text | | no compute |

## 5. Comparison

- **Protocol**: GADBench semi-supervised, 100 labels, the 10 shipped splits, one seed per split shared by all runs, early stopping on validation AUPRC; AUROC, AUPRC, Rec@K; paired Wilcoxon over splits; one rerun to report the noise floor.
- **BWGNN (homogeneous)**: the same code at $\eta=0$.
- **BWGNN (heterogeneous)**: one filter bank per relation, as in the original code (`homo=0`), run under this protocol. Needed on Amazon and YelpChi: without it a gain could be credited to "using relations" rather than to the signature.
- **ESO-GAD**: the paper's calibrator with the learned $\eta$ (the WSDM setting) and with $\eta$ selected on validation (this branch's default).
- **Controls**: the covariate permuted over the pairs; magnitudes only ($|r_c|$, no sign); relations reweighted by validation without the estimator; $r_c$ from all labels (oracle reference, marked as such).
- **Reference** from `z2_theory.md`: true signs and independent flips on the same splits (oracle-only).

## 6. What I expect, and what could make this fail

- **YelpChi**: the best chance. The same-user relation is reported as strongly assortative (label similarity 0.90) and is 1.3% of the edges, so the merged graph buries it. The heterogeneous BWGNN may capture much of the same gain; the contribution would then be the principled weighting with a certificate, not the use of relations.
- **Amazon**: uncertain. The reported label similarities (0.19 / 0.04 / 0.03) suggest that no relation makes an anomaly's neighbourhood assortative; if the audit confirms it, the theory predicts no gain and the method returns BWGNN.
- **The five single-relation graphs**: BWGNN by certificate, unless `count` or direction turns out informative.
- **Likely main table**: a gain on one or two graphs, ties elsewhere, ESO-GAD equal to BWGNN. That supports the theory (signs help exactly where pair evidence exists) more than it supports a new state of the art.

## 7. Decisions for the author

1. **Scope.** If a win on one or two graphs is not enough for ICML, the theory points to benchmarks that record something about each pair: edge types and timestamps (DGraph-Fin), observed ratings or trust values (signed fraud graphs), direction of payment (Elliptic, already in the data folder). Recommendation: decide after step 2, and add two such graphs if step 2 is positive on YelpChi only.
2. **T-Finance** stays excluded unless told otherwise.
3. **Relations from DGL's files** are used for Amazon and YelpChi (node-aligned with GADBench, checked).

## 8. Step 0: results of the audit (Nov 29)

`wsdm-2026/BWGNN_codebase/z2_audit.py`; output in `output/z2/audit/` (`summary.md`, one JSON per graph). Analysis with all labels, no training, 64 s for the six graphs. The signatures below use the true assortativities, so they are upper references for an estimator from 100 labels.

**The edges of most benchmark graphs are label-neutral.** Share of heterophilic edges, and what the degrees alone would give:

| Graph | heterophilic edges | by chance at these degrees | P(neighbor anomalous) at an anomaly / at a normal node | wrong-sign share of an anomaly's edges, unsigned |
| --- | --- | --- | --- | --- |
| Amazon | 0.051 | 0.054 | 0.086 / 0.026 | 0.914 |
| YelpChi | 0.227 | 0.239 | 0.184 / 0.132 | 0.816 |
| Questions | 0.160 | 0.164 | 0.109 / 0.088 | 0.891 |
| Reddit | 0.053 | 0.052 | 0.000 / 0.027 | 1.000 |
| Tolokers | 0.405 | 0.447 | 0.398 / 0.306 | 0.602 |
| Weibo | 0.023 | 0.093 | 0.760 / 0.012 | 0.240 |

Only Weibo's edges carry label information of their own. Reddit is bipartite (no anomaly is adjacent to an anomaly).

**Assortativity of the pair covariates** (P(neighbor anomalous) at an anomaly minus at a normal node):

| Graph | covariate value | share of the edges | at an anomaly | at a normal node | assortativity |
| --- | --- | --- | --- | --- | --- |
| YelpChi | same user (R-U-R) | 1.28% | 0.909 | 0.002 | **+0.907** |
| YelpChi | same product and month (R-T-R) | 10.27% | 0.155 | 0.145 | +0.010 |
| YelpChi | same product and rating (R-S-R) | 83.81% | 0.184 | 0.132 | +0.051 |
| YelpChi | R-T-R and R-S-R | 4.65% | 0.223 | 0.132 | +0.091 |
| Amazon | U-P-U alone | 1.76% | 0.196 | 0.234 | −0.038 |
| Amazon | U-S-U alone | 74.98% | 0.062 | 0.023 | +0.039 |
| Amazon | U-V-U alone | 13.31% | 0.068 | 0.028 | +0.040 |
| Amazon | U-P-U and U-V-U | 0.07% | 0.410 | 0.021 | +0.389 |
| Amazon | all three | 0.38% | 0.187 | 0.003 | +0.183 |
| Weibo | reciprocated | 8.14% | 0.932 | 0.012 | +0.920 |
| Weibo | one-way | 91.86% | 0.703 | 0.012 | +0.691 |
| Weibo | overlap, lowest to highest quintile | 20% each | 0.235 → 0.936 | 0.017 → 0.008 | +0.218 → +0.927 |
| Tolokers | overlap quintiles | 20% each | 0.376 → 0.454 | 0.348 → 0.319 | +0.028 → +0.135 |
| Questions | overlap buckets | | 0.064 → 0.163 | 0.061 → 0.140 | −0.026 → +0.023 |

**The gate** (the wrong-sign share of an anomaly's edge weight has to fall below 1/2, with coverage):

| Graph | unsigned | best signature over all edges | best single covariate value | anomalies it reaches | Verdict |
| --- | --- | --- | --- | --- | --- |
| Amazon | 0.914 | 0.828 (relations, $W=r$) | 0.590 (U-P-U and U-V-U) | 9.5% | **fail** |
| YelpChi | 0.816 | 0.790 (relations, $W=r$) | **0.091** (same user) | 18.2% (and 57.6% of the normal nodes) | **pass for the covered nodes only** |
| Weibo | 0.240 | 0.180 (overlap, $W=r$) | 0.064 (highest overlap quintile) | 96.5% | already below 1/2; little room |
| Tolokers | 0.602 | 0.592 | 0.546 | 56.0% | **fail** |
| Questions | 0.891 | none | 0.837 | 27.8% | **fail** |
| Reddit | 1.000 | none | none | | **fail** (bipartite) |

Readings.

1. **Amazon: no pair evidence.** Under every relation at least 59% of an anomaly's neighbours are normal, and the two patterns that are assortative hold 0.45% of the edges. The theory predicts no gain from relations, and the heterogeneous BWGNN should not gain for this reason either.
2. **YelpChi: one covariate is almost a label.** A same-user edge joins two reviews of the same class 91% of the time at an anomaly and 99.8% at a normal review. It reaches 18% of the anomalies. Weighted by assortativity over all edges it is drowned: R-S-R has 65 times its volume, so $W=r$ leaves the anomalies' wrong-sign share at 0.79. The signature has to keep the same-user edges as their own channel, not a pooled weight.
3. **Weibo is the homophilous case.** The unsigned operator already has the anomalies at 0.24 and label spreading alone reaches AUROC 0.99; overlap and reciprocity grade the edges well, but there is little left to gain.
4. **Tolokers, Questions, Reddit: nothing.** Neighbourhood overlap, the only label-free pair statistic available there, does not separate the classes.
5. **The training-free spreading proxy is not informative for sparse channels** (same-user edges alone: AUROC 0.503): 100 seeds do not reach the nodes. It is not used for the gate.
6. **The residual of the label vector can be lowered trivially by shrinking all edge weights**, because the self-loop then dominates (Questions: 0.463 to 0.137 with no information). The gate uses the wrong-sign share of the edge weight, which does not have this defect; the criterion of §1.4 needs a normalization before it is used as an objective.

**Consequences for the plan.**

- Step 2 is worth running on YelpChi (same-user channel) and, as a ceiling check, Weibo (overlap-weighted). Amazon stays in as the case where the theory predicts no gain. The other three are BWGNN by certificate.
- §3.3 changes: a covariate value enters as its own channel when its assortativity is high and its coverage partial (the same-user edges), and as a weight otherwise. The pooled $W=r$ rule is kept as an ablation.
- The decision of §7.1 moves forward. On these six graphs the largest possible effect is bounded by one relation reaching 18% of YelpChi's anomalies; the +16 AUPRC of the oracle signs has no counterpart in what the files record. A paper whose positive claim rests on signs needs at least one benchmark that records per-edge evidence.
- Not audited: a two-hop covariate for Reddit (users who post in the same subreddits), T-Finance, Elliptic.

## 9. ESO-GAD-C: off-manifold edge columns in the paper's calibrator (Nov 29)

Asked for by the author: keep the learned calibrator and the learned $\eta$ of the paper, and only add an information source for heterophilic edges. Code: `offmanifold.py` (label-free local charts on 2-hop balls, 32 principal directions, tangent rank 8; the node evidence $\ell_u$ of the note's Eq. (1) with the displacement estimated from the labeled anomalies; six symmetric edge columns: $|\ell_u-\ell_v|$, its square, $\ell_u+\ell_v$, its square, and the difference and sum of the tangent-space distances), `run_esogad_c.py` (the comparison), and an optional `fold_columns` argument in `edge_calibration.py` / `main_gadbench.calibrate` (unchanged behaviour without it). The columns of fold model $j$ use the labeled anomalies outside fold $j$ only; flipping every label outside the training set leaves the columns and the scores bit-identical (`--check leak`). `theory_check.py synthetic`: 41 of 41.

Weibo and Reddit, 10 shipped splits, learned $\eta$ from 0.5, one seed per split; output in `output/z2/esogad_c/`.

| | Reddit AUPRC | Δ vs BWGNN | Weibo AUPRC | Δ vs BWGNN |
| --- | --- | --- | --- | --- |
| BWGNN ($\eta=0$) | 4.20 ± 0.54 | | 89.57 ± 2.73 | |
| ESO-GAD | 4.25 ± 0.68 | +0.05 (5 / 5, p = 0.85) | 88.28 ± 1.73 | −1.29 (1 / 9, p = 0.084) |
| ESO-GAD-C | 4.19 ± 0.68 | −0.01 (5 / 5, p = 0.49) | 88.52 ± 1.43 | −1.05 (1 / 9, p = 0.084) |
| ESO-GAD-C, columns permuted over pairs | 4.14 ± 0.54 | −0.05 (6 / 4, p = 0.92) | 88.44 ± 1.82 | −1.13 (1 / 9, p = 0.084) |

ESO-GAD-C against ESO-GAD: −0.06 on Reddit (3 / 7, p = 0.49), +0.24 on Weibo (7 / 3, p = 0.43). The permuted control gives +0.16 on Weibo, so the +0.24 is not the columns.

| Edge scores (held-out edges, all labels) | Reddit: ESO-GAD → C | Weibo: ESO-GAD → C |
| --- | --- | --- |
| edge AUROC | 0.504 → 0.497 | 0.650 → 0.659 |
| Brier | 0.069 → 0.083 | 0.042 → 0.042 |
| P(AN > AA) | no AA edge | 0.280 → 0.278 |
| wrong-sign share of an anomaly's edge weight at $\eta=1$ (unsigned graph: 1.000 / 0.240) | 0.988 → 0.970 | 0.665 → 0.670 |
| the evidence $\ell$ as a node score, test AUROC | 0.567 | 0.546 |

- **The columns change nothing on either graph**, in detection or in the edge scores.
- **The evidence is a weak node score here** (AUROC 0.55 to 0.57), weaker than what the calibrator already reads from the raw features. The chart settings were fixed in advance and not tuned.
- **On Weibo the calibrator hurts, with or without the columns.** The unsigned graph has an anomaly's wrong-sign share at 0.24; the calibrated signature raises it to 0.67, because it scores anomaly–anomaly edges highest (mean $q$ 0.58 against 0.23 on AN edges) and 76% of an anomaly's edges are of that kind. This is the AA / AN inversion on the one graph where it matters.
- **The learned $\eta$ stays at its start** (0.47 to 0.52), as in every earlier run.
- **Cost**: 3.3 minutes for both graphs, 0.06 GPU-hours. Per split: charts 0.02 s and 0.37 s once per graph, Phase 1 0.68 s on Reddit and 4.06 → 4.14 s on Weibo, Phase 2 0.5 to 0.6 s. Peak 7.4 GB on Weibo, three times my estimate: the descriptor is copied once per fold model.

### 9.1 Check of these results (Nov 29)

Asked for by the author. Output of the corrected run: `output/z2/esogad_c_fixed/`; the tables of §9 are the first run and are kept as a record.

1. **The run reproduces.** BWGNN and ESO-GAD (learned $\eta$) agree split by split with the run of Nov 25 (`output/phase1/eta_grid/`): largest difference 0.0000 on Weibo and 0.0006 on Reddit in test AUPRC. All five fold models were trained in every split, and negative edges appear only in the splits where the learned $\eta$ ended above 0.5.

2. **A flaw in the first implementation, corrected.** `fit_charts` reduced the features to 32 principal directions and discarded the rest. On Weibo that rest is where the anomalies are: the squared norm of the standardized features alone has node AUROC 0.80, the chart evidence 0.58 to 0.63, the feature-only posterior the calibrator can form 0.85 to 0.91. The distance from the principal subspace was added as a label-free quantity (`out`, two more edge columns, eight in all). On Weibo it is a strong node score (AUROC 0.814) and its two edge columns have edge AUROC 0.70 for heterophily.

   Corrected run, 10 splits:

   | | Reddit AUPRC | vs ESO-GAD | Weibo AUPRC | vs ESO-GAD |
   | --- | --- | --- | --- | --- |
   | BWGNN | 4.20 ± 0.54 | | 89.57 ± 2.73 | |
   | ESO-GAD | 4.25 ± 0.68 | | 88.28 ± 1.73 | |
   | ESO-GAD-C (eight columns) | 4.07 ± 0.57 | −0.18 (2 / 8, p = 0.28) | 88.53 ± 1.60 | +0.25 (7 / 3, p = 0.28) |
   | ESO-GAD-C, columns permuted | 4.24 ± 0.49 | −0.00 (6 / 4, p = 0.63) | 88.65 ± 1.53 | +0.37 (6 / 4, p = 0.38) |

   The conclusion does not change: no difference from ESO-GAD, and the permuted control does as well.

3. **On Weibo the calibrator is worse than one of its inputs.** The added column alone separates heterophilic edges at AUROC 0.70; the calibrator trained with it reaches 0.659 (0.650 without). The limit is the training target, not the information: with the paper's rule the unlabeled endpoint of a singly-labeled edge is taken as normal, which on a graph where 76% of an anomaly's neighbours are anomalies is wrong most of the time, and produces the high scores on anomaly–anomaly edges.

4. **Weibo is evaluated after one gradient step.** The selected epoch is 0 in 8 or 9 of the 10 splits for every method. The training curve of BWGNN on splits 0 to 2: test AUPRC 0.93 / 0.89 / 0.91 after the first step, 0.55 / 0.26 / 0.47 after ten, 0.60 / 0.24 / 0.31 after sixty, with the training loss at $10^{-8}$. Weibo's features are not normalized (column standard deviations up to 95, entries up to 1,250) and the model memorizes the 100 labels at once. The GADBench code does not normalize features for its GNN detectors either, so this is the protocol and not a bug of this pipeline; but every Weibo number here, the paper's included, describes a network one step from its initialization, and differences between operators there should be read with that in mind.

5. **Reddit is at chance for everything.** Test AUPRC 4.2% at an anomaly rate of 3.3%; the feature-only posterior has node AUROC 0.55 to 0.58, degree 0.55. No method can be told apart on this graph under this protocol.

Cost of the check: 3.5 minutes for the corrected run and under a minute for the curves, 0.07 GPU-hours.

### 9.2 Tolokers (Nov 30)

Same script and settings (`run_esogad_c.py --datasets tolokers`, the corrected features), 10 shipped splits; output in `output/z2/esogad_c_fixed/`. Tolokers has 10 features, so nothing is discarded by the reduction and the two `out` columns are constant.

| | AUROC | AUPRC | Δ AUPRC vs BWGNN | Δ AUPRC vs ESO-GAD |
| --- | --- | --- | --- | --- |
| BWGNN | 70.50 ± 2.37 | 38.66 ± 2.12 | | |
| ESO-GAD | 69.65 ± 2.97 | 37.72 ± 3.35 | −0.95 (5 / 5, p = 0.28) | |
| ESO-GAD-C | 69.22 ± 3.08 | 36.88 ± 2.90 | **−1.78 (0 / 10, p = 0.002)** | **−0.83 (2 / 8, p = 0.037)** |
| ESO-GAD-C, columns permuted | 69.97 ± 2.98 | 37.99 ± 3.19 | −0.67 (4 / 6, p = 0.56) | +0.27 (3 / 7, p = 0.56) |

| Edge scores | ESO-GAD | ESO-GAD-C |
| --- | --- | --- |
| edge AUROC | 0.588 | 0.587 |
| Brier | 0.273 | 0.284 |
| P(AN > AA) | 0.437 | 0.445 |
| wrong-sign share at anomalies / normal nodes, $\eta=1$ (unsigned: 0.602 / 0.306) | 0.603 / 0.279 | 0.597 / 0.281 |
| negative edges at $\eta=1$ | 24.1% | 23.6% |

- **Unlike Weibo and Reddit, this graph is a real test**: the model is selected at epoch 7 to 21 in most splits and BWGNN is far from both chance and ceiling.
- **ESO-GAD-C is worse than ESO-GAD and than BWGNN.** Below BWGNN in all 10 splits; below ESO-GAD in 8 of 10; below its own permuted control by 1.11 (2 wins of 10, p = 0.049). The permuted control does not differ from ESO-GAD, so the loss comes from the content of the columns.
- **The columns do not improve the edge scores** (AUROC unchanged, Brier slightly worse). The evidence $\ell$ is a node score of AUROC 0.593; the tangent-space distance is at chance (0.499).
- **Checks**: BWGNN reproduces the Nov 25 run exactly; ESO-GAD differs from it by at most 0.9 points in one split (37.72 against 37.64 in the mean), which is the size of the rerun noise. The effect on ESO-GAD-C is of that order per split, consistent in sign, and not corrected for the number of comparisons made in this section.
- Cost: 2.0 minutes of timed work, 0.04 GPU-hours; Phase 1 3.25 s (ESO-GAD) and 3.26 s (ESO-GAD-C) per split, Phase 2 0.66 s and 0.75 s; peak 1.0 GB.

**Across the three graphs**: ESO-GAD-C against ESO-GAD is −0.18 (Reddit), +0.25 (Weibo), −0.83 (Tolokers). The off-manifold columns do not help on any of them and hurt on the one graph where the comparison has resolution.

### 9.3 Does the descriptor need more labels? Label-budget and chart-size sweep on Tolokers (Nov 30)

Hypothesis put to the test: the displacement behind the evidence $\ell$ is estimated from 16 labeled anomalies per fold, so the evidence, and with it the columns, should sharpen once the labeled anomalies clearly outnumber the chart directions (more labels, or fewer directions).

Design: `run_esogad_c.py --datasets tolokers --budgets 100,300,1000 --r 10,8,4`. Nested labeled sets: the shipped 100 labels of a split, plus nodes drawn from its test set with 20% anomalies; the test set is the shipped one minus all 900 drawn nodes (10,658 nodes), the same for every budget; validation set as shipped. 10 splits, learned $\eta$. Outside the paper's protocol: a label-budget analysis. Output: `output/z2/esogad_c_budget/`.

| labels (anomalies) | chart directions | evidence $\ell$: node AUROC | edge AUROC: ESO-GAD → C | AUPRC: BWGNN | ESO-GAD | ESO-GAD-C | C − ESO-GAD | C − permuted control | C − BWGNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 (20) | 10 | 0.593 | 0.588 → 0.586 | 38.97 | 37.95 | 37.91 | −0.04 (p = 0.63) | +0.15 (p = 0.38) | −1.06 (p = 0.19) |
| 100 (20) | 8 | 0.592 | 0.588 → 0.587 | 38.97 | 37.59 | 36.94 | −0.65 (p = 0.49) | −1.20 (p = 0.049) | −2.03 (p = 0.084) |
| 100 (20) | 4 | 0.599 | 0.588 → 0.585 | 38.97 | 37.91 | 37.34 | −0.56 (p = 0.064) | +0.32 (p = 0.63) | −1.63 (p = 0.006) |
| 300 (60) | 10 | 0.562 | 0.616 → 0.613 | 41.47 | 41.43 | 41.30 | −0.13 (p = 0.56) | +0.59 (p = 0.70) | −0.17 (p = 0.77) |
| 300 (60) | 8 | 0.563 | 0.616 → 0.613 | 41.61 | 41.16 | 41.58 | +0.41 (p = 0.43) | +0.58 (p = 0.38) | −0.03 (p = 1.00) |
| 300 (60) | 4 | 0.563 | 0.616 → 0.611 | 41.59 | 41.39 | 41.63 | +0.23 (p = 0.92) | +0.49 (p = 0.43) | +0.04 (p = 0.92) |
| 1,000 (200) | 10 | 0.571 | 0.640 → 0.641 | 44.40 | 44.06 | 43.48 | −0.57 (p = 0.77) | −0.35 (p = 0.77) | −0.91 (p = 0.38) |
| 1,000 (200) | 8 | 0.568 | 0.640 → 0.641 | 44.63 | 44.13 | 44.50 | +0.37 (p = 0.49) | +0.69 (p = 1.00) | −0.13 (p = 0.49) |
| 1,000 (200) | 4 | 0.581 | 0.640 → 0.639 | 44.52 | 43.75 | 44.93 | +1.18 (8 / 2, p = 0.084) | +1.21 (8 / 2, p = 0.027) | +0.41 (p = 0.77) |

The one cell that looked positive (1,000 labels, 4 directions) was rerun twice with the same seeds and settings (`esogad_c_budget_rep1`, `_rep2`):

| | BWGNN | ESO-GAD | ESO-GAD-C | permuted | C − ESO-GAD | C − permuted | C − BWGNN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| first run | 44.52 | 43.75 | 44.93 | 43.72 | +1.18 (8 / 2, p = 0.084) | +1.21 (8 / 2, p = 0.027) | +0.41 |
| rerun 1 | 44.78 | 43.94 | 44.52 | 43.62 | +0.59 (5 / 5, p = 0.92) | +0.90 (5 / 5, p = 0.49) | −0.26 |
| rerun 2 | 44.49 | 44.06 | 43.82 | 43.86 | −0.23 (3 / 7, p = 0.32) | −0.04 (4 / 6, p = 0.70) | −0.67 |
| mean of the three, per split | 44.60 | 43.92 | 44.43 | 43.73 | +0.51 (5 / 5, p = 0.77) | +0.69 (8 / 2, p = 0.13) | −0.17 (3 / 7, p = 0.43) |

Findings.

1. **The hypothesis is not supported.** The evidence does not sharpen: its node AUROC is 0.59 to 0.60 with 20 labeled anomalies and 0.56 to 0.58 with 60 or 200, for every chart size. It is limited by its model (one displacement of the anomalies in chart coordinates), not by how many anomalies the displacement is estimated from. My estimate that about 1,000 labels would be the scale at which it kicks in was wrong for this graph.
2. **No label budget and no chart size gives a reliable gain.** Of the nine cells one is nominally positive against its control and one nominally negative, among 27 uncorrected comparisons, and the positive one does not survive two reruns.
3. **Correction to §9.2.** The loss of ESO-GAD-C on the shipped Tolokers splits (−0.83, p = 0.037) is not reproduced by the same configuration here (100 labels, 10 directions: −0.04). The four runs at 100 labels give −0.83, −0.04, −0.65 and −0.56: no sign of a gain, and a small loss that is not established. The 0-of-10 against BWGNN of §9.2 becomes 3-of-10 here.
4. **Rerun noise is larger than the effects being tested.** Phase 1 is not deterministic on the GPU. Over the three identical runs the 10-split mean moves by 0.30 for ESO-GAD, 0.29 for BWGNN at this budget and 1.11 for ESO-GAD-C. A paired test over the splits of one run ignores this, so a single-run p-value near 0.05 is not evidence. Comparisons at this resolution need several reruns averaged per split, or a deterministic Phase 1.
5. **ESO-GAD does not beat BWGNN at any budget**: −1.0 to −1.4 with 100 labels, −0.0 to −0.4 with 300, −0.3 to −0.8 with 1,000, none significant.
6. **More labels help every method equally**: BWGNN 39.0 → 41.5 → 44.5 AUPRC, the calibrator's edge AUROC 0.588 → 0.616 → 0.640 with or without the columns. The label-free tangent-space distance stays at chance.

Cost: 19.9 minutes for the sweep and 4.6 for the two reruns, 0.41 GPU-hours; peak 1.0 GB.

## 10. Where the branch stands (Nov 30)

| Question | Answer | Where |
| --- | --- | --- |
| Do the benchmark files record pair evidence? | On one graph: YelpChi's same-user relation (wrong-sign share 0.091 at the anomalies it reaches, 18.2% of them). Amazon, Tolokers, Questions and Reddit fail the gate; Weibo is already assortative | §8 |
| Do off-manifold columns give the paper's calibrator such evidence? | No. Reddit −0.18, Weibo +0.25 against ESO-GAD (the permuted control: −0.00, +0.37); Tolokers at 100 labels −0.83, −0.04, −0.65, −0.56 over four runs | §9, §9.1, §9.2 |
| Does the descriptor need more labels? | No. The evidence's node AUROC is 0.59 to 0.60 at 100 labels and 0.56 to 0.58 at 300 and 1,000; no cell of the sweep gives a reliable gain; the one nominally positive cell (+1.18) averages +0.51 over three runs with 5 wins of 10 | §9.3 |
| Does ESO-GAD beat BWGNN on these three graphs? | No: Reddit +0.05, Weibo −1.29, Tolokers −1.4 to −0.0 over three budgets, none significant | §9, §9.3 |
| How large is the rerun noise? | 0.3 AUPRC on the 10-split mean for ESO-GAD and BWGNN, 1.1 for ESO-GAD-C: Phase 1 is not deterministic on the GPU. Single-run p-values near 0.05 are not evidence | §9.3 |

Withdrawn: the statement of §9.2 that ESO-GAD-C is worse than ESO-GAD on Tolokers (−0.83, p = 0.037). It is kept above as a record and corrected in §9.3.

Open, in the order I recommend (each needs a go-ahead):

1. Step 2 on YelpChi (same-user channel), with Weibo as the ceiling check and Amazon as the predicted null, each configuration run three times and averaged per split.
2. The scope decision of §7.1: add benchmarks with per-edge evidence, or frame the paper as a characterization with a certificate.
3. A deterministic Phase 1 (or the averaging rule) as the standard for every later comparison, the paper's tables included.

GPU-hours used on this branch: 0.17 (Amazon test) + 0.58 (§8 and §9), of about 6.4 over all branches.

## 11. Label propagation as the warm-up Phase 1 (Dec 1)

Asked for by the author. Theory (five statements), code, results and assessment: `lp_warmup.md`. In one paragraph: the edge heterophily extracted from propagated beliefs is a product form, so Z2 applies exactly; outside Weibo the calibrated beliefs call almost no node anomalous and the signature has 0.01 to 0.06% negative edges; on Weibo the propagated belief alone reaches AUPRC 95.0 (BWGNN 89.6) but the signed operator gains nothing from it and its signs cost 1.5 against the same weights without signs. No reliable gain over BWGNN on Reddit, Weibo, Tolokers or Questions. The run was stopped by the author before Amazon and YelpChi. True signs (oracle) give +95.8, +87.0, +54.7 and +2.2 on Reddit, Questions, Tolokers and Weibo. 0.35 GPU-hours.

## 12. Four Phase 1 sources with the learned and the grid η, against BWGNN (Dec 1)

`run_eta_compare.py`, Reddit, Weibo, Tolokers, Questions, 10 splits, three reruns as separate processes; tables and findings in `lp_warmup.md` (section "Learned η and grid η"). Average rank among nine methods in AUPRC: warm-up + LP with the learned η 2.00 (above BWGNN on 3 of 4 graphs, mean +0.18), LP with the learned η 3.50, warm-up + LP with the grid 3.50, BWGNN 4.00, ESO-GAD 5.50 (learned) and 6.00 (grid), ESO-GAD-C 6.50 (grid) and 8.75 (learned). The grid does not help any source; its choice is spread over all five values. Nothing is significantly above BWGNN on any graph. 0.55 GPU-hours.

## 13. Learned-grid η for LP and warm-up + LP (Dec 1–2)

η learned from 3 or 5 starts, best validation AUPRC reported; `run_eta_compare.py --starts`; stopped by the author in the third rerun (Questions has two reruns). Tables in `lp_warmup.md` (section "Learned-grid η"). The learned η ends where it starts (0.1 → 0.09–0.10, …, 0.9 → 0.89–0.90), so the rule is a selection among fixed operators. Mean Δ AUPRC to BWGNN for warm-up + LP: one start at 0.5 +0.18, 3 starts +0.02, 5 starts −0.51, fixed grid −0.12; for LP: +0.01, −0.04, +0.09, −0.31. Nothing reliably above BWGNN. 0.4 GPU-hours.

## 14. The signed operator as a regularizer (Dec 2)

Asked for by the author; Questions and Tolokers only. Theory R1–R8, predictions written before the run, results and assessment: `signed_regularizer.md`. BWGNN is the prediction model; the scores enter through a random training strength or a consistency loss between the unsigned and the signed view. Primary comparison negative (random η with LP scores: −0.04 on Questions, −0.91 on Tolokers). A consistency loss helps on Questions (+0.74 AUPRC at λ = 10, 8 wins of 10, p = 0.027) but equally with permuted scores (+0.61) and with a DropEdge view (+0.58), and it hurts on Tolokers (−0.38 to −1.67). The sharpness is not lower. Direction between the two graphs as R6 predicts (r√d = 0.05 against 0.9). 0.17 GPU-hours.

Held-out test on Reddit and YelpChi (Dec 2, 0.25 GPU-hours): as predicted, the consistency loss helps on Reddit (all six rows above BWGNN; with a DropEdge view +0.65 AUPRC, 8 wins of 10, p = 0.027, and +3.3 AUROC) and is neutral on YelpChi (−0.54 to +0.71, none significant). Mean effect of the six consistency rows by r√d: Questions (0.05) +0.53, Reddit (0.1) +0.36, YelpChi (0.7) +0.07, Tolokers (0.9) −0.88. Best method over the four graphs: consistency with a DropEdge view (3 of 4 above BWGNN, mean +0.39, pooled p = 0.064); with the LP scores −0.26. Amazon and Weibo not run.

## 15. Quick search: benchmarks and prior work with per-edge evidence (Dec 2)

Web search, about a dozen queries; search excerpts only, no paper read in full. Items marked (unverified) rest on one secondary source.

- **Anomaly setting.** Elliptic (on disk: 203,769 nodes, 234,355 payment edges stored directed, time step 1 to 49 as the first feature); DGraph-Fin (directed emergency-contact edges, dynamic; 11 edge types and a per-edge timestamp per a data card, 19 relations per another paper: unverified); rating platforms of REV2 (Kumar et al., WSDM 2018: Bitcoin OTC and Alpha, Epinions, Amazon, Flipkart; signed ratings with timestamps and fraud labels for users; label construction unverified); Ethereum phishing network (2.97M nodes, 13.6M edges with amount and timestamp, 1,165 labeled phishers); IBM's synthetic AML data (edge-level laundering labels: an edge-classification task, a different problem). T-Social has one untyped relation.
- **Known for our own graphs.** YelpChi's relation table is published: label similarity 0.90 for R-U-R and 0.05 for R-T-R and R-S-R; Amazon 0.19 / 0.04 / 0.03 (HA-GNN's table; our audit: 0.909 for R-U-R). The same-user evidence is known and is what multi-relation detectors use.
- **Heterophily setting.** Dir-GNN (Rossi et al., LoG 2023): keeping edge direction raises the effective homophily of heterophilic graphs, gains of 10 to 15%, negligible on homophilic graphs. H2GB (KDD 2025): nine heterophilic graphs with edge types. The standard heterophily benchmarks (Platonov et al., where Tolokers and Questions come from) have no edge features.
- **Homophily setting.** ogbn-proteins is the standard node-classification benchmark with edge features (8 per edge, no node features); otherwise little: with a homophilic graph the unsigned operator already works, which is what the theory says.
- **Prior work that overlaps the theory and must be read before any novelty claim**: Choi et al., "Better Not to Propagate: Understanding Edge Uncertainty and Over-smoothing in Signed Graph Neural Networks" (arXiv 2408.04895): signed propagation loses to blocked propagation when the edge-classification error is high; and their "Improving Signed Propagation for Graph Neural Networks in Multi-Class Environments" (arXiv 2301.08918).
- **Cheapest next steps** (each needs a go-ahead): the audit of §8 on Elliptic with direction and time step as pair covariates (a minute, no training); then the REV2 Bitcoin graphs, where the signs are observed.

## 16. Setup for Elliptic and Bitcoin-OTC (Dec 2)

Asked for by the author. Setup, the label-based audit and a one-split smoke test are done; the full comparison is not run.

**Data.**

- **Elliptic** is used as stored in the data folder: 203,769 transactions, 234,355 payment edges stored directed, 46,564 labeled (4,545 illicit, 9.8%), the GADBench semi-supervised splits (100 labels with 20 anomalies, 46,364 test nodes), 166 features with entries up to 289, time step 1 to 49 as the first feature. No edge joins two time steps, so time is not pair evidence.
- **Bitcoin-OTC** was downloaded (REV2 release and SNAP; `wsdm-2026/datasets_raw/bitcoin_otc/`, untracked; only the CSV files are read) and built by `prepare_bitcoin_otc.py` (run with `python -I`): 5,881 users, 35,592 ratings in −10..10 with timestamps (10.0% negative), 316 labeled users (180 fraudulent, 136 benign). No node features exist; 12 label-free statistics of a user's own ratings are used. Splits: stratified over the labeled users, columns 10–19 train 63 / val 63 / test 190 (the GADBench split of 100 labels with 20 anomalies does not fit 316 labels of which 57% are fraudulent).
- **The Bitcoin-OTC labels are a function of the edges.** REV2 defines benign users as the founder and the users he rated at least +5, and fraudulent users as those these trusted users uniformly rated at most −5. On the files: the founder is user 1, the rule gives 169 of the 180 published fraudulent users, and every fraudulent user is rated by a benign one. Two graphs are written: `bitcoin_otc` (all ratings; a positive control, circular as a benchmark) and `bitcoin_otc_clean` (the 1,743 ratings given by a labeled benign user to a labeled user removed, 4.9% of all; features recomputed). In the clean graph 50 labeled users have no rating left, which itself marks them.

**Code.** `pair_evidence.py` (direction and ratings aligned with the symmetrized graph), new covariates in `z2_audit.py` (direction; pair rating; rating given; rating received), `run_pair_evidence.py` (BWGNN, ESO-GAD, and for rated graphs the observed rating signs at η = 1, with the learned η, the rating values, and the signs permuted over pairs), two names added to `dataset.py`'s list. `theory_check.py synthetic`: 41 of 41.

**Audit** (`z2_audit.py --datasets elliptic,bitcoin_otc,bitcoin_otc_clean --out_dir ../../output/z2/audit_pair`; all labels, no training).

| Graph | heterophilic edges (by chance) | covariate value | share | P(neighbour anomalous) at an anomaly / at a normal node | assortativity |
| --- | --- | --- | --- | --- | --- |
| Elliptic | 0.046 (0.096) | this node pays the other | 50% | 0.522 / 0.023 | +0.499 |
| Elliptic | | the other pays this node | 50% | 0.561 / 0.026 | +0.535 |
| Bitcoin-OTC | 0.339 (0.438) | pair rating non-negative | 69.8% | 0.742 / 0.083 | **+0.659** |
| Bitcoin-OTC | | pair rating negative | 30.2% | 0.189 / 0.859 | **−0.670** |
| Bitcoin-OTC | | reciprocated / one-way | 50.9% / 49.1% | 0.452 / 0.135; 0.489 / 0.429 | +0.317 / +0.060 |

- **Elliptic: direction is not pair evidence.** The graph is already assortative (an illicit transaction's neighbour is illicit 52 to 56% of the time, a licit one's 2.5%), equally in both directions. The wrong-sign share at an anomaly is 0.46 on the unsigned graph. With a mean degree of 2.3 the 100 seeds reach almost nothing (spreading AUROC 0.50 at one hop, 0.66 at sixteen). Elliptic is a sparse relative of Weibo, not a case for signs.
- **Bitcoin-OTC: the first graph on which negative signs are supported.** A negatively rated pair is heterophilic 81% of the time at a fraudulent user and 86% at a benign one; a non-negatively rated pair is homophilic 74% and 92% of the time. Signing by the rating lowers the wrong-sign share from 0.523 / 0.251 (fraudulent / benign) to 0.225 / 0.096, and training-free spreading rises from AUROC 0.777 to 0.873 at one hop and from 0.898 to 0.971 at four. This is measured on the graph that contains the label-defining ratings.
- **The clean graph cannot be audited this way**: the truth of an edge needs two labels, and the labeled pairs that remain all have a fraudulent rater. Whether the remaining ratings (from unlabeled users) carry the evidence can only be seen in the trained comparison.

**Smoke test** (split 0, one run; not a result): Bitcoin-OTC BWGNN 98.9 AUPRC (the features include the mean rating received, so the full graph is near its ceiling), clean graph BWGNN 91.2 and rating signs at η = 1 92.6; Elliptic BWGNN 47.0 AUPRC / 89.4 AUROC, ESO-GAD 47.7 / 90.2.

**To run** (about 5 minutes for three reruns; needs a go-ahead): `for k in 0 1 2; do python run_pair_evidence.py --datasets bitcoin_otc,bitcoin_otc_clean,elliptic --rerun $k --out_dir ../../output/z2/pair_evidence; done`.

**Open choices**: the split for Bitcoin-OTC (20 / 20 / 60% of 316 labeled users); whether the clean graph should remove the label-defining ratings (done) or keep the edges and hide their ratings; Bitcoin-Alpha (same format, 240 labeled users) is downloaded and can be built with `--prefix alpha --name bitcoin_alpha`.

## 17. Recheck of ESO-GAD against BWGNN, Phase 1 fold by fold, and hard edge predictions on Reddit (Dec 2–3)

Asked for by the author. Three runs, about 17 minutes of GPU time in total (13 + under 1 + 2.4), peak 4.4 GB. Nothing here changes the method.

**17.1 Recheck against BWGNN** (`run_eta_compare.py --sources "ESO-GAD"`, nine graphs, `output/z2/esogad_recheck/`). The author stopped the run after the first rerun: 10 splits on eight graphs, 8 of 10 on YelpChi, one run each (single-run means move by about 0.3 AUPRC).

| Graph | BWGNN AUPRC | ESO-GAD, learned η: Δ (wins / losses, p) | ESO-GAD, grid η: Δ (wins / losses, p) |
| --- | --- | --- | --- |
| Amazon | 81.67 | −0.31 (6 / 4, 0.77) | +0.62 (4 / 5, 0.77) |
| YelpChi (8 splits) | 23.58 | −0.12 (3 / 5, 0.84) | −0.20 (5 / 3, 0.74) |
| Reddit | 4.20 | +0.05 (5 / 5, 0.85) | +0.01 (4 / 5, 0.86) |
| Weibo | 89.57 | −1.29 (1 / 9, 0.08) | −0.74 (2 / 4, 0.18) |
| Tolokers | 38.66 | −0.94 (5 / 5, 0.28) | −0.73 (3 / 7, 0.13) |
| Questions | 6.96 | −0.14 (5 / 5, 0.85) | −0.20 (3 / 7, 0.38) |
| Elliptic | 49.86 | +0.21 (7 / 3, 0.56) | +0.33 (7 / 3, 0.43) |
| Bitcoin-OTC clean | 93.51 | −0.42 (2 / 8, 0.13) | −0.50 (2 / 6, 0.40) |
| Bitcoin-OTC full | 98.18 | +0.23 (7 / 3, 0.70) | −0.14 (1 / 2, 0.29) |

ESO-GAD is above BWGNN on 3 of 9 graphs with either rule (mean Δ AUPRC −0.30 learned, −0.17 grid; AUROC −0.16 and −0.21). No positive difference is significant. Amazon's +0.62 with the grid is inside the noise: the grid's own η = 0 member scored 81.25 against 81.67 for the BWGNN row. The learned η ends at 0.49 to 0.52 everywhere.

**17.2 Phase 1 fold by fold** (`phase1_fold_report.py`, new; `edge_calibration.cross_fitted_edge_calibration(..., return_fold_probs=True)` returns each fold model's output; `output/z2/phase1_folds/report.md`). A pair counts as predicted heterophilic above 0.5; truth from all labels. Final q over the 10 splits:

| Graph | truly heterophilic (base rate) | predicted | precision | recall | accuracy (all-homophilic) | edge AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| Reddit | 4,164 of 78,516 (5.3%) | 1,223 ± 2,131 | 6.0% | 2.7% | 93.4% (94.7%) | 0.500 ± 0.081 |
| Questions | 24,633 of 153,540 (16.0%) | 44,192 ± 22,028 | 18.6% | 35.3% | 66.5% (84.0%) | 0.556 ± 0.046 |
| Bitcoin-OTC full | 508 of 1,498 with known truth (33.9%) | 470 ± 67 | 55.5% | 51.9% | 69.9% (66.1%) | 0.732 ± 0.028 |

- Reddit: on split 0 every fold model outputs "homophilic" on all pairs, its own training pairs included (fit = 1 − share of positive targets); no pair is predicted on 6 of 10 splits. The graph is bipartite (users and subreddits; every edge of an anomalous user is heterophilic), and a split has 2 or 3 pairs with two labels.
- Questions: four of five fold models fit their training pairs at 100% (607 inputs, about 550 pairs) and predict at the base rate on unseen pairs (precision 16%, AUROC 0.50 on split 0).
- Bitcoin-OTC full: a real signal (precision 55% against 34%). The one-label target ("the other end is normal") is right on 62% of the pairs where it can be checked, because 57% of the labeled users are fraudulent.

**17.3 Other cut-offs on Reddit** (`phase1_fold_report.py --sweep`). Lowering the threshold buys recall at the chance rate: q > 0.4 flags 3.1% of the pairs at precision 8.8% and recall 5.6%; q > 0.2 flags 23.1% at 5.5% and 25.2%; q > 0.1 flags 73.1% at 5.0% and 69.5%. Mean score 0.164 on heterophilic and 0.158 on homophilic pairs; the ranking is reversed (AUROC 0.40 to 0.44) on four splits.

**17.4 Hard predictions in the operator on Reddit** (`run_hard_threshold.py`, new; q̂ = 1 where q > 0.4; 10 splits, 3 reruns; `output/z2/hard_threshold/`).

| Method | AUROC | AUPRC | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) |
| --- | --- | --- | --- | --- |
| BWGNN | 57.87 ± 4.16 | 4.20 ± 0.54 | | |
| ESO-GAD, learned η (soft q) | 57.86 ± 4.08 | 4.24 ± 0.68 | −0.01 (5 / 5, 1.00) | +0.05 (5 / 5, 0.85) |
| hard, η = 1 | 57.07 ± 3.75 | 4.17 ± 0.60 | −0.80 (3 / 7, 0.56) | −0.02 (5 / 5, 1.00) |
| hard, learned η | 57.18 ± 3.93 | 4.07 ± 0.41 | −0.68 (2 / 8, 0.06) | −0.12 (5 / 5, 1.00) |
| hard, grid η | 57.56 ± 4.12 | 4.12 ± 0.51 | −0.31 (2 / 7, 0.14) | −0.08 (4 / 5, 0.44) |
| hard permuted, η = 1 (control) | 57.19 ± 4.21 | 4.07 ± 0.47 | −0.67 (3 / 7, 0.49) | −0.12 (4 / 6, 0.92) |

No gain. Four splits (0, 5, 8, 9) have no score above 0.4 and equal BWGNN (their wins and losses in the table are GPU noise in the last digits). On the six splits with flags the difference at η = 1 is −0.04 AUPRC (3 / 3); the flags are 5.5 to 12.5% correct. Hard against permuted flags: +0.10 AUPRC (8 / 2, p = 0.19). The share of an anomaly's edges with the wrong sign goes from 1.000 on the unsigned graph to 0.944.

**17.5 The η grid as channels of one network** (`run_eta_channels.py`, new; `multi_eta_bank.MultiEtaBank` in mode `concat` with the strengths fixed at 0, 0.25, 0.5, 0.75, 1; all channels concatenated before the output layers, one run, end to end; Reddit and Questions, 10 splits, 3 reruns, 13 minutes of GPU time, peak 0.9 GB; `output/z2/eta_channels/`). Block J of `open-loop-eso/todo_open_loop.md` had this model on the synthetic graph only.

| Method | Reddit AUROC | Reddit AUPRC (Δ vs BWGNN; wins / losses, p) | Questions AUROC | Questions AUPRC (Δ vs BWGNN; wins / losses, p) |
| --- | --- | --- | --- | --- |
| BWGNN | 57.87 | 4.20 | 62.11 | 6.96 |
| ESO-GAD, learned η | 57.89 | 4.25 (+0.05; 5 / 5, 0.85) | 62.60 | 6.82 (−0.14; 5 / 5, 0.85) |
| ESO-GAD, grid η (five runs, selection) | 57.35 | 4.21 (+0.01; 5 / 5, 0.92) | 61.91 | 6.77 (−0.20; 4 / 6, 0.43) |
| η channels, soft q | 57.40 | 4.19 (−0.00; 4 / 6, 1.00) | 61.85 | 6.81 (−0.15; 5 / 5, 0.85) |
| η channels, hard q̂ (q > 0.4) | 56.07 | 4.03 (−0.17; 2 / 8, 0.11) | 63.38 | 7.09 (+0.12; 5 / 5, 0.85) |
| η channels, logits averaged (one head per η) | 57.82 | 4.28 (+0.08; 5 / 5, 0.85) | 61.65 | 6.54 (−0.43; 3 / 7, 0.28) |
| control: five channels all at η = 0 | 56.61 | 4.09 (−0.10; 4 / 6, 0.23) | 63.19 | 7.25 (+0.28; 7 / 3, 0.32) |
| control: η channels, permuted q | 57.20 | 4.15 (−0.05; 4 / 6, 0.38) | 63.21 | 6.88 (−0.08; 4 / 6, 0.77) |

No gain over BWGNN on either graph, and no row differs from its controls: soft-q channels against five η = 0 channels +0.10 AUPRC on Reddit (5 / 5) and −0.43 on Questions (4 / 6); against permuted scores +0.05 and −0.07. The best row on Questions is the control without any signed operator. The output layer does not pick a strength: the share of its weight norm on the five groups of channels stays at 0.197 to 0.207 (0.20 = no preference) for real, hard and permuted scores alike. The channel model matches the grid with selection (−0.01 and +0.05 AUPRC) at about 60% of its time (1.1 s against 1.9 s per split on Reddit, 1.8 s against 3.1 s on Questions). The significant AUROC losses on Reddit (hard q̂ −1.79, five η = 0 channels −1.26, both 2 / 8, p = 0.02) come with the wider layer, not with the signs.

## 18. Attention-style η per edge and per region, η in [0, 2] (Dec 3; design and synthetic check, no real graph yet)

Author's idea: return to ESO-GAD with a learned η, let it range over [0, 2], and make it per edge or per region around the labeled nodes, borrowing GAT's attention. Code: `wsdm-2026/BWGNN_codebase/run_attn_eta.py`.

**Design.** Phase 1 (frozen, cross-fitted q) and the wavelet bank are unchanged. $W_{uv}=1-2\eta_{uv}\hat q_{uv}$ with $\eta_{uv}=2\,\sigma(b+e_{uv})$, $\eta_{uv}=\eta_{vu}$:

- **edge**: $e_{uv}=a^\top\mathrm{LeakyReLU}(P[h_u+h_v,\,|h_u-h_v|])$ on the encoder output $h$. This is GAT's scoring function made symmetric, with a sigmoid in place of the softmax over neighbours: η is a strength, and the normalization is the operator's $D^{-1/2}|W|D^{-1/2}$.
- **region**: $e_{uv}=(e_u+e_v)/2$, $e_u=\sum_a\alpha_{ua}\delta_a$ over the labeled nodes $a$ within `--hops` (2) of $u$; $\alpha_{u\cdot}$ is a softmax attention of $u$ over these anchors, $\delta_a$ a value computed from the anchor's $h$ and its label. A node without an anchor in reach keeps the global η; an anchor does not attend to itself, so its own label never enters its own η.
- $a$ and $\delta$ start at zero: every variant starts as the paper's model at η = 0.5.
- Optional edge loss: Brier loss of $\min(\eta_{uv}\hat q_{uv},1)$ against the Phase 1 target on the pairs with one or two training labels. For one global η its minimiser is the least-squares slope of the target on the score (the edge-level η of `dtu`).

**What carries over from the theory.** $W$ stays symmetric with self-loops at +1, so the spectrum stays in [0, 2] for every $\eta_{uv}\ge0$ (Proposition 1). An edge can turn negative only where $\hat q_{uv}>1/(2\eta_{uv})\ge1/4$: the score bounds what the attention may flip, which is the difference to FAGCN's free signed attention. Limit from Z2: the part of $\eta_{uv}$ that is a function of one endpoint is a reweighting plus a gauge; only the pair-specific part of $e_{uv}$ adds a signature, and with 100 labels the edge loss is driven by the one-label pairs, whose target is a node label.

**Synthetic check** (1,500 nodes, 5 splits, CPU, one run; not a result): the attention moves where the scalar does not (η mean 0.75 to 0.80 at the selected epoch against 0.53 for the global η in [0, 2]). With the edge loss η separates the truly heterophilic edges (0.91 edge, 0.93 region) from the homophilic ones (0.59, 0.68), and with permuted scores the mean η falls to 0.17 to 0.21 (the operator moves towards BWGNN). Detection is inside the noise of five splits: BWGNN 67.98 AUPRC, ESO-GAD 71.60, global η in [0, 2] 71.78, edge attention 69.23, region attention 71.27, with the edge loss 70.79 / 65.78 / 72.23; with permuted scores 64.74 (edge) and 66.13 (region). Every node of the synthetic graph is within two hops of a labeled node, so "region" is not yet tested as a local rule.

**To run on real graphs** (needs a go-ahead): `python run_attn_eta.py --datasets reddit,questions,bitcoin_otc --rerun k`; ten Phase 2 runs per split, an estimated 2 to 4 minutes per graph and rerun. Bitcoin-OTC full is the graph where the scores carry signal (edge AUROC 0.73); on Reddit and Questions they are at chance, so the expected outcome there is η shrinking, not a gain.

**18.1 Edge attention η on Reddit and Questions** (Dec 3; `run_attn_eta.py --methods "edge attention η"`, no edge loss, 10 splits, 3 reruns, 2.4 minutes of GPU time, peak 0.9 GB; `output/z2/attn_eta_edge/`). BWGNN and ESO-GAD are the rows of §17.5 (`--reference ../../output/z2/eta_channels`, same splits, seeds and reruns), not re-run.

| Method | Reddit AUROC | Reddit AUPRC (Δ vs BWGNN; wins / losses, p) | Questions AUROC | Questions AUPRC (Δ vs BWGNN; wins / losses, p) |
| --- | --- | --- | --- | --- |
| BWGNN | 57.87 ± 4.16 | 4.20 ± 0.54 | 62.11 ± 4.81 | 6.96 ± 1.24 |
| ESO-GAD, learned η in [0, 1] | 57.89 ± 4.07 | 4.25 ± 0.68 (+0.05; 5 / 5, 0.85) | 62.60 ± 3.53 | 6.82 ± 0.81 (−0.14; 5 / 5, 0.85) |
| ESO-GAD, grid η | 57.35 ± 3.88 | 4.21 ± 0.63 (+0.01; 5 / 5, 0.92) | 61.91 ± 3.48 | 6.77 ± 1.24 (−0.20; 4 / 6, 0.43) |
| edge attention η in [0, 2] | 57.93 ± 4.33 | 4.28 ± 0.70 (+0.08; 6 / 4, 0.92) | 62.60 ± 3.56 | 6.76 ± 0.79 (−0.21; 6 / 4, 1.00) |

Equal to ESO-GAD with the learned η (AUPRC +0.03 on Reddit, 4 / 6; −0.07 on Questions, 4 / 6) and not different from BWGNN. **The attention does not act per edge**: the standard deviation of η over the edges of a graph is 0.00 on Reddit and 0.01 on Questions (largest on a split 0.06), and η is the same on truly heterophilic and homophilic edges (0.63 / 0.63 and 0.46 / 0.46). What it does is move one common value: on Reddit the η at the selected epoch ranges from 0.04 to 2.00 over the splits (mean 0.63), on Questions from 0.35 to 0.50 (mean 0.46). Negative edges: 0.28% on Reddit (4.9% of them truly heterophilic), none on Questions. One Reddit split (5) goes to η = 2.0 at epoch 72 and scores 6.08 AUPRC against 4.30 for BWGNN; one split is not evidence.

**18.2 Reframing the learned η as edge attention: what the theory needs, and novelty** (Dec 3; `run_attn_eta.py --check theory`, CPU, 13 of 13 checks; `--headroom` on Reddit, Questions and Bitcoin-OTC, all labels, seconds; literature by web search, abstracts only).

*Reframing.* Corollaries 3 and 6 already say what η is: the reliability slope of the frozen calibrator, one number for all edges. The attention is the same object made local: $\eta_{uv}=\eta(z_{uv})$ is the reliability slope in the cell of the pair's covariates, $r_{uv}=\eta_{uv}\hat q_{uv}\in[0,2]$ the recalibrated score, $W=1-2r$. The range [0, 2] has a reason in the paper: under the E1 target the score estimates $\frac12q^*+P_{aa}$ (Proposition 2), so the slope is 2 where $P_{aa}=0$.

*Carries over unchanged (checked numerically).* Proposition 1 for every symmetric $\eta_{uv}\ge0$; it fails for GAT's asymmetric scores (operator not symmetric, complex eigenvalues in every random graph). Theorem 1 with $\eta_{uv}\ge\frac12$ on every heterophilic edge. Theorem 2. Theorem 8 (1)–(3) with $b_u$ the local Brier score of $\eta_{uv}\hat q_{uv}$. Theorem 4 (2): non-negative weights, softmax attention included, stay below $J^*_+$.

*New corollaries (exact, checked).* (a) Local Corollary 3: $1-2\eta(z)\hat q$ attains $J^*$ when the reliability is linear in $\hat q$ within each cell; no single η does (loss 14% in a two-cell example with slopes 1.8 and 0.4). (b) Local Corollary 6: Brier(global slope) − Brier(node slopes) $=\sum_uS^{qq}_u(\eta_{\mathrm{LS}}-\eta_u)^2$, so the gain of a local η is the weighted variance of the local slopes. (c) Floor: with $\eta_{uv}\le2$ an edge can turn negative only where $\hat q_{uv}>\frac14$; what remains of the Brier score is $\sum_{\text{heterophilic}}(1-2\hat q)_+^2$.

*Does not carry over; new work.* (1) Theorem 3 needs the operator to be independent of the feature noise (A1); an attention computed from the encoder output that is being filtered violates this. (2) Proposition 3: the attention is trained on the training labels, so a node's label reaches the strength of its own edges through the attention weights. (3) N9 applies to $\eta_{uv}$: the node loss does not identify it (measured in §18.1: spread 0.00 to 0.01), so the edge loss is required, and the attention becomes a second-stage calibrator. (4) Under A1 the features carry pair information only through the two node posteriors, so a feature-only attention is node-driven: a reweighting plus a gauge (Z2). (5) Theorems 5–7: restate in $r$ with $|W|\le3$; routine.

*Oracle headroom with the current scores* (mean over 10 splits; label frequency = 2 × frustration, Theorem 2).

| Graph | least-squares slope | label frequency at η = 0 / global slope / oracle node slopes / free η_uv | spread of node slopes | heterophilic pairs with q̂ ≤ 1/4 |
| --- | --- | --- | --- | --- |
| Reddit | 0.27 | 0.106 / 0.106 / 0.069 / 0.047 | 0.41 | 84.1% |
| Questions | 0.28 | 0.321 / 0.308 / 0.195 / 0.138 | 0.56 | 52.3% |
| Bitcoin-OTC full | 0.65 | 0.678 / 0.492 / 0.307 / 0.221 | 0.70 | 37.9% |

The best global slope on Reddit and Questions is below ½, so no edge is negative and the label frequency does not move: this is why no global η helped there. Local slopes could lower it by a third or more, but the oracle node slope is close to the node's class, so realizing it is the detection problem itself.

*Novelty.* Not new: signed attention from node features (FAGCN, GGCN, SAGNN, SignGT); supervised homophilic / heterophilic edge prediction followed by attention in GAD (H2-FDetector); calibrating or blocking signed propagation under edge error (Choi et al., IJCAI 2023 and UAI 2025); limits of attention in the contextual SBM (Fountoulakis et al., JMLR 2023); heterophily-based edge weighting before spectral filtering in GAD (HSMAD, ICML 2026, not read). New here: the strength as a local reliability slope with the exact gain identity (b), the bounded signed attention with its floor (c), and Theorem 8 as the reason the edge Brier loss is the right training signal. These are corollaries of Theorems 4 and 8, not a new theorem.

**18.3 Paper updated to the edge-attention strength** (Dec 3; method, theory, proofs and framing; `experiments.tex`, `details.tex` and the tables untouched at the author's request). Changes are listed in `theory-phase1/theory.md` §"Edge-wise strengths". The method, theory and proof sections compile with a stub preamble (the full paper cannot be built on this machine). `run_attn_eta.py`: the slope loss is now the unclipped Brier score of $\eta_{uv}\hat q_{uv}$, as in the paper, and `--check theory` has 16 checks. Open for the author: the experiments still describe the uniform learned η; the figure of the pipeline does not show the attention; the attention reads $H^{(0)}$ (reading the Phase 1 descriptors would make Theorem 3 apply without the caveat); the bib entry `ChoiBlock` needs its author list and venue verified; the main text grew by roughly three quarters of a page.
