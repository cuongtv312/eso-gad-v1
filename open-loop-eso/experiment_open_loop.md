# Open-loop ESO-GAD: experiments

Nov 25, 2026 · branch `open-loop-eso` · plan and item IDs: `todo_open_loop.md` · theory: `theory_open_loop.md` · verdict: `summary_open_loop.md`

## Rules that apply here

- Real-data runs start only after the author's go-ahead. Synthetic and CPU checks are free.
- Protocol for every real-data number: GADBench semi-supervised (100 training labels with 20 anomalies, 100 validation labels, the 10 shipped splits, at most 200 epochs, early stopping on validation AUPRC; AUROC, AUPRC, Rec@K; mean and population standard deviation over splits; paired Wilcoxon against the reference on the same splits).
- The reference is always run in the same code and on the same graph version as the method. Published BWGNN numbers are not the reference: the rebuilt code symmetrizes Weibo, Tolokers and Questions, which alone moves Weibo from 80.6 (GADBench) to 89.6.
- T-Finance has been left out of every run so far (author, Nov 24).
- Local RTX 3090. Budget 100 GPU-hours; about 8.2 used over all branches as of Dec 2 (2.1 by the runs listed below, 0.17 by the Z2 test on Amazon on the branch `Z2`, the rest on `dtu`, where the two calibration experiments of Nov 26 added 1.1).

## Done: real data

| Run | Date | Data | Result | Where |
| --- | --- | --- | --- | --- |
| $\eta$-learning probe | Nov 25 | Amazon, YelpChi, splits 0–4, three starts, eight conditions and a follow-up | The learned $\eta$ ends at its start (0.21 / 0.52 / 0.81 and 0.22 / 0.55 / 0.81). Step capped at 0.0025 per epoch; model selected at epoch 8 to 17; gradient on $\eta$ falls with the training loss; weights adapt to the current $\eta$. Oracle scores, lr 0.1, 1000 labels and a low-pass-only head do not change it | `theory-phase1/learn_eta_vs_fixed_eta.md` §8; `output/phase1/eta_probe/`; 1.5 GPU-hours |
| Probe runs read as a grid | Nov 25 | same runs, no new training | With 20%-flipped oracle scores a validation-selected $\eta$ reaches 0.968 (Amazon) and 0.974 (YelpChi) against 0.824 and 0.227 at $\eta=0$. With the calibrated scores +0.006 and +0.005, and the validation gain does not predict the test gain | note, Section 4 |
| Fixed-$\eta$ grid, selected on validation | Nov 25 | Reddit, Weibo, Amazon, YelpChi, Tolokers, Questions, 10 splits, $\eta\in\{0,.25,.5,.75,1\}$ and the learned reference | No dataset gains significantly over $\eta=0$. Δ AUPRC: Reddit +0.01, Weibo −0.74, Amazon +0.62, YelpChi −0.52, Tolokers −0.82, Questions −0.20; pooled 19 wins, 17 ties, 24 losses. Signing hurts on Weibo at large $\eta$ (89.6 at 0, 77.9 at 0.75) | `theory-phase1/learn_eta_vs_fixed_eta.md` §9; `output/phase1/eta_grid/summary.md`; 0.13 GPU-hours. Code: `run_eta_grid.py` and the grid mode that is now the default of `main_gadbench.py` |
| Radius of the operator (`radius_extension.py`) | Nov 26 | Amazon, 10 shipped splits | Trained model, test AUPRC: $\eta=0$ 81.67 at Beta order 2, 80.89 at order 4, 81.02 at order 8, so a longer radius does not help the unsigned operator here (the toy's surprise does not transfer). Signs with independent errors at $\eta=1$: right on 70% of the edges 95.68 (+14.0), on 60% 91.12 (+9.5); higher order adds at most +1. Signs from node beliefs wrong 30% of the time: −1.2 to +1.5. Calibrated scores: +0.50 / −0.57 / +0.36; permuted: +0.2 / −0.1 / −0.1. Spreading the labels without training: unsigned AUROC 0.68 to 0.79; independent errors amplified up to radius 16 (80% right: 0.88 to 0.997; 60%: 0.66 to 0.85; 55%: 0.58 to 0.71) and worse beyond; calibrated 0.60 to 0.89 (AUPRC 0.70) | `output/phase1/radius/`; 11.2 minutes, 0.19 GPU-hours |
| What the calibrated scores contain (analysis, all labels) | Nov 26 | Amazon, 10 splits, Phase 1 only | The mean score on a node's edges, used alone as an anomaly score: test AUROC 0.933, AUPRC 0.802 (the trained model: 0.817). Edge AUROC of the scores 0.764; of the two node means alone 0.834; of the scores after the node means are removed 0.650. Signs at threshold 0.5 are right on 22.5% of the heterophilic and 99.7% of the homophilic edges. **Inside the edges of one node the ranking is inverted for anomalies: AUROC 0.142** (0.793 for normal nodes) | 84 s |
| Label-free pair statistics as edge scores (`edge_structure_probe.py`) | Nov 26 | Amazon, splits 0–2, no training | Calibrator: pooled edge AUROC 0.787, node mean as a class score 0.942, inside an anomaly's edges 0.180, pair-specific part 0.493 pooled. Best raw statistic inside both classes: Jaccard 0.589 / 0.534 (pooled 0.565). Best pair-specific part pooled: common neighbours 0.559. Pair-specific parts rank correctly inside anomalies (0.65 to 0.72) and wrongly inside normal nodes (0.41 to 0.45). Forman curvature, the Ollivier bound and diffusion distance at $t=2$ are no better than overlap | `output/phase1/edge_structure_amazon.json`; 61 s, statistics 6 s |
| Z2 statements on Amazon (`z2_real_check.py`, branch `Z2`) | Nov 26 | Amazon: dense spectral checks on the 8,639 labeled nodes; trained model on 10 shipped splits | Oracle-only signs with controlled errors. Independent flips gain at every rate (+16.5 at 90% accuracy, +10.8 at 60%, +4.8 at 55%, each 10 of 10 splits); node-driven errors gain only with very accurate beliefs (+7.1 at 5% wrong nodes, nothing from 30%); the cross-fitted posterior's XOR signature gains nothing and equals its magnitudes. The label vector is an approximate eigenvector at $2\epsilon$ with the residual of Z6 to three digits, but not the slowest mode from $\epsilon=0.3$. 85 s spectral (6.7 GB), 34 s per split trained; 0.17 GPU-hours. Details in `z2/z2_theory.md` |
| Audit of the pair covariates (`z2_audit.py`, branch `Z2`) | Nov 29 | Amazon, YelpChi, Weibo, Tolokers, Questions, Reddit; all labels, no training | The edges are label-neutral on four graphs (heterophilic share equal to what the degrees give: Amazon 0.051 against 0.054, YelpChi 0.227 against 0.239, Questions 0.160 against 0.164, Reddit 0.053 against 0.052). One covariate is strong: YelpChi's same-user relation (assortativity +0.907, 1.28% of the edges, reaches 18% of the anomalies). No relation pattern of Amazon makes an anomaly's neighbourhood assortative. Weibo is already assortative. 64 s, no GPU-hours to speak of. Details in `z2/todo_z2.md` §8 |
| ESO-GAD-C: off-manifold edge columns in the paper's calibrator, learned $\eta$ (`offmanifold.py`, `run_esogad_c.py`, branch `Z2`) | Nov 29 | Weibo, Reddit, 10 shipped splits | No change against ESO-GAD (Reddit −0.06, Weibo +0.24 AUPRC, neither significant; the control with the columns permuted gives +0.16 on Weibo). On Weibo ESO-GAD and ESO-GAD-C are 1.3 and 1.1 below BWGNN (1 win of 10, p = 0.084): the calibrated signature raises an anomaly's wrong-sign share from 0.24 to 0.67. 3.3 minutes, 0.06 GPU-hours, peak 7.4 GB. Checked the same day (§9.1): baselines reproduce the Nov 25 run; the features had dropped everything outside 32 principal directions, corrected (eight columns), same conclusion; Weibo's models are selected after one gradient step and collapse afterwards (unnormalized features); Reddit is at chance. Another 0.07 GPU-hours. Tolokers (Nov 30, 10 splits, 2 minutes, 0.04 GPU-hours): ESO-GAD-C 36.88 against ESO-GAD 37.72 (−0.83, 2 wins of 10, p = 0.037) and BWGNN 38.66 (−1.78, 0 wins of 10, p = 0.002); the permuted control equals ESO-GAD. Label-budget sweep on Tolokers (Nov 30; 100 / 300 / 1,000 nested labels, 10 / 8 / 4 chart directions, common test set; 25 minutes, 0.41 GPU-hours): the off-manifold evidence does not sharpen with labels (node AUROC 0.59 to 0.56), no cell gives a reliable gain, the one nominally positive cell fails two reruns, and the −0.83 above is not reproduced (−0.04 in the same configuration). Rerun noise of the 10-split mean: 0.3 for ESO-GAD, 1.1 for ESO-GAD-C. Details in `z2/todo_z2.md` §9 |
| Label propagation as the warm-up Phase 1 (`lp_warmup.py`, `run_lp_warmup.py`, branch `Z2`) | Dec 1 | Reddit, Weibo, Tolokers (10 splits, 3 repeats), Questions (10 splits, 2 repeats); Amazon and YelpChi not run (stopped by the author) | Beliefs from label spreading or from a smoothed warm-up posterior, cross-fitted and recalibrated, XOR edge heterophily, the paper's Phase 2. No reliable gain over BWGNN on any of the four graphs (best: Weibo +0.72, 7 wins of 10, p = 0.105; Questions +0.62, p = 0.049 among about fifty comparisons). Outside Weibo 0.01 to 0.06% of the edges become negative. On Weibo the propagated belief alone has test AUPRC 95.0 (BWGNN 89.57), edge AUROC 0.948 (calibrator 0.650), and its signs cost 1.47 against the same weights without signs (0 wins of 10). True signs: +95.8 Reddit, +87.0 Questions, +54.7 Tolokers, +2.2 Weibo. 19.4 minutes, 0.35 GPU-hours, peak 2.5 GB. Details in `z2/lp_warmup.md` |
| ESO-GAD, ESO-GAD-C, LP and warm-up + LP, each with the learned η and the η grid, against BWGNN (`run_eta_compare.py`, branch `Z2`) | Dec 1 | Reddit, Weibo, Tolokers, Questions; 10 splits; three reruns as separate processes | Average rank among the nine methods in AUPRC: warm-up + LP learned η 2.00 (3 of 4 graphs above BWGNN, mean +0.18), LP learned η 3.50, warm-up + LP grid 3.50, BWGNN 4.00, ESO-GAD 5.50 / 6.00, ESO-GAD-C 8.75 / 6.50 (learned / grid). Nothing significantly above BWGNN on any graph; the grid helps no source and its choice is spread over all values; ESO-GAD-C with the grid is 1.03 below BWGNN on Tolokers (1 win of 10, p = 0.006). Rerun range of the 10-split mean: 0.00 BWGNN, up to 0.20 ESO-GAD, 0.91 ESO-GAD-C. 33 minutes, 0.55 GPU-hours, peak 7.3 GB. Details in `z2/lp_warmup.md` |
| Learned-grid η for LP and warm-up + LP: η learned from 3 or 5 starts, best validation AUPRC (`run_eta_compare.py --starts`, branch `Z2`) | Dec 1–2 | Reddit, Weibo, Tolokers (10 splits, three reruns), Questions (two reruns); stopped by the author in the third rerun | The learned η ends where it starts, so the rule selects among fixed operators. Mean Δ AUPRC to BWGNN, warm-up + LP: one start at 0.5 +0.18, 3 starts +0.02, 5 starts −0.51 (Weibo −1.55, reruns 2.55 apart), fixed grid −0.12; LP: +0.01, −0.04, +0.09, −0.31. Nothing reliably above BWGNN; one nominal cell (LP on Weibo, +0.64, p = 0.027, of 80 comparisons). About 24 minutes, 0.4 GPU-hours. Details in `z2/lp_warmup.md` |
| The signed operator as a regularizer of BWGNN: random training strength, consistency loss between the unsigned and the signed view; controls with permuted scores, a DropEdge view, DropEdge and uniform shrink (`run_signed_regularizer.py`, branch `Z2`) | Dec 2 | Questions, Tolokers; 10 splits; three reruns as separate processes | Primary (random η, LP scores): −0.04 AUPRC on Questions, −0.91 on Tolokers (1 win of 10, p = 0.020), no better than any control. Consistency loss on Questions: +0.74 with the LP scores at λ = 10 (8 of 10, p = 0.027), +0.61 with permuted scores, +0.58 with a DropEdge view; on Tolokers −1.67, −0.94, −0.38. The gain is generic, not from the heterophily scores. Sharpness not lower (higher on Tolokers); sensitivity to the signed operator falls as the theory says, for permuted scores as much as for real ones. 10 minutes, 0.17 GPU-hours, peak under 1 GB. **Held-out test on Reddit and YelpChi (same day, 15 minutes, 0.25 GPU-hours)**, predictions on record beforehand: on Reddit all six consistency rows are above BWGNN (DropEdge view at λ = 10: +0.65 AUPRC, 8 of 10, p = 0.027; +3.3 AUROC); on YelpChi −0.54 to +0.71, none significant. Mean of the six consistency rows by r√d: Questions +0.53, Reddit +0.36, YelpChi +0.07, Tolokers −0.88. Best over the four graphs: consistency with a DropEdge view (mean +0.39, 3 of 4 graphs, pooled p = 0.064); with the LP scores −0.26. Details in `z2/signed_regularizer.md` |
| Setup and audit of pair evidence on Elliptic and Bitcoin-OTC (`prepare_bitcoin_otc.py`, `pair_evidence.py`, `z2_audit.py`, branch `Z2`) | Dec 2 | Elliptic (as stored), Bitcoin-OTC (REV2 release; full and with the label-defining ratings removed); all labels, no training; one-split smoke test of `run_pair_evidence.py` | Elliptic: already assortative, the same in both payment directions (+0.50 / +0.54); direction is not pair evidence. Bitcoin-OTC: negative ratings mark heterophilic pairs (81% / 86%), non-negative ones homophilic pairs (74% / 92%); signing by the rating lowers the wrong-sign share from 0.52 / 0.25 to 0.23 / 0.10 and lifts training-free spreading from AUROC 0.78 to 0.87 at one hop. The labels of Bitcoin-OTC are defined from the ratings, so the full graph is a positive control only; the cleaned graph cannot be audited with labels. Under two minutes, no GPU-hours to speak of. Details in `z2/todo_z2.md` §16 |
| Calibrator with Jaccard, Salton and the Ollivier bound as features (`ec_structural_features.py`) | Nov 26 | Amazon, splits 0–2 | Four calibrators: the paper's; the paper's with the three statistics added; the three statistics alone with the paper's target; the same with the doubly-labeled target. Pooled edge AUROC 0.787 / 0.782 / 0.665 / 0.640; node mean as a class score 0.942 / 0.930 / 0.791 / 0.743; inside an anomaly's edges 0.180 / 0.176 / 0.391 / 0.399; pair-specific part 0.493 / 0.510 / 0.526 / 0.531. Test AUPRC at $\eta=1$ minus $\eta=0$ (82.74 ± 0.76): +0.15 / +0.39 / −0.22 / +0.64 | `output/phase1/ec_structural/amazon.json`; 112 s, 0.03 GPU-hours |

Reading for this branch: with the current Phase 1 there is nothing for any $\eta$ rule to find. This is item A4 closed for the validation rule (outcome B), and it is the measured ceiling of the routes that keep the current calibrator.

## Done: synthetic

All on the CPU. The graphs are generated from the model the method assumes, so these are checks of mechanisms, not evidence that the method works on data.

| Script | What it checks | Result |
| --- | --- | --- |
| `check_interface.py` | N1, N5–N7, N13–N16 numerically | All pass. Theorem 4 against Monte Carlo within 1%; identities to machine precision; N7's "iff" fails without $\sum_vc_v>0$ in 106 of 1,979 random nodes; the optimum of N7 is above 1 in 515 of 1,780 |
| `operator_learning_toy.py` | Operator learned by variable projection (closed-form readout, leave-one-out loss) | Three starts end within 0.03 (0.6 for the paper's training). Oracle and 20%-flipped oracle scores: test AUPRC 0.72 to 0.95–1.00. Unsigned operator with a learned self-loop: 0.784 against 0.718, and the calibrated-score gain disappears against it. Shuffled scores still move the operator and lower test AUPRC |
| `eta_manifold_aux_toy.py` | Global $\eta$ from the off-manifold sign target (N16) | Without splitting the features the estimate is about 3 whatever the data. With the split and 2-hop charts both null controls return about 0. The estimate is noisy (0.29 ± 0.37 against 0.75 ± 0.12 for the fit to the true signs). Real scores sign no better than shuffled ones |
| `eta_local_toy.py` | Local $\eta$ around the global estimate, nested levels with shrinkage | Global estimate reaches 59% to 92% of the oracle global fit (robust charts). Local levels gain nothing measurable even when fitted to the true signs. The held-out auxiliary loss keeps falling as the model gets more local while the true error rises |
| `wsdm-2026/BWGNN_codebase/stochastic_operator.py --datasets synthetic` | Stochastic operator: $\eta\sim U(0,1)$ and, optionally, scores sampled as Bernoulli($\hat q$), in K = 8 runs (output: best, average, better half) or resampled every epoch in one run; reference is $\eta=0$ averaged over the same K. Real Phase 2 model, 5 splits of a hard synthetic graph, where the calibrated scores are informative | Averaging 8 plain $\eta=0$ runs already gives +6.0 AUPRC, so that is the reference. Calibrated scores: best +19.1, average +15.7, better half +23.7 against it. 20%-flipped oracle scores: +44 to +46. Permuted scores: best −4.3, average −1.8 (worse in 5 of 5 splits), better half +0.0. Sampling the scores adds nothing and hurts single runs (best 52.6 against 68.7). One model trained with a new $\eta$ every epoch reproduces the shape of the $\eta$ profile (41.5 to 63.3 along $\eta$ against 43.6 to 67.3 for separate models; flat for permuted scores) at a fifth of the cost, with a weaker final model (63.3 against 70.0 for the grid) |
| `wsdm-2026/BWGNN_codebase/multi_eta_bank.py --datasets synthetic` | One network trained end to end: a BWGNN branch ($\eta=0$) and five signed branches whose strengths start at random values and are trainable; branch logits averaged (shared head or one head per branch) or all channels concatenated. Controls: the same model with every branch at $\eta=0$. Same synthetic splits as the stochastic operator | One run, 2.5 times the time of BWGNN. Calibrated scores: 62.3 to 66.3 against 43.6 for $\eta=0$ (grid of five separate runs 70.0). 20%-flipped oracle: 84.9 to 89.8 (grid 91.2). Permuted scores: −0.8 to −1.9; concatenation −8.8. **The strengths do not move** (0.011 to 0.017 by the selected epoch); fixed, evenly spaced strengths do as well or better. Six heads at $\eta=0$ give 43.6, so the gain is from the signed operators. Averaging only the better half of the branches by validation: 65.8 to 66.6, 87.3 to 88.4, and −0.2 to +0.8 on permuted scores, where it keeps the $\eta=0$ branch in 80% to 100% of the splits |
| `wsdm-2026/BWGNN_codebase/calibrated_bank.py --datasets synthetic` | A learnable bank: fixed signed branches (strengths, or hard signs above score quantiles), an auxiliary loss on every branch alone, and mixing weights fitted on the validation labels at the selected epoch. Upper bound for an edge-level calibration: mixing weights computed from the true calibration curve of the scores | Mixing weights fitted on 100 held-out labels do not calibrate: they stay near uniform, look the same for informative and permuted scores, and are never better than the plain average or the better half; with a weaker pull to uniform they become erratic and lose 4 to 8 points on permuted scores. The auxiliary loss is mixed (+4.8 on 20%-flipped oracle scores, −6.9 on the calibrated ones). Hard-sign branches averaged: 70.0 on the calibrated scores (the best one-run result, equal to the five-run grid), but −4.4 on permuted scores. Weights from the true calibration curve are null-aware (0.98 on the unsigned branch for permuted scores, 0.54 and 0.79 otherwise) and give 64.8 / 91.1 / 41.1 against 43.6 for $\eta=0$ |
| `wsdm-2026/BWGNN_codebase/radius_extension.py --datasets synthetic` | Radius of the operator. A: labels spread from the 100 labeled nodes through $(I-L/2)^k$, $k$ = 1 to 64, no training, for signs with independent errors, signs with node-driven errors, calibrated and permuted scores. B: the trained model at Beta order 2, 4, 8 and with $x_{16}$ as a feature. Mean degree 16 and 63, 5 splits each | Independent sign errors are amplified by the radius: signs right on 80% of the edges give node AUROC 0.81 at $k=1$ and 0.998 at $k=32$ (degree 16); 70% gives 0.70 to 0.91, and 1.00 at degree 63; 60% works only at degree 63 (0.71 to 0.94); 55% never. The pattern fits $(1-2\epsilon)\sqrt{d}\gtrsim1.5$. Node-driven errors are not amplified (plateau at 0.69 to 0.81, AUPRC falls to 0.1). **The unsigned operator gains as much from the radius**: spreading reaches 0.986 and 1.000 at $k=16$, Beta order 8 adds +13.7 and +33.9 AUPRC to the trained $\eta=0$ model, and $x_{16}$ of the unsigned operator as a feature adds +47 and +53 |
| `toy_chart_em.py` | Chart model against the one-hop descriptor | Cannot run here: its `toy` module was not carried over. The table in the note (chart coordinates 0.928 / 0.571 against raw features 0.745 / 0.202, unsigned) is unverified on this machine |

## Planned, by gate

Costs use the measured speed: one configuration on seven datasets and 10 splits is about 0.25 GPU-hours; the six-dataset grid with six runs per split took 0.13.

### Gate 0: does the reported gain exist under a clean protocol?

| ID | Experiment | Measures | Cost |
| --- | --- | --- | --- |
| R0 | WSDM code (`GADBench-master`, `ECHOGAD`) on the shipped splits, with its own BWGNN as the reference; and the rebuilt code with the legacy options (`--edge_target legacy --lambda_p … --edge_pos_weight 1 --train_on_self_loops 1 --no_symmetrize`) | Whether the WSDM table reproduces, and which setting carries the difference | 1 day, under 0.5 GPU-hours |
| F1 | Lazy BWGNN: $\eta=0$ with the self-loop weight selected on validation from a small grid | How much of any gain from $\eta$ is a self-loop effect | 0.3 GPU-hours |
| A1 | Carrier control: BWGNN with $s_u$ (mean cross-fitted score on a node's edges) as an extra feature | Whether the scores act as node evidence or as signs | 0.25 GPU-hours |

Pass: a paired gain over the same-code reference with p below 0.05 on at least three datasets, which survives F1 and A1.

### Gate 1: is there anything for the new Phase 1 to use?

| ID | Experiment | Measures | Cost |
| --- | --- | --- | --- |
| G3 | Chart structure of the features: share of local variance in the top-$k$ local directions against the global ones; ball sizes at 1 and 2 hops; dimension after PCA | Whether Assumption C describes the data at all | CPU, hours |
| G1 | Signature per graph, per relation (Amazon and YelpChi have three each) and on balls or covariate strata; all labels, analysis only | Whether a local signature differs from the global one | CPU, hours |
| A2 | Descriptor-block ablation of the current calibrator with `--exact_overlap`; within-node variance of the scores by class | Whether the structural block or the relations carry edge-specific information | 0.5 GPU-hours |
| A3 | Lift test (N10) on the current scores, read with A1 | Whether Phase 1 is more than noise | minutes |

Pass: local structure in the features on at least four graphs, and either a per-relation or local signature that differs from the global one, or an informative structural block.

### Gate 2: do chart coordinates help BWGNN?

| ID | Experiment | Measures | Cost |
| --- | --- | --- | --- |
| C1 | Charts in `BWGNN_codebase` (PCA where needed, capped balls, shrinkage, reweighted second pass, $\delta$ from the labeled anomalies) and a synthetic test | Implementation | 3–4 days, CPU |
| D3a | BWGNN against BWGNN + chart coordinates, same Phase 2 | The first real result of the branch | 0.5 GPU-hours |
| G2 | High-frequency energy ratio of the raw features, of $\ell_u$ and of the tangent coordinates | "The right-shift is off-manifold" on data | CPU |
| D2 | Edge AUROC / AUPRC / Brier on unlabeled pairs: one-hop MLP, global metric, local chart | Phase 1 quality | minutes |

Pass: a paired gain over BWGNN with p below 0.05 on at least three datasets and no significant loss on the others.

### Gate 3: does local signing add to that?

| ID | Experiment | Measures | Cost |
| --- | --- | --- | --- |
| H1 | Label-free local signature from the sign target (N16), synthetic first | Edge-specific prior without labels | CPU |
| C2, D3b | Signed operator with constant, per-relation and local compatibility; variance-aware weights | The ablation ladder above D3a | 1–1.5 GPU-hours |
| H5, A4 | Global $\hat\eta$ from the off-manifold target against the grid and the labeled-edge slope | Agreement of the estimators | 0.5 GPU-hours |
| D4 | Default-to-BWGNN rule: how often it signs; wins / ties / losses; shuffled-score and 20%-flipped-oracle controls | The guarantee experiments | 0.5 GPU-hours |

Pass: the signed rows beat D3a on at least two datasets and the controls behave (shuffled scores return BWGNN).

### Stochastic operator on real data (not gated; needs a go-ahead)

| ID | Experiment | Measures | Cost |
| --- | --- | --- | --- |
| S1 | `stochastic_operator.py --datasets amazon,yelp` (10 splits, K = 8; calibrated, 20%-flipped oracle and permuted scores) | Whether best / average / better-half of K random-$\eta$ runs beats $\eta=0$ averaged over K runs; whether one model trained with a new $\eta$ every epoch gives a usable $\eta$ profile | about 50 minutes, 0.85 GPU-hours |

Expectation from the fixed-$\eta$ grid: with the current calibrated scores the real graphs behave like the permuted control of the toy, so the plain average may lose slightly to the $\eta=0$ ensemble and the better-half output should be neutral. The oracle rows are the check that the mechanism works on real graphs.

| S2 | `multi_eta_bank.py --datasets amazon,yelp` (10 splits; calibrated, 20%-flipped oracle and permuted scores; the all-zero controls) | Whether one end-to-end model with a BWGNN branch and five signed branches beats $\eta=0$ and its own all-zero control; whether the better-half branch average falls back to BWGNN | about 50 minutes, 0.85 GPU-hours |

| S3 | `radius_extension.py --datasets yelp,reddit,questions` (Amazon done on Nov 26) | Whether a longer radius helps the unsigned operator on real graphs (spreading, Beta order 4 and 8, $x_{16}$ as a feature), and whether the calibrated signs add to it. Part A needs no training | about 15 minutes, 0.25 GPU-hours |

| S4 | `edge_structure_probe.py` on YelpChi and the sparse graphs (Amazon done on Nov 26) | For label-free pair statistics (overlap, curvature, diffusion distance) and for the calibrator: pooled edge AUROC, node mean as a class score, ranking inside one node's edges by class, and the same for the pair-specific part | about 10 minutes, no training |

### After the gates

| ID | Experiment | Cost |
| --- | --- | --- |
| D5 | Main tables on seven datasets, T-Finance included; baselines RF-Graph, XGB-Graph, PRAT, GREET, a sheaf-diffusion model, BWGNN + $s_u$; runtime with Phase 1 charged | 5–10 GPU-hours, baselines included |
| X6 | Label budget 20 to 1000 | 3 GPU-hours |
| F2–F4 | Learned operator with guards (only if gate 3 passes and time allows) | 2 GPU-hours |

Total for the full plan: about 15 to 20 GPU-hours, well inside the budget. Time, not compute, is the constraint.

## Order and dates

Assuming a deadline in late January 2027 (to be confirmed):

| Period | Work |
| --- | --- |
| Nov 26 – Dec 2 | Gate 0 and gate 1 in parallel |
| Dec 3 – Dec 9 | C1 and gate 2 |
| Dec 10 – Dec 16 | Gate 3 |
| Dec 17 – Jan 6 | Main tables, baselines, ablations, runtime |
| Jan 7 – deadline | Writing, theory integration, appendix |

If gate 1 or gate 2 fails, the remaining weeks go to the analysis paper described in `summary_open_loop.md`.
