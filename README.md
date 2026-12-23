# ESO-GAD: paper and source code

Edge-calibrated signed operators for graph anomaly detection (ICML 2027 submission). This file connects the
two versions of the paper on the branch `theory-v1` to the source code: which file implements which part of
the method, which script checks which theorem, which script produces which table, and where the paper and
the code differ. Status of Dec 23, 2026.

## The two papers

| Folder | What it is |
| --- | --- |
| `icml-paper/icml_ESO_GAD/` | The full paper: method, Section 5 with all theory, Section 6 experiments, Appendix A proofs. |
| `icml-paper/icml-theory/` | The theory version: the 8-page restructure (`icml_ESO_GAD/outline_8page.md.pdf`). Section 5 keeps four theorems and one corollary, the rest moves to Appendix C, Section 6 (experiments) is left out, and Appendix F illustrates the theory on a controlled graph. |

Both use the ICML 2027 style (`icml2027.sty`, `icml2027.bst`). The method is the same in both; the numbering
of the results differs, so every table below gives both numbers.

## Setup

- Python: conda environment `gcnenv` (Python 3.8, torch 2.0.1, dgl 0.9.1). Run every script from
  `wsdm-2026/BWGNN_codebase/` with `~/anaconda3/envs/gcnenv/bin/python`.
- Data: the GADBench files in `wsdm-2026/GADBench-master/datasets/` (not tracked; `ESOGAD_DATA_DIR` overrides
  the folder). The checks marked "CPU" below need no data.
- Results go to `output/` (not tracked).

## Method: paper to code

Sections and equations are those of `icml-theory` (4.1 to 4.4); `icml_ESO_GAD` has the same content in its
Sections 4.1 and 4.2 and Algorithm 1.

| Paper | Code |
| --- | --- |
| §4.1 edge descriptor $z_{uv}$ (Eq. 3) | `edge_calibration.py`: `build_edge_descriptors`, `compute_structural_stats` |
| §4.1 targets on $\mathcal E_2$ and $\mathcal E_1$ (Eq. 4) | `edge_calibration.py`: `cross_fitted_edge_calibration(edge_target='e1e2')`, `build_pseudo_lu_targets` |
| §4.1 calibrator loss, BCE + Brier (Eq. 5) | `edge_calibration.py`: `_train_fold_predictor` (with `pos_weight=False`), network `EdgeHeterophilyPredictor` |
| §4.1 node-grouped folds, scoring rule, $\hat q_{uu}=0$ | `edge_calibration.py`: `stratified_fold_assignment` and the scoring block of `cross_fitted_edge_calibration`; called through `main_gadbench.calibrate` |
| §4.2 signed weights, absolute degree, $L_\eta$ (Definition 1, Eqs. 6–8) | `ec_sbwgnn.py`: `build_signed_normalized_weight` |
| §4.2 sign / reweight / prune as weight rules | the `variant` argument of the same function (`main_gadbench.py --variant`, `--tau`) |
| §4.3 edge-wise strength, the attention (Eq. 10) | `run_attn_eta.py`: `AttnEta.edge_score`, `AttnEta.edge_eta` (mode `edge`) |
| §4.4 Beta kernels and their monomial form (Eq. 11, Eq. 34) | `BWGNN.py`: `calculate_theta2`; `ec_sbwgnn.py`: `EC_SBWGNN.channels` |
| §4.4 encoder, simplex gate with square-root weights, head (Eq. 12) | `ec_sbwgnn.py`: `EC_SBWGNN.encode`, `.gate`, `.forward` |
| §4.4 node loss + KL of the gate (Eq. 13) | `main_gadbench.py`: `train_node_model`; `EC_SBWGNN.gate_kl_regularizer` |
| §4.4 slope loss (Eq. 15) | `run_attn_eta.py`: `supervised_pairs` and the `lambda_e` term in `fit` |
| Algorithm 1, the whole pipeline under the GADBench protocol | `run_methods.py` (`--methods bwgnn,esogad,edgewise`); protocol in `gadbench.py` |
| A uniform strength: learned, from a grid, or fixed | `run_methods.py --methods esogad --eta_mode learned\|grid\|fixed`; `main_gadbench.py` |

`run_methods.py --methods edgewise` is the model of the method section (attention, $\eta_{\max}=2$, start at
$\eta=1/2$, slope loss with weight `--ew_beta`). `--methods esogad` is the uniform strength that Section 6 of
`icml_ESO_GAD` reports, and `--methods bwgnn` is the same code at $\eta=0$.

```
python run_methods.py --datasets synthetic --splits 0-1 --device cpu --out_dir /tmp/run_methods    # check, CPU
python run_methods.py --datasets amazon --methods bwgnn,esogad,edgewise --out_dir ../../output/runs/amazon
python run_methods.py --summarize ../../output/runs/amazon
```

Hyperparameters of Table "Key hyperparameters" (`icml_ESO_GAD`, Appendix): folds `--edge_folds`, calibrator
width `--edge_hidden`, calibrator epochs and learning rate `--edge_epochs`, `--edge_lr`, wavelet order
`--order`, hidden width `--hid_dim`, gate weight $\alpha$ `--lambda_g`, learning rate `--lr`.

## Theory: statement to script

Four commands cover the statements; all run on the CPU without data.

```
python theory_check.py synthetic          # 41 checks on random graphs, about a minute
python run_attn_eta.py --check theory     # 16 checks of the statements for edge-wise strengths, seconds
python theory_check.py crossfit           # the cross-fitting proposition on the calibrator's own code, seconds
python toy_gad.py --check                 # 11 checks on the controlled graph, seconds
```

The scripts print their checks with the numbering of `theory-phase1/theory.md` (column "Label in the
script"), which matches neither paper everywhere; use this table to translate.

| Statement | `icml_ESO_GAD` | `icml-theory` | Script | Label in the script |
| --- | --- | --- | --- | --- |
| Spectral validity | Prop. 1 | Prop. 1 (§4.2) | `theory_check.py synthetic`; `run_attn_eta.py --check theory` | Prop 1 |
| Reduction to a uniform strength | Remark 1 | Remark 1 (App. A) | `run_attn_eta.py --check theory` | Reduction |
| Oracle signs are a change of gauge | Thm. 1 (i)–(iii) | Thm. 1 | `theory_check.py synthetic` | Thm 1(i)–(iii) |
| … with edge-wise strengths | Thm. 1 (iv) | Prop. 2 (App. C.1) | `run_attn_eta.py --check theory` | Thm 1 (two lines) |
| Label frequency equals frustration | Thm. 2 | Thm. 5 (App. C.1) | `theory_check.py synthetic`; `run_attn_eta.py --check theory` | Thm 2 |
| Unsigned and reweighting regimes | Cor. 1 | Cor. 2 (App. C.1) | `theory_check.py synthetic` | Cor 1 |
| Label energy across channels | Cor. 2 | Cor. 3 (App. C.1) | `theory_check.py synthetic` | Cor 2 |
| Node-level separability | Thm. 3 (a)–(b) | Thm. 2 | `theory_check.py synthetic`; `toy_gad.py --check` | Thm 3(a), 3(b); Theorem 2(a), 2(b) |
| Beyond one step, first-order effect | Thm. 3 (c)–(d) | Prop. 4 (App. C.2) | `theory_check.py synthetic` | Thm 3(c), 3(d) |
| Optimal edge weights | Thm. 4 (i)–(iii) | Thm. 3 | `theory_check.py synthetic`; `run_attn_eta.py --check theory` | Thm 4(i)–(iii); Thm 4(2) |
| Error bound for arbitrary noise | Thm. 4 (iv) | Prop. 5 (App. C.2) | `theory_check.py synthetic` | Thm 4(iv) |
| The strength is a recalibration slope | Cor. 3 | Cor. 4 (App. C.2) | `theory_check.py synthetic` | Cor 3 |
| The attention is a local reliability slope | Cor. 4 | Cor. 5 (App. C.2) | `run_attn_eta.py --check theory` | Thm 4 / Cor 3 local (two lines) |
| Target of singly-labeled edges | Prop. 2 | Prop. 6 (App. C.3) | `theory_check.py synthetic` | Prop 2 |
| When the imputation helps | Cor. 5 | Cor. 6 (App. C.3) | `theory_check.py synthetic` | Cor 4 |
| Label-free scores under cross-fitting | Prop. 3 | Prop. 7 (App. C.3) | `theory_check.py crossfit` | (i), (ii) |
| Degree-free stability of the operator | Thm. 5 | Thm. 6 (App. C.4) | `theory_check.py synthetic`; `run_perturbation.py` | Thm 5; `dL`, `delta` |
| The Brier score controls the operator | Thm. 6 | Thm. 7 (App. C.4) | `theory_check.py synthetic` | Thm 6 |
| Robustness of the representation | Thm. 7, Lemma 2 | Thm. 8, Lemma 2 (App. C.4) | `theory_check.py synthetic`; `run_perturbation.py` | Thm 7, Lemma 2; `dZ` |
| Misaligned nodes | Cor. 6 | dropped | `theory_check.py synthetic` | Cor 5 |
| The Brier score controls separability | Thm. 8 (i)–(ii) | Thm. 4 | `theory_check.py synthetic`; `run_attn_eta.py --check theory`; `toy_gad.py --check` | Thm 8(i), 8(ii); Thm 8(1), 8(2); Theorem 4(ii) |
| The Brier score bounds the label frequency | Thm. 8 (iii) | Prop. 3 (App. C.1) | `theory_check.py synthetic`; `run_attn_eta.py --check theory` | Thm 8(iii); Thm 8(3) |
| Breakdown points | Cor. 7 (i)–(ii) | Cor. 1 | `theory_check.py synthetic`; `toy_gad.py --check` | Cor 6(i), 6(ii); Corollary 1(i), 1(ii) |
| The best strengths | Cor. 7 (iii)–(v) | Cor. 7 (App. C.5) | `theory_check.py synthetic`; `run_attn_eta.py --check theory` | Cor 6(iii); Cor 6 local (three lines) |
| The node loss does not identify the strengths | Prop. 4 | Prop. 8 (App. C.5) | `theory_check.py synthetic`; `run_attn_eta.py --check theory` | identity (not in paper); Sum of the Beta kernels |

`theory_check.py` has its own dense implementation of the operator and does not import the model, so it
checks the statements, not the model code. The model's operator is checked against the same statements by
`run_attn_eta.py --check theory`, by `run_perturbation.py` and by `theory_check.py crossfit`, which run
`ec_sbwgnn.py` and `edge_calibration.py` themselves. `theory_check.py real --dataset amazon` computes the
oracle quantities of the theory on a benchmark graph (all labels, analysis only).

## The controlled graph: Appendix F of `icml-theory`

`toy_gad.py` builds the graph (four node roles, class-centred features, edge scores of a chosen quality) and
prints the tables of Appendix F.

```
python toy_gad.py --check                               # exact quantities and their identities, CPU, seconds
python toy_gad.py --out ../../output/toy/toy.json       # all tables, 3 draws, about a minute on the GPU
```

| Appendix F | Printed as | Backs |
| --- | --- | --- |
| Table 2, roles and node factors | Table "roles" | Theorem 2(b) |
| Table 3, one-step readout error and trained model | Table "readout"; rows `none`, `oracle` of Table "trained" | Theorem 2(a), Theorem 1 |
| Table 4, sign / reweight / prune and the carrier control | Table "trained" | Theorem 3 |
| Table 5, local Brier score of the camouflaged anomalies | Table "Brier"; column Sign of Table "trained" | Theorem 4, Corollary 1 |
| Table 6, predictions for the benchmarks | not computed: the edge AUROC values are from `z2/todo_z2.md` §9 and §17 | – |

Run of Dec 23 (RTX 3090, 53 s): every number of Tables 2 to 5 is reproduced as printed in the paper. The plan
for the full toy study and the bridge to the benchmarks is `theory-phase1/toy_experiment_plan.md`; beyond
this script none of it has been run.

## Experiments of `icml_ESO_GAD` (Section 6): table to script

| In the paper | Script in this repository | Status |
| --- | --- | --- |
| Tables AUROC / AUPRC / Rec@K, rows ESO-GAD and BWGNN | `run_methods.py`, or `main_gadbench.py --dataset all` | Runs. The numbers in the paper are from the WSDM-era code (below) and are **not** reproduced by this code: over seven graphs and four seed sets the edge-wise model is +0.10 AUROC from BWGNN on average (`z2/todo_z2.md` §22). |
| The same tables, baseline rows | none | Third-party repositories under `wsdm-2026/` (GADBench, ConsisGAD, SpaceGNN, …), not tracked. |
| Signed against reweighting and pruning | `main_gadbench.py --variant sign\|reweight\|prune --tau 0.5` | Runs. The paper selects $\tau$ on validation; the script takes one $\tau$ per run. Not re-run since WSDM. |
| Robustness to calibration errors (figure) | `run_perturbation.py` | New on Dec 23, checked on a synthetic graph only. It also tests the bounds of the two theorems, which the figure does not. |
| Gate choices | `--gate_mode uniform`, `--lambda_g 0` in `run_methods.py` / `main_gadbench.py` | Runs. Not re-run since WSDM. |
| Sensitivity to the strength (figure) | `run_eta_grid.py`; results in `theory-phase1/learn_eta_vs_fixed_eta.md` §9 | Re-run on Nov 25. |
| Runtime | `run_methods.py` records `time_s`, `phase1_time_s`, `peak_gpu_gb` per run | For ESO-GAD and BWGNN only. |
| Dataset statistics, edge heterophily | `theory_check.py real --dataset …` (all labels) | Runs. |
| Expected size of $\mathcal E_2$ (table in the appendix) | closed form in the caption; measured counts `num_E_LL`, `num_E_LU` in the output of `main_gadbench.py` | – |

The tables of the paper were produced with the `ECHOGAD` detector in `wsdm-2026/GADBench-master/`
(`models/detector.py`, `models/gnn.py`, drivers `echogad_*.py`, `rq2_*.py`, `rq3_*.py`, `runtime_*.py`). That
folder is not tracked. `main_gadbench.py --edge_target legacy --lambda_p … --edge_pos_weight 1
--train_on_self_loops 1 --no_symmetrize` gives the calibrator settings of those runs.

Running a script on a benchmark graph is an experiment and is started only when the author asks
(`theory-phase1/experiment.md`).

## Where the paper and the code differ

1. **Kernel normalization.** The paper's Beta kernel has the factor $1/2$ (Eq. 11); BWGNN's coefficients
   (`calculate_theta2`) do not. The kernels of the code are twice the paper's, so they sum to $(P+1)I$, not
   $\frac{P+1}{2}I$. The head absorbs the factor; `run_perturbation.py` puts it in the bound.
2. **Node loss.** The paper writes a binary cross-entropy; the code uses a class-weighted cross-entropy on two
   logits, as GADBench does.
3. **Overlap statistics.** Above 5M edges (Amazon, YelpChi, T-Finance) the Jaccard and Salton columns of the
   descriptor are zero unless `--exact_overlap` is given.
4. **Calibrator network.** Two hidden layers (width `--edge_hidden` and half of it) and weight decay $10^{-5}$.
5. **Slope loss.** Self-loops are left out of the supervised pairs.
6. **Directed graphs.** Weibo, Tolokers and Questions are stored directed; the code symmetrizes them (the
   theory needs it), the WSDM-era runs did not (`--no_symmetrize`).
7. **Experiments and method in `icml_ESO_GAD`.** Section 4 describes the edge-wise strength with the slope loss;
   Section 6 still reports the uniform learned strength.
8. **Numerical-check ratios.** Appendix C.6 of `icml-theory` quotes the current `theory_check.py`; the
   appendix of `icml_ESO_GAD` still quotes the script of the earlier machine.

## What the tracked source does not contain

- The code behind the numbers of Section 6 of `icml_ESO_GAD` and all baselines (see above).
- The runs that Table 6 of `icml-theory` calls "to be measured" (Phase 1 quality on Amazon, YelpChi,
  T-Finance) and the predictions P1 to P5: planned as B1 to B4 in `theory-phase1/toy_experiment_plan.md`.

## Other folders

- `theory-phase1/`: status and plans. `theory.md` has the statements and the claim ids C1…C16 that
  `theory_check.py` prints, `experiment.md` the experiment blocks and the protocol.
- `z2/`, `open-loop-eso/`: side studies (the signed operator as a synchronization filter; an open-loop
  redesign). Their scripts are in the same source folder; the papers do not depend on them.
