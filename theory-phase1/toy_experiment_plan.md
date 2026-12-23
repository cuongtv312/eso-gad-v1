# Toy GAD graph and the experiment plan for the 8-page outline (Dec 19, branch `theory-v1`)

Plan only. Nothing here has changed the paper, and no real dataset was touched. The numbers marked *pilot* come from a
synthetic graph (3 seeds, simulated scores, 4 minutes on the GPU) and are there to show that the design works, not as results.

Numbering follows the outline `icml-paper/icml_ESO_GAD/outline_8page.md.pdf`: Proposition 1, Theorem 1 (old 1 (i)–(iii)),
Theorem 2 (old 3 (a)–(b)), Theorem 3 (old 4 (i)–(iii)), Theorem 4 (old 8 (i)–(ii)), Corollary 1 (old 7 (i)–(ii)).

## 1. Check of the outline, as far as the experiments are concerned

The mapping of new to old results is consistent with `theory.tex`. Six points need a decision or a change before Section 6 is written.

1. **Section 6.2 and 6.3 assume a gain that the current code does not show.** Default settings, four seed sets, seven graphs:
   edge-wise ESO-GAD is +0.10 AUROC above BWGNN on average, nothing significant (`z2/todo_z2.md` §22.5–§22.11; §17 for the
   uniform strength on nine graphs). The Signed > Reweighting > Pruning table is from the WSDM runs and has not been re-run.
   The plan below is built so that the theory is connected to whatever the benchmarks show, a gain or its absence.
2. **Corollary 1's sentence "hard signs help only if their error rate is below H/M" is too strong.** The identity is about the
   label frequency. On the toy, hard signs with 30% independent errors on a graph with H/M = 5% still raise AUROC from 70 to 86
   (*pilot*). What matters at node level is $\epsilon_u<\tilde h_u$, which a camouflaged anomaly satisfies for every $\epsilon_u<\frac12$.
   Reword to "lowers the label frequency only if", and state the node-level condition next to it.
3. **Open decision 1 (scope of Assumption 2) is the decisive one, and the toy can show it.** Scores derived from the endpoint
   features only (the XOR of node beliefs, even with the true class direction) give no gain over BWGNN on the toy (65 against 70,
   *pilot*), while pair-level evidence of the same nominal quality gives a large one. The benchmark calibrator reads endpoint
   features plus a few structural statistics, so it is mostly in the first case. The scope sentence in 5.2 has to say this.
4. **The carrier control is needed and signing survives it on the toy.** BWGNN with the node mean of the scores as an extra
   feature reaches 88 AUROC with oracle scores against 99.5 for signing, and 76 against 90.5 with uncertain pair scores (*pilot*).
5. **Open decision 2 (attention and slope loss).** The runs of §22 already are the "uniform vs edge-wise" rows the outline asks
   for in 6.5, and they show no difference from BWGNN; on T-Finance the learned strength ends near 0 or near 2 depending on the
   seed. Under the outline's own rule this points to a uniform strength in the main text and the attention in the appendix.
6. **The toy has no slot in the page budget.** Section 7 below proposes one.

## 2. The toy graph

One generator with four node roles, so that each theorem has nodes on which its statement is visible, and with a pair-level
evidence channel that is independent of the node features, so that Assumption 2 can be switched on and off.

| Role | Class | Share | Mean degree | $\tilde h_u$ | Why it is there |
| --- | --- | --- | --- | --- | --- |
| ordinary normal | normal | 82.8% | 29 | 0.01 | the bulk; the unsigned operator is already right here |
| victim normal | normal | 9.2% | 9 | 0.54 | normal nodes with many anomalous neighbours: makes the node mean of the scores a poor class signal (carrier control) |
| camouflaged anomaly | anomaly | 4.8% | 16 | 0.75 | $\tilde h_u>\frac12$: on the wrong side under the unsigned operator (Theorem 2, Corollary 1) |
| ring anomaly | anomaly | 3.2% | 24 | 0.16 | anomalies that an unsigned low-pass filter does detect; the control group |

- **Graph.** $n=3{,}000$, a four-block random graph with expected edges started per node (rows: from, columns: to, in the order
  of the table) `((14,0,0,0),(1,1,0,0),(3,10,1,1),(4,0,0,10))`, symmetrized, self-loops added. About 80,000 directed edges,
  edge heterophily H/M = 5.4%, anomaly rate 8%.
- **Features.** Assumption 1 exactly: $x_u=\bar y_u\mu+\xi_u$, $d=16$, $\|\mu\|/\sigma=0.5$ (feature-only AUROC about 0.76).
- **Labels.** GADBench-style: 100 training nodes (20 anomalies), 100 validation nodes, the rest test; 10 draws.
- **Scores.** Four sources, all symmetric with $q_{uu}=0$:
  1. oracle, $q=t^\star$;
  2. hard signs with independent errors, each pair flipped with probability $\epsilon$;
  3. calibrated pair scores with sharpness $\delta$: a pair covariate $c_{uv}=\delta\,t^\star_{uv}+\mathcal N(0,1)$ and
     $q_{uv}=\Pr[t^\star_{uv}=1\mid c_{uv}]$, so Assumption 2 holds with $p(q)=q$ (edge AUROC 0.76, 0.92, 0.98 for $\delta$ = 1, 2, 3);
  4. node-driven scores, $q_{uv}=\pi_u(1-\pi_v)+\pi_v(1-\pi_u)$ with $\pi$ a feature-only posterior: Assumption 2 fails.
  A mixing weight between sources 3 and 4 gives the dial "share of the score that is node-driven".
- **Dials for the sweeps.** Sharpness $\delta$, error rate $\epsilon$, node-driven share, feature strength $\|\mu\|/\sigma$,
  camouflage level (the 10 in the third row), degree.

**Status, Dec 23:** a first `toy_gad.py` exists. It has the generator, the four score sources, the exact quantities with 11 checks (`--check`) and the trained runs of the pilot, and it reproduces Tables 2–5 of Appendix F; the sweeps S1 and S2, T3's deflection and T6 are not in it yet.

Code to write: `wsdm-2026/BWGNN_codebase/toy_gad.py` (generator, score sources, the exact quantities, the trained runs,
`--summarize`, figures as PDF). The pilot script is at
`/tmp/claude-1003/-home-gnn-icml2027-esogad/5d436109-26c4-4ea7-b1f3-2b6d6d595ba0/scratchpad/toy/pilot2.py` (temporary).

## 3. Experiments on the toy, one per result

Each has an exact part (no training; the theorem's own quantity, computed on the graph) and a trained part (the full model:
Beta bank, gate, MLP head, GADBench loop), because the theorems are about one propagation step with a linear readout and the
paper has to show what survives in the trained model.

| Id | Result | Exact part | Trained part | Prediction | Pilot |
| --- | --- | --- | --- | --- | --- |
| T0 | Proposition 1 | Extreme eigenvalues of $L_\eta$ over random symmetric strengths in $[0,2]$ and over the four score sources; the same with GAT's order-dependent strengths | – | spectrum in $[0,2]$, $D\succeq I$; complex eigenvalues for the non-symmetric control | passes in the 16 existing checks |
| T1 | Theorem 1 | Dense eigendecomposition: spectrum of $L_1(t^\star)$ against $L_0$; distribution of the label signal $D^{1/2}\bar y$ over the eigenvalues for unsigned, oracle-signed, oracle-pruned, and noisy signs; label energy per Beta channel | – | same spectrum; all label energy at frequency 0 when signed, spread with mean $2H/M$ when unsigned; pruning also reaches 0 but on a different spectrum | not run (exact identity, seconds) |
| T2 | Theorem 2 | $\chi_u$ by role for unsigned / pruned / signed; error of the one-step readout against $\bar\Phi(\chi_u\|\mu\|/\sigma)$ | BWGNN, oracle prune, oracle sign; recall by role | $(1-2\tilde h_u)\sqrt{\tilde d_u}$, $\sqrt{(1-\tilde h_u)\tilde d_u}$, $\sqrt{\tilde d_u}$; camouflaged anomalies and half of the victims on the wrong side when unsigned | $\chi$ of camouflaged anomalies −2.01 / 1.96 / 4.00; readout error of anomalies 0.55 / 0.15 / 0.013 against predicted 0.52 / 0.11 / 0.019; trained AUROC 69.6 / 96.3 / 99.5, AUPRC 21 / 80 / 94 |
| T3 | Theorem 3 | Deflection $J$ per node for the optimal soft sign, the non-negative optimum, unsigned, reweighting, pruning and hard signs, over $\delta$; the gap $J^{\star2}-J^{\star2}_+$ against the information on edges with $p>\frac12$; Monte Carlo of the readout | sign / reweight / prune / carrier control with the calibrated pair scores over $\delta$; the same with node-driven scores and along the node-driven share | sign above every non-negative rule once edges with $p>\frac12$ exist; no gain when the scores are node-driven | $\delta=2$: sign 90.5, reweight 71.8, prune 71.4, carrier 76.2; $\delta=3$: 97.6, 80.5, 82.8, 86.5; $\delta=1$: all at BWGNN's level (70); node-driven: 64.7 |
| T4 | Theorem 4 | Per node: $1-\chi_u^2/\tilde d_u$ against $4b_u^\eta$, by role, for every score source and $\eta\in\{0.5,1,2\}$ | Gain over BWGNN against the mean local Brier score of the camouflaged anomalies, one point per score source and level | every point on or below the diagonal; the trained gain appears as the local Brier of the camouflaged anomalies falls through $\frac14$ | inequality holds to rounding; share of camouflaged anomalies with $b_u<\frac14$ / on the correct side / trained AUROC: 0.00 / 0.02 / 70.4 ($\delta=1$), 0.10 / 0.64 / 90.5 ($\delta=2$), 0.85 / 0.99 / 97.6 ($\delta=3$) |
| T5 | Corollary 1 | $\chi_u=(1-2\epsilon_u)\sqrt{\tilde d_u}$ and label frequency $2\epsilon$ over $\epsilon$; the two breakdown points, $\epsilon=H/M$ (label frequency) and $\epsilon_u=\tilde h_u$ (node) | Hard signs over $\epsilon\in\{0.02,\dots,0.45\}$ on three graphs with H/M of about 3%, 10% and 30% (camouflage dial) | the label frequency crosses the unsigned value at $\epsilon=H/M$; detection keeps gaining until $\epsilon$ approaches $\frac12$ for independent errors | first pilot graph (victims at $\tilde h_u=0.27$, H/M = 5.9%): AUROC 99.5 ($\epsilon=0$), 98.4 (0.1), 96.3 (0.2), 87.7 (0.3), 76.2 (0.4) against 72.1 for BWGNN |
| T6 | the pipeline | Phase 1 of the paper run on the toy with 100 labels: its edge AUROC, local Brier by role, node-driven share | ESO-GAD as in the paper (a) on features only, (b) with the pair covariate $c_{uv}$ as a calibrator column (`fold_columns`), against BWGNN and the carrier control | (a) behaves like the node-driven source, (b) like the pair scores at the calibrator's measured sharpness | not run |

Two sweeps tie the table together and give the picture for the paper:

- **S1, phase diagram.** Gain of signing over BWGNN on the grid sharpness $\delta$ × node-driven share (6 × 5 cells, 10 draws).
- **S2, feature strength.** The same gain against $\|\mu\|/\sigma\in\{0.25,0.5,1,2\}$ with oracle and $\delta=2$ scores. Theorem 2
  predicts that the unsigned bank is limited to $\chi_u\le2$ through its high-pass channel, so the gain should shrink as the
  features alone become sufficient. This is the dial on which the benchmarks differ most from the toy (GADBench reports
  92 AUROC for an MLP on Amazon).

Cost: T0–T5, T6 and the two sweeps are about 1,500 trained runs of 3 to 5 seconds, under 2 GPU-hours, synthetic data only.

## 4. From the toy to the benchmarks

The toy isolates three conditions under which signing pays: the scores are sharp enough at the camouflaged nodes (Theorem 4),
their evidence is pair-level and not a function of the endpoint features (Assumption 2 of Theorem 3), and the features alone
do not already separate the classes (Theorem 2). Each is a measurable quantity on a real graph. The bridge is to measure them
and to check that they predict the measured difference between ESO-GAD and BWGNN.

| Id | What is done on the seven graphs | Uses | What it connects |
| --- | --- | --- | --- |
| B1 | Per graph and class: H/M, $\tilde h_u$, share of anomalies with $\tilde h_u>\frac12$, $\chi_u$ under unsigned / oracle prune / oracle sign. With the Phase 1 scores of the 10 splits: edge AUROC, local Brier $b_u^\eta$ by class, share of anomalies with $b_u^\eta<\frac14$ and on the correct side, $1-\chi_u^2/\tilde d_u$ against $4b_u^\eta$; node-driven share of $\hat q$ (variance explained by the XOR of cross-fitted node beliefs, and edge AUROC of the residual) | all labels, Phase 1 only | Theorems 2 and 4 and Corollary 1 as measured properties of the benchmarks; reworked Figure 2 (outline 6.4) |
| B2 | Semi-synthetic dose–response: the real graph and features with the toy's score sources built from the true $t^\star$ (independent flips $\epsilon$; calibrated pair scores $\delta$; node-driven XOR), each as sign / carrier control against BWGNN, 10 splits | all labels (upper bound, analysis only) | Theorems 1–3 at benchmark scale: how much signing could gain on each graph and at what score quality |
| B3 | No new run: the measured difference ESO-GAD − BWGNN (§17, §22, four seed sets) placed on B2's curve at the sharpness and node-driven share that B1 measures for the real calibrator | – | the practical result explained by the theory: predicted against measured gain per graph |
| B4 | The outline's new rows with the real scores: signed but uncalibrated (hard threshold; shuffled scores), carrier control (BWGNN + node mean of $\hat q$), and sign / reweight / prune re-run with the current code, 10 splits × 2 seed sets | training | Section 6.3; whether Table 4 of the WSDM version stands |

Expected reading, to be confirmed or refuted by B1–B3: the benchmark calibrators sit at low sharpness and a high node-driven
share (Reddit's edge AUROC is 0.50 and Questions' 0.56 in §17.2), where the toy predicts no gain, which is what §22 measures;
B2 shows how far each graph is from the regime where the theorems promise a gain.

Cost, all of it needing a go-ahead because it uses the real datasets: B1 about 0.5 GPU-hours (Phase 1 on 10 splits; T-Finance
30 s per split), B2 about 2 GPU-hours (about 12 score sources × 10 splits × 7 graphs, Phase 2 only), B4 about 1.5 GPU-hours.

## 5. What each outcome would mean for the paper

| If | Then |
| --- | --- |
| B2 shows a large gain with sharp pair scores on the benchmarks and B1 puts the real calibrator far from that regime | The theory is supported at scale and the bottleneck is Phase 1. The honest headline is the mechanism and its conditions; the main table reports ESO-GAD level with BWGNN and says why. Stronger Phase 1 evidence (pair covariates, as on YelpChi's same-user relation and Bitcoin-OTC) becomes the experiment that shows a real gain |
| B2 shows little gain even with oracle signs on some graphs | The feature-strength condition binds there (S2); those graphs are outside the scope of Theorem 2 and the paper says so |
| B4 reproduces Signed > Reweighting > Pruning with the real scores | Section 6.3 stays as outlined, with the toy as the controlled version |
| B4 does not reproduce it | Section 6.3 is carried by the toy and B2, and the table with real scores moves to the appendix with the measured values |

## 6. Mapping to the outline

| Outline item | Filled by |
| --- | --- |
| 5.1 text after Theorem 1 and Theorem 2 | one forward pointer each to the toy figure, panels (a) and (b) |
| 6.3 "Does signing do the work?" | T2, T3 on the toy; B2 and B4 on the benchmarks; the carrier control and the uncalibrated row are in both |
| 6.4 "Calibration error and separability" | T4 and T5 on the toy; B1 on the benchmarks, same axes (local Brier against $1-\chi_u^2/\tilde d_u$, the $\frac14$ line) |
| 6.5 "Calibration strength" | existing runs of §17 and §22 (uniform against edge-wise); $\eta$ sensitivity on the toy at three sharpness levels |
| Open decision 1 | T3 with node-driven scores, S1, B1's node-driven share |
| Appendix C.6 "Numerical checks" | T0, T1, the exact parts of T2–T5, with the 41 + 16 existing checks |
| Appendix F | S1, S2, T6, the per-graph tables of B1 and B2 |

## 7. Page budget for Section 6 (2.00 pages)

One full-width toy figure with four panels, about 0.30 page: (a) the four roles with $\chi_u$ under the three operators
(Theorem 2), (b) the label signal over the spectrum (Theorem 1), (c) trained AUPRC against sharpness for sign / reweight /
prune / carrier control, with the node-driven point (Theorem 3), (d) $1-\chi_u^2/\tilde d_u$ against $4b_u^\eta$ with the
$\frac14$ line, toy nodes and the benchmark graphs as points (Theorem 4, Corollary 1).

| Subsection | Outline | Proposed | Change |
| --- | --- | --- | --- |
| 6.1 Setup | 0.25 | 0.20 | one sentence for the toy |
| 6.2 Main results | 0.65 | 0.55 | one merged table |
| 6.3 Does signing do the work? | 0.45 | 0.60 | includes the toy figure; one small table with toy and benchmark columns |
| 6.4 Calibration error and separability | 0.40 | 0.40 | panel (d) replaces the old Figure 2; text on B1 and B3 |
| 6.5 Calibration strength | 0.25 | 0.25 | – |

## 8. Order of work

1. `toy_gad.py`: generator, score sources, exact parts of T0–T5; check against the closed forms (CPU, synthetic).
2. Trained parts of T2–T6 and sweeps S1, S2 (synthetic, under 2 GPU-hours).
3. After a go-ahead: B1, then B2, then B4 (about 4 GPU-hours).
4. B3 and the toy figure; then the decisions of Section 5 and the rewrite of Sections 5 and 6.

## 9. Pilot numbers (synthetic, 3 seeds; AUROC / AUPRC / Rec@K, test)

| Source of the scores | Sign | Reweight | Prune | Carrier control |
| --- | --- | --- | --- | --- |
| none (BWGNN) | 69.6 / 21.1 / 28.2 | | | |
| oracle | 99.5 / 93.6 / 90.0 | | 96.3 / 80.3 / 76.8 | 88.4 / 45.6 / 47.5 |
| hard signs, 30% independent errors | 85.7 / 45.5 / 48.3 | | | 77.1 / 26.6 / 30.3 |
| calibrated pair scores, $\delta=1$ | 70.4 / 21.7 / 28.5 | 69.2 / 21.0 / 26.2 | 69.7 / 21.3 / 28.8 | 69.9 / 17.1 / 21.8 |
| calibrated pair scores, $\delta=2$ | 90.5 / 46.4 / 48.8 | 71.8 / 24.1 / 31.3 | 71.4 / 24.5 / 30.5 | 76.2 / 22.8 / 29.0 |
| calibrated pair scores, $\delta=3$ | 97.6 / 77.0 / 73.8 | 80.5 / 37.0 / 43.0 | 82.8 / 42.0 / 46.7 | 86.5 / 39.8 / 43.0 |
| node-driven (XOR of feature posteriors) | 64.7 / 15.4 / 21.2 | | | 66.8 / 17.7 / 20.5 |

The standard deviation of AUPRC over the three seeds is 3 to 13 points, so only the large differences should be read.
