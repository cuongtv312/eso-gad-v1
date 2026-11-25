# Open-loop ESO-GAD: summary of the branch and feasibility for ICML

Nov 25, 2026, updated Nov 26 · branch `open-loop-eso` · companions in this folder: `todo_open_loop.md` (plan), `theory_open_loop.md` (results N1–N16 and their status), `experiment_open_loop.md` (what was run, what is planned), `open_loop_theory.tex` (theory source with proofs)

## What this branch is

ESO-GAD redesigned so that nothing flows back from the node classifier into the operator.

- **Phase 1** fits a local chart of the normal data around each node (origin, tangent directions) and reads a node's displacement off that manifold as evidence. Edge-type posteriors follow from the two evidences and a compatibility prior that can depend on label-free edge covariates.
- **Phase 2** is BWGNN's Beta-wavelet bank on a signed Laplacian, fed with chart coordinates. BWGNN ($\eta=0$, flat charts) is a member of the family and the default.
- **$\eta$** is not trained with the node loss. It is estimated or selected before Phase 2.
- **Story**: BWGNN's spectral operator on PRAT's geometry. PRAT's indefinite form is global; here it is local and lies off the manifold of the normal data.

## What is established

| Finding | Evidence | Kind |
| --- | --- | --- |
| The learned $\eta$ is its start value | Probe on Amazon and YelpChi: 0.2 / 0.5 / 0.8 end at 0.21 / 0.52 / 0.81 and 0.22 / 0.55 / 0.81; four measured causes | real data |
| With the current calibrator no $\eta$ beats $\eta=0$ | Fixed-$\eta$ grid, six datasets, 10 splits: Δ AUPRC between −0.82 and +0.62, no p below 0.07, 19 wins / 17 ties / 24 losses | real data (`theory-phase1/learn_eta_vs_fixed_eta.md` §9) |
| Selection finds $\eta$ where the scores carry signal | Same probe runs read as a grid: with 20%-flipped oracle scores, YelpChi 0.974 against 0.227 at $\eta=0$ | real data, oracle scores |
| N1–N16: edge posterior on charts, echo decomposition, transfer and dominance, what one $\eta$ recovers, guarantees against BWGNN, edge interval, centring, label-free sign target | proofs, `check_interface.py` | theory |
| Signs built from the two endpoints alone carry no neighbor information | Corollary N4; in two toys real scores sign no better than shuffled ones | theory + synthetic |
| $\eta$ is confounded with the self-loop weight | Toy: unsigned operator with a learned self-loop 0.784 against 0.718; the calibrated-score gain disappears against it | synthetic |
| An operator learned by variable projection is identified | Toy: three starts within 0.03 (0.6 for the paper's training); fails the shuffled-score control without a guard | synthetic |
| A global $\eta$ from the off-manifold target works; local refinement adds nothing measurable | Toy: 59% to 92% of the oracle global fit; local levels within noise even when fitted to the true signs | synthetic |

## Findings of Nov 26

The session of Nov 26 asked how $\eta$ and the operator should be set, and ended at the edge predictor. In order:

**Real data (Amazon).**

| Finding | Evidence |
| --- | --- |
| The signed operator is not the weak part. Signs with independent errors give large gains at $\eta=1$ and Beta order 2 | 10 splits, test AUPRC: 81.67 at $\eta=0$; 91.12 (+9.5) with signs right on 60% of the edges; 95.68 (+14.0) with 70% |
| A longer radius adds little on Amazon, and nothing to the unsigned operator | Order 4 and 8: at most +1 for signed, −0.7 for unsigned. One hop already pools about 740 edges |
| The calibrator's scores are a node score | The mean score on a node's edges alone: test AUPRC 0.802 (trained model 0.817). After additive node effects are removed the pooled edge AUROC is 0.493 |
| Inside an anomaly's edges the calibrator's ranking is inverted | Edge AUROC inside one anomaly's edges 0.142 to 0.180 (0.79 to 0.81 for normal nodes); signs right on 22.5% of the heterophilic edges |
| Errors that come from the nodes are not amplified, whatever the radius | Signs from node beliefs wrong 30% of the time: −1.2 to +1.5 AUPRC; label spreading plateaus |
| No label-free pair statistic supplies the missing signal | Overlap, Forman and Ollivier-bound curvature, diffusion distance: best pair-specific pooled AUROC 0.559; only Jaccard ranks correctly inside both classes (0.589 / 0.534) |
| Jaccard, Salton and the Ollivier bound as calibrator features change nothing | 3 splits: added to the descriptor, or alone, with either target; $\eta=1$ minus $\eta=0$ between −0.22 and +0.64 |
| Label spreading with the calibrated scores (AUROC 0.887 at radius 16) is a diagnostic, not a ceiling | The trained model reaches 0.92, the node mean of the scores 0.933, spreading with true signs 1.000 |

**Edge-level $\eta$ (run on the branch `dtu`, where its code and write-up are).** The least-squares slope of the edge target on the score has no start value and recovers the true slope to within 0.07, but it is not 0 for permuted scores (0.49 and 0.83); a fit with an intercept is. The calibrated strength is far below the strength detection uses when the scores are informative (20%-flipped oracle scores on Amazon: 83.7 AUPRC at the estimate against 98.5 at $\eta=0.75$), because one global slope ignores that a flagged edge is far more likely heterophilic at a node with many flagged edges. Averaging Phase 1 over three seeds removes most of the estimate's instability.

**Designs checked on a synthetic graph only** (blocks I, J, K of the to-do list). K runs with random $\eta$, and one network with a BWGNN branch and five signed branches, both work when the scores are informative; the safe output is the average of the better half by validation. The branch strengths do not move during training, so the gain is from having several operators, not from learning $\eta$. Mixing weights learned from 100 held-out labels do not calibrate. On that synthetic graph a longer radius helped the unsigned operator as much as signing did, which makes order-2 BWGNN the wrong reference there; this did not transfer to Amazon.

**What it adds up to.** How $\eta$ is set, how many operators are used and how long the radius is are second-order. The operator already converts a weak edge predictor into a large gain, provided its errors are independent across the edges of a node. The paper's calibrator does not have that property, and neither overlap, curvature nor diffusion distance supplies it on Amazon. The requirement on a new Phase 1 is now measurable: a node mean that does not separate the classes, a correct ranking inside the edges of one node for both classes, and both again after node effects are removed (`edge_structure_probe.py`).

## What is not established

Nothing in the chart-based design has been run on a real graph. These measurements decide whether it can work; the first four are not done, the fifth is done for Amazon only and is negative so far:

1. **Do the benchmark features have chart structure?** (G3) Amazon and YelpChi have 25 and 32 handcrafted features.
2. **Does a local signature differ from the global one?** (G1) By estimate the global signature is definite on five of seven graphs, so the signed operator needs local or per-relation structure.
3. **Is the paper's reported gain a sign effect?** (A1 carrier control, F1 lazy-BWGNN control)
4. **Does the WSDM table reproduce?** The rebuilt code follows the paper's rule and shows no gain. The WSDM runs used different code (`GADBench-master`, legacy target, graphs as stored). In the rebuilt code plain $\eta=0$ on the symmetrized Weibo graph gives 89.6 AUPRC, above the 86.2 that the WSDM table reports for ESO-GAD.
5. **Is there an edge predictor whose errors are not node-driven?** On Amazon: not from the endpoint features (the calibrator), not from overlap, curvature or diffusion distance. Untested: relation types (three per graph on Amazon and YelpChi), the chart-based evidence with a covariate-dependent prior, and the other graphs.

## Feasibility for ICML: three routes compared

Assumption: a deadline in late January 2027, as in recent years, which leaves about nine weeks. The date has to be confirmed.

| | A. WSDM method with more theory | B. Change only how $\eta$ is set | C. This branch |
| --- | --- | --- | --- |
| What the paper would claim | The signed operator helps; Section 5 explains why | The same, with $\eta$ selected or computed | Off-manifold inputs and a locally signed operator extend BWGNN, with guarantees against it |
| Real-data evidence for a gain | None in the rebuilt code on six datasets | Measured: none | None yet |
| Evidence against | The paper's own theory predicts no gain with its edge target (non-positive lift, pruning in place of signing); probe and grid confirm | The grid; the validation gain does not carry to the test set | Echo corollary: endpoint-only signs add nothing; toys show small or no sign effect without edge-specific information |
| What is new for a reviewer | Theorems 1–8 on an unchanged method | Nothing | Chart model, echo decomposition, guarantees, the PRAT–BWGNN link |
| Work left | Reproduce the table; rewrite every claim about learned $\eta$ | Done | Charts in the code, four deciding measurements, full tables, baselines, writing |
| Main risk | The table does not reproduce under a clean protocol | No contribution | The deciding measurements come out negative |
| Judgement | Not submittable as planned unless the reproduction (gate 0) succeeds | Not a paper; a correction every route needs | The only route with untested upside; high risk; decidable in about two weeks |

**Route A.** The plan was to keep the WSDM results table and strengthen the theory. That rests on the table. The rebuilt code, which implements the paper's rule, finds no gain over $\eta=0$ on any of six datasets, and the theory developed since explains why. If the WSDM code reproduces its numbers on the shipped splits, the difference between the two codes becomes the first thing to understand (hyperparameter search, legacy target, directed graphs). If it does not, route A has no result to explain.

**Route B.** Setting $\eta$ on validation removes the start-value artefact and is correct, but it is measured: no gain. It belongs in every route as a fix.

**Route C.** It brings new information into the model (chart coordinates, relation-level or local signatures), which is the only way the measured ceiling of routes A and B can move. Its theory is ahead of its evidence: sixteen results, all in a one-step linear Gaussian model, and no real-data run. Its own analysis is also the strongest argument against half of it: the operator built from endpoint evidence is mostly echo, so the part most likely to help is the input (chart coordinates), which is less novel than a learned signed operator.

**Fallback (A′).** If the gates below fail, the material supports an analysis paper: what a signed spectral operator can and cannot gain under weak edge supervision (frustration identity, optimal weights, echo decomposition, non-identification of $\eta$, the probe and the grid). It is honest and complete, but a negative result of this kind is a hard sell for the ICML main track.

## Gates

| Gate | Question | Runs | Cost | Pass means | Fail means |
| --- | --- | --- | --- | --- | --- |
| 0 | Does the WSDM gain exist under a clean protocol? | WSDM code on the shipped splits; lazy BWGNN (F1); BWGNN + $s_u$ (A1) | 1–2 days, under 1 GPU-hour | Route A has a result; find what differs from the rebuilt code | No route can rely on the WSDM table |
| 1 | Is there anything for the new Phase 1 to use? | Chart structure of the features (G3); signature per graph, per relation and locally (G1); descriptor-block ablation (A2) | 2–3 days, mostly CPU | Build the charts | Stop route C; go to A′ |
| 2 | Do chart coordinates help BWGNN? | Charts in the code (C1); BWGNN against BWGNN + chart coordinates, seven datasets, 10 splits | about 1 week, 1–2 GPU-hours | Route C has its first real result | Stop route C; go to A′ |
| 3 | Does local signing add to that? | Signed operator with per-relation or local signature; global $\hat\eta$; default-to-BWGNN rule; controls | about 1 week, 2–4 GPU-hours | Full method; write the operator as the second contribution | Paper is "off-manifold BWGNN" without the signed operator, or A′ |

Gates 0 and 1 are independent and can run in the first week. A decision on route C is possible by about Dec 9 (after gate 2). After that five to six weeks remain for tables, baselines and writing, which is tight but workable only if gate 2 passes cleanly.

## Recommendation

1. Run gates 0 and 1 now. They are cheap and decide the most.
2. Do not invest further in $\eta$ mechanisms (learned operator, auxiliary loss, local $\eta$, random or multiple strengths, longer radius) before gate 3. The synthetic studies and the Amazon runs of Nov 26 agree that the strength is not where the gain is.
3. Lead the story with off-manifold inputs to the spectral bank; treat the signed operator as conditional on gates 1 and 3.
4. Keep the analysis paper (A′) as the planned fallback, not as a surprise in January. The Amazon results of Nov 26 strengthen it: they separate what the operator can do (+10 to +14 AUPRC from a 60% to 70% accurate edge predictor with independent errors) from what the calibrator delivers (a node score).
5. Make the acceptance test of `edge_structure_probe.py` the first check of every candidate edge predictor, before any training. Next candidates, in order of cost: relation types on Amazon and YelpChi, then the chart-based evidence.

## Limits of this assessment

- The feasibility judgement is mine, from the evidence in this workspace. It is not a prediction of review outcomes.
- All evidence for the new design is synthetic, and the toys were generated from the same model the method assumes.
- The WSDM numbers quoted here come from `theory-phase1/learn_eta_vs_fixed_eta.md` §1.4, which marks them as an automated extraction to be checked against the PDF.
- T-Finance has not been run in the rebuilt code.
