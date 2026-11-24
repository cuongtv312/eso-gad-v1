# Open-loop ESO-GAD: summary of the branch and feasibility for ICML

Nov 25, 2026 · branch `open-loop-eso` · companions in this folder: `todo_open_loop.md` (plan), `theory_open_loop.md` (results N1–N16 and their status), `experiment_open_loop.md` (what was run, what is planned), `open_loop_theory.tex` (theory source with proofs)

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
| With the current calibrator no $\eta$ beats $\eta=0$ | Fixed-$\eta$ grid, six datasets, 10 splits: Δ AUPRC between −0.82 and +0.62, no p below 0.07, 19 wins / 17 ties / 24 losses | real data (run in the working tree on Nov 25, write-up in `theory-phase1/` not committed yet) |
| Selection finds $\eta$ where the scores carry signal | Same probe runs read as a grid: with 20%-flipped oracle scores, YelpChi 0.974 against 0.227 at $\eta=0$ | real data, oracle scores |
| N1–N16: edge posterior on charts, echo decomposition, transfer and dominance, what one $\eta$ recovers, guarantees against BWGNN, edge interval, centring, label-free sign target | proofs, `check_interface.py` | theory |
| Signs built from the two endpoints alone carry no neighbor information | Corollary N4; in two toys real scores sign no better than shuffled ones | theory + synthetic |
| $\eta$ is confounded with the self-loop weight | Toy: unsigned operator with a learned self-loop 0.784 against 0.718; the calibrated-score gain disappears against it | synthetic |
| An operator learned by variable projection is identified | Toy: three starts within 0.03 (0.6 for the paper's training); fails the shuffled-score control without a guard | synthetic |
| A global $\eta$ from the off-manifold target works; local refinement adds nothing measurable | Toy: 59% to 92% of the oracle global fit; local levels within noise even when fitted to the true signs | synthetic |

## What is not established

Nothing in the new design has been run on a real graph. Four measurements decide whether it can work, and none of them is done:

1. **Do the benchmark features have chart structure?** (G3) Amazon and YelpChi have 25 and 32 handcrafted features.
2. **Does a local signature differ from the global one?** (G1) By estimate the global signature is definite on five of seven graphs, so the signed operator needs local or per-relation structure.
3. **Is the paper's reported gain a sign effect?** (A1 carrier control, F1 lazy-BWGNN control)
4. **Does the WSDM table reproduce?** The rebuilt code follows the paper's rule and shows no gain. The WSDM runs used different code (`GADBench-master`, legacy target, graphs as stored). In the rebuilt code plain $\eta=0$ on the symmetrized Weibo graph gives 89.6 AUPRC, above the 86.2 that the WSDM table reports for ESO-GAD.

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
2. Do not invest further in $\eta$ mechanisms (learned operator, auxiliary loss, local $\eta$) before gate 3. Three synthetic studies agree that the strength is not where the gain is.
3. Lead the story with off-manifold inputs to the spectral bank; treat the signed operator as conditional on gates 1 and 3.
4. Keep the analysis paper (A′) as the planned fallback, not as a surprise in January.

## Limits of this assessment

- The feasibility judgement is mine, from the evidence in this workspace. It is not a prediction of review outcomes.
- All evidence for the new design is synthetic, and the toys were generated from the same model the method assumes.
- The WSDM numbers quoted here come from `theory-phase1/learn_eta_vs_fixed_eta.md` §1.4, which marks them as an automated extraction to be checked against the PDF.
- T-Finance has not been run in the rebuilt code.
