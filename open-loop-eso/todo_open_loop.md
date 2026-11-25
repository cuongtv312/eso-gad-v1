# TODO: ESO-GAD without the feedback loop

Design: Phase 1 = local-chart latent edge model; Phase 2 = signed operator with BWGNN (`eta = 0`) as certified fallback; nothing flows back.
Theory: `open_loop_theory.tex` in this folder (results N1–N16), status table in `theory_open_loop.md`. The numbers are local to the note; `theory-phase1/theory.md` uses N1–N10 for other candidate results.
Experiments done and planned: `experiment_open_loop.md`. Summary and feasibility for ICML: `summary_open_loop.md`.
Branch: `open-loop-eso`. Commits for this line of work start with `OpenLoop:`.

This list supersedes `notes/todo.md`. Still valid from the old list: **F1** (signature field), **F2.1** (calibrator validation), **F2.2** (node-classifier control). No longer needed: **F2.3–F2.5** (frustrated/cut split, consensus preview), which only served the loop. The old list and the earlier note are not in this repository, so F1, F2.1 and F2.2 have to be restated here before they can be run.

---

## Plan to ICML (Nov 25, 2026)

Verdict of `summary_open_loop.md`: keeping the WSDM method with more theory is not submittable unless its table reproduces; changing only how $\eta$ is set is measured and gives nothing; this branch is the only route with untested upside and is decidable in about two weeks. Deadline assumed in late January 2027 (confirm).

Work in this order. Each gate is a stop-or-go decision; details and pass criteria are in `experiment_open_loop.md`.

- [ ] **Gate 0 (Nov 26 – Dec 2): does the reported gain exist under a clean protocol?** R0 (WSDM code and legacy options on the shipped splits), F1 (lazy BWGNN), A1 (carrier control).
- [ ] **Gate 1 (Nov 26 – Dec 2): is there anything for the new Phase 1 to use?** G3 (chart structure of the features), G1 (signature per graph, per relation, locally), A2 (descriptor blocks with exact overlap), A3 (lift test, read with A1).
- [ ] **Gate 2 (Dec 3 – Dec 9): do chart coordinates help BWGNN?** C1 (charts in the code), D3 first two rows, G2, D2.
- [ ] **Gate 3 (Dec 10 – Dec 16): does local signing add to that?** H1, C2, the rest of D3, H5 with A4, D4.
- [ ] **After the gates (Dec 17 – deadline):** D5 main tables with baselines and T-Finance, label budget, writing.
- [ ] **Fallback if gate 1 or 2 fails:** the analysis paper (what a signed spectral operator can and cannot gain under weak edge supervision).

Not before gate 3: more $\eta$ mechanisms (blocks F and H beyond H1). Three synthetic studies agree that the strength is not where the gain is.

Closed on Nov 25:
- [x] $\eta$ is not learned by the node loss (probe).
- [x] A4 for the validation rule: the fixed-$\eta$ grid on six datasets gives no gain over $\eta=0$ (Δ AUPRC −0.82 to +0.62; 19 wins, 17 ties, 24 losses). Write-up in `theory-phase1/learn_eta_vs_fixed_eta.md` §9; code `run_eta_grid.py`.
- [x] Note checked; N6 and N7 corrected; N13–N16 added.

Closed on Nov 26 (details in blocks I to M and in `summary_open_loop.md`, "Findings of Nov 26"):
- [x] Random $\eta$ over K runs, a bank of signed branches in one network, and mixing weights with an auxiliary loss: designed and checked on a synthetic graph. They are ways of using scores, not sources of information.
- [x] Amazon: independent sign errors are worth +9.5 (60% right) to +14.0 (70% right) AUPRC at Beta order 2; a longer radius adds at most +1 and nothing to the unsigned operator.
- [x] Amazon: the calibrator's scores are a node score, inverted inside an anomaly's edges, with nothing left once node effects are removed.
- [x] Amazon: overlap, curvature and diffusion distance do not supply a pair-specific signal, as raw statistics or as calibrator features.
- [ ] Open from Nov 26, in this order: relation types as the edge-level signal (M3); the same measurements on YelpChi and the sparse graphs (L1, S4); node-conditional calibration (K1) once an informative edge score exists.

---

## Check of Nov 25, 2026

What was checked and what changed. Details are in the note and in `theory-phase1/learn_eta_vs_fixed_eta.md` §8.

- [x] Proofs of N1–N3, N5–N8, N11, N12 re-derived by hand. `check_interface.py` runs on this machine and passes.
- [x] N5–N7 against the paper's Theorem 4 and its appendix proof: same conditioning (on $y_u$ and the scores), same $c_v=1-2p(\hat q_{uv})$, self-loop with $c_u=1$ and no sign variance.
- [x] **N6 corrected.** $J^\star=J_0$ iff $c_v$ is constant. $J^\star=J(c)$ alone also holds for hard signs.
- [x] **N7 corrected.** The "strict iff $\rho_u>0$" needs $\sum_v c_v>0$ (106 counterexamples in 1,979 random nodes without it). The optimum $\eta^\star_u$ is now stated; it is above 1, outside the implemented range, at 515 of 1,780 random nodes.
- [x] The paper on this branch has Theorem 8 and Corollary 6, which the note did not know. N5 is now placed next to Theorem 8 and N7 next to Corollary 6(iii).
- [x] Cross-references in the note printed as "NN7"; fixed.
- [x] **$\eta$ does not learn (probe brought from `dtu`).** Amazon and YelpChi, shipped splits 0–4: from the starts 0.2 / 0.5 / 0.8 the learned $\eta$ ends at 0.21 / 0.52 / 0.81 and 0.22 / 0.55 / 0.81. The step is capped at 0.0025 per epoch, the model is selected after 8 to 17 epochs, the gradient on $\eta$ falls with the training loss, and the weights adapt to the current $\eta$. Oracle scores, lr 0.1 on $\eta$, 1000 labels and a low-pass-only head do not change it. Consequence for this design: the node loss to $\eta$ path is the last feedback path and it carries nothing, so $\eta$ is set before Phase 2 (C3) and the operator does not move during training.
- [ ] Not reproducible here: the toy table of the note. `toy_chart_em.py` imports `toy` (`make_graph`, `signed_op`, `phase2`) from `/home/claude/sim`, which was not carried over.
- [ ] The note's PDF is the provided build and does not contain these changes. TeX Live on this machine lacks `booktabs`, `enumitem`, `xcolor` and `hyperref`'s dependencies; the source compiles with stand-ins for those.

---

## A. Decide first (cheap, on the current code, no new model)

These three decide what the paper can claim. Run on Amazon, YelpChi, Tolokers, Questions; 10 splits.

- [ ] **A1. Carrier control (gate 0).** Train BWGNN with one extra input feature per node: the mean cross-fitted score on its edges, `s_u`. Compare with ESO-GAD.
  - If BWGNN + `s_u` matches ESO-GAD: the current gain is carried node evidence, not a sign effect (Corollary N4). The paper must say so and the new Phase 1 has to supply edge-specific information.
  - If ESO-GAD is clearly better: signing does real work; report the control in the main text.
- [ ] **A2. Edge-specific information inventory (gate 1).**
  - [ ] Check whether the loader keeps relation ids for Amazon and YelpChi; if so, record per-relation edge heterophily. (Nov 25: the default loader reads GADBench's homogeneous graphs and drops them. DGL's multi-relation Amazon and YelpChi are in `~/.dgl`; `Dataset(name, source='dgl', homo=False)` keeps the relations. The node order of the two sources still has to be matched.)
  - [ ] Descriptor-block ablation of the current calibrator: endpoint-feature block only, structural block only, both. Edge AUROC / AUPRC / Brier on E0 with oracle labels. (Run with `--exact_overlap`: by default the Salton / Jaccard statistics are zeroed above 5M edges, which leaves only degree features in the structural block on Amazon and YelpChi.)
  - [ ] Within-node resolution: variance of `q_hat` over each node's edges, by class. (Theorem N6: zero resolution means zero gain.)
- [ ] **A3. Lift test (Prop. N10)** on the current scores: permutation p-value of `mean s_u (labeled anomalies) - mean s_u (labeled normal)` per split. Uses only training labels and cross-fitted scores.
  - The test detects node-class information, which can be pure echo (Corollary N4). The paper's edge target estimates "touches an anomaly" (Proposition 2), so the current scores are expected to pass while fixed $\eta=1$ does not beat $\eta=0$ on Amazon or YelpChi (0.830 against 0.824, 0.251 against 0.227, five splits). Read A3 together with A1, never alone.
  - "Lift" here is a difference of class means of $s_u$. It is not the node-wise lift of `learn_eta_vs_fixed_eta.md` §2.2 (contrast inside a node's edges), which is what A2's within-node resolution measures.
- [ ] Carry over F1 (does a local signature differ from the global one?) and F2.1–F2.2 from the old list.
- [ ] **A4. How $\eta$ is set (Section 4 of the note).** Cheap, and it decides how the paper speaks about $\eta$.
  - [x] Preview from the probe runs (Nov 25, no new run): a grid selected on validation AUPRC finds $\eta\in\{0.5, 0.8\}$ on every split with oracle or 20%-flipped oracle scores (YelpChi 0.974 against 0.227 at $\eta=0$ and 0.793 for the model left at its start). With the calibrated scores it gives +0.006 and +0.005 over $\eta=0$ and the validation gain does not predict the test gain (correlation 0.10 and −0.22).
  - [x] Validation-selected grid implemented and run (Nov 25): `main_gadbench.py` now fixes $\eta$ and selects it from $\{0, .25, .5, .75, 1\}$ on validation AUPRC, ties to the smaller value; `run_eta_grid.py` on Reddit, Weibo, Amazon, YelpChi, Tolokers, Questions, 10 splits. No significant gain over $\eta=0$ anywhere (Δ AUPRC −0.82 to +0.62; 19 wins, 17 ties, 24 losses over 60 splits), and the validation gain of the best signed value (+2.5 to +3.4 points on four datasets) does not carry to the test set. Outcome B for this rule with the current calibrator. `theory-phase1/learn_eta_vs_fixed_eta.md` §9.
  - [ ] Implement the node-level estimator $\hat\eta_J$ (one signed step on standardized features, cross-fitted direction, grid search over $\eta$) and the paired lower bound for the gain over $\eta=0$. No training; test on the synthetic graph first.
  - [ ] Implement $\hat\eta_{\mathrm{LS}}$ on cross-fitted doubly-labeled edges with sampling-rate weights; report the number of such edges per split.
  - [ ] Agreement table per dataset and split: $\hat\eta_J$, $\hat\eta_{\mathrm{LS}}$, the validation-selected grid value, and the best fixed value in hindsight.
  - [ ] Controls for the decision rule: shuffled scores (must return BWGNN), 20%-flipped oracle scores (must sign).
  - Outcome A: the estimators agree and the rule signs where the fixed-$\eta$ curve has a gain. The paper says "$\eta$ is estimated in Phase 1" and shows the agreement.
  - Outcome B: they disagree or the rule returns BWGNN everywhere. With the current calibrator $\eta$ is not worth a parameter; the claim has to wait for the new Phase 1 (B–D).

**Decision after A:**
| A1 | A2 | Action |
|---|---|---|
| signing does real work | structural block or relations informative | Build B–D as planned |
| carrier only | structural block or relations informative | Build B–D; lead with covariate-dependent compatibility |
| carrier only | nothing edge-specific | Reframe: chart coordinates as the contribution, signing as optional; reconsider the title claim |

---

## B. Theory

- [x] Check N5–N7 against the appendix proof of Theorem 4: same conditioning, same definition of `c_v`, self-loop handled the same way. (Nov 25: they agree.)
- [ ] Decide the range of $\eta$: keep $[0,1]$ and state N7 for it, or widen it (Proposition 1 holds for every $\eta\ge0$).
- [ ] Write the general-SNR statement of N7 with a single global `eta` (sum over nodes), or state it per node as an upper bound.
- [ ] Decide how Assumption 1's independence clause is reworded; add the two-regime remark (coupling part under Assumption 2, echo part under Corollary N4).
- [ ] Split-feature construction: state the block-independence condition precisely (whitened coordinates).
- [ ] Stratified version of N11 (per-class bounds combined with the class prior); empirical-Bernstein radius.
- [ ] Optional: consistency of the chart estimates (ball size against `d` and `k`), and of the GLS estimate of `delta` from 20 anomalies.
- [ ] Renumber into the draft; Corollary 3 and Theorem 3(d) become corollaries of N7.

---

## C. Implementation

### C1. Phase 1: local charts (gate 2)
- [ ] Reduce features if `d` is large (Weibo 400, Questions 301): PCA to `r <= 32`.
- [ ] Balls: 2-hop with neighbor sampling (cap 256); fall back to 1-hop on dense graphs. (Amazon has mean degree about 740, so a 2-hop ball is nearly the whole graph: the capped 1-hop ball is the normal case there.)
- [ ] Per node: robust origin `o_u`; top-`k` local eigenpairs (`k` in {2, 3, 4}); isotropic remainder `s_u^2`; shrink toward the global covariance when the ball has fewer than about `5*r` nodes.
- [ ] `delta` by GLS from the labeled anomalies **only** (the unsupervised update drifted in the toy).
- [ ] Node evidence `l_u` (Eq. 1) and chart coordinates `Sigma_u^{-1} (x_u - o_u - delta/2)`.
- [ ] Sparse graphs (Questions, Reddit): check ball sizes; a kNN-in-feature-space ball is the fallback.

### C2. Phase 1: edge posterior
- [ ] Compatibility `C_uv = softmax(theta' z_uv + b)` with covariates: relation indicators, Jaccard, common-neighbor count, degree asymmetry, and (if F1 passes) a local signature estimate.
- [ ] EM over all edges for `(theta, b)` only; labeled endpoints clamped; node-grouped cross-fitting with the cross-fold rule of Proposition 3.
- [ ] Calibrate `l_u -> alpha*l_u + beta` on held-out labeled nodes; correct `beta` for the 20/80 label ratio (needs an estimate of the anomaly rate).
- [ ] Output `q_hat = P(an) + P(na)`; keep `P(aa)` for analysis.

### C3. Phase 2
- [ ] Feed chart coordinates (concatenated with raw features) into the encoder.
- [ ] Optional: variance-aware weights with a learnable `kappa >= 0` (Prop. N8).
- [ ] `eta` selection: **not learned** (Check of Nov 25); the procedure is Section 4 of the note and A4 above. Two candidates, both fixed before Phase 2: the least-squares slope of Corollary 6(iii) on cross-fitted doubly-labeled edges (needs a fallback where those are few; the Nov 18 count on the earlier machine was 4 on Questions, 6 on Reddit and 50 on YelpChi in split 0, not re-counted here), and a grid `{0, .25, .5, .75, 1}` selected on validation AUPRC (N12). The learned variant stays as an ablation with its start value stated.
- [ ] Fallback rule: lift test (N10) on training labels; certified comparison with BWGNN (N11) on a part of the validation set not used for early stopping. (GADBench uses all 100 validation labels for early stopping. Holding out 50 gives a radius of 0.30 at $\delta=0.1$ and halves the early-stopping set.)
- [ ] Make the `eta = 0` member literally BWGNN (same readout) or include BWGNN itself as a candidate.

---

## D. Experiments

### D1. Synthetic (extend the toy)
- [ ] Rewrite the missing `toy` module (`make_graph`, `signed_op`, `phase2`) or port the toy to `BWGNN_codebase`, then rerun the chart toy with the real Phase 2 code.
- [ ] Report the covariate alone next to the toy's last row: with `kappa = 2` it has edge AUROC 0.92 by itself.
- [ ] Sweep covariate strength, chart contrast (origin spread, tangent variance), anomaly rate.
- [ ] Verify N6–N7 empirically: gain against within-node resolution and against `rho^2`.

### D2. Phase 1 quality (oracle labels for analysis only)
- [ ] Edge AUROC / AUPRC / Brier / reliability on E0, E1, E2: one-hop MLP, global metric, local chart, local chart + covariates.
- [ ] Node-XOR control for each.
- [ ] Coupling share: mean `|c_uv - m_u*m_v|` relative to `|c_uv|` (Theorem N3), per dataset.

### D3. Ablation ladder (same Phase 2 throughout)
- [ ] BWGNN
- [ ] BWGNN + chart coordinates
- [ ] + signed, constant compatibility
- [ ] + signed, covariate-dependent compatibility
- [ ] + variance-aware weights
- [ ] Split-feature variant of the last signed row
Each step must be justified by its own row; if "BWGNN + chart coordinates" takes most of the gain, the paper says so.

### D4. "Not worse than BWGNN"
- [ ] Paired comparison with BWGNN per dataset and split: wins / ties / losses, mean difference with a paired test.
- [ ] How often the lift test and the certified rule select the signed model; resulting performance of the safeguarded method.
- [ ] The same for the decision rule of Section 4 of the note (node-level bound, then validation): how often it signs, and wins / ties / losses of the safeguarded method.
- [ ] Negative control: shuffle `q_hat` across edges; the safeguarded method should return BWGNN.

### D5. Main tables (only after D2–D4)
- [ ] Baselines to add: RF-Graph, XGB-Graph, PRAT, GREET, a sheaf-diffusion model, BWGNN + `s_u` (A1).
- [ ] Runtime with Phase 1 chart fitting charged.

---

## F. Alternative Phase 2: operator learned by variable projection (Section 5 of the note)

Purpose: make the learned spectral operator the central object. The readout is solved exactly for every operator and the operator is trained on a leave-one-out loss, so the weights cannot absorb it.

- [x] Toy (`operator_learning_toy.py`, synthetic, CPU): three starts end within 0.03 of each other for every score set; with oracle and 20%-flipped oracle scores the operator becomes signed (test AUPRC 0.72 to 0.95–1.00, label frequency 0.129 to 0.04–0.00).
- [x] Found in the toy: $\eta$ also changes the weight of the self-loop relative to the neighbors. An unsigned operator with a learned self-loop weight reaches 0.784 against 0.718, and the gain of the calibrated scores disappears against it.
- [x] Found in the toy: with shuffled scores the operator still moves and test AUPRC falls. The leave-one-out loss is optimistic once the operator is tuned on it.
- [ ] **F1. "Lazy BWGNN" control on real data (gate 0)**: $\eta=0$ with a learned or grid-selected self-loop weight, against BWGNN and against the draft's model. This also checks whether part of the WSDM gain is a self-loop effect. Cheap; do it with A1.
- [ ] **F2. Guard**: shuffled-score null for the gain in the operator loss (B shuffles, seconds each), penalty towards BWGNN, and the validation check of Section 4. Rerun the toy: the shuffled row must return BWGNN, the 20%-flipped row must sign.
- [ ] **F3. Port to `BWGNN_codebase`** (GPU, sparse products on the full graph, readout on the 100 labeled nodes): operator with $\eta$, the self-loop weight and one curvature parameter; per-relation slopes where relation ids exist (A2).
- [ ] **F4. Real data** (needs a go-ahead): start-independence, operator trajectory and label frequency, controls, and the ladder BWGNN / lazy BWGNN / learned operator with ridge readout / learned operator with the network.
- [ ] **F5. Theory**: identifiability of the operator loss in the one-step model (is its minimizer the deflection-optimal map of N7? the toy's oracle row stops at 0.58, not 1); the map family contains the optimal aggregator at all nodes at once; containment of lazy BWGNN.
- [ ] **F6. Related work**: learned graph shift operators, bilevel graph-structure learning, signed attention weights. State exactly what is new here before it is called the central novelty.

---

## G. Off-manifold BWGNN (Section 6 of the note)

Story: BWGNN's spectral operator on PRAT's geometry. PRAT (arXiv:2611.06265, NeurIPS 2026) uses the matrix of class-pair edge densities as an indefinite metric and attends by signed squared pseudo-distances; its signature is global and its weights are non-negative. Here the indefinite form is local and lies off the manifold of the normal data; it supplies the inputs and the signs of BWGNN's wavelet bank.

- [x] N13 (edge interval): the log-odds of heterophily is convex in the difference of the two off-manifold evidences and concave in their sum, for every prior. Proved and checked (`check_interface.py`).
- [x] N14 (two-class signature): PRAT's matrix is indefinite iff $\det C<0$. Estimate from the paper's dataset table (anomalies of average degree): definite on Amazon, YelpChi, T-Finance, Reddit, Weibo; indefinite on Tolokers; Questions undetermined.
- [x] N15 (centring): a signed operator sends everything that is smooth over the graph to frequency $2w_-$, so its inputs must change sign with the class; the chart evidence does ($\ell_u\sim\mathcal N(\pm\Delta_u^2/2,\Delta_u^2)$). Proved and checked.
- [ ] **G1. Measure the signature (gate 1)** per graph and per relation (Amazon and YelpChi have three relations each), and a local version on balls or covariate strata. This is F1 of the old list. It decides whether the operator half of the story stands: the signed operator needs places where the local signature differs from the global one.
- [ ] **G2. "Right-shift is off-manifold" on data**: BWGNN's high-frequency energy ratio for the raw features, for the chart evidence $\ell_u$ and for the tangent coordinates, against the anomaly rate. Prediction: the shift is in $\ell_u$ and absent in the tangent coordinates. Needs C1 (charts).
- [ ] **G3. Do the benchmark features have chart structure? (gate 1)** Share of local variance in the top-$k$ local eigen-directions against the global ones, per dataset. If not, the manifold story does not apply to that graph.
- [ ] **G4. Ladder** (same Phase 2): BWGNN; BWGNN + chart coordinates; + signed by the interval with a global prior; + signed with a local signature; lazy BWGNN (F1) and BWGNN + $s_u$ (A1) as controls. Lead with whichever row carries the gain.
- [ ] **G5. PRAT as a baseline** on Tolokers and Questions (both are in its tables), under the GADBench protocol.
- [ ] **G6. Read the rest of the PRAT paper** (appendix A on two labels, the label-free variant, the limitations) before the related-work paragraph is written; the note's description rests on a partial read of the arXiv text.
- Order of claims until G1 and A1 are in: off-manifold inputs to the spectral bank first, the signed operator on a local signature second.

---

## H. Learning $\eta$ from the local manifold with an auxiliary loss (Section 7 of the note)

The product of the two off-manifold evidences of an edge, $\hat s_{uv}=4\ell_u\ell_v/(\Delta_u^2\Delta_v^2)$, is an unbiased, label-free estimate of the edge's true sign (N16). The auxiliary loss fits the operator weight to it on all edges; $\eta=\beta/(\alpha+\beta)$.

- [x] N16 proved and checked. The loss has no start value, cannot be interpolated by the classifier, and returns $\eta=0$ (BWGNN) for uninformative scores.
- [x] Toy (`eta_manifold_aux_toy.py`): without splitting the features into a score block and a target block the estimate is about 3 whatever the data; with the split and 2-hop charts both null controls return about 0; 1-hop charts are too small for the shuffled control.
- [x] Toy: the estimate is too noisy as it is (0.29 ± 0.37 against 0.75 ± 0.12 for the fit to the true signs), because the target is weak ($\Delta^2\approx1$). A strength fitted per ball tracks the truth with correlation 0.2.
- [x] Toy: with scores built from the endpoint evidence alone, signing separates the classes no better than with shuffled scores. There is nothing for $\eta$ to find until the scores carry edge-specific information.
- [ ] **H1. Use the target for the local signature first** (N16(ii)): regress $\hat s_{uv}$ on relation types and structural covariates to get a label-free heterophily rate per stratum. This is G1 without labels, and it needs no feature split. Synthetic test with a planted covariate, then real data.
- [ ] **H2. Lower the variance of the target**: more blocks with rotation, evidence averaged over repeated splits, robust loss; report the standard error of $\eta$ next to it.
- [ ] **H3. Local strength as a function of chart statistics** (not through the auxiliary loss: in the toy, ball statistics as predictors fit chart errors): weights $c_v/(1+\kappa_v(1-c_v^2))$ with $\kappa_v=\tau\Delta_v^2/4$ and one coefficient $\tau$ fitted globally ($\tau=1$ is the theory, $\tau=0$ the soft signs).
- [ ] **H4. Radius**: chart radius 1 or 2 hops against ball size and dimension (reduce dimension first on small balls); the radius of the fitting ball for $\eta$ is a separate choice and should be larger.
- [x] **Direction chosen (author, Nov 25): one global $\eta$ from the off-manifold target, local values learned around it.** Toy (`eta_local_toy.py`, 6,000 nodes): the global estimate reaches 59% to 92% of the oracle global fit when the charts are refitted with suspected anomalies down-weighted. A local correction per ball with strong shrinkage is harmless and moves $\eta$ in the right direction (0.70 against 0.52 in two regions whose true values are 0.88 and 0.40), without a measurable gain in error; with weak shrinkage it hurts.
- [x] Toy: even fitted to the true signs, local levels gain almost nothing over the global one. Where the scores are unreliable they are nearly constant, so a strength has nothing to multiply.
- [x] Toy: the held-out auxiliary loss cannot choose the degree of locality. It keeps falling as the model gets more local while the error against the true signs rises, because chart errors are shared inside a ball and across both feature blocks.
- [ ] **H5. Real data** (needs a go-ahead): global $\hat\eta$ from the off-manifold target per dataset with its spread over splits, next to the grid of A4; then the shrunk local correction, with the shrinkage chosen on the validation labels and the global value as the default. Report how often the local level is switched on.
- [ ] **H6.** A label-free selector for locality that is not fooled by chart errors (for example charts and target fitted on disjoint node sets). Until then the validation labels decide.
- [ ] Depends on C1 (charts, with the reweighted second pass) and on G3 (do the benchmark features have chart structure).

---

## I. Stochastic operator: random $\eta$, sampled scores, best or average model (author's idea, Nov 26)

K runs of Phase 2, each with its own $\eta\sim U(0,1)$ and its own draw of the scores; the output is the best run, or the average of the runs. Code: `wsdm-2026/BWGNN_codebase/stochastic_operator.py` (also a one-run variant that draws a new operator every epoch).

- [x] Implemented with the real Phase 2 model and checked on a hard synthetic graph (5 splits, K = 8).
- [x] **The reference has to be $\eta=0$ averaged over the same K runs.** Averaging alone is worth +6.0 AUPRC in the toy.
- [x] With informative scores it works: best +19.1, average +15.7, better half (by validation) +23.7 against that reference; +44 to +46 with 20%-flipped oracle scores.
- [x] **With permuted scores the plain average loses** (−1.8, worse in 5 of 5 splits) and the best run loses more (−4.3). The better half is neutral (+0.0). Use the better half, not the plain average or the single best.
- [x] **Sampling the scores does not help.** Bernoulli draws leave the average unchanged and make single runs worse (52.6 against 68.7). Draw $\eta$ only.
- [x] One model trained with a new $\eta$ every epoch gives the $\eta$ profile in one run (monotone for informative scores, flat for permuted ones) and picks the same $\eta$ as the grid, but its final model is weaker (63.3 against 70.0). It is a cheap selector, not the final model.
- [ ] **I1. Real data (S1 of `experiment_open_loop.md`)**: Amazon and YelpChi, calibrated, oracle and permuted scores. Needs a go-ahead; about 50 minutes.
- [ ] **I2. Anchor the pool**: always include $\eta=0$ members, so that the better-half output can fall back to BWGNN.
- [ ] **I3. Statement for the paper**: for a convex loss the averaged model is no worse than the average member; selection over the pool is N12. Say which output the guarantee covers.
- Relation to the rest: this is a way of setting $\eta$ (block A4), not a new source of information. With the current calibrated scores the grid found nothing on six datasets, so I1 is expected to be neutral on the calibrated rows.

---

## J. BWGNN plus five signed branches in one network, trained end to end (author's idea, Nov 26)

One model, one run: branch 0 is $\eta=0$ (BWGNN); five more branches use $W=1-2\eta_b\hat q$ with $\eta_b$ started at random values and trainable; the predictor output is the average of the branch outputs. Code: `wsdm-2026/BWGNN_codebase/multi_eta_bank.py`.

- [x] Implemented (shared head, one head per branch, or all channels into one head) and checked on the synthetic graph of block I.
- [x] **It works in one run where the scores are informative**: 62 to 66 AUPRC against 43.6 for $\eta=0$ with the calibrated scores of the toy (five separate runs with selection: 70.0), 85 to 90 with 20%-flipped oracle scores (91.2), at 2.5 times the time of one BWGNN run.
- [x] **The strengths do not move.** By the selected epoch (10 to 25) each has changed by 0.011 to 0.017, as the probe predicts. Fixed strengths give the same result, and fixed evenly spaced ones are the best row. The gain comes from having several operators at once, not from learning $\eta$: describe the model as a bank of operators, not as learned strengths.
- [x] The gain is not capacity: six heads all at $\eta=0$ give 43.6.
- [x] Average the branch outputs; do not concatenate the channels (−8.8 on permuted scores, and the head spreads its weight evenly over the branches).
- [x] **Fallback inside one run**: averaging only the better half of the branches by their own validation AUPRC gives 66 and 87 to 88 on the informative rows and −0.2 to +0.8 on permuted scores, where it keeps the $\eta=0$ branch in 80% to 100% of the splits (0% on the informative rows).
- [x] Why a few branches suffice: $W(\eta)=(1-\eta)W(0)+\eta W(1)$, so before normalization polynomials of degree $P$ in the operator are spanned by $P+1$ strengths.
- [ ] **J1. Real data (S2 of `experiment_open_loop.md`)**. Needs a go-ahead; about 50 minutes. Expected to be neutral on the calibrated rows for the same reason as I1.
- [ ] **J2.** Keep the standalone quality of the $\eta=0$ branch: inside the joint model it is weaker than BWGNN alone (35 against 44), because the shared encoder serves the signed branches. Options: stop the gradient of the signed branches into the encoder, or add a small loss on branch 0.
- [ ] **J3.** State containment precisely: with a shared head and every strength at 0 the model is the $\eta=0$ model of this code (checked: identical result). With one head per branch it is not BWGNN unless the better-half rule selects branch 0.

---

## K. A learnable bank calibrated against the noise of the scores (author's question, Nov 26)

Can the bank of block J be made learnable with an auxiliary loss, so that it discounts noisy $\hat q$? Code: `wsdm-2026/BWGNN_codebase/calibrated_bank.py`; synthetic check on the splits of blocks I and J.

- [x] **Mixing weights learned from held-out node labels do not work.** One weight per branch, fitted on the 100 validation labels at the selected epoch. They stay near uniform, are the same for informative and permuted scores, and never beat the plain average or the better half. With less pull to uniform they turn erratic and cost 4 to 8 points on permuted scores. A hundred labels cannot identify six mixing weights of branches whose predictions are this similar.
- [x] **An auxiliary loss on every branch alone is mixed**: +4.8 with 20%-flipped oracle scores, −6.9 with the calibrated scores of the toy. It repairs the $\eta=0$ branch inside the bank only in the oracle case (34 to 47; 39 to 41 otherwise).
- [x] **Branches with hard signs above score quantiles** give the best one-run result on informative scores (70.0, equal to five separate runs) and the worst on permuted ones (−4.4). The mixture of such branches is a monotone step function of the score, so its weights are a calibration curve.
- [x] **What does calibrate: mixing weights computed from an edge-level calibration curve.** With the true curve (an upper bound) the weight on the unsigned branch is 0.98 for permuted scores and 0.54 / 0.79 for the calibrated and oracle scores. Detection: 64.8 / 91.1 / 41.1. It is safe by construction, but on informative scores it signs less than the plain average does (64.8 against 70.0), the same gap between calibration and detection that the edge-level $\eta$ showed on `dtu`.
- [ ] **K1. Edge-level calibration curve without true labels**: binned mean of the edge targets by score quantile on supervised edges, monotone part only. Needs edge targets that are not the modal ones: the ver02 teacher (branch `dtu`) or the off-manifold target (N16, block H).
- [ ] **K2.** Decide the rule for the output: better half by validation (blocks I, J) is the only rule so far that both keeps the gain and falls back; the calibrated mixture is safer but leaves gain unused.
- Conclusion for now: do not train the bank's strengths or mixing weights with node labels. If the bank is to react to noise in $\hat q$, the signal has to be edge-level.

---

## L. Integrating a better-than-random edge predictor: extend the radius (author's question, Nov 26)

With the true signs the signed Laplacian is the unsigned one in another gauge (Theorem 1) and the label vector is its zero-frequency mode. So the low-pass kernel $(I-L/2)^P$ of the signed operator moves towards the labels as $P$ grows, where the unsigned one smooths them away. A longer radius pools sign evidence over many paths. Code: `wsdm-2026/BWGNN_codebase/radius_extension.py`.

- [x] **Independent sign errors are amplified.** Labels spread from the 100 labeled nodes, no training: signs right on 80% of the edges give node AUROC 0.81 at radius 1 and 0.998 at radius 32; 70% gives 0.91 at degree 16 and 1.00 at degree 63.
- [x] **There is a threshold**, about $(1-2\epsilon)\sqrt{d}\gtrsim1.5$ for an error rate $\epsilon$ and mean degree $d$: 60% right works at degree 63 and not at 16; 55% works at neither. By that rule a predictor that is right 54% to 56% of the time would be enough on Amazon (degree about 740) and YelpChi (about 170); Reddit and Questions (degree 15 and 3) would need 70% to 90%.
- [x] **Node-driven errors are not amplified.** Signs built from node beliefs that are wrong 20% to 30% of the time plateau at AUROC 0.69 to 0.81 and their AUPRC collapses. This is the echo case (N4), and it is the kind of error the current calibrator makes.
- [x] **The unsigned operator gains as much from a longer radius.** In the toy, unsigned spreading reaches AUROC 0.986 and 1.000 at radius 16, Beta order 8 adds +13.7 and +33.9 AUPRC to the trained $\eta=0$ model, and the spread labels as one input feature add +47 and +53. The toy's anomalies have excess anomaly–anomaly links (definite signature), so its unsigned graph carries the classes at low frequency. **Every earlier toy gain on this graph was measured against BWGNN at order 2, which is the wrong reference.**
- [x] Signing adds to the long-radius unsigned operator only when the signs are clearly informative: 0.998 against 0.986 with 80% right; below it with 70%.
- [x] **L1 on Amazon (Nov 26, 10 splits).** (i) A longer radius does not help the unsigned operator: 81.67 at order 2, 80.89 and 81.02 at orders 4 and 8, 80.69 with the spread labels as a feature. Order 2 stays the reference on Amazon. (ii) Signs with independent errors help a lot at $\eta=1$ and order 2 already: +14.0 AUPRC when 70% of the edges are right, +9.5 when 60% are. Higher order adds at most +1, because one hop already pools 740 edges. (iii) Signs from wrong node beliefs give nothing. (iv) The calibrated scores give nothing (+0.5 / −0.6 / +0.4).
- [x] **L2 on Amazon: the calibrated scores are a node score, and their ranking inside an anomaly's edges is inverted.** The mean score on a node's edges alone gives test AUPRC 0.802 against 0.817 for the trained model. Inside the edges of one anomaly the scores rank heterophilic edges below homophilic ones (AUROC 0.142; 0.793 for normal nodes): the paper's target marks anomaly–anomaly edges as the most heterophilic (Proposition 2). Signs are right on 22.5% of the heterophilic edges.
- [ ] **L1 on the other graphs (S3 of `experiment_open_loop.md`)**: does a longer radius help the unsigned operator on the benchmark graphs, and do the calibrated signs add to it? Part A needs no training. This belongs with gate 0: it changes the reference for every other comparison.
- [ ] **L2 on the other graphs. Error structure of the real calibrator**: how much of its sign error is node-driven. Measure the within-node correlation of the errors, or compare its spreading curve with those of independent and node-driven noise of the same accuracy.
- [ ] **L3. Theory (N17)**: for independent sign errors the expected signed operator is $(1-2\epsilon)$ times the true one, so the label mode decays as $(1-\epsilon)^k$ and every other mode faster; state the threshold against the fluctuation, of order $1/\sqrt d$. Check the synchronization literature before claiming it.
- [ ] **L5. Requirement for the new Phase 1, from L1 and L2**: errors that are independent across the edges of a node, and a ranking inside an anomaly's edges that is not inverted. Report the within-node edge AUROC by class and the edge AUROC after removing the node means for every candidate predictor; on Amazon 60% sign accuracy with independent errors is worth about +10 AUPRC.
- [ ] **L4. Design consequence**: three ways to extend the radius in BWGNN: a higher Beta order on the signed branch; the spread labels $x_k$ as an input feature (training-free; a labeled node's own label enters its feature, which needs a leave-out version); a two-hop sign vote to denoise the scores first.

---

## M. An edge predictor with errors that are not node-driven; curvature and diffusion as candidates (author's question, Nov 26)

Why the current calibrator's errors are node-driven: it scores a pair from the features of its two endpoints, and on the graphs above 5M edges (Amazon, YelpChi, T-Finance) the overlap statistics in its descriptor are zeroed by the size guard, so nothing in its input is specific to the pair. What the network cannot get from the nodes is the type of the edge given the two node beliefs; that can only come from pair-level observations: the joint neighbourhood of the two nodes, relation types, or metadata.

Proposal (two channels):
- **Node channel**: a node belief from the features. It goes to the network as a feature, or nowhere. It is not allowed to build signs.
- **Edge channel**: label-free pair statistics with additive node effects removed ($r_{uv}=\text{stat}_{uv}-\mu-a_u-a_v$), mapped to a heterophily score with the labeled edges; the target is what the node beliefs leave unexplained. This is the covariate-dependent compatibility $C_{uv}(z^s_{uv})$ of the note (C2), with the residualisation as the new part.
- **Acceptance test for any edge score** (code: `wsdm-2026/BWGNN_codebase/edge_structure_probe.py`, analysis with all labels): the node mean of the score must not separate the classes; inside the edges of one node the score must rank heterophilic edges above homophilic ones for anomalies and for normal nodes; and this must still hold for the pair-specific part.

- [x] Probe implemented: common neighbours, Jaccard, Salton, Forman curvature, the Jost–Liu bound of the Ollivier–Ricci curvature, diffusion distance at $t=1,2$, with the calibrator as reference.
- [x] Code check on the synthetic graph (its structure is artificial, so this says how to read the test, not which statistic wins on data). **Raw curvature and raw diffusion distance are node scores in disguise**: their pooled edge AUROC is 0.90 to 0.98, their node mean separates the classes perfectly (they are dominated by the two degrees), and inside an anomaly's edges their ranking is inverted (0.01 to 0.05). After the node effects are removed, diffusion distance keeps pair-specific information (inside an anomaly 0.79 to 0.85, inside a normal node 0.68 to 0.75), the two curvatures do not (below 0.5), and Jaccard / Salton are clean but weak (0.57 / 0.51).
- [x] **M1. Amazon (Nov 26, 3 splits, 61 s).** No label-free pair statistic passes cleanly, and none is strong.
  - The calibrator is entirely node-driven: after its additive node effects are removed its pooled edge AUROC is 0.493 (0.787 before); its node mean separates the classes with AUROC 0.942; inside an anomaly's edges its ranking is inverted (0.180).
  - Raw statistics are partly node scores too (node mean 0.65 to 0.77), and all but Jaccard are inverted or at chance inside an anomaly's edges (common neighbours 0.242, Forman 0.207, diffusion distance 0.297 and 0.399, Salton 0.499).
  - **Jaccard is the only raw statistic that ranks correctly inside the edges of both classes, weakly: 0.589 for anomalies, 0.534 for normal nodes** (pooled 0.565; lower overlap means heterophilic).
  - Pair-specific parts: the best pooled AUROC is 0.559 (common neighbours). Their ranking is right inside an anomaly's edges (0.65 to 0.72 for common neighbours, Jaccard, Salton, diffusion distance at $t=1$) and wrong inside a normal node's (0.41 to 0.45): the direction of the effect depends on the class of the node, so one monotone map cannot serve both.
  - Curvature is not better than overlap (Forman 0.339 / 0.593 for the pair-specific part; the Ollivier bound 0.606 / 0.467), and diffusion distance at $t=2$ carries nothing pair-specific (0.565 / 0.504).
- [x] **Jaccard, Salton and the Ollivier bound as the calibrator's features (Nov 26, Amazon, 3 splits; `ec_structural_features.py`).** No gain in detection and no pair-specific signal.
  - Added to the paper's descriptor they change nothing: pooled edge AUROC 0.782 (0.787 without), node mean as a class score 0.930, inside an anomaly's edges 0.176, pair-specific part 0.510.
  - As the only features, the calibrator is less of a node score (node mean 0.791; 0.743 with the doubly-labeled target) but much weaker (pooled 0.665 and 0.640), still inverted inside an anomaly's edges (0.391 and 0.399), and its pair-specific part is 0.526 and 0.531 pooled.
  - Test AUPRC at $\eta=1$ against $\eta=0$ (82.74 ± 0.76 on these splits): +0.15 (paper's descriptor), +0.39 (with the three statistics added), −0.22 (structural only), +0.64 (structural only, doubly-labeled target); spread over splits 0.5 to 1.6. Label spreading at radius 16: 0.897 / 0.896 / 0.783 / 0.790, against 0.77 for the unsigned operator.
  - The trained map loses the one thing raw Jaccard had (0.589 inside an anomaly's edges): the Ollivier bound and Salton point the other way there, and 557 doubly-labeled edges do not sort that out.
- [ ] **M2.** If a pair-specific statistic passes on Amazon: use it as the sign source in `radius_extension.py` (spreading curve and trained model) against the reference of +9.5 AUPRC for 60% accuracy with independent errors.
- [ ] **M3.** Per-relation versions on Amazon and YelpChi (the multi-relation graphs are in `~/.dgl`), and run the calibrator with `--exact_overlap` so that its own structural block is not empty.

---

## E. Risks to watch
- Chart fitting on sparse or very high-degree graphs (ball size, memory on T-Finance).
- 20 labeled anomalies for a `d`-dimensional `delta`: reduce dimension first; report sensitivity to the label draw.
- The certified rule has little power at 100 labels; it will often return BWGNN. Report it as a guarantee, not as the selection mechanism.
- If A1 shows a carrier effect, the "sign, don't prune" message needs to be narrowed before submission.
- With $\eta$ fixed before training, the paper can no longer describe the operator as adapting during training, unless the alternative Phase 2 of block F is adopted: there the operator is learned, before the network is trained. The argument for the operator has to rest on the fixed-$\eta$ results (grid and computed $\eta$) and on N6–N7.
