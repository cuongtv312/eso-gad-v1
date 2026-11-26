# Open-loop ESO-GAD: theory status

Nov 25, 2026 · branch `open-loop-eso` · source with proofs: `open_loop_theory.tex` · numerical checks: `check_interface.py` (CPU, seconds)

The numbers N1–N16 are local to this branch. They are not the candidate results N1–N10 of `theory-phase1/theory.md`. "Paper" means `icml-paper/icml_ESO_GAD/` on this branch (Theorems 1–8, Corollaries 1–6, Propositions 1–3, Assumptions 1–3).

## Setting

**Assumption C (local chart model).** Each node has a chart $(o_u,\Sigma_u)$ with $\Sigma_u=T_u\Lambda_uT_u^\top+s_u^2I$. Given the labels, $x_u\sim\mathcal N(o_u+y_u\delta,\Sigma_u)$ independently across nodes. The endpoint classes of an edge have a joint law $C_{uv}$ (entries $\pi^{aa},\pi^{an},\pi^{nn}$) that may depend on label-free edge covariates. The paper's Assumption 1 is the flat case.

**Off-manifold evidence.** $\ell_u=\delta^\top\Sigma_u^{-1}(x_u-o_u-\tfrac12\delta)$, the log-likelihood ratio of the two classes. $\Delta_u^2=\delta^\top\Sigma_u^{-1}\delta$.

Results N5–N8 are in the one-step linear setting of the paper's Theorem 4 and need its Assumption 2 (given the scores, the relative signs on a node's edges are independent).

## Results

| ID | Statement in one line | Status | What it is for | Experiment that tests it |
| --- | --- | --- | --- | --- |
| N1 | Edge-type posterior on charts: it depends on the features only through $(\ell_u,\ell_v)$, with odds $2\pi^{an}\cosh\frac{\ell_u-\ell_v}2\big/(\pi^{aa}e^{(\ell_u+\ell_v)/2}+\pi^{nn}e^{-(\ell_u+\ell_v)/2})$ | proved, checked | Phase 1 model; replaces the one-hop descriptor | D2 (edge quality), G3 (chart structure) |
| N2 | What the chart contributes: only off-manifold displacement counts; no imputation of the unlabeled endpoint is needed; near-identical evidence can still be heterophilic iff $\det C<0$ | proved | Removes the bias of the paper's Proposition 2 | D2 |
| N3 | Echo decomposition: soft sign = $m_um_v$ + coupling, coupling $=4\det C\,e^{\ell_u+\ell_v}/Z^2$ | proved, checked | Says which part of a sign lets neighbors inform a node | D2 (coupling share) |
| N4 | Signs built from the endpoints alone carry no neighbor information | proved | The main constraint on the design: edge-specific information must enter through $C_{uv}$ | A1 (carrier control); toys |
| N5 | Transfer identity: $J(\vartheta)=J^\star\cos\angle_\varsigma(\vartheta,\vartheta^\star)$; the loss is quadratic in the weight error | proved, checked | Second-order statement in the setting of Theorem 4; companion of the paper's Theorem 8 | D1 |
| N6 | Calibrated signing never loses to the unsigned operator; gain $=\frac{\|\mu\|^2}{\sigma^2}\tilde d_u\mathrm{Var}_v(c_v)$ at small signal | proved, checked; equality case corrected Nov 25 | The gain is the resolution of the scores inside a node's edges | A2 (within-node resolution) |
| N7 | One $\eta$ recovers the share $\rho_u^2$ of the attainable gain; optimum $\eta_u^\star=\beta/(\alpha+\beta)$ | proved, checked; conditions corrected Nov 25 ($\sum_vc_v>0$; optimum can exceed 1) | What a single strength is worth; companion of Corollary 6(iii) | A4 (agreement of the estimators) |
| N8 | Variance-aware weights $\hat c/(1+\kappa(1-\hat c^2))$ contain the optimal aggregator and keep spectral validity | proved | With charts, $\kappa_v=\Delta_v^2/4$: no free strength | H3 |
| N9 | Containment: BWGNN is the member $\eta=0$ | proved | Structural guarantee. It is a property of the family, not of training | D4 |
| N10 | Exact lift test: an uninformative Phase 1 is signed with probability at most $\alpha$ | proved | Guards against noise scores only; class-informative echo passes it | A3 with A1 |
| N11 | Certified fallback: the deployed model is worse than BWGNN with probability at most $\delta$ | proved | Distribution-free guarantee; little power at 100 labels (radius 0.21, or 0.30 on 50) | D4 |
| N12 | Selection over a grid containing 0 | proved | Guarantee for the validation rule | A4, D4 |
| N13 | Edge interval: the log-odds of heterophily is convex in $\ell_u-\ell_v$ and concave in $\ell_u+\ell_v$ for every prior; its quadratic part has signature (1,1) | proved, checked | The link to PRAT: an indefinite form at pair level, with a second direction that needs the chart origin | G1 |
| N14 | For two classes PRAT's signature matrix is indefinite iff $\det C<0$ | proved, checked | Shows when the global diagnosis fails under class imbalance | G1 (measured signatures) |
| N15 | Centring: a signed operator sends every signal that is smooth over the graph to frequency $2w_-$; the chart evidence is class-centred, $\ell_u\sim\mathcal N(\pm\Delta_u^2/2,\Delta_u^2)$ | proved, checked | Why signed propagation needs chart coordinates; "the right-shift is off-manifold" | G2 |
| N16 | Label-free sign target: $\hat s_{uv}=4\ell_u\ell_v/(\Delta_u^2\Delta_v^2)$ is unbiased for the true sign; the auxiliary loss recovers the strength and, regressed on covariates, the local signature | proved, checked | Global $\hat\eta$ without labels; label-free local signature | H1, H5 |

## How the results sit against the paper

| Paper | Open-loop result | Relation |
| --- | --- | --- |
| Assumption 1 (class-centred features, noise independent of the scores) | Assumption C, N15(ii) | The chart step produces class-centred inputs. Independence from the scores fails when scores are functions of the same features; the split construction restores it |
| Proposition 2 (singly-labeled target estimates "touches an anomaly") | N2(ii), N13 | The chart posterior needs no imputation; the linear term of N13 is the same effect |
| Theorem 3(d), Corollary 3 | N6, N7 | Become special cases |
| Theorem 4 (optimal weights) | N5–N8 | Same setting; N5–N7 are new consequences |
| Theorem 8, Corollary 6 (Brier controls separability, least-squares $\eta$) | N5, N7, N16 | N5 is the same identity with the posterior as reference; N16 estimates the Brier criterion without labels |
| "Learnable $\eta$" | N9 with the probe | Not defensible. $\eta$ is estimated or selected before Phase 2 |

## Corrections made on Nov 25

- N6: $J^\star=J_0$ iff $c_v$ is constant. $J^\star=J(c)$ alone also holds for hard signs.
- N7: the "strict iff $\rho_u>0$" needs $\sum_vc_v>0$; the optimum is stated and can lie above 1, outside the implemented range.
- Cross-references that printed as "NN7" are fixed.

## Design conclusions that follow from the theory and the toys

1. **The input half of the story is supported, the operator half is conditional.** N4 says endpoint-only signs are echo. The signed operator needs covariate-dependent or local compatibility (relation types, local signature).
2. **$\eta$ is set before Phase 2.** Candidates: node-level deflection estimate, least-squares slope on labeled edges, validation grid, or the off-manifold auxiliary loss (N16). BWGNN is the default.
3. **The self-loop weight must be a parameter of the reference.** $\eta$ shrinks every weight except the self-loop, so part of any gain from $\eta$ can be a laziness effect.
4. **A local $\eta$ is not where the gain is.** Where scores are unreliable they are nearly constant, so a strength multiplies nothing there.
5. **What the operator needs from Phase 1 is independence of the sign errors across the edges of a node** (candidate N17, measured on Amazon on Nov 26). With it, 60% sign accuracy is worth about +10 AUPRC at Beta order 2; without it (errors from node beliefs) nothing is gained at any radius. Pooled edge AUROC does not measure it: the calibrator has 0.79 pooled and 0.49 once node effects are removed.
6. **The paper's edge target inverts the ranking inside an anomaly's edges** (Proposition 2, measured: edge AUROC 0.14 to 0.18 inside one anomaly's edges on Amazon). By N7 the best strength for those nodes is 0.
7. **Calibration and detection ask for different strengths when the scores carry node-level information.** A pooled reliability curve gives a flagged edge a low probability of being heterophilic, while at a node with many flagged edges it is high. A calibrated global $\eta$ (edge-level slope, branch `dtu`) therefore under-signs; a node-conditional calibration is the open alternative.

## Open theory

| Item | Why it matters | Priority |
| --- | --- | --- |
| General-signal statement of N7 with one global $\eta$ (sum over nodes), or stated per node as an upper bound | The paper uses one $\eta$ | medium |
| Rewording of Assumption 1's independence clause; the two regimes (coupling under Assumption 2, echo under N4) | Needed before any of N5–N8 is quoted for chart-based scores | high |
| Split-feature construction: exact block-independence condition in whitened coordinates | N16 and Assumption 2 both rest on it; the toy shows the estimate fails without the split | high |
| Consistency of the chart estimates (ball size against dimension and $k$) and of $\delta$ from 20 anomalies | Every chart result assumes known charts | medium |
| Effect of chart errors on N16: errors are shared inside a ball and across blocks | The toy shows local fits chase them | medium |
| Identifiability of the variable-projection operator loss; is its minimizer the optimum of N7? | In the toy the oracle row stops at 0.58, not 1 | low until gate 3 |
| Stratified version of N11 and an empirical-Bernstein radius | Power at 100 labels | low |
| N17 (candidate; **proved on the branch `Z2` as Z3–Z5 of `z2/z2_theory.md`, Nov 26**): radius extension as synchronization. With independent sign errors of rate $\epsilon$ the expected signed operator is $(1-2\epsilon)$ times the true one, the label mode is its slowest mode, and it is recovered when $(1-2\epsilon)\sqrt d$ exceeds a constant; node-driven errors are not reduced | Says how a weak edge predictor should enter the operator, and why the current one gives nothing. Toy: threshold near 1.5, no amplification for node-driven errors | high |
| Heteroscedastic Theorem 4: optimal weight with node-specific signal level | Gives N8 its $\kappa_v$ from the chart; stated in the note, not written as a result | low |

## Limits

- Every result is in a one-step linear Gaussian model. Nothing is proved for the trained multi-layer network.
- The toys that support the design were generated from Assumption C.
- Novelty against the literature is not checked: PRAT (only partly read), learned graph shift operators, bilevel structure learning, sheaf diffusion, signed attention.
