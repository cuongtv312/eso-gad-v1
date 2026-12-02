"""Cross-fitted edge-heterophily calibration for EC-SBWGNN.

Implements Section 2.1 and Algorithm 1 (steps 1-3) of the EC-SBWGNN note:
a symmetric edge descriptor z_uv, a small MLP q_psi(z_uv) approximating
Pr(y_u != y_v | z_uv), and K-fold cross-fitting over the labeled node set
so that no edge's calibrated probability is produced by a model that saw
either endpoint's label during training.

Design decision: q_psi is trained ONLY here and then frozen. Algorithm 1's
main loop (step 5) lists (theta, omega, eta, g) as the trainable parameters
and does not re-list psi, so L_edge / L_Brier in the paper's loss formula
are read as the objective used during this cross-fitted pretraining stage,
not as a term that keeps updating psi jointly with the node classifier.
This also removes any circular dependency between the edge predictor and
the node predictor by construction, without needing a stop-gradient hack.
"""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, average_precision_score
except ImportError:  # pragma: no cover
    StratifiedKFold = None
    roc_auc_score = None
    average_precision_score = None


def expected_calibration_error(probs, targets, n_bins=10):
    """Standard ECE for a binary probability estimate: bin predictions into
    `n_bins` equal-width bins over [0,1], and take the bin-size-weighted
    average gap between each bin's mean predicted probability (confidence)
    and its mean true target (empirical positive rate)."""
    probs = probs.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = probs.shape[0]
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (probs > lo) & (probs <= hi) if i > 0 else (probs >= lo) & (probs <= hi)
        if not np.any(in_bin):
            continue
        conf = probs[in_bin].mean()
        acc = targets[in_bin].mean()
        ece += (in_bin.sum() / n) * abs(conf - acc)
    return float(ece)


class EdgeHeterophilyPredictor(nn.Module):
    """q_psi: small MLP mapping a symmetric edge descriptor to a heterophily logit."""

    def __init__(self, feat_dim, struct_dim, hidden_dim=32):
        super().__init__()
        in_dim = 2 * feat_dim + 1 + struct_dim  # |xu-xv|, xu*xv, cos(xu,xv), r_uv
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2 if hidden_dim >= 2 else hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2 if hidden_dim >= 2 else hidden_dim, 1),
        )

    def forward(self, z):
        return self.mlp(z).squeeze(-1)  # logits, shape [num_edges]


@torch.no_grad()
def common_neighbors_chunked(src, dst, n, device, chunk=2048):
    """Exact (A @ A)[u, v] for every edge (u, v), in row chunks on `device`:
    one sparse-times-dense product per chunk, so memory is O(chunk * n) and
    never the full, nearly dense A @ A. Used above the size guard of
    compute_structural_stats."""
    src_d, dst_d = src.to(device), dst.to(device)
    A_t = torch.sparse_coo_tensor(torch.stack([dst_d, src_d]),
                                  torch.ones(src_d.shape[0], device=device), (n, n)).coalesce()
    order = torch.argsort(src_d)
    src_s, dst_s = src_d[order], dst_d[order]
    bounds = torch.searchsorted(src_s, torch.arange(0, n + chunk, chunk, device=device))
    cn = torch.zeros(src_d.shape[0], device=device)
    for i in range(bounds.shape[0] - 1):
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        if lo == hi:
            continue
        r0 = i * chunk
        rows = min(chunk, n - r0)
        dense = torch.zeros(n, rows, device=device)            # A[r0:r0+rows, :]^T
        dense[dst_s[lo:hi], src_s[lo:hi] - r0] = 1.0
        prod = torch.sparse.mm(A_t, dense)                     # (A[rows] @ A)^T, shape [n, rows]
        cn[order[lo:hi]] = prod[dst_s[lo:hi], src_s[lo:hi] - r0]
    return cn.cpu()


def compute_structural_stats(graph, max_edges_for_common_neighbors=5_000_000, exact_overlap_device=None):
    """Label-free, symmetric structural edge statistics r_uv.

    r_uv = [log-degree sum, |log-degree difference|, Salton index, Jaccard index].
    The two neighborhood-overlap statistics require a sparse A @ A product; on
    very large graphs (e.g. T-Social) this can blow up in memory, so above
    `max_edges_for_common_neighbors` they are skipped and left at zero, keeping
    only the cheap degree-based statistics. This mirrors the note's own
    complexity discussion (Sec 2.3) rather than silently failing.

    exact_overlap_device: if given, graphs above the guard get the exact
    overlap statistics from common_neighbors_chunked on that device instead
    of zeros.
    """
    src, dst = graph.edges()
    n = graph.num_nodes()
    num_edges = graph.num_edges()

    deg = graph.in_degrees().float().clamp(min=1)
    log_deg = torch.log1p(deg)
    deg_sum = (log_deg[src] + log_deg[dst]).unsqueeze(-1)
    deg_diff = (log_deg[src] - log_deg[dst]).abs().unsqueeze(-1)

    if num_edges <= max_edges_for_common_neighbors:
        src_np, dst_np = src.numpy().copy(), dst.numpy().copy()
        A = sp.csr_matrix((np.ones(num_edges, dtype=np.float32), (src_np, dst_np)), shape=(n, n))
        A.data[:] = 1.0
        CN = A.dot(A).tocsr()
        cn_vals = np.asarray(CN[src_np, dst_np]).flatten()
        deg_np = deg.numpy()
        denom = np.sqrt(np.clip(deg_np[src_np] * deg_np[dst_np], 1e-12, None))
        salton = cn_vals / denom
        union = np.clip(deg_np[src_np] + deg_np[dst_np] - cn_vals, 1.0, None)
        jaccard = cn_vals / union
        salton_t = torch.tensor(salton, dtype=torch.float32).unsqueeze(-1)
        jaccard_t = torch.tensor(jaccard, dtype=torch.float32).unsqueeze(-1)
    elif exact_overlap_device is not None:
        cn = common_neighbors_chunked(src, dst, n, exact_overlap_device)
        salton_t = (cn / (deg[src] * deg[dst]).clamp(min=1e-12).sqrt()).unsqueeze(-1)
        jaccard_t = (cn / (deg[src] + deg[dst] - cn).clamp(min=1.0)).unsqueeze(-1)
    else:
        salton_t = torch.zeros(num_edges, 1)
        jaccard_t = torch.zeros(num_edges, 1)

    return torch.cat([deg_sum, deg_diff, salton_t, jaccard_t], dim=-1)


def build_edge_descriptors(graph, feat, struct_stats, eps=1e-8):
    """z_uv = [|xu-xv|, xu (.) xv, cos(xu,xv), r_uv]. Symmetric under u<->v swap by construction."""
    src, dst = graph.edges()
    xu, xv = feat[src], feat[dst]
    diff = (xu - xv).abs()
    prod = xu * xv
    cos = F.cosine_similarity(xu, xv, dim=-1, eps=eps).unsqueeze(-1)
    return torch.cat([diff, prod, cos, struct_stats], dim=-1)


def symmetrize_edge_values(graph, values):
    """Average q_uv and q_vu (pseudocode step 3). z is already symmetric, so this
    is mostly a defensive no-op; skipped for multigraphs where a unique reverse
    edge id is ill-defined (e.g. homogenized multi-relational Yelp/Amazon graphs
    can carry parallel edges between the same pair of nodes)."""
    if graph.is_multigraph:
        return values
    src, dst = graph.edges()
    try:
        rev_eids = graph.edge_ids(dst, src)
    except Exception:
        return values
    return 0.5 * (values + values[rev_eids])


def stratified_fold_assignment(labels, train_mask, k, seed=2):
    """Assigns each train (labeled) node to one of k stratified folds; -1 elsewhere."""
    train_idx = train_mask.nonzero(as_tuple=True)[0].numpy()
    train_labels = labels[train_mask].numpy()
    fold_of = -np.ones(labels.shape[0], dtype=np.int64)

    if StratifiedKFold is None or k < 2 or len(np.unique(train_labels)) < 2:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(train_idx))
        for i, idx in enumerate(perm):
            fold_of[train_idx[idx]] = i % max(k, 1)
        return torch.tensor(fold_of, dtype=torch.long)

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for fold_id, (_, val_idx) in enumerate(skf.split(train_idx, train_labels)):
        fold_of[train_idx[val_idx]] = fold_id
    return torch.tensor(fold_of, dtype=torch.long)


def _pos_weight(t):
    """(n_neg/n_pos), detached -- shared imbalance-weighting rule used for
    both the exact (E_LL) and pseudo (E_LU) BCE terms, each computed from
    its own edge set's own class balance."""
    n_pos = t.sum().clamp(min=1.0)
    n_neg = (t.numel() - t.sum()).clamp(min=1.0)
    return (n_neg / n_pos).detach()


def _train_fold_predictor(z, t, eligible, feat_dim, struct_dim, hidden_dim, epochs, lr, weight_decay,
                           z_lu=None, t_lu=None, eligible_lu=None, lambda_p=0.0, use_pos_weight=True):
    """Trains one fold's q_psi. With lambda_p=0 (default) this is exactly
    the original E_LL-only objective. With lambda_p>0 and a non-empty
    eligible_lu mask, adds the separately-normalized pseudo-supervision
    term from weak_edge_supervision.tex:

        L_edge = (1/|E_LL|) sum_{E_LL} ell(q,t) + lambda_p * (1/|E_LU|) sum_{E_LU} ell(q,t~)

    Each term's own `.mean()` reduction (via F.binary_cross_entropy_with_logits
    / F.mse_loss's default reduction) already implements the "normalize
    separately" requirement -- pseudo edges being far more numerous than
    exact edges cannot dominate simply by outnumbering them, since each sum
    is divided by its own edge count before lambda_p is applied.

    use_pos_weight=False drops the class weight from the BCE terms, which is
    the loss the paper writes (BCE + Brier). Targets may be soft (in [0,1]).
    """
    model = EdgeHeterophilyPredictor(feat_dim, struct_dim, hidden_dim).to(z.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    z_ll, t_ll = z[eligible], t[eligible]
    pos_weight_ll = _pos_weight(t_ll) if use_pos_weight else None

    use_lu = lambda_p > 0 and eligible_lu is not None and eligible_lu.sum().item() > 0
    if use_lu:
        z_lu_e, t_lu_e = z_lu[eligible_lu], t_lu[eligible_lu]
        pos_weight_lu = _pos_weight(t_lu_e) if use_pos_weight else None

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits_ll = model(z_ll)
        bce_ll = F.binary_cross_entropy_with_logits(logits_ll, t_ll, pos_weight=pos_weight_ll)
        brier_ll = F.mse_loss(torch.sigmoid(logits_ll), t_ll)
        loss = bce_ll + brier_ll

        if use_lu:
            logits_lu = model(z_lu_e)
            bce_lu = F.binary_cross_entropy_with_logits(logits_lu, t_lu_e, pos_weight=pos_weight_lu)
            brier_lu = F.mse_loss(torch.sigmoid(logits_lu), t_lu_e)
            loss = loss + lambda_p * (bce_lu + brier_lu)

        loss.backward()
        opt.step()
    model.eval()
    return model


def build_pseudo_lu_targets(labels, u_labeled, v_labeled, src, dst):
    """weak_edge_supervision.tex, Case 2/3: for an E_LU edge with exactly
    one labeled endpoint w (label y_w), the unlabeled endpoint is assumed
    normal (anomalies are rare), so the pseudo heterophily target reduces
    to t~_uv = y_w directly:
        - labeled normal (y_w=0) -- unlabeled  -> pseudo-homophilic (t~=0)
        - labeled anomaly (y_w=1) -- unlabeled -> pseudo-heterophilic (t~=1)
    Symmetric in which endpoint is the labeled one. Only meaningful where
    exactly one of u_labeled/v_labeled holds -- the caller masks by that.
    """
    labels_src = labels[src].float()
    labels_dst = labels[dst].float()
    return torch.where(u_labeled, labels_src, labels_dst)


def cross_fitted_node_posterior(feat, labels, train_mask, fold_of, k, hidden_dim=64, epochs=200,
                                lr=1e-2, weight_decay=1e-4, device=None):
    """Feature-only node posterior pi_v = Pr[y_v = 1 | x_v], cross-fitted with
    the same node folds as the edge calibrator: model j is trained on the
    labeled nodes outside fold j (unweighted BCE on standardized features).

    Returns (pi_folds [K, n], pi_oof [n]): pi_oof is the out-of-fold value for
    a labeled node (the model that never saw its label) and the mean of the K
    models for an unlabeled node. A fold whose training nodes are all of one
    class falls back to the training base rate.
    """
    if device is None:
        device = feat.device
    x = feat.detach().float().to(device)
    x = (x - x.mean(0, keepdim=True)) / x.std(0, keepdim=True).clamp(min=1e-6)
    y = labels.detach().float().to(device)
    fold = fold_of.to(device)
    labeled = train_mask.to(device)
    n = x.shape[0]
    pi_folds = torch.zeros(k, n, device=device)
    for j in range(k):
        tr = labeled & (fold != j)
        if tr.sum().item() == 0:
            pi_folds[j] = y[labeled].mean() if labeled.any() else 0.0
            continue
        if y[tr].unique().numel() < 2:
            pi_folds[j] = y[tr].mean()
            continue
        model = nn.Sequential(nn.Linear(x.shape[1], hidden_dim), nn.ReLU(),
                              nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                              nn.Linear(hidden_dim, 1)).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(x[tr]).squeeze(-1), y[tr]).backward()
            opt.step()
        with torch.no_grad():
            pi_folds[j] = torch.sigmoid(model(x).squeeze(-1))
    own = fold.clamp(min=0).unsqueeze(0)
    pi_oof = torch.where(labeled, pi_folds.gather(0, own).squeeze(0), pi_folds.mean(0))
    return pi_folds, pi_oof


EDGE_TARGETS = ('e2', 'e1e2', 'soft')


def cross_fitted_edge_calibration(graph, feat, labels, train_mask, k=5, hidden_dim=32,
                                   epochs=150, lr=1e-2, weight_decay=1e-5, seed=2,
                                   max_edges_for_common_neighbors=5_000_000,
                                   lambda_p=0.0, oracle_lu=False, device=None,
                                   edge_target=None, pos_weight=True, train_on_self_loops=True,
                                   exact_overlap=False, return_extras=False, descriptor=None,
                                   fold_columns=None, return_fold_probs=False):
    """Runs Algorithm 1 steps 1-3 and returns a frozen, per-edge calibrated
    heterophily probability tensor q (shape [num_edges], no grad), plus a
    diagnostics dict for reporting edge-calibration quality (Sec 5, G1/G2).

    lambda_p>0 additionally supervises q_psi on labeled-unlabeled edges
    E_LU with pseudo labels (weak_edge_supervision.tex). lambda_p=0 (the
    default) exactly reproduces the original E_LL-only calibrator.

    oracle_lu=True replaces the pseudo target on E_LU with the *true*
    hidden edge label (1[y_u != y_v], using labels that would not normally
    be visible for unlabeled nodes) -- an offline-analysis-only upper
    bound on how much the pseudo-supervision idea could help if the
    "unlabeled endpoint is normal" assumption were replaced by ground
    truth. Never use oracle_lu for a result reported as achievable at
    deployment time; it exists purely to bound Exp. "Oracle-E_LU" in the
    ablation.

    device: where the (potentially millions-of-edges) MLP training/
    inference runs. The structural-stats/fold-assignment preprocessing
    below is numpy/scipy/sklearn-based and always runs on CPU regardless
    of `device` (a one-time, comparatively cheap cost); only the tensors
    that feed the repeated per-epoch MLP forward/backward passes are moved
    to `device`. Defaults to `feat`'s own device if not given.

    edge_target selects the training set and target of each fold model:
        None   : the original code path above, driven by lambda_p (E_LL, plus
                 lambda_p times a separately averaged E_LU term).
        'e2'   : doubly-labeled edges only.
        'e1e2' : the rule of the paper (Sec. 4.1): one loss over E_2 and E_1
                 together, with the modal target t = y_labeled on E_1.
        'soft' : as 'e1e2', with the unlabeled endpoint imputed by a
                 cross-fitted feature-only node posterior pi_v:
                 t = y_u (1 - pi_v) + (1 - y_u) pi_v.
    With 'e1e2', oracle_lu=True puts the true hidden edge label on E_1 (the
    analysis-only ceiling of the target comparison).
    pos_weight=False drops the class weight of the BCE term (the paper's loss).
    train_on_self_loops=False keeps self-loops (whose score is fixed to 0
    anyway) out of the training edges; at 100 labels they would otherwise
    outnumber the real doubly-labeled edges.
    exact_overlap=True computes Salton/Jaccard exactly above the size guard
    (on `device`) instead of leaving them at zero.
    return_extras=True also returns a dict with the fold assignment, the
    out-of-fold node posterior (for 'soft') and the edge masks.
    descriptor: an [num_edges, D] tensor that replaces the edge descriptor
    z_uv (for calibrators on other inputs, e.g. pair statistics only). It must
    be label-free and symmetric in the two endpoints. Folds, targets, loss and
    scoring rule are unchanged.
    fold_columns: a list of k tensors [num_edges, c] of extra descriptor
    columns, one per fold model (symmetric in the two endpoints). Fold model j
    is trained and applied on [z_uv, fold_columns[j]]. Columns that were
    computed with labels must not use a label of fold j in entry j; label-free
    columns are the same tensor k times. None leaves everything unchanged.
    return_fold_probs=True (with return_extras) adds to the extras the output
    of every fold model on every edge, 'fold_probs' [k, num_edges] on the CPU
    (0.5 for a fold that could not be trained), and 'fold_trained' [k].
    """
    if edge_target is not None and edge_target not in EDGE_TARGETS:
        raise ValueError('unknown edge_target {!r}'.format(edge_target))
    if device is None:
        device = feat.device
    graph_cpu = graph.to('cpu') if graph.device.type != 'cpu' else graph
    feat_cpu = feat.detach().cpu()
    labels_cpu = labels.detach().cpu()
    train_mask_cpu = train_mask.detach().cpu()

    if descriptor is None:
        struct = compute_structural_stats(graph_cpu, max_edges_for_common_neighbors,
                                          exact_overlap_device=device if exact_overlap else None)
        z = build_edge_descriptors(graph_cpu, feat_cpu, struct)
        model_feat_dim, model_struct_dim = feat.shape[1], struct.shape[1]
    else:
        z = descriptor.detach().float().cpu()
        model_feat_dim, model_struct_dim = 0, z.shape[1] - 1     # the predictor's input width is 2 * feat + 1 + struct
    if fold_columns is not None:
        if len(fold_columns) != k or any(c.shape[0] != z.shape[0] for c in fold_columns):
            raise ValueError('fold_columns needs one [num_edges, c] tensor per fold')
        model_struct_dim += fold_columns[0].shape[1]
    src, dst = graph_cpu.edges()
    self_loop_mask = src == dst

    fold_of = stratified_fold_assignment(labels_cpu, train_mask_cpu, k, seed)
    fu, fv = fold_of[src], fold_of[dst]
    u_labeled = fu >= 0
    v_labeled = fv >= 0
    both_labeled = u_labeled & v_labeled          # E_LL
    exactly_one_labeled = u_labeled ^ v_labeled    # E_LU
    trainable_ll = both_labeled if train_on_self_loops else (both_labeled & ~self_loop_mask)

    t = (labels_cpu[src] != labels_cpu[dst]).float()  # exact target, valid for any edge
    if oracle_lu:
        t_lu_target = t
    else:
        t_lu_target = build_pseudo_lu_targets(labels_cpu, u_labeled, v_labeled, src, dst)

    # fold of whichever endpoint is labeled, for E_LU edges (the other
    # endpoint has fold_of == -1 and never gates exclusion)
    labeled_fold = torch.where(u_labeled, fu, fv)

    # Move everything the MLP training/inference loop touches to `device`;
    # graph_cpu/fold_of/src/dst above stay CPU-only bookkeeping.
    z_dev = z.to(device)
    t_dev = t.to(device)
    t_lu_dev = t_lu_target.to(device)
    fu_dev, fv_dev = fu.to(device), fv.to(device)
    both_labeled_dev = trainable_ll.to(device)
    exactly_one_labeled_dev = exactly_one_labeled.to(device)
    labeled_fold_dev = labeled_fold.to(device)

    pi_folds, pi_oof = None, None
    if edge_target == 'soft':
        pi_folds, pi_oof = cross_fitted_node_posterior(feat_cpu, labels_cpu, train_mask_cpu, fold_of, k, device=device)
        src_dev, dst_dev = src.to(device), dst.to(device)
        u_labeled_dev = u_labeled.to(device)
        y_lab_dev = torch.where(u_labeled, labels_cpu[src], labels_cpu[dst]).float().to(device)
        unl_dev = torch.where(u_labeled_dev, dst_dev, src_dev)   # the unlabeled endpoint of an E_LU edge

    def z_of(j):
        """Descriptor of fold model j."""
        if fold_columns is None:
            return z_dev
        return torch.cat([z_dev, fold_columns[j].detach().float().to(device)], dim=1)

    models = [None] * k
    for j in range(k):
        z_j = z_of(j)
        eligible_ll = both_labeled_dev & (fu_dev != j) & (fv_dev != j)
        # Node-wise cross-fitting extended to E_LU (weak_edge_supervision.tex,
        # point 4): exclude every edge whose pseudo target depends on a
        # labeled node u in the held-out fold j, exactly as for E_LL.
        eligible_lu = exactly_one_labeled_dev & (labeled_fold_dev != j)

        if edge_target in ('e1e2', 'soft'):
            # One loss over E_2 and E_1 together. Fold model j never sees a
            # label (or, for 'soft', a node posterior fitted on a label) of
            # fold j.
            pooled = eligible_ll | eligible_lu
            if edge_target == 'soft':
                pi_unl = pi_folds[j][unl_dev]
                t_lu_j = y_lab_dev * (1.0 - pi_unl) + (1.0 - y_lab_dev) * pi_unl
            else:
                t_lu_j = t_lu_dev
            t_pool = torch.where(both_labeled_dev, t_dev, t_lu_j)
            hard = (t_pool[pooled] > 0.5)
            if pooled.sum().item() < 4 or hard.all().item() or (~hard).all().item():
                continue
            models[j] = _train_fold_predictor(
                z_j, t_pool, pooled, model_feat_dim, model_struct_dim, hidden_dim, epochs, lr, weight_decay,
                use_pos_weight=pos_weight)
            continue

        if eligible_ll.sum().item() < 4 or t_dev[eligible_ll].sum().item() == 0 or (~t_dev[eligible_ll].bool()).sum().item() == 0:
            continue
        models[j] = _train_fold_predictor(
            z_j, t_dev, eligible_ll, model_feat_dim, model_struct_dim, hidden_dim, epochs, lr, weight_decay,
            z_lu=z_j, t_lu=t_lu_dev, eligible_lu=eligible_lu,
            lambda_p=0.0 if edge_target == 'e2' else lambda_p, use_pos_weight=pos_weight)

    with torch.no_grad():
        E = z_dev.shape[0]
        probs = torch.stack([
            torch.sigmoid(models[j](z_of(j))) if models[j] is not None else torch.full((E,), 0.5, device=device)
            for j in range(k)
        ], dim=0)  # [K, E]

        # Unchanged from the original: "touch" is defined purely by fold
        # membership of fu/fv, so it already generalizes correctly to E_LU
        # edges (an unlabeled endpoint has fold -1 and never touches any
        # fold) without any code change here.
        fold_ids = torch.arange(k, device=device).unsqueeze(1)  # [K,1]
        touch = (fold_ids == fu_dev.unsqueeze(0)) | (fold_ids == fv_dev.unsqueeze(0))  # [K,E]
        no_touch = ~touch.any(dim=0)
        mask = touch.float()
        mask[:, no_touch] = 1.0  # neither endpoint labeled: ensemble average of all folds
        weights = mask / mask.sum(dim=0, keepdim=True).clamp(min=1.0)
        q = (weights * probs).sum(dim=0)

        fold_probs = probs.cpu() if return_fold_probs else None
        q = torch.where(self_loop_mask.to(device), torch.zeros_like(q), q)  # a node is trivially homophilic with itself
        q_cpu = symmetrize_edge_values(graph_cpu, q.cpu())  # graph structural query (edge_ids) is CPU-only
        q = q_cpu.to(device).clamp(0.0, 1.0)

    diagnostics = evaluate_edge_calibration(q_cpu.clamp(0.0, 1.0), t, trainable_ll)
    diagnostics['num_trained_folds'] = sum(m is not None for m in models)
    diagnostics['num_E_LL'] = int(trainable_ll.sum().item())
    diagnostics['num_E_LU'] = int(exactly_one_labeled.sum().item())
    diagnostics['num_E_LL_hetero'] = int(t[trainable_ll].sum().item())  # |E_LL^hetero|: true-heterophilic among E_LL
    diagnostics['edge_target'] = edge_target
    diagnostics['pos_weight'] = pos_weight
    diagnostics['lambda_p'] = lambda_p
    diagnostics['oracle_lu'] = oracle_lu

    # Pseudo-label accuracy of the "unlabeled endpoint assumed normal"
    # assumption itself (measured against true labels, mode-independent of
    # whether oracle_lu was actually used for training) -- both overall over
    # E_LU and restricted to the "anomaly-related" subset where the
    # unlabeled endpoint's TRUE label is 1 (anomalous), i.e. exactly where
    # the assumption is wrong and pseudo-supervision could mislead q_psi.
    pseudo_targets_for_eval = build_pseudo_lu_targets(labels_cpu, u_labeled, v_labeled, src, dst)
    unlabeled_true_label = torch.where(u_labeled, labels_cpu[dst], labels_cpu[src]).float()
    lu_mask = exactly_one_labeled
    if lu_mask.sum().item() > 0:
        correct = (pseudo_targets_for_eval == t).float()
        diagnostics['pseudo_lu_accuracy'] = float(correct[lu_mask].mean().item())
        anomaly_related_mask = lu_mask & (unlabeled_true_label == 1)
        diagnostics['num_E_LU_anomaly_related'] = int(anomaly_related_mask.sum().item())
        if anomaly_related_mask.sum().item() > 0:
            diagnostics['pseudo_lu_accuracy_anomaly_related'] = float(correct[anomaly_related_mask].mean().item())
    if return_extras:
        extras = {'fold_of': fold_of, 'pi_oof': None if pi_oof is None else pi_oof.cpu(),
                  'both_labeled': both_labeled, 'exactly_one_labeled': exactly_one_labeled}
        if return_fold_probs:
            extras['fold_probs'] = fold_probs
            extras['fold_trained'] = [m is not None for m in models]
        return q, diagnostics, extras
    return q, diagnostics


def evaluate_edge_calibration(q, t, both_labeled_mask):
    """Reports out-of-fold edge-calibration quality on labeled-labeled edges:
    BCE, Brier score, and AUC where computable. Useful for Sec 5's G1/G2
    discussion (edge-estimator reliability) even though these are not used
    as a training loss once q is frozen."""
    diag = {}
    if both_labeled_mask.sum().item() == 0:
        return diag
    q_e = q[both_labeled_mask].clamp(1e-6, 1 - 1e-6)
    t_e = t[both_labeled_mask]
    diag['edge_bce'] = F.binary_cross_entropy(q_e, t_e).item()
    diag['edge_brier'] = F.mse_loss(q_e, t_e).item()
    diag['edge_ece'] = expected_calibration_error(q_e, t_e)
    if t_e.unique().numel() == 2:
        if roc_auc_score is not None:
            diag['edge_auc'] = float(roc_auc_score(t_e.numpy(), q_e.detach().numpy()))
        if average_precision_score is not None:
            diag['edge_ap'] = float(average_precision_score(t_e.numpy(), q_e.detach().numpy()))
    return diag
