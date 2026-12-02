"""Label propagation as the warm-up Phase 1 (ESO-LP).

Phase 1 produces a belief a_u in [0, 1] per node by propagating the training labels over the graph, and from it the
edge heterophily of the XOR rule

    q_uv = a_u (1 - a_v) + a_v (1 - a_u),      so that      1 - 2 q_uv = (1 - 2 a_u)(1 - 2 a_v).

Phase 2 is unchanged: the signed operator W = 1 - 2 eta q with the Beta-wavelet bank.

Two warm-ups:
    LP             label spreading F <- alpha P F + (1 - alpha) Y from the labeled nodes only (P = D^-1 A over closed
                   neighbourhoods, Y one-hot at the seeds, a = F_1 / (F_0 + F_1); the seeds' anomaly rate where no
                   mass arrives)
    warm-up + LP   every non-seed node starts from the posterior of a warm-up node model (the cross-fitted feature
                   posterior of edge_calibration.cross_fitted_node_posterior), the seeds from their labels, and the
                   same recursion smooths it ("predict, then propagate")

Calibration. Smoothed beliefs sit near the seeds' base rate and seldom cross 1/2, so the raw XOR rule gives almost no
negative edge. `platt` refits the belief with a two-parameter logistic map on the out-of-fold beliefs of the training
nodes; its slope is free, so a graph on which anomalies avoid each other (Reddit) gets the direction it needs.

Leakage. Beliefs are cross-fitted with the calibrator's folds: fold run j uses the labeled nodes outside fold j as
seeds, a labeled node takes the belief of the run that did not see its label, an unlabeled node the mean of the K
runs. Validation and test labels are never read here.

Theory: z2/lp_warmup.md (the signature is of product form, so Z2 of z2_theory.md applies to it exactly).
"""
import torch


@torch.no_grad()
def propagate(graph, y0, alpha, steps):
    """F after `steps` rounds of F <- alpha P F + (1 - alpha) y0, started at y0. P averages over the in-edges of the
    graph as given (GADBench graphs carry one self-loop per node)."""
    src, dst = (e.to(y0.device) for e in graph.edges())
    n = y0.shape[0]
    deg = torch.zeros(n, dtype=y0.dtype, device=y0.device).index_add_(0, dst, torch.ones(src.numel(), dtype=y0.dtype, device=y0.device)).clamp(min=1.0)
    f = y0.clone()
    for _ in range(steps):
        f = alpha * torch.zeros_like(f).index_add_(0, dst, f[src]) / deg.unsqueeze(1) + (1.0 - alpha) * y0
    return f


@torch.no_grad()
def lp_beliefs(graph, labels, seeds, alpha, steps, warm=None):
    """Belief a [n] (float64). `seeds` is a boolean mask of the nodes whose label is used."""
    y = labels.to(seeds.device).double()
    s = seeds.double()
    if warm is None:
        f = propagate(graph, torch.stack([(1.0 - y) * s, y * s], dim=1), alpha, steps)
        mass = f.sum(1)
        prior = (y * s).sum() / s.sum().clamp(min=1.0)
        return torch.where(mass > 0, f[:, 1] / mass.clamp(min=1e-300), prior.expand_as(mass))
    start = torch.where(seeds, y, warm.to(seeds.device).double())
    return propagate(graph, start.unsqueeze(1), alpha, steps).squeeze(1)


@torch.no_grad()
def cross_fitted_beliefs(graph, labels, train_mask, fold_of, k, alpha, steps, warm_folds=None, device=None):
    """(beliefs of the K fold runs [K, n], out-of-fold belief [n]), float32 on `device`."""
    device = device or labels.device
    train_mask, fold_of = train_mask.to(device).bool(), fold_of.to(device)
    runs = []
    for j in range(k):
        seeds = train_mask & (fold_of != j)
        runs.append(lp_beliefs(graph, labels, seeds, alpha, steps, None if warm_folds is None else warm_folds[j]))
    runs = torch.stack(runs)
    own = fold_of.clamp(min=0).unsqueeze(0)
    oof = torch.where(fold_of >= 0, runs.gather(0, own).squeeze(0), runs.mean(0))
    return runs.float(), oof.float().clamp(0.0, 1.0)


def platt(belief, labels, train_mask):
    """(recalibrated belief, slope). Logistic regression of the training labels on the standardized logit of the
    out-of-fold belief; the belief is left at the training base rate when it is constant on the training nodes."""
    from sklearn.linear_model import LogisticRegression
    train_mask = train_mask.to(belief.device).bool()
    z = torch.logit(belief.double().clamp(1e-6, 1.0 - 1e-6))
    zt, yt = z[train_mask], labels.to(belief.device)[train_mask]
    if float(zt.std()) < 1e-9 or yt.unique().numel() < 2:
        return torch.full_like(belief, float(yt.float().mean())), 0.0
    mean, std = zt.mean(), zt.std()
    model = LogisticRegression(C=10.0).fit(((zt - mean) / std).cpu().numpy().reshape(-1, 1), yt.cpu().numpy())
    slope, offset = float(model.coef_[0, 0]), float(model.intercept_[0])
    return torch.sigmoid(slope * (z - mean) / std + offset).to(belief.dtype), slope


def xor_scores(graph, belief):
    """q_uv of the XOR rule; self-loops 0."""
    src, dst = (e.to(belief.device) for e in graph.edges())
    q = belief[src] + belief[dst] - 2.0 * belief[src] * belief[dst]
    return torch.where(src == dst, torch.zeros_like(q), q)


@torch.no_grad()
def signed_propagate(graph, w, x0, steps):
    """x after `steps` rounds of x <- D^-1 W x, D_u = sum_v |W_uv| (no restart): label propagation on a signed graph."""
    src, dst = (e.to(x0.device) for e in graph.edges())
    deg = torch.zeros_like(x0).index_add_(0, dst, w.abs()).clamp(min=1e-300)
    x = x0.clone()
    for _ in range(steps):
        x = torch.zeros_like(x).index_add_(0, dst, w * x[src]) / deg
    return x
