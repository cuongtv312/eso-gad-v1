"""Off-manifold edge columns for the edge calibrator (ESO-GAD-C).

The calibrator, its folds, target, loss and scoring rule are those of ESO-GAD; this module only supplies extra,
symmetric descriptor columns per edge. They come from the local-chart model of open-loop-eso/open_loop_theory.tex
(Sections 1 and 6, the PRAT-style off-manifold evidence):

  charts (label-free, once per graph)
      x        the features, standardized and reduced to r principal directions with unit variance
      o_u      mean of x over the ball of u (the closed neighborhood, diffused `hops` times)
      Sigma_u  covariance of x over the ball, shrunk towards the identity, split into its top-k eigenpairs
               (the local tangent space T_u, Lambda_u) and the residual variance s_u^2
      off_u    squared distance of x_u - o_u from the local tangent space, in units of s_u^2
      out_u    squared distance of the standardized features from the r principal directions, per discarded
               dimension: what the reduction to r directions throws away (added on Nov 29, after the first run on Weibo
               showed that the anomalies there are outliers in exactly those directions)

  node evidence (needs the labeled anomalies)
      delta    displacement of the anomalies, by generalized least squares over the labeled anomalies
      ell_u    delta' Sigma_u^-1 (x_u - o_u - delta / 2)          the log-likelihood ratio of Eq. (1) of the note

  edge columns, symmetric in (u, v)
      |ell_u - ell_v|, (ell_u - ell_v)^2, ell_u + ell_v, (ell_u + ell_v)^2      the interval of Theorem (saddle)
      |off_u - off_v|, off_u + off_v, |out_u - out_v|, out_u + out_v             label-free (on a log scale)

Leakage. delta uses labels, so the columns are built once per fold model: entry j uses the labeled anomalies outside
fold j only, exactly as fold model j of the calibrator does. Validation and test labels are never read.
"""
import torch

NAMES = ('|d ell|', '(d ell)^2', 'sum ell', '(sum ell)^2', '|d off|', 'sum off', '|d out|', 'sum out')


@torch.no_grad()
def fit_charts(graph, feat, device, r=32, k=8, hops=2, shrink=0.1, chunk=200_000):
    """Label-free local charts of every node. `graph` has one self-loop per node (closed neighborhoods)."""
    src, dst = (e.to(device) for e in graph.edges())
    x = feat.detach().float().to(device)
    x = (x - x.mean(0)) / x.std(0).clamp(min=1e-6)
    n, d = x.shape
    r = min(r, d)
    out = torch.zeros(n, device=device)
    if d > r:
        torch.manual_seed(0)                                    # pca_lowrank is randomized
        _, _, v = torch.pca_lowrank(x, q=r, center=False)
        proj_r = x @ v
        out = ((x ** 2).sum(1) - (proj_r ** 2).sum(1)).clamp(min=0.0) / (d - r)      # energy outside the r directions
        x = proj_r
    x = x / x.std(0).clamp(min=1e-6)
    k = max(min(k, r - 1), 1)
    deg = torch.zeros(n, device=device).index_add_(0, dst, torch.ones(src.numel(), device=device)).clamp(min=1.0)

    def mean_over_neighbors(h):
        out = torch.zeros_like(h)
        for i in range(0, src.numel(), chunk):
            out.index_add_(0, dst[i:i + chunk], h[src[i:i + chunk]])
        return out / deg.view(-1, *([1] * (h.dim() - 1)))

    m1, m2 = x, x.unsqueeze(2) * x.unsqueeze(1)
    for _ in range(hops):
        m1, m2 = mean_over_neighbors(m1), mean_over_neighbors(m2)
    cov = m2 - m1.unsqueeze(2) * m1.unsqueeze(1)
    cov = (1.0 - shrink) * cov + shrink * torch.eye(r, device=device)
    lam, vec = torch.linalg.eigh(cov)
    s2 = lam[:, :r - k].mean(1).clamp(min=1e-4)                 # residual variance off the tangent space
    lam_k = (lam[:, r - k:] - s2.unsqueeze(1)).clamp(min=0.0)
    t_k = vec[:, :, r - k:]
    res = x - m1
    proj = torch.einsum('nrk,nr->nk', t_k, res)
    off = ((res ** 2).sum(1) - (proj ** 2).sum(1)).clamp(min=0.0) / s2
    return {'x': x, 'o': m1, 'T': t_k, 'gain': lam_k / (lam_k + s2.unsqueeze(1)), 's2': s2, 'off': off, 'out': out, 'r': r, 'k': k}


def _apply_inverse(charts, v, index=None):
    """Sigma_u^-1 v_u for the nodes in `index` (all nodes if None)."""
    t, gain, s2 = charts['T'], charts['gain'], charts['s2']
    if index is not None:
        t, gain, s2 = t[index], gain[index], s2[index]
    proj = torch.einsum('nrk,nr->nk', t, v)
    return (v - torch.einsum('nrk,nk->nr', t, gain * proj)) / s2.unsqueeze(1)


@torch.no_grad()
def node_evidence(charts, anomalies):
    """ell_u for every node, with delta estimated from the labeled anomalies `anomalies` (node indices)."""
    x, o, r = charts['x'], charts['o'], charts['r']
    eye = torch.eye(r, device=x.device)
    t, gain, s2 = charts['T'][anomalies], charts['gain'][anomalies], charts['s2'][anomalies]
    inv = (eye.unsqueeze(0) - torch.einsum('nrk,nk,nsk->nrs', t, gain, t)) / s2.view(-1, 1, 1)       # Sigma_u^-1 of the anomalies
    a = inv.sum(0) + 1e-6 * eye
    b = torch.einsum('nrs,ns->r', inv, (x - o)[anomalies])
    delta = torch.linalg.solve(a, b)
    centred = x - o - 0.5 * delta.unsqueeze(0)
    return (_apply_inverse(charts, centred) * delta.unsqueeze(0)).sum(1), delta


def _standardize(c):
    c = (c - c.mean(0)) / c.std(0).clamp(min=1e-6)
    return c.clamp(-10.0, 10.0)


@torch.no_grad()
def edge_columns(graph, charts, ell):
    src, dst = (e.to(ell.device) for e in graph.edges())
    off, out = torch.log1p(charts['off']), torch.log1p(charts['out'])
    med = ell.median()
    scale = (1.4826 * (ell - med).abs().median()).clamp(min=1e-6)        # robust scale: ell has heavy tails where s_u^2 is small
    ell = ((ell - med) / scale).clamp(-8.0, 8.0)
    d, m = ell[src] - ell[dst], ell[src] + ell[dst]
    return _standardize(torch.stack([d.abs(), d ** 2, m, m ** 2, (off[src] - off[dst]).abs(), off[src] + off[dst],
                                     (out[src] - out[dst]).abs(), out[src] + out[dst]], dim=1))


@torch.no_grad()
def fold_columns(graph, charts, labels, train_mask, fold_of, k):
    """One [num_edges, 8] tensor per fold model. Entry j reads the labels of the training nodes outside fold j only.
    Also returns the node evidence of each fold (for diagnostics)."""
    device = charts['x'].device
    labels, train_mask, fold_of = labels.to(device), train_mask.to(device).bool(), fold_of.to(device)
    cols, ells = [], []
    for j in range(k):
        anomalies = (train_mask & (labels == 1) & (fold_of != j)).nonzero(as_tuple=True)[0]
        if anomalies.numel() == 0:                             # no labeled anomaly outside the fold: no evidence
            ell = torch.zeros(labels.shape[0], device=device)
        else:
            ell, _ = node_evidence(charts, anomalies)
        ells.append(ell)
        cols.append(edge_columns(graph, charts, ell))
    return cols, ells


def permute_over_pairs(cols, pair, loop, generator):
    """The same permutation of the unordered pairs applied to the columns of every fold (control)."""
    num = int(pair.max()) + 1
    is_loop = torch.zeros(num, dtype=torch.bool, device=pair.device).scatter_(0, pair, loop)
    idx = (~is_loop).nonzero(as_tuple=True)[0]
    perm = idx[torch.randperm(idx.numel(), generator=generator).to(idx.device)]
    out = []
    for c in cols:
        per_pair = torch.zeros(num, c.shape[1], device=c.device).index_copy_(0, pair, c)
        shuffled = per_pair.clone()
        shuffled[idx] = per_pair[perm]
        out.append(shuffled[pair])
    return out
