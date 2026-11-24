"""Toy check of an alternative Phase 2: the operator is learned by variable projection.

Synthetic camouflage graph, CPU, NOT a benchmark. The question is only whether the operator
parameters become identified (same end point from every start) once the readout is solved in
closed form and the operator is trained on a cross-validated loss.

Operator      W_uv = 1 - 2 g(q_uv), self-loops a, L = I - D^-1/2 W D^-1/2 with D_u = sum_v |W_uv|.
                eta family : g(q) = eta * q                        (the paper's family, eta >= 0)
                map family : g monotone, piecewise linear in q with K slopes >= 0 (eta family: equal slopes)
              The self-loop weight a >= 0 is fixed at 1 (the paper) or learned. With a fixed, eta also changes
              how much a node keeps of itself, because every other weight shrinks and the self-loop does not.
              With a learned, the reference at eta = 0 is BWGNN with a learned self-loop ("lazy BWGNN"), and
              only the contrast between a node's edges is left for eta.
Features      Phi(theta) = [B_k(L_theta) X]_k, the Beta bank of BWGNN (P = 2) on standardized raw features.
Readout       ridge regression on the labeled nodes, solved exactly for every theta.
Operator loss leave-one-out squared error of that readout (closed form), class-weighted.
              It cannot be driven to zero by the readout, so its gradient in theta does not vanish.

    python operator_learning_toy.py            # a few minutes on the CPU
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wsdm-2026', 'BWGNN_codebase'))
import dgl                                         # noqa: E402
import gadbench                                    # noqa: E402
import main_gadbench as mg                         # noqa: E402
from BWGNN import calculate_theta2                 # noqa: E402

THETAS = calculate_theta2(d=2)
STARTS = (0.2, 0.5, 0.8)


def make_graph(seed, n=1500, rate=0.08, d=8, signal=0.25):
    """Anomalies link mostly to normal nodes (camouflage); features are class means plus unit noise."""
    rng = np.random.RandomState(seed)
    y = (rng.rand(n) < rate).astype(np.int64)
    src, dst = [], []
    for u in range(n):
        for _ in range(8):
            if y[u] == 1 and rng.rand() < 0.25:
                v = rng.choice(np.where(y == 1)[0])
            else:
                v = rng.choice(np.where(y == 0)[0]) if rng.rand() < 0.9 else rng.randint(n)
            if v != u:
                src.append(u); dst.append(v)
    g = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=n)
    g = dgl.add_self_loop(dgl.to_bidirected(dgl.remove_self_loop(g)))
    x = np.outer(2 * y - 1, rng.randn(d) * signal) + rng.randn(n, d)
    g.ndata['feature'] = torch.tensor(x, dtype=torch.float32)
    g.ndata['label'] = torch.tensor(y)
    return g


def edge_weights(q, theta, loop, knots=None, self_w=None):
    """theta: one value (eta family) or K slopes (map family, knots = K + 1 bin edges on [0, 1])."""
    if knots is None:
        g = theta * q
    else:
        width = knots[1:] - knots[:-1]
        g = (theta * torch.clamp((q[:, None] - knots[:-1]) / width, 0.0, 1.0) * width).sum(1)
    own = torch.ones_like(q) if self_w is None else self_w * torch.ones_like(q)
    return torch.where(loop, own, 1.0 - 2.0 * g)


def bank(x, w, src, dst):
    n = x.shape[0]
    deg = torch.zeros(n, dtype=x.dtype).index_add(0, dst, w.abs()).clamp(min=1e-6)
    wn = w * deg[src].pow(-0.5) * deg[dst].pow(-0.5)
    powers = [x]
    for _ in range(len(THETAS[0]) - 1):
        h = powers[-1]
        powers.append(h - torch.zeros_like(h).index_add(0, dst, wn[:, None] * h[src]))
    return torch.cat([sum(float(t[j]) * powers[j] for j in range(len(t))) for t in THETAS], 1)


def loo_ridge(phi, y_pm, train, log_lam, cw):
    """Leave-one-out residuals of ridge regression (dual form). Returns the weighted loss and the scores of all nodes."""
    a = phi[train]
    scale = (a * a).sum() / a.shape[0]                   # makes the ridge strength free of the feature scale
    k = a @ a.T + scale                                  # the constant adds an intercept
    inv = torch.linalg.inv(k + log_lam.exp() * scale * torch.eye(k.shape[0], dtype=phi.dtype))
    alpha = inv @ y_pm
    resid = alpha / torch.diagonal(inv)
    loss = (cw * resid ** 2).sum() / cw.sum()
    return loss, (phi @ a.T + scale) @ alpha


def label_frequency(w, src, dst, ybar):
    """Rayleigh quotient of the label signal on L_theta (Theorem 2 of the paper); uses all labels, analysis only."""
    return float(1.0 - (w * ybar[src] * ybar[dst]).sum() / w.abs().sum())


def learn_operator(x, q, src, dst, loop, y, train, theta0, knots=None, steps=200, lr=0.05, lazy=False, freeze=False):
    """lazy: also learn the self-loop weight. freeze: keep theta at theta0 (the reference at eta = 0)."""
    y_pm = (2.0 * y[train] - 1.0).to(x.dtype)
    cw = torch.where(y[train] == 1, 1.0 / (y[train] == 1).sum(), 1.0 / (y[train] == 0).sum()).to(x.dtype)
    theta = torch.tensor(theta0, dtype=x.dtype).clone().requires_grad_(not freeze)
    log_lam = torch.tensor(0.0, dtype=x.dtype, requires_grad=True)
    self_w = torch.tensor(1.0, dtype=x.dtype, requires_grad=True) if lazy else None
    opt = torch.optim.Adam([p for p in (theta, log_lam, self_w) if p is not None and p.requires_grad], lr=lr)
    for _ in range(steps):
        loss, _ = loo_ridge(bank(x, edge_weights(q, theta, loop, knots, self_w), src, dst), y_pm, train, log_lam, cw)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            theta.clamp_(min=0.0)
            if lazy:
                self_w.clamp_(min=0.0)
    return theta.detach(), log_lam.detach(), (self_w.detach() if lazy else None)


def evaluate(x, q, src, dst, loop, y, train, theta, log_lam, self_w=None, knots=None):
    y_pm = (2.0 * y[train] - 1.0).to(x.dtype)
    cw = torch.where(y[train] == 1, 1.0 / (y[train] == 1).sum(), 1.0 / (y[train] == 0).sum()).to(x.dtype)
    w = edge_weights(q, theta, loop, knots, self_w)
    loss, scores = loo_ridge(bank(x, w, src, dst), y_pm, train, log_lam, cw)
    rest = ~train
    ap = gadbench.evaluate(y[rest].numpy(), scores[rest])['AUPRC']
    ybar = 2.0 * y.to(x.dtype) - 1.0
    cw_rest = torch.where(y[rest] == 1, 1.0 / (y[rest] == 1).sum(), 1.0 / (y[rest] == 0).sum()).to(x.dtype)
    held_out = float((cw_rest * (scores[rest] - ybar[rest]) ** 2).sum() / cw_rest.sum())   # same loss on the unlabeled nodes
    return float(loss), held_out, ap, label_frequency(w, src, dst, ybar)


def run(seed):
    g = make_graph(seed)
    y = g.ndata['label']; known = torch.ones(g.num_nodes(), dtype=torch.bool)
    train = gadbench.random_split(y, known, np.random.RandomState(seed))[0]
    src, dst = g.edges(); loop = src == dst
    x = g.ndata['feature'].double(); x = (x - x.mean(0)) / x.std(0)
    dev = torch.device('cpu')
    gadbench.set_seed(seed)
    scores = {'calibrated': mg.calibrate(g, y, train, mg.default_config(), seed, dev, known)[0]}
    for key, flip in (('oracle', 0.0), ('oracle, 20% flipped', 0.2)):
        scores[key] = mg.calibrate(g, y, train, mg.default_config(q_mode='oracle', oracle_flip=flip), seed, dev, known)[0]
    pair = mg.undirected_pair_index(g)
    perm = torch.randperm(int(pair.max()) + 1, generator=torch.Generator().manual_seed(seed))
    by_pair = torch.zeros(int(pair.max()) + 1).index_put((pair,), scores['calibrated'])
    scores['calibrated, shuffled over pairs'] = torch.where(loop, torch.zeros_like(by_pair[pair]), by_pair[perm][pair])
    out = {}
    zero = torch.tensor(0.0, dtype=torch.float64)
    knots = torch.linspace(0, 1, 7, dtype=torch.float64)
    for key, q in scores.items():
        q = q.double().cpu()
        res = {}
        for lazy in (False, True):
            tag = 'lazy' if lazy else 'paper'
            args = (x, q, src, dst, loop, y, train)
            ends, last = [], None
            for s0 in STARTS:
                last = learn_operator(*args, s0, lazy=lazy)
                ends.append(float(last[0]))
            ref = learn_operator(*args, 0.0, lazy=lazy, freeze=True)
            fmap = learn_operator(*args, [0.5] * 6, knots=knots, lazy=lazy)
            res[tag] = dict(ends=ends, base=evaluate(*args, *ref), eta=evaluate(*args, *last),
                            map=evaluate(*args, *fmap, knots=knots), slopes=fmap[0].tolist(),
                            self_w=[float(v[2]) if lazy else 1.0 for v in (ref, last)])
        out[key] = res
    return out


if __name__ == '__main__':
    results = [run(seed) for seed in range(5)]
    print('Operator learned by variable projection, synthetic graph, {} seeds (mean over seeds).'.format(len(results)))
    print('Cells: leave-one-out loss on the labeled nodes / the same loss on the unlabeled nodes / test AUPRC / label frequency.\n')
    for tag, title in (('paper', 'Self-loop fixed at 1 (the paper\'s family)'), ('lazy', 'Self-loop weight learned in every row')):
        print(title)
        print('{:32s} {:>24s} {:>7s} {:>7s} | {:>27s} | {:>27s} | {:>27s} | {:>14s}'.format(
            'scores', 'eta from .2 / .5 / .8', 'spread', 'sd', 'eta = 0', 'learned eta', 'learned map', 'self-loop 0/eta'))
        for key in results[0]:
            ends = np.array([r[key][tag]['ends'] for r in results])
            cell = lambda name: ' / '.join('{:.3f}'.format(v) for v in np.mean([r[key][tag][name] for r in results], 0))
            print('{:32s} {:>24s} {:7.3f} {:7.2f} | {:>27s} | {:>27s} | {:>27s} | {:>14s}'.format(
                key, ' / '.join('{:.2f}'.format(v) for v in ends.mean(0)), float((ends.max(1) - ends.min(1)).mean()),
                float(ends.mean(1).std()),
                cell('base'), cell('eta'), cell('map'),
                ' / '.join('{:.2f}'.format(v) for v in np.mean([r[key][tag]['self_w'] for r in results], 0))))
        print()
    print('Slopes of the learned map on six equal bins of the score, self-loop learned (mean over seeds):')
    for key in results[0]:
        print('{:32s} {}'.format(key, ' '.join('{:.2f}'.format(v) for v in np.mean([r[key]['lazy']['slopes'] for r in results], 0))))
