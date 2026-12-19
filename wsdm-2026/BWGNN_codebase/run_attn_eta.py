"""ESO-GAD with a learned eta in [0, 2] that is not one number: an attention-style eta per edge, or per region around
the labeled nodes. Phase 1 (the frozen scores q) and the wavelet bank are the paper's; only the strength changes.

    W_uv = 1 - 2 eta_uv q_uv,   eta_uv = 2 sigmoid(b + e_uv),   eta_uv = eta_vu

    global   e_uv = 0: one eta in [0, 2] (the paper's learned eta with eta_max = 2)
    edge     e_uv = a^T LeakyReLU(P [h_u + h_v, |h_u - h_v|]): GAT's scoring function on the encoder output h, made
             symmetric in the endpoints, with a sigmoid in place of GAT's softmax over the neighbours (eta is a strength,
             not a share; the normalization is the operator's D^-1/2 |W| D^-1/2)
    region   e_uv = (e_u + e_v) / 2 with e_u = sum_a alpha_ua delta_a over the labeled nodes a within `--hops` of u:
             alpha_u. is a softmax attention of u over these anchors (dot product of projected h), delta_a a value
             computed from the anchor's h and its label. A node with no anchor in reach keeps the global eta, and an
             anchor does not attend to itself (its own label never enters its own eta).

a and delta start at zero, so every variant starts as the paper's model at eta = 0.5. W stays symmetric with self-loops
at +1, so the spectrum of the signed Laplacian stays in [0, 2] for every value of eta_uv (Proposition 1 needs nothing else).
With q in [0, 1] the edge can become negative only where q_uv > 1/4: the score bounds what the attention may flip.

Optional auxiliary loss (--lambda_e > 0 rows): on the pairs with one or two training labels, the Brier loss of the
recalibrated score eta_uv q_uv against the Phase 1 target (true 1[y_u != y_v] with two labels, the labeled
endpoint's label with one). For one global eta its minimiser is the least-squares slope of the target on the score.

    python run_attn_eta.py --datasets synthetic --splits 0-4 --device cpu --out_dir /tmp/attn_eta      # check
    python run_attn_eta.py --datasets reddit,questions --rerun 0 --out_dir ../../output/z2/attn_eta
    python run_attn_eta.py --summarize ../../output/z2/attn_eta
    python run_attn_eta.py --check theory                                                              # CPU, seconds
    python run_attn_eta.py --headroom --datasets reddit,questions,bitcoin_otc --out_dir ../../output/z2/attn_eta_headroom
    python run_attn_eta.py --datasets reddit,questions --methods "edge attention η" --reference ../../output/z2/eta_channels --rerun 0 --out_dir ../../output/z2/attn_eta_edge
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import gadbench
import main_gadbench as mg
from ec_sbwgnn import EC_SBWGNN, build_signed_normalized_weight
from run_esogad_c import _paired, load

MODES = ('global', 'edge', 'region')
EDGE_CHUNK = 1000000              # the edge scoring runs in chunks of this many edges, recomputed in the backward pass,
CHUNK_ABOVE = 20000000            # on graphs with more edges than this (T-Finance: 42.5M; all at once it needs about 50 GB)
NAN = float('nan')


def anchors_in_reach(graph, anchors, hops):
    """[N, A] bool: anchor a is within `hops` of node u (u itself excluded)."""
    n = graph.num_nodes()
    src, dst = graph.edges()
    adj = torch.sparse_coo_tensor(torch.stack([dst, src]), torch.ones(src.numel(), device=src.device), (n, n))
    x = torch.zeros(n, anchors.numel(), device=src.device)
    x[anchors, torch.arange(anchors.numel(), device=src.device)] = 1.0
    reach = x.clone()
    for _ in range(hops):
        x = (torch.sparse.mm(adj, x) > 0).float()
        reach = torch.maximum(reach, x)
    reach[anchors, torch.arange(anchors.numel(), device=src.device)] = 0.0
    return reach > 0


class AttnEta(EC_SBWGNN):
    def __init__(self, in_feats, h_feats, graph, q, mode='edge', eta_init=0.5, eta_max=2.0, d=2, att_dim=16,
                 anchors=None, anchor_labels=None, reach=None):
        super().__init__(in_feats, h_feats, 2, graph, q, d=d, eta_init=eta_init, learn_eta=True, eta_max=eta_max)
        self.mode, self.att_dim = mode, att_dim
        self.edge_chunk, self.chunk_above = EDGE_CHUNK, CHUNK_ABOVE
        src, dst = graph.edges()
        self.register_buffer('src', src)
        self.register_buffer('dst', dst)
        if mode == 'edge':
            self.att = nn.Linear(2 * h_feats, att_dim)
            self.vec = nn.Linear(att_dim, 1, bias=False)
            nn.init.zeros_(self.vec.weight)
        elif mode == 'region':
            self.key = nn.Linear(h_feats, att_dim, bias=False)
            self.val = nn.Linear(h_feats, att_dim)
            self.vec = nn.Parameter(torch.zeros(2, att_dim))      # one read-out per label of the anchor
            self.cls = nn.Parameter(torch.zeros(2))
            self.register_buffer('anchors', anchors)
            self.register_buffer('anchor_labels', anchor_labels)
            self.register_buffer('reach', reach)
            self.register_buffer('covered', reach.any(1))

    def eta_params(self):
        return [self.eta_raw] + ([self.cls] if self.mode == 'region' else [])

    def edge_score(self, h, src, dst):
        hu, hv = h[src], h[dst]
        return self.vec(F.leaky_relu(self.att(torch.cat([hu + hv, (hu - hv).abs()], dim=-1)), 0.2)).squeeze(-1)

    def edge_eta(self, h):
        if self.mode == 'global':
            return self.eta_max * torch.sigmoid(self.eta_raw)
        if self.mode == 'edge':
            n = self.src.numel()
            if n <= self.chunk_above:
                e = self.edge_score(h, self.src, self.dst)
            else:                                                 # same values; memory of one chunk at a time
                parts = []
                for i in range(0, n, self.edge_chunk):
                    s, d = self.src[i:i + self.edge_chunk], self.dst[i:i + self.edge_chunk]
                    parts.append(checkpoint(self.edge_score, h, s, d) if torch.is_grad_enabled() and h.requires_grad
                                 else self.edge_score(h, s, d))
                e = torch.cat(parts)
            return self.eta_max * torch.sigmoid(self.eta_raw + e)
        k = self.key(h)
        score = (k @ k[self.anchors].t()) / math.sqrt(self.att_dim)
        score = score.masked_fill(~self.reach, -1e9)
        alpha = torch.softmax(score, dim=1) * self.reach          # rows without an anchor in reach are all zero
        ha = h[self.anchors]
        delta = (F.leaky_relu(self.val(ha), 0.2) * self.vec[self.anchor_labels]).sum(-1) + self.cls[self.anchor_labels]
        node = alpha @ delta
        return self.eta_max * torch.sigmoid(self.eta_raw + 0.5 * (node[self.src] + node[self.dst]))

    def forward(self, in_feat, return_eta=False):
        h = self.encode(in_feat)
        eta = self.edge_eta(h)
        w_norm, W, _ = build_signed_normalized_weight(self.g, self.q, eta, self.self_loop_mask)
        outs = self.channels(h, w_norm)
        g = self.gate()
        h_final = torch.cat([torch.sqrt(g[k].clamp(min=1e-12)) * outs[k] for k in range(self.num_channels)], dim=-1)
        logits = self.linear4(self.act(self.linear3(h_final)))
        return (logits, eta, W) if return_eta else logits


def supervised_pairs(graph, labels, train_mask):
    """Edges with one or two training labels (no self-loops) and the Phase 1 target (e1e2)."""
    src, dst = graph.edges()
    lu, lv = train_mask[src], train_mask[dst]
    idx = ((lu | lv) & (src != dst)).nonzero(as_tuple=True)[0]
    s, d = src[idx], dst[idx]
    both = train_mask[s] & train_mask[d]
    target = torch.where(both, (labels[s] != labels[d]).float(), torch.where(train_mask[s], labels[s], labels[d]).float())
    return idx, target


def fit(graph_dev, labels_dev, masks, q, seed, device, mode, lambda_e=0.0, eta_max=2.0, eta_lr=None, hops=2, truth=None, cfg=None,
        eta_init=0.5, att_dim=16):
    """The GADBench loop of main_gadbench.train_node_model with the attention eta and the optional edge loss."""
    cfg = cfg or mg.default_config()
    train_mask, val_mask, test_mask = (m.to(device) for m in masks)
    feat = graph_dev.ndata['feature']
    kw = {}
    if mode == 'region':
        anchors = train_mask.nonzero(as_tuple=True)[0]
        kw = {'anchors': anchors, 'anchor_labels': labels_dev[anchors], 'reach': anchors_in_reach(graph_dev, anchors, hops)}
    gadbench.set_seed(seed)
    model = AttnEta(feat.shape[1], cfg.hid_dim, graph_dev, q, mode=mode, eta_init=eta_init, eta_max=eta_max, d=cfg.order, att_dim=att_dim, **kw).to(device)
    eta_ids = {id(p) for p in model.eta_params()}
    opt = torch.optim.Adam([{'params': [p for p in model.parameters() if id(p) not in eta_ids], 'lr': cfg.lr},
                            {'params': model.eta_params(), 'lr': cfg.lr if eta_lr is None else eta_lr}])
    y_train = labels_dev[train_mask]
    ce_weight = torch.tensor([1.0, (1 - y_train).sum().item() / max(y_train.sum().item(), 1)], device=device)
    y_val, y_test = labels_dev[val_mask].cpu().numpy(), labels_dev[test_mask].cpu().numpy()
    sup_idx, sup_t = supervised_pairs(graph_dev, labels_dev, train_mask)
    loop = model.self_loop_mask
    best = {'val': -1.0}
    wait, t0 = 0, time.time()
    for epoch in range(cfg.epochs):
        model.train()
        logits, eta, _ = model(feat, return_eta=True)
        loss = F.cross_entropy(logits[train_mask], y_train, weight=ce_weight) + cfg.lambda_g * model.gate_kl_regularizer()
        if lambda_e > 0 and sup_idx.numel() > 0:
            e = eta if eta.dim() == 0 else eta[sup_idx]
            loss = loss + lambda_e * ((e * q[sup_idx] - sup_t) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logits, eta, W = model(feat, return_eta=True)
            probs = logits.softmax(1)[:, 1]
        val = gadbench.evaluate(y_val, probs[val_mask])
        if val['AUPRC'] > best['val']:
            test = gadbench.evaluate(y_test, probs[test_mask])
            e = eta.expand(q.numel()) if eta.dim() == 0 else eta
            best = {'val': val['AUPRC'], 'AUPRC': test['AUPRC'], 'AUROC': test['AUROC'], 'RecK': test['RecK'], 'epoch': epoch,
                    'eta_mean': float(e[~loop].mean()), 'eta_std': float(e[~loop].std()), 'eta_min': float(e[~loop].min()), 'eta_max': float(e[~loop].max()),
                    'negative': float((W[~loop] < 0).float().mean())}
            if truth is not None:                                 # analysis only: all labels
                known, t, at_anomaly = truth
                best.update(eta_hetero=float(e[known & t].mean()) if (known & t).any() else NAN, eta_homo=float(e[known & ~t].mean()),
                            wrong_at_anomaly=float(((W < 0) != t)[at_anomaly].float().mean()) if at_anomaly.any() else NAN,
                            negative_correct=float(t[known & (W < 0)].float().mean()) if (known & (W < 0)).any() else NAN)
            if mode == 'region':
                cov = model.covered[model.src] | model.covered[model.dst]
                best.update(covered_nodes=float(model.covered.float().mean()), eta_in_region=float(e[cov & ~loop].mean()) if (cov & ~loop).any() else NAN,
                            eta_outside=float(e[~cov & ~loop].mean()) if (~cov & ~loop).any() else NAN)
            wait = 0
        else:
            wait += 1
            if wait > cfg.patience:
                break
    best.update(time_s=time.time() - t0, parameters=sum(p.numel() for p in model.parameters()))
    return best


def run_split(name, graph, labels, known, split, device, args):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split)
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    learned = mg.default_config(learn_eta=True)
    src, dst = graph_dev.edges()
    loop = src == dst
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    gadbench.set_seed(seed)
    t0 = time.time()
    q, _, _ = mg.calibrate(graph, labels.cpu(), masks[0].cpu(), learned, seed, device, known)
    rec = {'dataset': name, 'split': split, 'phase1_time_s': time.time() - t0, 'methods': {}}
    kn = known.to(device)
    t = labels_dev[src] != labels_dev[dst]
    truth = (kn[src] & kn[dst] & ~loop, t, kn[src] & kn[dst] & ~loop & (labels_dev[dst] == 1))
    index = mg.undirected_pair_index(graph).to(device)
    num = int(index.max()) + 1
    per_pair = torch.zeros(num, device=device).scatter_(0, index, q)
    ok = torch.zeros(num, dtype=torch.bool, device=device).scatter_(0, index, ~loop)
    ids = ok.nonzero(as_tuple=True)[0]
    shuffled = per_pair.clone()
    shuffled[ids] = per_pair[ids[torch.randperm(ids.numel(), generator=torch.Generator().manual_seed(seed + 3)).to(device)]]
    permuted = shuffled[index]

    def single(scores, cfg):
        gadbench.set_seed(seed)
        t0 = time.time()
        r = mg.train_node_model(graph_dev, labels_dev, masks, scores, cfg, device)
        return {'AUPRC': r['test']['AUPRC'], 'AUROC': r['test']['AUROC'], 'RecK': r['test']['RecK'], 'val': r['val']['AUPRC'], 'epoch': r['epoch'],
                'eta_mean': r['eta'], 'eta_std': 0.0, 'negative': r['r_minus'], 'time_s': time.time() - t0}

    run = lambda scores, mode, lam: fit(graph_dev, labels_dev, masks, scores, seed, device, mode, lambda_e=lam, eta_max=args.eta_max,
                                        eta_lr=args.eta_lr, hops=args.hops, truth=truth)
    rows = {'BWGNN': lambda: single(torch.zeros_like(q), mg.default_config(fix_eta=True, eta_init=0.0)),
            'ESO-GAD, learned η in [0, 1]': lambda: single(q, learned),
            'global η': lambda: run(q, 'global', 0.0),
            'edge attention η': lambda: run(q, 'edge', 0.0),
            'region attention η': lambda: run(q, 'region', 0.0),
            'global η + edge loss': lambda: run(q, 'global', args.lambda_e),
            'edge attention η + edge loss': lambda: run(q, 'edge', args.lambda_e),
            'region attention η + edge loss': lambda: run(q, 'region', args.lambda_e),
            'edge attention η + edge loss, permuted q': lambda: run(permuted, 'edge', args.lambda_e),
            'region attention η + edge loss, permuted q': lambda: run(permuted, 'region', args.lambda_e)}
    wanted = [x.strip() for x in args.methods.split(';') if x.strip()] or list(rows)
    m = rec['methods']
    for key in wanted:
        m[key] = rows[key]()
    rec['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    print('{} split {}: '.format(name, split) + ' | '.join('{} {:.4f}'.format(k, v['AUPRC']) for k, v in m.items()), flush=True)
    return rec


def check_theory(seed=0, trials=40):
    """Which statements of Section 5 survive eta_uv in place of eta (dense numpy on random graphs, CPU, seconds).
    Everything is written in the recalibrated score r_uv = eta_uv q_uv in [0, 2], W = 1 - 2 r off the diagonal."""
    rng = np.random.RandomState(seed)
    out, worst = [], {}

    def instance(n=60, p=0.12, symmetric=True, oracle=False):
        A = np.triu(rng.rand(n, n) < p, 1)
        A = (A | A.T).astype(float)
        y = np.where(rng.rand(n) < 0.25, -1.0, 1.0)
        t = (np.outer(y, y) < 0).astype(float) * A
        q = t.copy() if oracle else np.triu(rng.rand(n, n), 1)
        q = (q + q.T) * A if not oracle else q
        eta = rng.uniform(0.5 if oracle else 0.0, 2.0, (n, n))
        eta = np.triu(eta, 1) + np.triu(eta, 1).T if symmetric else eta
        W = A * (1.0 - 2.0 * eta * q) + np.eye(n)
        return A, y, t, q, eta, W

    def lap(W):
        d = np.abs(W).sum(1)
        return np.eye(len(W)) - W / np.sqrt(np.outer(d, d)), d

    def record(name, value, ok, note):
        out.append((name, value, bool(ok), note))

    # 1. Proposition 1 with a symmetric eta_uv in [0, 2]; and what an asymmetric (GAT-style) eta does
    lo, hi, dmin, complex_share, asym = 1e9, -1e9, 1e9, 0, 0.0
    for _ in range(trials):
        _, _, _, _, _, W = instance()
        L, d = lap(W)
        ev = np.linalg.eigvalsh(L)
        lo, hi, dmin = min(lo, ev.min()), max(hi, ev.max()), min(dmin, d.min())
        _, _, _, _, _, Wa = instance(symmetric=False)
        La, _ = lap(Wa)
        asym = max(asym, np.abs(La - La.T).max())
        complex_share += float(np.abs(np.linalg.eigvals(La).imag).max() > 1e-8) / trials
    record('Prop 1: spectrum of L for symmetric eta_uv in [0, 2]', '[{:.4f}, {:.4f}], min D {:.2f}'.format(lo, hi, dmin), lo > -1e-9 and hi < 2 + 1e-9 and dmin >= 1 - 1e-12, 'must lie in [0, 2], D >= 1')
    record('Prop 1 needs symmetry: asymmetric eta_uv', 'operator not symmetric (max |L - L^T| {:.2f}), complex eigenvalues in {:.0%} of the graphs'.format(asym, complex_share), complex_share > 0.5, 'GAT\'s e_uv != e_vu breaks the quadratic form')

    # 2. Theorem 1 with oracle scores and any eta_uv >= 1/2 on the heterophilic edges
    res, spec, below = 0.0, 0.0, 1e9
    for _ in range(trials):
        A, y, t, q, eta, W = instance(oracle=True)
        L, d = lap(W)
        res = max(res, np.abs(L @ (np.sqrt(d) * y)).max())
        Lp, _ = lap(np.abs(W))
        spec = max(spec, np.abs(np.linalg.eigvalsh(L) - np.linalg.eigvalsh(Lp)).max())
        eta2 = np.where(t > 0, 0.25, eta)                         # heterophilic edges kept positive: the label is no longer in the kernel
        L2, d2 = lap(A * (1 - 2 * eta2 * q) + np.eye(len(A)))
        yt = np.sqrt(d2) * y
        below = min(below, float(yt @ L2 @ yt / (yt @ yt)))
    record('Thm 1: L D^1/2 y = 0 for oracle scores, eta_uv in [1/2, 2] on heterophilic edges', 'max residual {:.1e}; spectrum equal to that of |W| to {:.1e}'.format(res, spec), res < 1e-9 and spec < 1e-9, 'gauge identity L = Y L_|W| Y')
    record('Thm 1 fails below 1/2', 'label frequency {:.3f} or more when eta_uv = 1/4 on heterophilic edges'.format(below), below > 1e-3, 'the threshold is per edge')

    # 3. Theorem 2 (label frequency = 2 x frustration) and Theorem 8 with r_uv in [0, 2]
    gap2, gap8a, slack_b, slack_c = 0.0, 0.0, 1e9, 1e9
    for _ in range(trials):
        A, y, t, q, eta, W = instance()
        L, d = lap(W)
        yt = np.sqrt(d) * y
        rho = float(yt @ L @ yt / (yt @ yt))
        S = np.outer(y, y)
        Wo = W.copy()
        fr = (np.abs(Wo) * ((np.sign(Wo) != S) & (Wo != 0))).sum() / np.abs(Wo).sum()
        gap2 = max(gap2, abs(rho - 2 * fr))
        At = A + np.eye(len(A))
        dt = At.sum(1)
        r = eta * q * A
        b = (At * (r - t) ** 2).sum(1) / dt
        kappa = (W * S).sum(1) / np.sqrt((W ** 2).sum(1))
        cos = (W * S * At).sum(1) / (np.sqrt((W ** 2).sum(1)) * np.sqrt(dt))
        gap8a = max(gap8a, np.abs(kappa - np.sqrt(dt) * cos).max())
        slack_b = min(slack_b, (kappa ** 2 - dt * (1 - 4 * b)).min())
        slack_c = min(slack_c, 2 * (dt * b).sum() / d.sum() - rho)
    record('Thm 2: label frequency = 2 x frustration', 'max gap {:.1e}'.format(gap2), gap2 < 1e-9, 'any symmetric real weights')
    record('Thm 8(1): kappa_u = sqrt(d_u) cos(theta_u)', 'max gap {:.1e}'.format(gap8a), gap8a < 1e-9, '')
    record('Thm 8(2): kappa_u^2 >= d_u (1 - 4 b_u), b_u the local Brier score of eta_uv q_uv', 'smallest slack {:.3f}'.format(slack_b), slack_b > -1e-9, 'r_uv up to 2')
    record('Thm 8(3): label frequency <= 2 sum d_u b_u / sum D_u', 'smallest slack {:.3f}'.format(slack_c), slack_c > -1e-9, '')

    # 4. Corollary 6 for local slopes: exact gain of node slopes over the global slope; what remains for a free eta_uv in [0, 2]
    gap, floor_gap = 0.0, 0.0
    for _ in range(trials):
        A, y, t, q, eta, W = instance()
        sqq, sqt = (q ** 2).sum(1), (q * t).sum(1)
        e_ls = sqt.sum() / sqq.sum()
        e_u = sqt / np.maximum(sqq, 1e-12)
        brier = lambda e: (A * (e * q - t) ** 2).sum()
        gap = max(gap, abs((brier(e_ls) - brier(e_u[:, None])) - (sqq * (e_ls - e_u) ** 2).sum()))
        r_star = np.clip(np.where(q > 0, t / np.maximum(q, 1e-12), 0.0), 0, 2) * q
        floor_gap = max(floor_gap, abs((A * (r_star - t) ** 2).sum() - (A * t * np.clip(1 - 2 * q, 0, None) ** 2).sum()))
    record('Cor 6 local: Brier(global slope) - Brier(node slopes) = sum_u S_u^qq (eta_LS - eta_u)^2', 'max gap {:.1e}'.format(gap), gap < 1e-8, 'the gain of a local eta is the weighted variance of the node slopes')
    record('Cor 6 local: floor of a free eta_uv in [0, 2] = sum over heterophilic edges of (1 - 2 q)_+^2', 'max gap {:.1e}'.format(floor_gap), floor_gap < 1e-9, 'only heterophilic edges with q < 1/2 remain; the sign can be right iff q > 1/4')

    # 5. Theorem 4 / Corollary 3 with a reliability slope that depends on a covariate: J = |mu| sum(w c) / sqrt(sum w^2 tau)
    worst_scalar, worst_cell, worst_nonneg = 1e9, 0.0, 1e9
    for _ in range(trials):
        m = 40
        cell = rng.rand(m) < 0.5
        qv = rng.uniform(0.05, 0.5, m)
        slope = np.where(cell, 1.8, 0.4)                          # true reliability: p = slope(z) q
        c = 1 - 2 * slope * qv
        mu, sigma = 0.05, 1.0                                     # low-signal regime: tau is constant up to mu^2
        tau = sigma ** 2 + mu ** 2 * (1 - c ** 2)
        J = lambda w: mu * (w * c).sum() / np.sqrt((w ** 2 * tau).sum())
        j_star = mu * np.sqrt((c ** 2 / tau).sum())
        j_plus = mu * np.sqrt((np.clip(c, 0, None) ** 2 / tau).sum())
        j_cell = J(1 - 2 * slope * qv)
        j_scalar = max(J(1 - 2 * e * qv) for e in np.linspace(0, 2, 401))
        j_nonneg = max(J(np.clip(1 - 2 * e * qv, 0, None)) for e in np.linspace(0, 2, 401))
        worst_cell = max(worst_cell, 1 - j_cell / j_star)
        worst_scalar = min(worst_scalar, 1 - j_scalar / j_star)
        worst_nonneg = min(worst_nonneg, j_plus - j_nonneg)
    record('Thm 4 / Cor 3 local: eta(z) = reliability slope in the cell of z attains J*', 'largest relative gap {:.1e}'.format(worst_cell), worst_cell < 1e-3, 'low-signal regime')
    record('... and no single eta does', 'smallest relative loss of the best scalar {:.3f}'.format(worst_scalar), worst_scalar > 1e-3, 'two cells with slopes 1.8 and 0.4')
    record('Thm 4(2): non-negative weights (softmax attention included) stay below J*_+', 'smallest slack {:.1e}'.format(worst_nonneg), worst_nonneg > -1e-9, '')
    # 6. Reduction to a uniform strength, group slopes on a symmetric partition, and the sum of the Beta kernels
    red, grp, ksum, kconst = 0.0, 0.0, 0.0, []
    from BWGNN import calculate_theta2
    thetas = calculate_theta2(d=2)
    for _ in range(trials):
        A, y, t, q, eta, W = instance()
        L, _ = lap(W)
        r = eta * q
        L2, _ = lap(A * (1.0 - 2.0 * 2.0 * (r / 2.0)) + np.eye(len(A)))        # uniform strength 2 on the scores r / 2
        red = max(red, np.abs(L - L2).max())
        cell = np.add.outer(y, y)                                               # symmetric partition of the edges: -2, 0, 2 by endpoint classes
        e_ls = (q * t).sum() / (q ** 2).sum()
        total = lambda e: (A * (e * q - t) ** 2).sum()
        e_grp, pred = np.zeros_like(q), 0.0
        for c in (-2.0, 0.0, 2.0):
            m = (cell == c) & (A > 0)
            sqq, sqt = (q[m] ** 2).sum(), (q[m] * t[m]).sum()
            e_c = sqt / max(sqq, 1e-12)
            e_grp[m] = e_c
            pred += sqq * (e_ls - e_c) ** 2
        grp = max(grp, abs((total(e_ls) - total(e_grp)) - pred), np.abs(e_grp - e_grp.T).max())
        K = sum(sum(th[j] * np.linalg.matrix_power(L, j) for j in range(len(th))) for th in thetas)
        const = np.trace(K) / len(L)
        kconst.append(const)
        ksum = max(ksum, np.abs(K - const * np.eye(len(L))).max())
    record('Reduction: L(eta_uv, q) = L_2(eta_uv q_uv / 2)', 'max entry gap {:.1e}'.format(red), red < 1e-12, 'statements for every q and uniform eta transfer')
    record('Cor 6 local on a symmetric partition (by endpoint classes): gain = sum_g S_g^qq (eta_LS - eta_g)^2', 'max gap {:.1e}'.format(grp), grp < 1e-8, 'group strengths are symmetric')
    record('Sum of the Beta kernels is a multiple of I for every strength (P = 2)', 'constant {:.3f} to {:.3f}, max entry gap {:.1e}'.format(min(kconst), max(kconst), ksum), ksum < 1e-9 and max(kconst) - min(kconst) < 1e-9,
           'P + 1 with the code\'s coefficients, (P + 1) / 2 with the paper\'s factor 1/2; the head can always recover H0, so the node loss does not identify eta')
    passed = sum(ok for _, _, ok, _ in out)
    print('| Check | Result | Pass | Note |\n| --- | --- | --- | --- |')
    for name, value, ok, note in out:
        print('| {} | {} | {} | {} |'.format(name, value, 'yes' if ok else 'NO', note))
    print('\n{} of {} checks pass'.format(passed, len(out)))
    return passed == len(out)


def headroom(name, graph, labels, known, splits, device):
    """What a local eta could buy with the current scores (all labels; analysis only): the Brier score of eta q and the
    label frequency (Theorem 2) for eta = 0, 0.5, 1, the least-squares slope, oracle node slopes and a free eta_uv in [0, 2]."""
    src, dst = graph.edges()
    pair = (src < dst) & known[src] & known[dst]
    t = (labels[src] != labels[dst]).float()[pair]
    s, d = src[pair], dst[pair]
    n = graph.num_nodes()
    rows = []
    for split in splits:
        seed = gadbench.trial_seed(split)
        gadbench.set_seed(seed)
        q, _, _ = mg.calibrate(graph, labels.cpu(), gadbench.split_masks(graph, split)[0].cpu(), mg.default_config(learn_eta=True), seed, device, known)
        q = q.cpu()[pair]
        sqq = torch.zeros(n).index_add_(0, s, q * q).index_add_(0, d, q * q)
        sqt = torch.zeros(n).index_add_(0, s, q * t).index_add_(0, d, q * t)
        e_ls = float((q * t).sum() / (q * q).sum().clamp(min=1e-12))
        e_node = (sqt / sqq.clamp(min=1e-12)).clamp(0, 2)
        variants = {'η = 0 (BWGNN)': torch.zeros_like(q), 'η = 0.5': torch.full_like(q, 0.5), 'η = 1': torch.ones_like(q),
                    'global least-squares slope': torch.full_like(q, min(max(e_ls, 0.0), 2.0)),
                    'oracle node slopes, η_uv = (η_u + η_v) / 2': 0.5 * (e_node[s] + e_node[d]),
                    'free η_uv in [0, 2] (oracle)': torch.where(t > 0, (1.0 / q.clamp(min=1e-6)).clamp(max=2.0), torch.zeros_like(q))}   # Brier-optimal: η q = min(1, 2 q) on heterophilic pairs
        anomaly_end = (labels[s] == 1) | (labels[d] == 1)
        row = {'split': split, 'eta_ls': e_ls, 'node_slope_std': float(e_node[sqq > 0].std()), 'het_q_below_quarter': float((q[t > 0] <= 0.25).float().mean())}
        for key, eta in variants.items():
            w = 1 - 2 * eta * q
            wrong = (w < 0) != (t > 0)
            row[key] = {'brier': float(((eta * q - t) ** 2).mean()), 'frequency': float(2 * (w.abs() * wrong).sum() / w.abs().sum().clamp(min=1e-12)),
                        'negative': float((w < 0).float().mean()), 'wrong_at_anomaly': float(wrong[anomaly_end].float().mean())}
        rows.append(row)
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    mean = lambda f: float(np.mean([f(r) for r in rows]))
    print('\n## {} ({} splits; {:,} pairs with known truth, {:.1f}% heterophilic)\n'.format(name, len(rows), int(pair.sum()), 100 * float(t.mean())))
    print('Least-squares slope {:.2f}; spread of the oracle node slopes (std) {:.2f}; truly heterophilic pairs with q <= 1/4 (cannot turn negative for any η <= 2): {:.1f}%.\n'.format(
        mean(lambda r: r['eta_ls']), mean(lambda r: r['node_slope_std']), 100 * mean(lambda r: r['het_q_below_quarter'])))
    print('| Strength | Brier score of η q | label frequency (2 x frustration) | negative pairs | wrong sign on pairs at an anomaly |\n| --- | --- | --- | --- | --- |')
    for k in keys:
        print('| {} | {:.4f} | {:.4f} | {:.1f}% | {:.3f} |'.format(k, mean(lambda r: r[k]['brier']), mean(lambda r: r[k]['frequency']), 100 * mean(lambda r: r[k]['negative']), mean(lambda r: r[k]['wrong_at_anomaly'])))
    return rows


def summarize(out_dir, reference=None):
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# Attention-style η per edge and per region, against BWGNN', '',
             'GADBench semi-supervised protocol, shipped splits. Runs repeated as separate processes and averaged per split; paired Wilcoxon over the splits. '
             'η columns are taken at the selected epoch; "η on heterophilic / homophilic" and the sign columns use all labels (analysis only).', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        by = {(r['split'], r.get('rerun', 0)): r for r in allr}
        ref_path = os.path.join(reference, fname) if reference else None
        if ref_path and os.path.exists(ref_path):                # BWGNN and ESO-GAD rows of an earlier run, same splits and reruns
            for x in map(json.loads, open(ref_path)):
                r = by.get((x['split'], x.get('rerun', 0)))
                if r is not None:
                    old = {k: dict(v, eta_mean=v.get('eta', NAN)) for k, v in x['methods'].items() if k == 'BWGNN' or k.startswith('ESO-GAD')}
                    r['methods'] = dict(old, **{k: v for k, v in r['methods'].items() if k not in old})
            allr = [r for r in allr if 'BWGNN' in r['methods']]
        splits, reruns = sorted({r['split'] for r in allr}), sorted({r.get('rerun', 0) for r in allr})
        reruns = [p for p in reruns if all((s, p) in by for s in splits)] or reruns
        splits = [s for s in splits if all((s, p) in by for p in reruns)]
        per = lambda f: np.array([np.nanmean([f(by[(s, p)]) for p in reruns]) for s in splits], float)
        ms = lambda v, s=100.0: '{:.2f} ± {:.2f}'.format(s * np.nanmean(v), s * np.nanstd(v))
        methods = list(by[(splits[0], reruns[0])]['methods'])
        metric = lambda key, name: per(lambda r: r['methods'][key].get(name, NAN))
        f2 = lambda v: 'n/a' if not np.isfinite(v).any() else '{:.2f}'.format(np.nanmean(v))
        lines += ['## {} ({} splits, {} reruns)'.format(allr[0]['dataset'], len(splits), len(reruns)), '',
                  '| Method | AUROC | AUPRC | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) | η mean | η spread over edges (std) | η on heterophilic / homophilic edges | negative edges | of these truly heterophilic | wrong sign at anomalies | epoch | time (s) |',
                  '| --- |' + ' --- |' * 12]
        for key in methods:
            cell = lambda name: '' if key == 'BWGNN' or 'BWGNN' not in methods else '{:+.2f} ({} / {}, {:.3f})'.format(*_paired(metric('BWGNN', name), metric(key, name)))
            lines.append('| {} | {} | {} | {} | {} | {} | {} | {} / {} | {}% | {} | {} | {:.0f} | {:.1f} |'.format(
                key, ms(metric(key, 'AUROC')), ms(metric(key, 'AUPRC')), cell('AUROC'), cell('AUPRC'), f2(metric(key, 'eta_mean')), f2(metric(key, 'eta_std')),
                f2(metric(key, 'eta_hetero')), f2(metric(key, 'eta_homo')), f2(100 * metric(key, 'negative')),
                'n/a' if not np.isfinite(metric(key, 'negative_correct')).any() else '{:.1f}%'.format(100 * np.nanmean(metric(key, 'negative_correct'))),
                f2(metric(key, 'wrong_at_anomaly')), metric(key, 'epoch').mean(), metric(key, 'time_s').mean()))
        reg = 'region attention η + edge loss'
        for a_, b_ in (('edge attention η', 'ESO-GAD, learned η'), ('edge attention η', 'ESO-GAD, grid η'), ('edge attention η', 'ESO-GAD, learned η in [0, 1]'), ('edge attention η', 'global η')):
            if a_ in methods and b_ in methods:
                lines += ['', '{} minus {}: AUROC {:+.2f} ({} / {}, p = {:.3f}), AUPRC {:+.2f} ({} / {}, p = {:.3f}).'.format(
                    a_, b_, *_paired(metric(b_, 'AUROC'), metric(a_, 'AUROC')), *_paired(metric(b_, 'AUPRC'), metric(a_, 'AUPRC')))]
        if reg not in methods:
            lines += ['', 'Peak {:.1f} GB.'.format(max(r['peak_gpu_gb'] for r in allr)), '']
            continue
        lines += ['', 'Region: {:.1f}% of the nodes have a labeled node in reach; η inside the regions {} and outside {} (with the edge loss).'.format(
                      100 * np.nanmean(metric(reg, 'covered_nodes')), f2(metric(reg, 'eta_in_region')), f2(metric(reg, 'eta_outside'))),
                  'Real scores minus permuted scores, AUPRC: edge attention + edge loss {:+.2f} ({} / {}, p = {:.3f}); region attention + edge loss {:+.2f} ({} / {}, p = {:.3f}).'.format(
                      *_paired(metric('edge attention η + edge loss, permuted q', 'AUPRC'), metric('edge attention η + edge loss', 'AUPRC')),
                      *_paired(metric('region attention η + edge loss, permuted q', 'AUPRC'), metric(reg, 'AUPRC'))),
                  '', 'Peak {:.1f} GB.'.format(max(r['peak_gpu_gb'] for r in allr)), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='reddit,questions')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--rerun', type=int, default=0)
    p.add_argument('--eta_max', type=float, default=2.0)
    p.add_argument('--eta_lr', type=float, default=None, help='learning rate of the scalar eta parameters (default: the model\'s 0.01)')
    p.add_argument('--lambda_e', type=float, default=1.0, help='weight of the edge loss in the rows that use it')
    p.add_argument('--hops', type=int, default=2, help='radius of a region around a labeled node')
    p.add_argument('--check', type=str, default=None, choices=('theory',), help='numerical checks of the statements with a per-edge eta (CPU)')
    p.add_argument('--headroom', action='store_true', help='oracle analysis: what a local eta could buy with the current scores (all labels)')
    p.add_argument('--methods', type=str, default='', help='rows to run, separated by semicolons (default: all)')
    p.add_argument('--reference', type=str, default=None, help='out_dir of an earlier run whose BWGNN and ESO-GAD rows are used in the summary')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/attn_eta')
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.check == 'theory':
        return check_theory()
    if args.headroom:
        os.makedirs(args.out_dir, exist_ok=True)
        device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        for name in args.datasets.split(','):
            graph, known = load(name)
            rows = headroom(name, graph, graph.ndata['label'], known, mg.parse_trials(args.splits), device)
            with open(os.path.join(args.out_dir, 'headroom_{}.json'.format(name)), 'w') as f:
                json.dump(rows, f)
        return
    if args.summarize:
        return summarize(args.summarize, args.reference)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        graph, known = load(name)
        labels = graph.ndata['label']
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {(r['split'], r.get('rerun', 0)) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        t0 = time.time()
        for split in mg.parse_trials(args.splits):
            if (split, args.rerun) in done:
                continue
            rec = run_split(name, graph, labels, known, split, device, args)
            rec['rerun'] = args.rerun
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        print('{} rerun {}: {:.1f} min'.format(name, args.rerun, (time.time() - t0) / 60), flush=True)
    summarize(args.out_dir, args.reference)


if __name__ == '__main__':
    main()
