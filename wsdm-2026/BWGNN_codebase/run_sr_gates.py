"""The two go / no-go tests of the SR-ESO-GAD plan (SR_ESO_GAD_research_plan.md, gates GA and GB).

GA  Node-conditioned test of the extra pair evidence C. Five cross-fitted edge models with the paper's supervision:
        U           the paper's descriptor
        U+C         plus C: sketched multi-hop overlaps (K = 2, r = 64) and leave-one-out neighbourhood context
        U+T         plus the node teacher's beliefs of the two endpoints (control C7)
        U+T+C       plus both
        U+T+permC   plus the teacher and C given to other pairs (placebo)
    The node teacher T is a cross-fitted MLP on [x, P x, P^2 x] (no labels of the held-out fold). On held-out pairs
    (no training endpoint, truth known) the script reports edge AUROC and Brier and, as the test, the AUROC INSIDE
    CELLS of the two teacher beliefs: 0.5 means the score knows nothing about the pair beyond the two nodes. C passes
    when U+T+C beats U+T inside the cells by more than the placebo does. Phase 2 at eta = 1 with each score, and with
    the U+T+C score permuted over pairs, is the downstream control.

GB  Soft-gauge baseline: no edge model at all. m = 1 - 2 p from the teacher (prior-shifted to the assumed prevalence),
    Z_k = m * W_k(L_0)(m * H0): BWGNN's unsigned bank between two node-wise multiplications. Rows: BWGNN, soft gauge,
    soft gauge without the prior shift, soft gauge with m permuted over nodes, the product signs 1 - 2 q_xor = m_u m_v
    in the signed operator at eta = 1, and the teacher alone.

Prevalence: the anomaly rate of the population is taken as known (the plan's explicit assumption).

    python run_sr_gates.py --datasets synthetic --splits 0-1 --device cpu --out_dir /tmp/sr_gates      # check
    python run_sr_gates.py --datasets yelp,bitcoin_otc,bitcoin_otc_clean --rerun 0 --out_dir ../../output/sr/gates
    python run_sr_gates.py --summarize ../../output/sr/gates
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import gadbench
import main_gadbench as mg
from ec_sbwgnn import EC_SBWGNN, build_signed_normalized_weight
from edge_calibration import cross_fitted_edge_calibration, cross_fitted_node_posterior, stratified_fold_assignment
from run_esogad_c import _paired, load

EDGE_MODELS = ('U', 'U+C', 'U+T', 'U+T+C', 'U+T+permC')
NAN = float('nan')


def row_norm_adj(graph, device):
    src, dst = graph.edges()
    keep = src != dst
    s, d = src[keep].to(device), dst[keep].to(device)
    n = graph.num_nodes()
    deg = torch.zeros(n, device=device).index_add_(0, d, torch.ones(d.numel(), device=device))
    P = torch.sparse_coo_tensor(torch.stack([d, s]), 1.0 / deg.clamp(min=1)[d], (n, n)).coalesce()
    return P, deg


def pair_evidence_columns(graph, device, r=64, d_c=16, seed=0):
    """C: label-free, symmetric columns per directed edge (same value for both directions)."""
    feat = graph.ndata['feature'].float().to(device)
    feat = (feat - feat.mean(0, keepdim=True)) / feat.std(0, keepdim=True).clamp(min=1e-6)
    P, deg = row_norm_adj(graph, device)
    gen = torch.Generator().manual_seed(seed)
    n = graph.num_nodes()
    Z0 = (torch.randn(n, r, generator=gen) / r ** 0.5).to(device)
    Z1 = torch.sparse.mm(P, Z0)
    Z2 = torch.sparse.mm(P, Z1)
    G = feat @ (torch.randn(feat.shape[1], d_c, generator=gen) / d_c ** 0.5).to(device)
    S1 = torch.sparse.mm(P, G) * deg.unsqueeze(1)                 # sum of the neighbours' projected features
    src, dst = (x.to(device) for x in graph.edges())
    cols = []
    for lo in range(0, src.numel(), 1 << 20):
        u, v = src[lo:lo + (1 << 20)], dst[lo:lo + (1 << 20)]
        dot = lambda A, B: 0.5 * ((A[u] * B[v]).sum(1) + (A[v] * B[u]).sum(1))
        topo = [dot(Z1, Z1), dot(Z1, Z2), dot(Z2, Z2), (Z1[u] - Z1[v]).pow(2).sum(1), (Z2[u] - Z2[v]).pow(2).sum(1)]
        du, dv = (deg[u] - 1).clamp(min=0), (deg[v] - 1).clamp(min=0)           # leave the queried neighbour out
        cu = (S1[u] - G[v]) / du.clamp(min=1).unsqueeze(1) * (du > 0).unsqueeze(1)
        cv = (S1[v] - G[u]) / dv.clamp(min=1).unsqueeze(1) * (dv > 0).unsqueeze(1)
        missing = ((du == 0) | (dv == 0)).float()
        cols.append(torch.cat([torch.stack(topo, 1), (cu - cv).abs(), cu * cv, F.cosine_similarity(cu, cv, dim=1).unsqueeze(1), missing.unsqueeze(1)], 1).cpu())
    C = torch.cat(cols)
    loop = (graph.edges()[0] == graph.edges()[1])
    C[loop] = 0.0
    return (C - C.mean(0, keepdim=True)) / C.std(0, keepdim=True).clamp(min=1e-6)


def teacher_features(graph, device):
    feat = graph.ndata['feature'].float().to(device)
    feat = (feat - feat.mean(0, keepdim=True)) / feat.std(0, keepdim=True).clamp(min=1e-6)
    P, _ = row_norm_adj(graph, device)
    x1 = torch.sparse.mm(P, feat)
    return torch.cat([feat, x1, torch.sparse.mm(P, x1)], 1).cpu()


def prior_shift(p, rate_labeled, rate_population):
    shift = np.log(rate_population / (1 - rate_population)) - np.log(rate_labeled / (1 - rate_labeled))
    return torch.sigmoid(torch.logit(p.clamp(1e-4, 1 - 1e-4)) + shift)


def inside_cells_auc(score, t, pu, pv, bins=10):
    """AUROC of the score for heterophily inside cells of the two endpoint beliefs (unordered pair of quantile bins),
    averaged with weights n_pos * n_neg. 0.5: nothing beyond the two node beliefs."""
    edges = np.quantile(np.concatenate([pu, pv]), np.linspace(0, 1, bins + 1)[1:-1])
    a, b = np.digitize(pu, edges), np.digitize(pv, edges)
    cell = np.minimum(a, b) * bins + np.maximum(a, b)
    num = den = 0.0
    for c in np.unique(cell):
        m = cell == c
        pos, neg = int(t[m].sum()), int((~t[m]).sum())
        if pos and neg:
            num += pos * neg * roc_auc_score(t[m], score[m])
            den += pos * neg
    return num / den if den else NAN


class SoftGauge(EC_SBWGNN):
    """Z_k = m * W_k(L_0)(m * H0): the unsigned bank between two node-wise multiplications by m."""

    def __init__(self, in_feats, h_feats, graph, m, d=2, self_term=False):
        super().__init__(in_feats, h_feats, 2, graph, torch.zeros(graph.num_edges(), device=graph.device), d=d, eta_init=0.0, learn_eta=False)
        self.register_buffer('m', m.unsqueeze(1))
        self.self_term = self_term
        if self_term:                                             # diagonal of W_k(L_0): the Bayes filter keeps a node's own term unscaled
            assert d == 2, 'the diagonal is written out for order 2'
            w_norm, _, _ = build_signed_normalized_weight(graph, self.q, self.eta, self.self_loop_mask)
            src, dst = graph.edges()
            n = graph.num_nodes()
            s1 = torch.zeros(n, device=graph.device).index_add_(0, dst[self.self_loop_mask], w_norm.squeeze(-1)[self.self_loop_mask])   # (S_0)_uu
            s2 = torch.zeros(n, device=graph.device).index_add_(0, dst, w_norm.squeeze(-1) ** 2)                                         # (S_0^2)_uu
            powers = [torch.ones(n, device=graph.device), 1 - s1, 1 - 2 * s1 + s2]                                                       # diag of L^0, L^1, L^2
            self.register_buffer('diag', torch.stack([sum(th[j] * powers[j] for j in range(3)) for th in self.thetas], 0).unsqueeze(-1))

    def forward(self, in_feat):
        w_norm, _, _ = build_signed_normalized_weight(self.g, self.q, self.eta, self.self_loop_mask)
        h0 = self.encode(in_feat)
        outs = self.channels(self.m * h0, w_norm)
        g = self.gate()
        own = lambda k: self.diag[k] * (1 - self.m ** 2) * h0 if self.self_term else 0.0
        z = torch.cat([torch.sqrt(g[k].clamp(min=1e-12)) * (self.m * outs[k] + own(k)) for k in range(self.num_channels)], dim=-1)
        return self.linear4(self.act(self.linear3(z)))


def fit_gauge(graph_dev, labels_dev, masks, m, seed, device, cfg, self_term=False):
    train_mask, val_mask, test_mask = (x.to(device) for x in masks)
    feat = graph_dev.ndata['feature']
    gadbench.set_seed(seed)
    model = SoftGauge(feat.shape[1], cfg.hid_dim, graph_dev, m.to(device), d=cfg.order, self_term=self_term).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    y_train = labels_dev[train_mask]
    ce_weight = torch.tensor([1.0, (1 - y_train).sum().item() / max(y_train.sum().item(), 1)], device=device)
    y_val, y_test = labels_dev[val_mask].cpu().numpy(), labels_dev[test_mask].cpu().numpy()
    best, wait = {'val': -1.0}, 0
    for epoch in range(cfg.epochs):
        model.train()
        loss = F.cross_entropy(model(feat)[train_mask], y_train, weight=ce_weight) + cfg.lambda_g * model.gate_kl_regularizer()
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            probs = model(feat).softmax(1)[:, 1]
        val = gadbench.evaluate(y_val, probs[val_mask])['AUPRC']
        if val > best['val']:
            best, wait = dict(gadbench.evaluate(y_test, probs[test_mask]), val=val, epoch=epoch), 0
        else:
            wait += 1
            if wait > cfg.patience:
                break
    return best


def run_split(name, graph, labels, known, split, device, cache):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split)
    train_mask = masks[0].cpu()
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    cfg = mg.default_config(learn_eta=True)
    full = mg.default_config(fix_eta=True, eta_init=1.0)
    base = mg.default_config(fix_eta=True, eta_init=0.0)
    k = cfg.edge_folds
    src, dst = graph.edges()
    loop = src == dst
    if 'C' not in cache:
        cache['C'] = pair_evidence_columns(graph, device)
        cache['tx'] = teacher_features(graph, device)
        cache['pair'] = mg.undirected_pair_index(graph)
    C, pair = cache['C'], cache['pair']
    rec = {'dataset': name, 'split': split, 'edge': {}, 'gateA': {}, 'gateB': {}}
    t0 = time.time()

    # ---- node teacher, cross-fitted with the calibrator's folds
    fold_of = stratified_fold_assignment(labels.cpu(), train_mask, k, seed)
    gadbench.set_seed(seed)
    pi_folds, pi_oof = cross_fitted_node_posterior(cache['tx'], labels, train_mask, fold_of, k, device=device)
    pi_folds, pi_oof = pi_folds.cpu(), pi_oof.cpu()
    rate_l, rate_p = float(labels[train_mask].float().mean()), float(labels[known].float().mean())   # population rate: assumed known
    p_shift = prior_shift(pi_oof, rate_l, rate_p)
    test = masks[2].cpu()
    rec['teacher'] = dict(gadbench.evaluate(labels[test].numpy(), pi_oof[test]), rate_labeled=rate_l, rate_population=rate_p)

    # ---- five cross-fitted edge models
    num = int(pair.max()) + 1
    perm = torch.randperm(num, generator=torch.Generator().manual_seed(seed + 7))
    Cperm = torch.zeros(num, C.shape[1]).index_copy_(0, pair, C)[perm][pair]
    Cperm[loop] = 0.0
    tcols = lambda p: torch.stack([p[src] + p[dst], (p[src] - p[dst]).abs(), p[src] * p[dst]], 1)
    T = [tcols(pi_folds[j]) for j in range(k)]
    extra = {'U': lambda: None, 'U+C': lambda: [C] * k, 'U+T': lambda: T, 'U+T+C': lambda: [torch.cat([T[j], C], 1) for j in range(k)],
             'U+T+permC': lambda: [torch.cat([T[j], Cperm], 1) for j in range(k)]}       # built one at a time: each list is k x [E, 42]
    held = ((src < dst) & known[src] & known[dst] & ~train_mask[src] & ~train_mask[dst]).nonzero(as_tuple=True)[0]
    if held.numel() > 1_000_000:
        held = held[torch.randperm(held.numel(), generator=torch.Generator().manual_seed(seed))[:1_000_000]]
    t = (labels[src[held]] != labels[dst[held]]).numpy()
    aa = ((labels[src[held]] == 1) & (labels[dst[held]] == 1)).numpy()
    pu, pv = pi_oof[src[held]].numpy(), pi_oof[dst[held]].numpy()
    q = {}
    for key in EDGE_MODELS:
        gadbench.set_seed(seed)
        q[key], _, _ = cross_fitted_edge_calibration(
            graph, graph.ndata['feature'], labels.cpu(), train_mask, k=k, hidden_dim=cfg.edge_hidden, epochs=cfg.edge_epochs, lr=cfg.edge_lr,
            weight_decay=cfg.edge_wd, seed=seed, max_edges_for_common_neighbors=cfg.max_edges_cn, device=device, edge_target=cfg.edge_target,
            pos_weight=False, train_on_self_loops=False, return_extras=True, fold_columns=extra[key]())
        s = q[key].cpu()[held].numpy()
        both = t | aa
        rec['edge'][key] = {'auroc': float(roc_auc_score(t, s)), 'brier': float(((s - t) ** 2).mean()), 'cells': float(inside_cells_auc(s, t, pu, pv)),
                            'an_gt_aa': float(roc_auc_score(t[both], s[both])) if aa.any() and t.any() else NAN}
    xor = (p_shift[src] + p_shift[dst] - 2 * p_shift[src] * p_shift[dst])
    xor[loop] = 0.0
    sx = xor[held].numpy()
    rec['edge']['teacher product'] = {'auroc': float(roc_auc_score(t, sx)), 'brier': float(((sx - t) ** 2).mean()), 'cells': float(inside_cells_auc(sx, t, pu, pv)), 'an_gt_aa': NAN}
    rec['held'] = {'pairs': int(held.numel()), 'hetero': int(t.sum()), 'aa': int(aa.sum())}
    del extra, T, Cperm

    # ---- Phase 2
    def phase2(scores, c):
        gadbench.set_seed(seed)
        r = mg.train_node_model(graph_dev, labels_dev, masks, scores.to(device), c, device)
        return dict(r['test'], negative=r['r_minus'], epoch=r['epoch'])

    bw = phase2(torch.zeros(graph.num_edges()), base)
    rec['gateA']['BWGNN'] = rec['gateB']['BWGNN'] = bw
    for key in ('U', 'U+T', 'U+T+C', 'U+T+permC'):
        rec['gateA'][key + ', η = 1'] = phase2(q[key], full)
    qc = q['U+T+C'].cpu()
    shuffled = torch.zeros(num).index_copy_(0, pair, qc)[torch.randperm(num, generator=torch.Generator().manual_seed(seed + 3))][pair]
    shuffled[loop] = 0.0
    rec['gateA']['U+T+C permuted over pairs, η = 1'] = phase2(shuffled, full)
    rec['gateA']['U+T+C, learned η'] = phase2(q['U+T+C'], cfg)

    m_shift, m_raw = 1 - 2 * p_shift, 1 - 2 * pi_oof
    rec['gateB']['soft gauge'] = fit_gauge(graph_dev, labels_dev, masks, m_shift, seed, device, cfg)
    rec['gateB']['soft gauge, no prior shift'] = fit_gauge(graph_dev, labels_dev, masks, m_raw, seed, device, cfg)
    rec['gateB']['soft gauge, m permuted over nodes'] = fit_gauge(graph_dev, labels_dev, masks, m_shift[torch.randperm(m_shift.numel(), generator=torch.Generator().manual_seed(seed + 5))], seed, device, cfg)
    rec['gateB']['product signs in the signed operator, η = 1'] = phase2(xor, full)
    rec['gateB']['teacher alone'] = {k2: rec['teacher'][k2] for k2 in ('AUROC', 'AUPRC', 'RecK')}
    rec['m_stats'] = {'mean': float(m_shift.mean()), 'negative_share': float((m_shift < 0).float().mean()),
                      'anomaly_mean': float(m_shift[known & (labels == 1)].mean()), 'normal_mean': float(m_shift[known & (labels == 0)].mean())}
    rec['time_s'] = time.time() - t0
    print('{} split {}: cells U+T {:.3f} U+T+C {:.3f} placebo {:.3f} | AUPRC BWGNN {:.4f} soft gauge {:.4f} U+T+C η=1 {:.4f} | {:.0f}s'.format(
        name, split, rec['edge']['U+T']['cells'], rec['edge']['U+T+C']['cells'], rec['edge']['U+T+permC']['cells'], bw['AUPRC'],
        rec['gateB']['soft gauge']['AUPRC'], rec['gateA']['U+T+C, η = 1']['AUPRC'], rec['time_s']), flush=True)
    return rec


def run_gauge_followup(name, graph, labels, known, split, device, cache):
    """GB again without the edge models: BWGNN, soft gauge, soft gauge with the self term (the Bayes filter of the factorized case), teacher."""
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split)
    train_mask = masks[0].cpu()
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    cfg = mg.default_config(learn_eta=True)
    if 'tx' not in cache:
        cache['tx'] = teacher_features(graph, device)
    fold_of = stratified_fold_assignment(labels.cpu(), train_mask, cfg.edge_folds, seed)
    gadbench.set_seed(seed)
    _, pi_oof = cross_fitted_node_posterior(cache['tx'], labels, train_mask, fold_of, cfg.edge_folds, device=device)
    pi_oof = pi_oof.cpu()
    p = prior_shift(pi_oof, float(labels[train_mask].float().mean()), float(labels[known].float().mean()))
    m = 1 - 2 * p
    gadbench.set_seed(seed)
    r = mg.train_node_model(graph_dev, labels_dev, masks, torch.zeros(graph.num_edges(), device=device), mg.default_config(fix_eta=True, eta_init=0.0), device)
    test = masks[2].cpu()
    rec = {'dataset': name, 'split': split, 'rows': {
        'BWGNN': r['test'], 'soft gauge': fit_gauge(graph_dev, labels_dev, masks, m, seed, device, cfg),
        'soft gauge + self term': fit_gauge(graph_dev, labels_dev, masks, m, seed, device, cfg, self_term=True),
        'self term, m permuted over nodes': fit_gauge(graph_dev, labels_dev, masks, m[torch.randperm(m.numel(), generator=torch.Generator().manual_seed(seed + 5))], seed, device, cfg, self_term=True),
        'teacher alone': gadbench.evaluate(labels[test].numpy(), pi_oof[test])}}
    print('{} split {}: '.format(name, split) + ' | '.join('{} {:.4f}'.format(k2, v['AUPRC']) for k2, v in rec['rows'].items()), flush=True)
    return rec


def summarize_followup(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        splits = sorted({r['split'] for r in allr})
        per = lambda key, f: np.array([np.mean([r['rows'][key][f] for r in allr if r['split'] == s]) for s in splits])
        print('\n## {} ({} splits, {} reruns)\n\n| Method | AUROC | AUPRC | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) |\n| --- | --- | --- | --- | --- |'.format(allr[0]['dataset'], len(splits), len(allr) // len(splits)))
        for key in allr[0]['rows']:
            d = ['', ''] if key == 'BWGNN' else ['{:+.2f} ({} / {}, {:.3f})'.format(*_paired(per('BWGNN', f), per(key, f))) for f in ('AUROC', 'AUPRC')]
            print('| {} | {:.2f} ± {:.2f} | {:.2f} ± {:.2f} | {} | {} |'.format(key, 100 * per(key, 'AUROC').mean(), 100 * per(key, 'AUROC').std(), 100 * per(key, 'AUPRC').mean(), 100 * per(key, 'AUPRC').std(), d[0], d[1]))
        print('Self term minus plain soft gauge (AUPRC): {:+.2f} ({} / {}, p = {:.3f}); self term minus teacher alone: {:+.2f} ({} / {}, p = {:.3f}).'.format(
            *_paired(per('soft gauge', 'AUPRC'), per('soft gauge + self term', 'AUPRC')), *_paired(per('teacher alone', 'AUPRC'), per('soft gauge + self term', 'AUPRC'))))


def summarize(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# SR-ESO-GAD gates', '', 'GADBench semi-supervised protocol, shipped splits; reruns averaged per split; paired Wilcoxon over the splits. Edge columns: held-out pairs, all labels (analysis only).', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        splits = sorted({r['split'] for r in allr})
        per = lambda f: np.array([np.nanmean([f(r) for r in allr if r['split'] == s]) for s in splits], float)
        ms = lambda v, s=1.0, d=3: ('{:.%df} ± {:.%df}' % (d, d)).format(s * np.nanmean(v), s * np.nanstd(v))
        h = allr[0]['held']
        lines += ['## {} ({} splits, {} reruns; {:,} held-out pairs, {:.1f}% heterophilic, {:.1f}% AA; teacher alone: AUROC {}, AUPRC {})'.format(
                      allr[0]['dataset'], len(splits), len(allr) // len(splits), h['pairs'], 100 * h['hetero'] / h['pairs'], 100 * h['aa'] / h['pairs'],
                      ms(per(lambda r: r['teacher']['AUROC']), 100, 2), ms(per(lambda r: r['teacher']['AUPRC']), 100, 2)), '',
                  '**GA, edge level**', '', '| Edge model | edge AUROC | Brier | AUROC inside cells of the teacher beliefs | P(AN > AA) |', '| --- | --- | --- | --- | --- |']
        for key in list(EDGE_MODELS) + ['teacher product']:
            e = lambda f: per(lambda r: r['edge'][key][f])
            lines.append('| {} | {} | {} | {} | {} |'.format(key, ms(e('auroc')), ms(e('brier'), 1, 4), ms(e('cells')), ms(e('an_gt_aa'))))
        cell = lambda key: per(lambda r: r['edge'][key]['cells'])
        lines += ['', 'Inside the cells: U+T+C minus U+T {:+.3f} ({} / {}, p = {:.3f}); placebo minus U+T {:+.3f} ({} / {}, p = {:.3f}); U+T+C minus placebo {:+.3f} ({} / {}, p = {:.3f}).'.format(
            *[x / 100 if i % 4 == 0 else x for i, x in enumerate(_paired(cell('U+T'), cell('U+T+C')) + _paired(cell('U+T'), cell('U+T+permC')) + _paired(cell('U+T+permC'), cell('U+T+C')))]), '']
        for gate, title in (('gateA', '**GA, downstream**'), ('gateB', '**GB, soft gauge**')):
            lines += [title, '', '| Method | AUROC | AUPRC | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) | negative edges |', '| --- | --- | --- | --- | --- | --- |']
            for key in allr[0][gate]:
                met = lambda f: per(lambda r: r[gate][key][f])
                d = ['', ''] if key == 'BWGNN' else ['{:+.2f} ({} / {}, {:.3f})'.format(*_paired(per(lambda r: r[gate]['BWGNN'][f]), met(f))) for f in ('AUROC', 'AUPRC')]
                neg = '{:.1f}%'.format(100 * met('negative').mean()) if 'negative' in allr[0][gate][key] else ''
                lines.append('| {} | {} | {} | {} | {} | {} |'.format(key, ms(met('AUROC'), 100, 2), ms(met('AUPRC'), 100, 2), d[0], d[1], neg))
            lines.append('')
        sg, pm = per(lambda r: r['gateB']['soft gauge']['AUPRC']), per(lambda r: r['gateB']['soft gauge, m permuted over nodes']['AUPRC'])
        st = allr[0]['m_stats']
        lines += ['Soft gauge minus permuted m (AUPRC): {:+.2f} ({} / {}, p = {:.3f}). m: mean on anomalies {:.2f}, on normal nodes {:.2f}, negative on {:.1f}% of the nodes (split {}). Time per split {:.0f} s.'.format(
            *_paired(pm, sg), st['anomaly_mean'], st['normal_mean'], 100 * st['negative_share'], allr[0]['split'], np.mean([r['time_s'] for r in allr])), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='yelp,bitcoin_otc,bitcoin_otc_clean')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--rerun', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/sr/gates')
    p.add_argument('--summarize', type=str, default=None)
    p.add_argument('--gauge_followup', action='store_true', help='GB only, with the self-term correction')
    args = p.parse_args()
    if args.summarize:
        return summarize_followup(args.summarize) if args.gauge_followup else summarize(args.summarize)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        graph, known = load(name)
        labels = graph.ndata['label']
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {(r['split'], r.get('rerun', 0)) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        cache = {}
        for split in mg.parse_trials(args.splits):
            if (split, args.rerun) in done:
                continue
            rec = (run_gauge_followup if args.gauge_followup else run_split)(name, graph, labels, known, split, device, cache)
            rec['rerun'] = args.rerun
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
    summarize_followup(args.out_dir) if args.gauge_followup else summarize(args.out_dir)


if __name__ == '__main__':
    main()
