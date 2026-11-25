"""Can a label-free, feature-free pair statistic predict edge heterophily with errors that are not node-driven?

The edge calibrator scores a pair from the features of its two endpoints, so its errors are shared by all edges of
a node (on Amazon the mean score of a node's edges is as good an anomaly score as the trained model, and the ranking
inside an anomaly's edges is inverted). A statistic of the pair's joint neighbourhood has no such link to a node's
class belief. Candidates, all computed from the graph alone:

    common neighbours, Jaccard, Salton                       overlap of the two neighbourhoods
    Forman curvature (augmented)                             4 - d_u - d_v + 3 * triangles
    Ollivier-Ricci curvature, Jost-Liu lower bound           from degrees and triangles
    diffusion distance at t = 1, 2                           || P^t(u, .) - P^t(v, .) ||_2 of the random walk

For every statistic, oriented so that larger means "more likely heterophilic" (the orientation is chosen on the
labeled training edges only), the script reports with ALL labels (analysis):
    pooled edge AUROC; AUROC inside the edges of one node, for anomalies and for normal nodes; edge AUROC after
    the two node means are removed; and how well the node mean alone separates the classes (the carrier check).
The same numbers are printed for the Phase 1 calibrator as the reference.

    python edge_structure_probe.py --datasets synthetic                  # code check
    python edge_structure_probe.py --datasets amazon --out ../../output/phase1/edge_structure.json
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import gadbench
import main_gadbench as mg
from edge_calibration import common_neighbors_chunked
from radius_extension import synthetic


def pair_statistics(graph, device, diffusion_2=True, chunk=20_000):
    """Label-free statistics of every directed non-loop edge. Returns (index of the edges, dict of tensors)."""
    src, dst = graph.edges()
    n = graph.num_nodes()
    off = (src != dst).nonzero(as_tuple=True)[0]
    s, d = src[off], dst[off]
    deg = torch.zeros(n).index_add_(0, s, torch.ones(off.numel()))
    cn = common_neighbors_chunked(s, d, n, device).float().cpu()          # number of common neighbours = triangles on the edge
    du, dv = deg[s], deg[d]
    lo, hi = torch.minimum(du, dv), torch.maximum(du, dv)
    stats = {'common neighbours': cn, 'Jaccard': cn / (du + dv - cn).clamp(min=1.0), 'Salton': cn / (du * dv).sqrt().clamp(min=1.0),
             'Forman curvature': 4.0 - du - dv + 3.0 * cn,
             # Jost and Liu (2014): lower bound of the Ollivier-Ricci curvature of an edge with `cn` triangles
             'Ollivier curvature (Jost-Liu bound)': -(1 - 1 / du - 1 / dv - cn / lo).clamp(min=0) - (1 - 1 / du - 1 / dv - cn / hi).clamp(min=0) + cn / hi,
             # || P(u, .) - P(v, .) ||^2 for the simple random walk: 1/d_u + 1/d_v - 2 cn / (d_u d_v)
             'diffusion distance, t = 1': (1 / du + 1 / dv - 2 * cn / (du * dv)).clamp(min=0).sqrt()}
    if diffusion_2 and n <= 50_000:
        idx = torch.stack([d, s]).to(device)
        P = torch.sparse_coo_tensor(idx, (1.0 / deg[d]).to(device), (n, n)).coalesce()
        Q = torch.sparse.mm(P, P.to_dense())                              # P^2, dense n x n
        sq = (Q * Q).sum(1)
        out = torch.zeros(off.numel())
        sd, dd = s.to(device), d.to(device)
        for i in range(0, off.numel(), chunk):
            a, b = sd[i:i + chunk], dd[i:i + chunk]
            out[i:i + chunk] = (sq[a] + sq[b] - 2 * (Q[a] * Q[b]).sum(1)).clamp(min=0).sqrt().cpu()
        stats['diffusion distance, t = 2'] = out
        del Q
    return off, s, d, stats


def evaluate(score, s, d, t, valid, labels, test_nodes, node_edges, n):
    """All labels. `score`: larger = more heterophilic. Edges are directed (u = dst receives)."""
    sc, tt = score[valid], t[valid]
    pick = torch.randperm(sc.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]
    out = {'edge_auroc': float(roc_auc_score(tt[pick].numpy(), sc[pick].numpy()))}
    count = torch.zeros(n).index_add_(0, d, torch.ones_like(score)).clamp(min=1.0)
    mean = torch.zeros(n).index_add_(0, d, score) / count
    # additive node effects score_uv ~ mu + a_u + a_v by backfitting; the residual is what is specific to the pair
    mu, a = score.mean(), torch.zeros(n)
    for _ in range(10):
        a = torch.zeros(n).index_add_(0, d, score - mu - a[s]) / count
    resid = score - mu - a[s] - a[d]
    out['edge_auroc_without_node_means'] = float(roc_auc_score(tt[pick].numpy(), resid[valid][pick].numpy()))
    y = labels[test_nodes].numpy()
    a = float(roc_auc_score(y, mean[test_nodes].numpy()))
    out['node_mean_auroc'] = max(a, 1 - a)                            # how much of the statistic is a node score
    within = {}
    for cls in (1, 0):
        vals, vals_r = [], []
        for m in node_edges[cls]:                             # the valid edges of one sampled test node
            tu = t[m]
            if 0 < tu.sum() < tu.numel():
                vals.append(roc_auc_score(tu.numpy(), score[m].numpy()))
                vals_r.append(roc_auc_score(tu.numpy(), resid[m].numpy()))
        within[cls] = (float(np.mean(vals)) if vals else float('nan'), float(np.mean(vals_r)) if vals_r else float('nan'), len(vals))
    out['within_anomalies'], out['within_normal'] = within[1][0], within[0][0]
    out['within_anomalies_resid'], out['within_normal_resid'] = within[1][1], within[0][1]
    out['nodes_used'] = [within[1][2], within[0][2]]
    return out


def run(name, graph, device, split, pre):
    """pre = (off, s, d, stats, seconds): the pair statistics, which depend on the graph only."""
    labels = graph.ndata['label']
    known = torch.ones(graph.num_nodes(), dtype=torch.bool) if name == 'synthetic' else gadbench.known_label_mask(graph)
    masks = gadbench.random_split(labels, known, np.random.RandomState(split)) if name == 'synthetic' else gadbench.split_masks(graph, split)
    train = masks[0].cpu()
    n = graph.num_nodes()
    off, s, d, stats, stat_time = pre
    t = (labels[s] != labels[d]).float()
    valid = known[s] & known[d]
    both_labeled = train[s] & train[d]                                # orientation uses the training labels only
    test_nodes = masks[2].cpu().nonzero(as_tuple=True)[0]
    rng = np.random.RandomState(split)
    order = torch.argsort(d)                                          # edges grouped by receiving node, for the per-node tests
    start = torch.searchsorted(d[order], torch.arange(n + 1))
    node_edges = {}
    for cls in (1, 0):
        nodes = test_nodes[labels[test_nodes] == cls]
        nodes = nodes[torch.tensor(rng.permutation(len(nodes))[:150])]
        node_edges[cls] = [e[valid[e]] for e in (order[start[u]:start[u + 1]] for u in nodes.tolist())]
    seed = gadbench.trial_seed(split)
    gadbench.set_seed(seed)
    q, _, _ = mg.calibrate(graph, labels.cpu(), train, mg.default_config(), seed, device, known)
    rows = {'edge calibrator (Phase 1)': evaluate(q.cpu()[off], s, d, t, valid, labels, test_nodes, node_edges, n)}
    for key, value in stats.items():
        value = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
        lab = both_labeled.nonzero(as_tuple=True)[0]
        sign = 1.0
        if lab.numel() > 10 and 0 < t[lab].sum() < lab.numel():
            sign = 1.0 if roc_auc_score(t[lab].numpy(), value[lab].numpy()) >= 0.5 else -1.0
        rows[key] = evaluate(sign * value, s, d, t, valid, labels, test_nodes, node_edges, n)
        rows[key]['orientation'] = 'larger = heterophilic' if sign > 0 else 'smaller = heterophilic'
    return {'dataset': name, 'split': split, 'edges': int(off.numel()), 'heterophily': float(t[valid].mean()),
            'doubly_labeled_edges': int(both_labeled.sum()), 'statistics_time_s': stat_time, 'rows': rows}


def report(records):
    name = records[0]['dataset']
    print('\n## {} ({} split(s), {:,} directed edges, heterophily {:.3f}; pair statistics in {:.0f} s)\n'.format(
        name, len(records), records[0]['edges'], records[0]['heterophily'], np.mean([r['statistics_time_s'] for r in records])))
    print('| Edge score | pooled edge AUROC | node mean as a class score | inside one anomaly\'s edges | inside one normal node\'s edges | '
          'pair-specific part: pooled | pair-specific part: inside an anomaly | pair-specific part: inside a normal node | orientation |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for key in records[0]['rows']:
        m = lambda f: np.nanmean([r['rows'][key][f] for r in records])
        print('| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {} |'.format(
            key, m('edge_auroc'), m('node_mean_auroc'), m('within_anomalies'), m('within_normal'), m('edge_auroc_without_node_means'),
            m('within_anomalies_resid'), m('within_normal_resid'), records[0]['rows'][key].get('orientation', '')))
    print('\nAll columns are AUROC against true heterophily except the node mean (AUROC against the node class). The pair-specific '
          'part is the score minus additive node effects. A score with errors that are not node-driven has a node mean near 0.5 and '
          'both "inside" columns above 0.5.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='synthetic')
    p.add_argument('--splits', type=str, default='0')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--no_diffusion_2', action='store_true')
    p.add_argument('--out', type=str, default=None)
    p.add_argument('--time_budget', type=float, default=None, help='Seconds; no new split is started after this')
    args = p.parse_args()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    everything = []
    begin = time.time()
    for name in args.datasets.split(','):
        records, pre = [], None
        for split in mg.parse_trials(args.splits):
            if records and args.time_budget and time.time() - begin > args.time_budget:
                break
            graph = synthetic(split, m=16) if name == 'synthetic' else (pre[5] if pre else gadbench.load_graph(name))
            if pre is None or name == 'synthetic':
                t0 = time.time()
                pre = pair_statistics(graph, device, not args.no_diffusion_2)
                pre = pre + (time.time() - t0, graph)
            records.append(run(name, graph, device, split, pre[:5]))
            print('{} split {} done at {:.0f} s'.format(name, split, time.time() - begin), flush=True)
        report(records)
        everything += records
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(everything, f)


if __name__ == '__main__':
    main()
