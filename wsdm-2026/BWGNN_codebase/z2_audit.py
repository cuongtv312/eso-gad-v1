"""Step 0 of z2/todo_z2.md: what do the benchmark graphs record about a pair, and is it worth a signature?

ANALYSIS WITH ALL LABELS, no training. For every graph and every label-free pair covariate c(u, v):

    relation      pattern of the relations that join the pair (Amazon, YelpChi; DGL's multi-relation files)
    reciprocity   the edge is stored in both directions or in one (graphs shipped directed)
    overlap       quintile of the Jaccard index of the two neighborhoods (every graph)
    direction     graphs stored directed: this node points to the other, the other points to this node, or both
                  (Elliptic: payer / payee; Bitcoin-OTC: rater / rated). Added Dec 2, pair_evidence.py
    rating        Bitcoin-OTC: sign of the pair's rating; the rating this node gave; the rating this node received

it reports, per covariate value: the share of the edges; H[i] = P(the other endpoint is an anomaly | this endpoint has
class i); the assortativity r = H[1] - H[0] (0: the edge says nothing about the labels; < 0: endpoints agree less than
chance); the heterophily of the value at an anomaly and at a normal node.

Then, for the unsigned operator and for candidate signatures W built from the TRUE assortativities (so these are upper
references for an estimator that would use 100 labels):

    f_A, f_N       the share of a node's absolute edge weight (self-loop included) whose sign disagrees with the truth,
                   averaged over the anomalies / the normal nodes with the weight d_u of t = D^1/2 ybar.
                   L_W t = diag(2 f_u) t, so the label vector is an eigenvector when f is the same for all nodes
    theta, resid   Rayleigh quotient of t and ||(L_W - theta) t|| / ||t||
    kept degree    mean absolute edge weight per node, by class; share of the nodes left with no edge weight
    spreading      training-free proxy: (I - L_W / 2)^k applied to the training labels of a shipped split, scored on the
                   test nodes (AUROC / AUPRC, mean over the 10 splits)

    python z2_audit.py --datasets amazon,yelp,weibo,tolokers,questions,reddit --out_dir ../../output/z2/audit
"""
import argparse
import contextlib
import io
import json
import os
import time

import numpy as np
import torch

import gadbench
import pair_evidence
from edge_calibration import common_neighbors_chunked
from radius_extension import lowpass_powers, seed_vector

RELATIONS = {'amazon': ('FraudAmazonDataset', ('net_upu', 'net_usu', 'net_uvu'), ('P', 'S', 'V')),
             'yelp': ('FraudYelpDataset', ('net_rur', 'net_rtr', 'net_rsr'), ('U', 'T', 'S'))}
KS = (1, 2, 4, 16)


def relation_covariate(name, graph):
    """Index of the relation pattern of every directed edge (self-loops get their own value) and the value names."""
    import dgl.data
    cls, etypes, letters = RELATIONS[name]
    with contextlib.redirect_stdout(io.StringIO()):
        hetero = getattr(dgl.data, cls)()[0]
    n = graph.num_nodes()
    assert hetero.num_nodes() == n and torch.allclose(hetero.ndata['feature'].float(), graph.ndata['feature'].float(), atol=1e-4)
    src, dst = graph.edges()
    key = src * n + dst
    pattern = torch.zeros(src.numel(), dtype=torch.long)
    for i, e in enumerate(etypes):
        s, d = hetero.edges(etype=e)
        pattern += torch.isin(key, torch.unique(s * n + d)).long() << i
    names = {p: '+'.join(letters[i] for i in range(3) if p >> i & 1) for p in range(1, 8)}
    assert bool((pattern[src != dst] > 0).all()), 'an edge of the GADBench file is in no relation'
    return pattern, names


def reciprocity_covariate(name, graph):
    """1: the pair is stored in both directions in the shipped file, 2: in one direction."""
    with contextlib.redirect_stdout(io.StringIO()):
        shipped = gadbench.load_graph(name, symmetrize=False, verbose=False)
    n = graph.num_nodes()
    s, d = shipped.edges()
    stored = torch.unique(s * n + d)
    src, dst = graph.edges()
    both = torch.isin(src * n + dst, stored) & torch.isin(dst * n + src, stored)
    return torch.where(both, 1, 2), {1: 'reciprocated', 2: 'one-way'}


def overlap_covariate(graph, device, bins=5):
    """Quintile of the Jaccard index of the two neighborhoods (self-loops excluded)."""
    src, dst = graph.edges()
    n = graph.num_nodes()
    off = src != dst
    deg = torch.zeros(n).index_add_(0, dst[off], torch.ones(int(off.sum())))
    cn = common_neighbors_chunked(src[off], dst[off], n, device).float()
    jac = cn / (deg[src[off]] + deg[dst[off]] - cn).clamp(min=1.0)
    edges = torch.quantile(jac[torch.randperm(jac.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]].double(),
                           torch.linspace(0, 1, bins + 1, dtype=torch.double)[1:-1])
    edges = torch.unique(edges)                                              # many ties at 0 on sparse graphs
    value = torch.zeros(src.numel(), dtype=torch.long)
    value[off] = torch.bucketize(jac.double(), edges) + 1
    lo = [0.0] + edges.tolist()
    hi = edges.tolist() + [1.0]
    return value, {i + 1: 'Jaccard {:.3f}-{:.3f}'.format(lo[i], hi[i]) for i in range(len(lo))}


def audit(name, device, out_dir):
    t0 = time.time()
    graph = gadbench.load_graph(name, verbose=False)
    labels = graph.ndata['label']
    known = gadbench.known_label_mask(graph)
    n = graph.num_nodes()
    src, dst = graph.edges()
    loop = src == dst
    valid = known[src] & known[dst] & ~loop                                   # the truth of an edge needs both labels
    ys, yd = labels[src], labels[dst]
    hetero_edge = (ys != yd)
    g_dev = graph.to(device)
    src_d, dst_d = g_dev.edges()
    loop_d, valid_d, het_d = loop.to(device), valid.to(device), hetero_edge.to(device)
    ybar = (2.0 * labels.float() - 1.0).to(device)
    is_anom = ((labels == 1) & known).to(device)
    is_norm = ((labels == 0) & known).to(device)
    rec = {'dataset': name, 'nodes': n, 'nodes_known': int(known.sum()), 'anomaly_rate': float(labels[known].float().mean()),
           'mean_degree': float((~loop).sum()) / n, 'covariates': {}, 'signatures': {}}
    v_a = float((valid & (ys == 1)).sum()) / float(valid.sum())
    rec['anomaly_share_of_edge_endpoints'] = v_a
    rec['heterophilic_share'] = float(hetero_edge[valid].float().mean())
    rec['heterophilic_share_by_chance'] = 2 * v_a * (1 - v_a)
    print('\n== {}: {} nodes ({} labeled, anomaly rate {:.3f}), mean degree {:.1f}; heterophilic edges {:.3f} (by chance at these degrees {:.3f})'.format(
        name, n, rec['nodes_known'], rec['anomaly_rate'], rec['mean_degree'], rec['heterophilic_share'], rec['heterophilic_share_by_chance']), flush=True)

    covs = {}
    if name in RELATIONS:
        covs['relation'] = relation_covariate(name, graph)
    if not gadbench.is_symmetric(gadbench.load_graph(name, symmetrize=False, verbose=False)):
        value, names = reciprocity_covariate(name, graph)
        if int((value[~loop] == 1).sum()) > 0:
            covs['reciprocity'] = (value, names)
        covs['direction'] = (pair_evidence.direction(name, graph), {1: 'this node points to the other', 2: 'the other points to this node', 3: 'both directions'})
    if name in pair_evidence.RATED:
        given, received, pair = pair_evidence.ratings(name, graph)
        sign = lambda r: torch.where(r.isnan(), torch.zeros(r.numel(), dtype=torch.long), torch.where(r < 0, 2, 1))
        covs['pair rating'] = (sign(pair), {1: 'non-negative', 2: 'negative'})
        covs['rating this node gave'] = (sign(given), {1: 'non-negative', 2: 'negative'})
        covs['rating this node received'] = (sign(received), {1: 'non-negative', 2: 'negative'})
    covs['overlap'] = overlap_covariate(graph, device)

    def table(value, names):
        rows = {}
        for c, label in names.items():
            m = (value == c) & valid
            if int(m.sum()) == 0:
                continue
            from_a, from_n = m & (ys == 1), m & (ys == 0)
            h1 = float((yd[from_a] == 1).float().mean()) if int(from_a.sum()) else float('nan')
            h0 = float((yd[from_n] == 1).float().mean()) if int(from_n.sum()) else float('nan')
            rows[c] = {'name': label, 'share': float(m.sum()) / float(valid.sum()), 'edges': int(m.sum()), 'H_anomaly': h1, 'H_normal': h0,
                       'assortativity': h1 - h0 if h1 == h1 and h0 == h0 else 0.0, 'heterophily_at_anomaly': 1 - h1, 'heterophily_at_normal': h0,
                       'edges_from_anomalies': int(from_a.sum())}
        return rows

    pooled = table(torch.ones(src.numel(), dtype=torch.long), {1: 'all edges'})[1]
    rec['pooled'] = pooled

    def evaluate(w):
        """w: per-edge weight on the device, self-loops 1."""
        aw = w.abs()
        d = torch.zeros(n, device=device).index_add_(0, dst_d, aw)                              # includes the self-loop
        true_sign = torch.where(het_d, -1.0, 1.0)
        wrong = valid_d & (torch.sign(w) * true_sign < 0)
        measured = torch.zeros(n, device=device).index_add_(0, dst_d, aw * (valid_d | loop_d).float())   # weight whose truth is known
        f = torch.zeros(n, device=device).index_add_(0, dst_d, aw * wrong.float()) / measured.clamp(min=1e-9)
        # the same share among the edges only (no self-loop): does not shrink when all edge weights are scaled down
        edge_w = torch.zeros(n, device=device).index_add_(0, dst_d, aw * valid_d.float())
        edge_wrong = torch.zeros(n, device=device).index_add_(0, dst_d, aw * wrong.float())
        share = lambda m: float(edge_wrong[m].sum() / edge_w[m].sum().clamp(min=1e-9))
        kn = is_anom | is_norm
        wa, wn = d * is_anom.float(), d * is_norm.float()
        theta = float((d * 2 * f)[kn].sum() / d[kn].sum())
        out = {'edge_f_anomaly': share(is_anom), 'edge_f_normal': share(is_norm),
               'f_anomaly': float((wa * f).sum() / wa.sum()), 'f_normal': float((wn * f).sum() / wn.sum()),
               'f_anomaly_node_mean': float(f[is_anom].mean()), 'f_normal_node_mean': float(f[is_norm].mean()),
               'theta': theta, 'residual': float(((d * (2 * f - theta) ** 2)[kn].sum() / d[kn].sum()).sqrt()),
               'kept_degree_anomaly': float((d - 1)[is_anom].mean()), 'kept_degree_normal': float((d - 1)[is_norm].mean()),
               'no_edge_weight_anomaly': float(((d - 1) < 1e-6)[is_anom].float().mean()), 'no_edge_weight_normal': float(((d - 1) < 1e-6)[is_norm].float().mean()),
               'negative_weight_share': float(aw[(w < 0) & ~loop_d].sum() / aw[~loop_d].sum().clamp(min=1e-9))}
        spread = {k: [] for k in KS}
        for split in range(10):
            masks = gadbench.split_masks(graph, split)
            x0 = seed_vector(labels.to(device), masks[0].to(device))
            xs = lowpass_powers(g_dev, w, x0, KS)
            y_test = labels[masks[2].cpu()].numpy()
            for k in KS:
                spread[k].append(gadbench.evaluate(y_test, xs[k][masks[2].to(device)]))
        out['spreading'] = {str(k): {m: float(np.mean([s[m] for s in spread[k]])) for m in ('AUROC', 'AUPRC')} for k in KS}
        return out

    ones = torch.ones(src.numel(), device=device)
    rec['signatures']['unsigned'] = evaluate(ones)
    for cname, (value, names) in covs.items():
        rows = table(value, names)
        rec['covariates'][cname] = rows
        print('  covariate `{}`'.format(cname))
        for c, r in rows.items():
            print('    {:<22} share {:6.2%}  H[anomaly] {:.3f}  H[normal] {:.3f}  assortativity {:+.3f}  heterophily at an anomaly {:.3f} / at a normal node {:.3f}'.format(
                r['name'], r['share'], r['H_anomaly'], r['H_normal'], r['assortativity'], r['heterophily_at_anomaly'], r['heterophily_at_normal']), flush=True)
        r_of = torch.zeros(int(value.max()) + 1)
        for c, r in rows.items():
            r_of[c] = r['assortativity']
        weight = r_of[value].to(device)
        best = max(rows, key=lambda c: rows[c]['assortativity'])
        cands = {'W = r': weight, 'W = max(r, 0)': weight.clamp(min=0), 'W = atanh r': torch.atanh(weight.clamp(-0.999, 0.999)),
                 'only `{}`'.format(rows[best]['name']): (value == best).float().to(device)}
        for label, w in cands.items():
            w = torch.where(loop_d, ones, w)
            rec['signatures']['{}: {}'.format(cname, label)] = evaluate(w)
    print('  {:<44} {:>7} {:>7} {:>6} {:>6} {:>7} {:>7} {:>8} {:>8} {:>8} {:>8} | spreading AUROC / AUPRC at k = 1, 2, 4, 16'.format(
        'signature', 'edge fA', 'edge fN', 'f_A', 'f_N', 'theta', 'resid', 'deg A', 'deg N', 'noedge A', 'noedge N'))
    for label, s in rec['signatures'].items():
        print('  {:<44} {:7.3f} {:7.3f} {:6.3f} {:6.3f} {:7.3f} {:7.3f} {:8.1f} {:8.1f} {:8.1%} {:8.1%} | '.format(
            label, s['edge_f_anomaly'], s['edge_f_normal'], s['f_anomaly'], s['f_normal'], s['theta'], s['residual'], s['kept_degree_anomaly'], s['kept_degree_normal'],
            s['no_edge_weight_anomaly'], s['no_edge_weight_normal']) +
            '  '.join('{:.3f}/{:.3f}'.format(s['spreading'][str(k)]['AUROC'], s['spreading'][str(k)]['AUPRC']) for k in KS), flush=True)
    rec['time_s'] = time.time() - t0
    with open(os.path.join(out_dir, name + '.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    return rec


def summarize(out_dir):
    lines = ['# Step 0: audit of the pair covariates', '',
             'Analysis with all labels, no training. Signatures use the true assortativities: upper references for an estimator from 100 labels.', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.json')):
        r = json.load(open(os.path.join(out_dir, fname)))
        lines += ['## {}'.format(r['dataset']), '',
                  '{} nodes ({} labeled, anomaly rate {:.3f}), mean degree {:.1f}. Heterophilic edges {:.3f}; by chance at these degrees {:.3f}. '
                  'Pooled: P(neighbor is an anomaly) {:.3f} at an anomaly and {:.3f} at a normal node, assortativity {:+.3f}.'.format(
                      r['nodes'], r['nodes_known'], r['anomaly_rate'], r['mean_degree'], r['heterophilic_share'], r['heterophilic_share_by_chance'],
                      r['pooled']['H_anomaly'], r['pooled']['H_normal'], r['pooled']['assortativity']), '']
        for cname, rows in r['covariates'].items():
            lines += ['Covariate `{}`:'.format(cname), '', '| value | share of the edges | P(neighbor anomalous) at an anomaly | at a normal node | assortativity | heterophily at an anomaly | edges from anomalies |',
                      '| --- | --- | --- | --- | --- | --- | --- |']
            for c, v in rows.items():
                lines.append('| {} | {:.2%} | {:.3f} | {:.3f} | {:+.3f} | {:.3f} | {} |'.format(
                    v['name'], v['share'], v['H_anomaly'], v['H_normal'], v['assortativity'], v['heterophily_at_anomaly'], v['edges_from_anomalies']))
            lines.append('')
        lines += ['| signature | wrong-sign share of the edge weight: anomalies / normal | with the self-loop (f): anomalies / normal | θ | residual | kept degree: anomalies / normal | no edge weight: anomalies / normal | negative weight | spreading AUROC / AUPRC, k = 1 | k = 4 | k = 16 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for label, s in r['signatures'].items():
            sp = s['spreading']
            lines.append('| {} | {:.3f} / {:.3f} | {:.3f} / {:.3f} | {:.3f} | {:.3f} | {:.1f} / {:.1f} | {:.1%} / {:.1%} | {:.1%} | {:.3f} / {:.3f} | {:.3f} / {:.3f} | {:.3f} / {:.3f} |'.format(
                label, s['edge_f_anomaly'], s['edge_f_normal'], s['f_anomaly'], s['f_normal'], s['theta'], s['residual'], s['kept_degree_anomaly'], s['kept_degree_normal'],
                s['no_edge_weight_anomaly'], s['no_edge_weight_normal'],
                s['negative_weight_share'], sp['1']['AUROC'], sp['1']['AUPRC'], sp['4']['AUROC'], sp['4']['AUPRC'], sp['16']['AUROC'], sp['16']['AUPRC']))
        lines += ['', 'Time {:.0f} s.'.format(r['time_s']), '']
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='amazon,yelp,weibo,tolokers,questions,reddit')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/audit')
    args = p.parse_args()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        audit(name, device, args.out_dir)
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
