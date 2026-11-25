"""The edge calibrator with pair statistics as its features: Jaccard, Salton and the Ollivier-Ricci curvature bound.

Same folds, loss, scoring rule and Phase 2 as the paper's calibrator; only the descriptor (and, in one variant, the
target) changes:

    default                      |x_u - x_v|, x_u * x_v, cosine, degree statistics (the overlap statistics are zero on
                                 graphs above the size guard, Amazon included)
    features + structural        the default descriptor with Jaccard, Salton and the Ollivier bound filled in
    structural only              Jaccard, Salton, Ollivier bound and nothing else, the paper's target (E_2 and E_1)
    structural only, E2 target   the same three inputs trained on the doubly-labeled edges only, whose target is the
                                 true edge type (the E_1 target says "touches a labeled anomaly", which is a node property)

Per calibrator: the tests of edge_structure_probe.py (analysis, all labels), labels spread through the signed operator
(no training), and the trained model at eta = 0.5 and 1 against eta = 0.

    python ec_structural_features.py --datasets amazon --splits 0-2 --out_dir ../../output/phase1/ec_structural
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import gadbench
import main_gadbench as mg
from edge_calibration import build_edge_descriptors, cross_fitted_edge_calibration
from edge_structure_probe import evaluate, pair_statistics
from radius_extension import lowpass_powers, seed_vector, synthetic

VARIANTS = ('default', 'features + structural', 'structural only', 'structural only, E2 target')
KEYS = ('Jaccard', 'Salton', 'Ollivier curvature (Jost-Liu bound)')


def descriptors(graph, off, stats):
    """The three pair statistics on every edge of the graph (0 on self-loops), standardized over the non-loop edges."""
    cols = []
    for key in KEYS:
        v = torch.nan_to_num(stats[key].float(), nan=0.0, posinf=0.0, neginf=0.0)
        full = torch.zeros(graph.num_edges())
        full[off] = (v - v.mean()) / v.std().clamp(min=1e-6)
        cols.append(full)
    structural = torch.stack(cols, 1)
    src, dst = graph.edges()
    log_deg = torch.log1p(graph.in_degrees().float().clamp(min=1))
    degree = torch.stack([log_deg[src] + log_deg[dst], (log_deg[src] - log_deg[dst]).abs()], 1)
    combined = build_edge_descriptors(graph, graph.ndata['feature'], torch.cat([degree, structural], 1))
    return structural, combined


def calibrate(graph, labels, train_mask, seed, device, variant, structural, combined):
    cfg = mg.default_config()
    kw = dict(k=cfg.edge_folds, hidden_dim=cfg.edge_hidden, epochs=cfg.edge_epochs, lr=cfg.edge_lr, weight_decay=cfg.edge_wd,
              seed=seed, max_edges_for_common_neighbors=cfg.max_edges_cn, device=device, pos_weight=False,
              train_on_self_loops=False)
    gadbench.set_seed(seed)
    if variant == 'default':
        return cross_fitted_edge_calibration(graph, graph.ndata['feature'], labels, train_mask, edge_target='e1e2', **kw)
    if variant == 'features + structural':
        return cross_fitted_edge_calibration(graph, graph.ndata['feature'], labels, train_mask, edge_target='e1e2', descriptor=combined, **kw)
    target = 'e2' if variant.endswith('E2 target') else 'e1e2'
    return cross_fitted_edge_calibration(graph, graph.ndata['feature'], labels, train_mask, edge_target=target, descriptor=structural, **kw)


def run_split(name, graph, labels, known, split, device, pre):
    seed = gadbench.trial_seed(split)
    masks = gadbench.random_split(labels, known, np.random.RandomState(split)) if name == 'synthetic' else gadbench.split_masks(graph, split)
    train = masks[0].cpu()
    off, s, d, stats, structural, combined = pre
    n = graph.num_nodes()
    t = (labels[s] != labels[d]).float()
    valid = known[s] & known[d]
    test_nodes = masks[2].cpu().nonzero(as_tuple=True)[0]
    rng = np.random.RandomState(split)
    order = torch.argsort(d)
    start = torch.searchsorted(d[order], torch.arange(n + 1))
    node_edges = {}
    for cls in (1, 0):
        nodes = test_nodes[labels[test_nodes] == cls]
        nodes = nodes[torch.tensor(rng.permutation(len(nodes))[:150])]
        node_edges[cls] = [e[valid[e]] for e in (order[start[u]:start[u + 1]] for u in nodes.tolist())]

    graph_dev, labels_dev = graph.to(device), labels.to(device)
    y_test = labels[masks[2].cpu()].numpy()
    x0 = seed_vector(labels_dev, masks[0].to(device))
    src, dst = graph.edges()
    loop = (src == dst).to(device)

    def train_model(q, eta):
        gadbench.set_seed(seed)
        r = mg.train_node_model(graph_dev, labels_dev, masks, q, mg.default_config(fix_eta=True, eta_init=float(eta)), device)
        return {'AUPRC': r['test']['AUPRC'], 'AUROC': r['test']['AUROC'], 'r_minus': r['r_minus']}

    rec = {'dataset': name, 'split': split, 'variants': {}}
    t0 = time.time()
    for variant in VARIANTS:
        t1 = time.time()
        q, diag = calibrate(graph, labels.cpu(), train, seed, device, variant, structural, combined)
        phase1 = time.time() - t1
        row = evaluate(q.cpu()[off], s, d, t, valid, labels, test_nodes, node_edges, n)
        row['sign_right_heterophilic'] = float((q.cpu()[off][valid & (t > 0.5)] > 0.5).float().mean())
        row['sign_right_homophilic'] = float((q.cpu()[off][valid & (t < 0.5)] <= 0.5).float().mean())
        w = torch.where(loop, torch.ones_like(q), 1.0 - 2.0 * q)
        spread = lowpass_powers(graph_dev, w, x0, ks=(1, 16))
        row['spread'] = {str(k): gadbench.evaluate(y_test, x[masks[2].to(device)])['AUROC'] for k, x in spread.items()}
        if 'eta0' not in rec:
            rec['eta0'] = train_model(q, 0.0)
        row['eta0.5'], row['eta1'] = train_model(q, 0.5), train_model(q, 1.0)
        row.update({'phase1_time_s': phase1, 'num_E2': diag.get('num_E_LL'), 'trained_folds': diag.get('num_trained_folds')})
        rec['variants'][variant] = row
    rec['time_s'] = time.time() - t0
    print('{} split {} done in {:.0f} s'.format(name, split, rec['time_s']), flush=True)
    return rec


def report(records):
    m = lambda f: np.nanmean([f(r) for r in records])
    sd = lambda f: np.nanstd([f(r) for r in records])
    print('\n## {} ({} splits)\n'.format(records[0]['dataset'], len(records)))
    print('Edge scores (AUROC against true heterophily; the node mean against the node class). Analysis, all labels.\n')
    print('| Calibrator | pooled | node mean as a class score | inside an anomaly\'s edges | inside a normal node\'s edges | pair-specific: pooled | '
          'pair-specific: inside anomaly / normal | sign right on heterophilic / homophilic edges |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for v in VARIANTS:
        g = lambda key: m(lambda r: r['variants'][v][key])
        print('| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} / {:.3f} | {:.1f}% / {:.1f}% |'.format(
            v, g('edge_auroc'), g('node_mean_auroc'), g('within_anomalies'), g('within_normal'), g('edge_auroc_without_node_means'),
            g('within_anomalies_resid'), g('within_normal_resid'), 100 * g('sign_right_heterophilic'), 100 * g('sign_right_homophilic')))
    base = m(lambda r: r['eta0']['AUPRC'])
    print('\nDetection. Test AUPRC in percent, mean ± standard deviation over splits; η = 0: {:.2f} ± {:.2f} (AUROC {:.2f}).\n'.format(
        100 * base, 100 * sd(lambda r: r['eta0']['AUPRC']), 100 * m(lambda r: r['eta0']['AUROC'])))
    print('| Calibrator | η = 0.5: AUPRC (Δ) | η = 1: AUPRC (Δ) | η = 1: AUROC | negative edges at η = 1 | label spreading AUROC, k = 1 / 16 | Phase 1 time |')
    print('| --- | --- | --- | --- | --- | --- | --- |')
    for v in VARIANTS:
        cell = lambda key: '{:.2f} ± {:.2f} ({:+.2f})'.format(
            100 * m(lambda r: r['variants'][v][key]['AUPRC']), 100 * sd(lambda r: r['variants'][v][key]['AUPRC']),
            100 * m(lambda r: r['variants'][v][key]['AUPRC'] - r['eta0']['AUPRC']))
        print('| {} | {} | {} | {:.2f} | {:.2f}% | {:.3f} / {:.3f} | {:.1f} s |'.format(
            v, cell('eta0.5'), cell('eta1'), 100 * m(lambda r: r['variants'][v]['eta1']['AUROC']),
            100 * m(lambda r: r['variants'][v]['eta1']['r_minus']), m(lambda r: r['variants'][v]['spread']['1']),
            m(lambda r: r['variants'][v]['spread']['16']), m(lambda r: r['variants'][v]['phase1_time_s'])))
    print('\nDoubly-labeled edges per split (directed): {:.0f}.'.format(m(lambda r: r['variants']['default']['num_E2'])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='amazon')
    p.add_argument('--splits', type=str, default='0-2')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/phase1/ec_structural')
    args = p.parse_args()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        records, pre, graph = [], None, None
        for split in mg.parse_trials(args.splits):
            if name == 'synthetic' or graph is None:
                graph = synthetic(split, m=16) if name == 'synthetic' else gadbench.load_graph(name)
                off, s, d, stats = pair_statistics(graph, device, diffusion_2=False)
                pre = (off, s, d, stats) + descriptors(graph, off, stats)
            labels = graph.ndata['label']
            known = torch.ones(graph.num_nodes(), dtype=torch.bool) if name == 'synthetic' else gadbench.known_label_mask(graph)
            records.append(run_split(name, graph, labels, known, split, device, pre))
        with open(os.path.join(args.out_dir, name + '.json'), 'w') as f:
            json.dump(records, f)
        report(records)


if __name__ == '__main__':
    main()
