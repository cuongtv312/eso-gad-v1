"""ESO-GAD against ESO-GAD-C: the paper's pipeline with off-manifold edge columns added to the calibrator.

Both methods use the paper's settings: the calibrator's rule and loss, the learned eta (started at 0.5), the
Beta-wavelet bank, the GADBench semi-supervised protocol, the shipped splits and one seed per split. The ONLY
difference is the descriptor of the edge calibrator:

    ESO-GAD      z_uv = [|x_u - x_v|, x_u * x_v, cos, structural statistics]
    ESO-GAD-C    z_uv plus eight off-manifold columns (offmanifold.py), built per fold model without that fold's labels

References and controls on the same splits and seeds:
    BWGNN                         eta = 0, same code
    ESO-GAD-C, columns permuted   the added columns permuted over the pairs: does it matter WHICH edge gets which value?

Edge-level numbers are analysis with all labels on held-out edges (both endpoints outside the training set).

    python run_esogad_c.py --datasets synthetic --splits 0-1 --out_dir /tmp/esogad_c      # check
    python run_esogad_c.py --check leak                                                    # CPU
    python run_esogad_c.py --datasets weibo,reddit --out_dir ../../output/z2/esogad_c
    python run_esogad_c.py --summarize ../../output/z2/esogad_c
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import gadbench
import main_gadbench as mg
import offmanifold as om
from edge_calibration import stratified_fold_assignment

METHODS = ('ESO-GAD', 'ESO-GAD-C', 'ESO-GAD-C, columns permuted')


def load(name):
    if name != 'synthetic':
        graph = gadbench.load_graph(name, verbose=False)
        return graph, gadbench.known_label_mask(graph)
    from radius_extension import synthetic
    graph = synthetic(0, n=1500, m=8)
    n = graph.num_nodes()
    tm, vm, sm = [torch.zeros(n, 20, dtype=torch.bool) for _ in range(3)]
    for c in range(20):
        tm[:, c], vm[:, c], sm[:, c] = gadbench.random_split(graph.ndata['label'], torch.ones(n, dtype=torch.bool), np.random.RandomState(c))
    graph.ndata['train_masks'], graph.ndata['val_masks'], graph.ndata['test_masks'] = tm, vm, sm
    return graph, torch.ones(n, dtype=torch.bool)


class HeldOut:
    """Edges with both endpoints outside the training set (and with known labels); analysis only."""

    def __init__(self, graph, labels, known, train_mask, seed, max_edges=1_000_000):
        src, dst = graph.edges()
        ok = (src != dst) & known[src] & known[dst] & ~train_mask[src] & ~train_mask[dst]
        idx = ok.nonzero(as_tuple=True)[0]
        if idx.numel() > max_edges:
            idx = idx[torch.randperm(idx.numel(), generator=torch.Generator().manual_seed(seed))[:max_edges]]
        self.idx = idx
        ys, yd = labels[src[idx]], labels[dst[idx]]
        self.t = (ys != yd).numpy()
        self.aa, self.nn = ((ys == 1) & (yd == 1)).numpy(), ((ys == 0) & (yd == 0)).numpy()
        self.at_anomaly, self.at_normal = (yd == 1).numpy(), (yd == 0).numpy()          # by the receiving node

    def metrics(self, q, eta):
        q = q.detach().cpu()[self.idx].numpy()
        t, an = self.t, self.t
        out = {'auroc': float(roc_auc_score(t, q)), 'auprc': float(average_precision_score(t, q)), 'brier': float(((q - t) ** 2).mean()),
               'mean_nn': float(q[self.nn].mean()), 'mean_aa': float(q[self.aa].mean()) if self.aa.any() else float('nan'), 'mean_an': float(q[an].mean())}
        both = an | self.aa
        out['p_an_gt_aa'] = float(roc_auc_score(an[both], q[both])) if self.aa.any() and an[both].any() and not an[both].all() else float('nan')
        # the audit's gate quantity under W = 1 - 2 eta q: share of the edge weight with the wrong sign, by class of the node
        for tag, strength in (('learned', eta), ('eta1', 1.0)):
            w = 1.0 - 2.0 * strength * q
            wrong = np.abs(w) * ((w < 0) != t)
            for cls, mask in (('anomaly', self.at_anomaly), ('normal', self.at_normal)):
                out['wrong_share_{}_{}'.format(cls, tag)] = float(wrong[mask].sum() / max(np.abs(w)[mask].sum(), 1e-12))
            out['negative_share_' + tag] = float((w < 0).mean())
        return out


def budget_masks(graph, labels, split, budget, largest):
    """Nested labeled sets for the label-budget sweep. The shipped split gives the first 100 training labels and the
    validation set. `largest - 100` further nodes (20% anomalies, as in the shipped sets) are drawn once from the
    shipped test set; a budget takes the first `budget - 100` of them. The test set is the shipped one minus ALL the
    drawn nodes, so it is the same for every budget of a split."""
    train, val, test = (m.clone() for m in gadbench.split_masks(graph, split))
    extra = largest - 100
    if extra <= 0:
        return train, val, test
    rng = np.random.RandomState(1000 + split)
    pool = test.numpy()
    y = labels.cpu().numpy()
    anomalies = rng.permutation(np.where(pool & (y == 1))[0])[:extra // 5]
    normals = rng.permutation(np.where(pool & (y == 0))[0])[:extra - extra // 5]
    test[torch.from_numpy(np.concatenate([anomalies, normals]))] = False
    take = budget - 100
    chosen = np.concatenate([anomalies[:take // 5], normals[:take - take // 5]])
    train[torch.from_numpy(chosen)] = True
    return train, val, test


def run_split(name, graph, labels, known, split, device, cache, masks=None, r=32):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split) if masks is None else masks
    train_mask = masks[0].cpu()
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    cfg = mg.default_config(learn_eta=True)                       # the paper's setting: eta trained with the node loss from 0.5
    base = mg.default_config(fix_eta=True, eta_init=0.0)
    held = HeldOut(graph, labels.cpu(), known.cpu(), train_mask, seed)
    src, dst = graph_dev.edges()
    loop = src == dst
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    rec = {'dataset': name, 'split': split, 'methods': {}, 'phase1': {}}

    # label-free charts, once per graph
    if ('charts', r) not in cache:
        t0 = time.time()
        cache[('charts', r)] = om.fit_charts(graph, graph.ndata['feature'], device, r=r)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        cache[('charts_time_s', r)] = time.time() - t0
    if 'pair' not in cache:
        cache['pair'] = mg.undirected_pair_index(graph).to(device)
    charts = cache[('charts', r)]
    rec['charts_time_s'] = cache[('charts_time_s', r)]
    rec.update({'r': charts['r'], 'tangent_rank': charts['k'], 'train_labels': int(train_mask.sum()), 'train_anomalies': int(labels[train_mask].sum()),
                'test_nodes': int(masks[2].sum())})

    t0 = time.time()
    fold_of = stratified_fold_assignment(labels.cpu(), train_mask, cfg.edge_folds, seed)       # the calibrator's own folds
    cols, ells = om.fold_columns(graph, charts, labels, train_mask, fold_of, cfg.edge_folds)
    rec['columns_time_s'] = time.time() - t0
    permuted = om.permute_over_pairs(cols, cache['pair'], loop, torch.Generator().manual_seed(seed + 5))

    # what the added quantities know by themselves (all labels; analysis)
    test = masks[2].cpu()
    y_test = labels[test].numpy()
    ell_mean = torch.stack(ells).mean(0).cpu()
    rec['evidence_node_auroc'] = float(roc_auc_score(y_test, ell_mean[test].numpy()))
    rec['off_node_auroc'] = float(roc_auc_score(y_test, charts['off'].cpu()[test].numpy()))
    rec['out_node_auroc'] = float(roc_auc_score(y_test, charts['out'].cpu()[test].numpy())) if float(charts['out'].max()) > 0 else float('nan')
    col_mean = torch.stack(cols).mean(0).cpu()[held.idx].numpy()
    rec['column_edge_auroc'] = {om.NAMES[i]: float(roc_auc_score(held.t, col_mean[:, i])) for i in range(len(om.NAMES))}

    def phase2(q, config):
        gadbench.set_seed(seed)
        t0 = time.time()
        r = mg.train_node_model(graph_dev, labels_dev, masks, q, config, device)
        return {'test': r['test'], 'val': r['val'], 'eta': r['eta'], 'r_minus': r['r_minus'], 'epoch': r['epoch'], 'time_s': time.time() - t0}

    def pipeline(columns):
        gadbench.set_seed(seed)
        t0 = time.time()
        q, diag, _ = mg.calibrate(graph, labels.cpu(), train_mask, cfg, seed, device, known, fold_columns=columns)
        p1 = time.time() - t0
        out = phase2(q, cfg)
        out.update({'phase1_time_s': p1, 'edge': held.metrics(q, out['eta']), 'trained_folds': diag.get('num_trained_folds')})
        return out

    any_q = torch.zeros(src.numel(), device=device)
    rec['methods']['BWGNN'] = phase2(any_q, base)
    rec['methods']['ESO-GAD'] = pipeline(None)
    rec['methods']['ESO-GAD-C'] = pipeline(cols)
    rec['methods']['ESO-GAD-C, columns permuted'] = pipeline(permuted)
    rec['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    m = rec['methods']
    print('{} split {}: AUPRC BWGNN {:.4f} | ESO-GAD {:.4f} (eta {:.2f}) | ESO-GAD-C {:.4f} (eta {:.2f}) | permuted {:.4f} || edge AUROC {:.3f} -> {:.3f}; '
          'evidence as a node score: AUROC {:.3f} | phase 1 {:.1f}s -> {:.1f}s'.format(
              name, split, m['BWGNN']['test']['AUPRC'], m['ESO-GAD']['test']['AUPRC'], m['ESO-GAD']['eta'], m['ESO-GAD-C']['test']['AUPRC'],
              m['ESO-GAD-C']['eta'], m['ESO-GAD-C, columns permuted']['test']['AUPRC'], m['ESO-GAD']['edge']['auroc'], m['ESO-GAD-C']['edge']['auroc'],
              rec['evidence_node_auroc'], m['ESO-GAD']['phase1_time_s'], m['ESO-GAD-C']['phase1_time_s']), flush=True)
    return rec


def _paired(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(b, float) - np.asarray(a, float)
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = float('nan')
    return 100 * d.mean(), int((d > 1e-9).sum()), int((d < -1e-9).sum()), p


def summarize(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# ESO-GAD against ESO-GAD-C (off-manifold edge columns)', '',
             'Paper settings: learned η from 0.5, GADBench semi-supervised protocol, shipped splits, one seed per split. Edge-level numbers: analysis with all labels on held-out edges.', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        rs = sorted((json.loads(l) for l in open(os.path.join(out_dir, fname))), key=lambda r: r['split'])
        col = lambda f: np.array([f(r) for r in rs], float)
        ms = lambda v, s=100.0, d=2: '{:.{d}f} ± {:.{d}f}'.format(s * np.nanmean(v), s * np.nanstd(v), d=d)
        lines += ['## {} ({} splits{})'.format(rs[0].get('tag', rs[0]['dataset']), len(rs),
                                               '; {} training labels with {} anomalies, {} chart directions, {} test nodes'.format(
                                                   rs[0]['train_labels'], rs[0]['train_anomalies'], rs[0]['r'], rs[0]['test_nodes']) if 'train_labels' in rs[0] else ''),
                  '', '**Detection** (test, percent).', '',
                  '| Method | AUROC | AUPRC | Rec@K | learned η | negative edges | Δ AUPRC vs BWGNN (wins / losses, p) | Δ AUPRC vs ESO-GAD (wins / losses, p) |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        base = col(lambda r: r['methods']['BWGNN']['test']['AUPRC'])
        eso = col(lambda r: r['methods']['ESO-GAD']['test']['AUPRC'])
        for key in ('BWGNN',) + METHODS:
            g = lambda f: col(lambda r: f(r['methods'][key]))
            v = g(lambda m: m['test']['AUPRC'])
            cell = lambda ref: '{:+.2f} ({} / {}, {:.3f})'.format(*_paired(ref, v))
            lines.append('| {} | {} | {} | {} | {} | {} | {} | {} |'.format(
                key, ms(g(lambda m: m['test']['AUROC'])), ms(v), ms(g(lambda m: m['test']['RecK'])), ms(g(lambda m: m['eta']), 1.0, 3),
                ms(g(lambda m: m['r_minus'])) + '%', '' if key == 'BWGNN' else cell(base), '' if key in ('BWGNN', 'ESO-GAD') else cell(eso)))
        lines += ['', 'Epoch of the selected model (0 = after one gradient step), per split: BWGNN {}; ESO-GAD {}; ESO-GAD-C {}.'.format(
            [r['methods']['BWGNN']['epoch'] for r in rs], [r['methods']['ESO-GAD']['epoch'] for r in rs], [r['methods']['ESO-GAD-C']['epoch'] for r in rs])]
        lines += ['', '**Edge scores.** "Wrong-sign share" is the share of a node\'s edge weight whose sign under W = 1 − 2ηq disagrees with the truth (η = 1; with W = 1 it is the heterophily of the node).', '',
                  '| Calibrator | edge AUROC | edge AUPRC | Brier | mean q on NN / AA / AN | P(AN > AA) | wrong-sign share at anomalies / normal nodes (η = 1) | negative edges at η = 1 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for key in METHODS:
            g = lambda f: col(lambda r: r['methods'][key]['edge'][f])
            lines.append('| {} | {} | {} | {} | {:.3f} / {:.3f} / {:.3f} | {} | {:.3f} / {:.3f} | {}% |'.format(
                key, ms(g('auroc'), 1.0, 3), ms(g('auprc'), 1.0, 3), ms(g('brier'), 1.0, 4), np.nanmean(g('mean_nn')), np.nanmean(g('mean_aa')), np.nanmean(g('mean_an')),
                ms(g('p_an_gt_aa'), 1.0, 3), np.nanmean(g('wrong_share_anomaly_eta1')), np.nanmean(g('wrong_share_normal_eta1')), ms(g('negative_share_eta1'))))
        lines += ['', 'The added quantities by themselves: the node evidence ℓ as an anomaly score on the test nodes, AUROC {}; the label-free distance from the local tangent space, AUROC {}; the label-free distance from the principal subspace, AUROC {}. '
                  'Edge AUROC of each column for heterophily: {}.'.format(ms(col(lambda r: r['evidence_node_auroc']), 1.0, 3), ms(col(lambda r: r['off_node_auroc']), 1.0, 3), ms(col(lambda r: r.get('out_node_auroc', float('nan'))), 1.0, 3),
                                                                        ', '.join('{} {:.3f}'.format(k, np.mean([r['column_edge_auroc'][k] for r in rs])) for k in om.NAMES)), '',
                  '**Time per split** (s): charts {:.2f} once per graph; columns {:.2f}; Phase 1 ESO-GAD {:.2f}, ESO-GAD-C {:.2f}; Phase 2 ESO-GAD {:.2f}, ESO-GAD-C {:.2f}, BWGNN {:.2f}. Peak {:.1f} GB.'.format(
                      rs[0]['charts_time_s'], col(lambda r: r['columns_time_s']).mean(), col(lambda r: r['methods']['ESO-GAD']['phase1_time_s']).mean(),
                      col(lambda r: r['methods']['ESO-GAD-C']['phase1_time_s']).mean(), col(lambda r: r['methods']['ESO-GAD']['time_s']).mean(),
                      col(lambda r: r['methods']['ESO-GAD-C']['time_s']).mean(), col(lambda r: r['methods']['BWGNN']['time_s']).mean(), max(r['peak_gpu_gb'] for r in rs)), '']
    # one row per configuration, when the folder holds a sweep
    files = sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl') and '_n' in f)
    if files:
        lines += ['## Sweep', '', '| configuration | labels (anomalies) | chart directions | evidence ℓ: node AUROC | edge AUROC: ESO-GAD → C | AUPRC: BWGNN | ESO-GAD | ESO-GAD-C | permuted | C − ESO-GAD (wins / losses, p) | C − permuted (wins / losses, p) | C − BWGNN (wins / losses, p) |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        rows = []
        for fname in files:
            rs = sorted((json.loads(l) for l in open(os.path.join(out_dir, fname))), key=lambda r: r['split'])
            g = lambda k: np.array([r['methods'][k]['test']['AUPRC'] for r in rs])
            b, e, c, pm = g('BWGNN'), g('ESO-GAD'), g('ESO-GAD-C'), g('ESO-GAD-C, columns permuted')
            cell = lambda ref: '{:+.2f} ({} / {}, {:.3f})'.format(*_paired(ref, c))
            rows.append((rs[0]['dataset'], rs[0]['train_labels'], rs[0]['r'], '| {} | {} ({}) | {} | {:.3f} | {:.3f} → {:.3f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {} | {} | {} |'.format(
                fname[:-6], rs[0]['train_labels'], rs[0]['train_anomalies'], rs[0]['r'], np.mean([r['evidence_node_auroc'] for r in rs]),
                np.mean([r['methods']['ESO-GAD']['edge']['auroc'] for r in rs]), np.mean([r['methods']['ESO-GAD-C']['edge']['auroc'] for r in rs]),
                100 * b.mean(), 100 * e.mean(), 100 * c.mean(), 100 * pm.mean(), cell(e), cell(pm), cell(b))))
        lines += [row[3] for row in sorted(rows, key=lambda x: (x[0], x[1], -x[2]))] + ['']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def leak_check():
    """Flip every label outside the training set of the synthetic graph: columns and scores must not change."""
    graph, known = load('synthetic')
    labels, dev = graph.ndata['label'], torch.device('cpu')
    train_mask = gadbench.split_masks(graph, 0)[0].cpu()
    cfg = mg.default_config(learn_eta=True)
    charts = om.fit_charts(graph, graph.ndata['feature'], dev)

    def pipeline(lab):
        fold_of = stratified_fold_assignment(lab, train_mask, cfg.edge_folds, 5)
        cols, _ = om.fold_columns(graph, charts, lab, train_mask, fold_of, cfg.edge_folds)
        gadbench.set_seed(5)
        q, _, _ = mg.calibrate(graph, lab, train_mask, cfg, 5, dev, known, fold_columns=cols)
        return cols + [q]
    flipped = torch.where(train_mask, labels, 1 - labels)
    same = [bool(torch.equal(a, b)) for a, b in zip(pipeline(labels), pipeline(flipped))]
    print('labels outside the training set flipped: the five fold columns and the scores are identical:', same)
    assert all(same)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='weibo,reddit')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/esogad_c')
    p.add_argument('--summarize', type=str, default=None)
    p.add_argument('--check', type=str, default=None, choices=('leak',))
    p.add_argument('--budgets', type=str, default=None,
                   help='label-budget sweep, e.g. 100,300,1000: nested labeled sets on a common test set (budget_masks). '
                        'Default: the shipped 100-label splits as they are')
    p.add_argument('--r', type=str, default='32', help='number of principal directions of the charts; several values separated by commas')
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    if args.check == 'leak':
        return leak_check()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    budgets = [int(b) for b in args.budgets.split(',')] if args.budgets else [None]
    ranks = [int(x) for x in args.r.split(',')]
    for name in args.datasets.split(','):
        graph, known = load(name)
        labels = graph.ndata['label']
        cache = {}
        for budget in budgets:
            for r in ranks:
                tag = name if budget is None and r == 32 else '{}_n{}_r{}'.format(name, budget or 100, r)
                path = os.path.join(args.out_dir, tag + '.jsonl')
                done = {json.loads(l)['split'] for l in open(path)} if os.path.exists(path) else set()
                for split in mg.parse_trials(args.splits):
                    if split in done:
                        continue
                    masks = None if budget is None else budget_masks(graph, labels, split, budget, max(budgets))
                    rec = run_split(name, graph, labels, known, split, device, cache, masks=masks, r=r)
                    rec['tag'] = tag
                    with open(path, 'a') as f:
                        f.write(json.dumps(rec) + '\n')
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
