"""Two phases with a label-propagation warm-up as Phase 1 (ESO-LP), against BWGNN and ESO-GAD.

Phase 1 (lp_warmup.py): beliefs from label propagation, cross-fitted on the calibrator's folds, and the XOR edge
heterophily q_uv = a_u (1 - a_v) + a_v (1 - a_u). Beliefs are recalibrated on the out-of-fold beliefs of the training
nodes (lp_warmup.platt). The propagation strength alpha is chosen per split from ALPHAS by the validation AUPRC of
the belief (ties to the smaller alpha). Phase 2: the paper's signed wavelet bank.

Runs per split (same seed, GADBench semi-supervised protocol):
    BWGNN                                   eta = 0
    ESO-GAD                                 the paper's calibrator, learned eta from 0.5
    LP | warm-up + LP                       learned eta from 0.5, and eta = 1 (the full product-form signature)
    ..., hard signs                         pseudo-labels (belief above 1/2), W = +1 / -1 by whether they agree
    warm-up only, eta = 1                   the warm-up posterior without propagation: what does propagation add?
    ..., beliefs permuted, eta = 1          control: the same beliefs given to other nodes
    ..., magnitudes only                    control: |W|, signs dropped (Z2: the signs of a product form are a gauge)
    true signs                              oracle reference, all labels; not a method

Analysis with all labels: the belief as an anomaly score on the test nodes, held-out edge scores, and how fast the
class contrast decays when the TRUE labels are propagated (z2/lp_warmup.md, statement L1).

    python run_lp_warmup.py --check theory                                                  # CPU, synthetic
    python run_lp_warmup.py --datasets synthetic --splits 0-1 --repeats 1 --out_dir /tmp/lp   # check
    python run_lp_warmup.py --datasets reddit,weibo,tolokers,questions,amazon,yelp --repeats 3 --out_dir ../../output/z2/lp_warmup
    python run_lp_warmup.py --summarize ../../output/z2/lp_warmup
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import gadbench
import lp_warmup as lp
import main_gadbench as mg
from edge_calibration import cross_fitted_node_posterior, stratified_fold_assignment
from run_esogad_c import HeldOut, _paired, load

ALPHAS = (0.5, 0.9, 0.99)
STEPS = 20
SOURCES = ('LP', 'warm-up + LP')
METHODS = ('BWGNN', 'ESO-GAD', 'LP, learned η', 'LP, η = 1', 'LP, hard signs', 'warm-up + LP, learned η', 'warm-up + LP, η = 1',
           'warm-up + LP, hard signs', 'warm-up only, η = 1',
           'LP, beliefs permuted, η = 1', 'warm-up + LP, beliefs permuted, η = 1', 'LP, magnitudes only', 'warm-up + LP, magnitudes only',
           'true signs (oracle)')


def _scores(y, s):
    return {'AUROC': float(roc_auc_score(y, s)), 'AUPRC': float(average_precision_score(y, s))}


@torch.no_grad()
def contrast_decay(graph, labels, known, device, hops=3):
    """c_k = E[(P^k y)_u | anomaly] - E[(P^k y)_u | normal] with P the mean over the neighbours (no self-loop, known
    labels only). In a two-class block model c_k = r^k with r = c_1 the assortativity. All labels: analysis."""
    src, dst = (e.to(device) for e in graph.edges())
    known, y = known.to(device), labels.to(device).double()
    keep = (src != dst) & known[src] & known[dst]
    src, dst = src[keep], dst[keep]
    n = y.shape[0]
    deg = torch.zeros(n, dtype=torch.float64, device=device).index_add_(0, dst, torch.ones(src.numel(), dtype=torch.float64, device=device))
    ok = known & (deg > 0)
    x, out = y.clone(), []
    for _ in range(hops):
        x = torch.zeros_like(x).index_add_(0, dst, x[src]) / deg.clamp(min=1.0)
        out.append(float(x[ok & (y == 1)].mean() - x[ok & (y == 0)].mean()))
    return out


def run_split(name, graph, labels, known, split, device, cache):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split)
    train_mask, val_mask, test_mask = (m.cpu() for m in masks)
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    learned = mg.default_config(learn_eta=True)                   # the paper's setting
    base = mg.default_config(fix_eta=True, eta_init=0.0)
    full = mg.default_config(fix_eta=True, eta_init=1.0)
    held = HeldOut(graph, labels.cpu(), known.cpu(), train_mask, seed)
    src, dst = graph_dev.edges()
    loop = src == dst
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    if 'contrast' not in cache:
        cache['contrast'] = contrast_decay(graph, labels, known, device)
    rec = {'dataset': name, 'split': split, 'methods': {}, 'beliefs': {}, 'edge': {}, 'contrast': cache['contrast']}
    y_val, y_test = labels[val_mask].numpy(), labels[test_mask].numpy()

    # ---- Phase 1: the warm-up
    t0 = time.time()
    k = learned.edge_folds
    fold_of = stratified_fold_assignment(labels.cpu(), train_mask, k, seed)
    gadbench.set_seed(seed)
    pi_folds, pi_oof = cross_fitted_node_posterior(graph.ndata['feature'], labels, train_mask, fold_of, k, device=device)
    rec['warmup_time_s'] = time.time() - t0
    rec['beliefs']['warm-up only'] = dict(_scores(y_test, pi_oof.cpu()[test_mask].numpy()), val_AUPRC=float(average_precision_score(y_val, pi_oof.cpu()[val_mask].numpy())))
    chosen = {}
    t0 = time.time()
    for source in SOURCES:
        best = None
        for alpha in ALPHAS:
            _, a = lp.cross_fitted_beliefs(graph_dev, labels_dev, train_mask, fold_of, k, alpha, STEPS,
                                           warm_folds=None if source == 'LP' else pi_folds, device=device)
            a, slope = lp.platt(a, labels_dev, train_mask)
            a_cpu = a.cpu()
            val = float(average_precision_score(y_val, a_cpu[val_mask].numpy()))
            rec['beliefs']['{}, α = {:g}'.format(source, alpha)] = dict(_scores(y_test, a_cpu[test_mask].numpy()), val_AUPRC=val, slope=slope)
            if best is None or val > best[0] + 1e-12:
                best = (val, alpha, a, slope)
        chosen[source] = best[2]
        pseudo = (best[2].cpu()[test_mask] > 0.5).numpy()
        rec['beliefs'][source] = dict(_scores(y_test, best[2].cpu()[test_mask].numpy()), alpha=best[1], val_AUPRC=best[0], slope=best[3],
                                      believed_anomalous=float(pseudo.mean()),
                                      pseudo_precision=float(y_test[pseudo].mean()) if pseudo.any() else float('nan'),
                                      pseudo_recall=float(pseudo[y_test == 1].mean()))
    rec['lp_time_s'] = time.time() - t0
    # reach of the seeds: share of the test nodes with a labeled neighbour
    seed_nb = torch.zeros(labels.shape[0], device=device).index_add_(0, dst[~loop], train_mask.to(device).float()[src[~loop]])
    rec['test_nodes_with_a_labeled_neighbour'] = float((seed_nb.cpu()[test_mask] > 0).float().mean())

    def phase2(q, config):
        gadbench.set_seed(seed)
        t0 = time.time()
        r = mg.train_node_model(graph_dev, labels_dev, masks, q, config, device)
        return {'test': r['test'], 'val': r['val'], 'eta': r['eta'], 'r_minus': r['r_minus'], 'epoch': r['epoch'], 'time_s': time.time() - t0}

    def from_weights(w):                                          # W = w at eta = 1
        return phase2(torch.where(loop, torch.zeros_like(w), (1.0 - w) / 2.0), full)

    m = rec['methods']
    m['BWGNN'] = phase2(torch.zeros(src.numel(), device=device), base)
    gadbench.set_seed(seed)
    t0 = time.time()
    q_cal, _, _ = mg.calibrate(graph, labels.cpu(), train_mask, learned, seed, device, known)
    rec['calibrator_time_s'] = time.time() - t0
    m['ESO-GAD'] = phase2(q_cal, learned)
    rec['edge']['ESO-GAD'] = held.metrics(q_cal, m['ESO-GAD']['eta'])
    gen = torch.Generator().manual_seed(seed + 9)
    for source in SOURCES:
        a = chosen[source]
        q = lp.xor_scores(graph_dev, a)
        m[source + ', learned η'] = phase2(q, learned)
        m[source + ', η = 1'] = phase2(q, full)
        rec['edge'][source] = held.metrics(q, m[source + ', learned η']['eta'])
        b = 1.0 - 2.0 * a
        m[source + ', magnitudes only'] = from_weights((b[src] * b[dst]).abs())
        hard = torch.where(a > 0.5, -torch.ones_like(a), torch.ones_like(a))
        m[source + ', hard signs'] = from_weights(hard[src] * hard[dst])
        shuffled = a[torch.randperm(a.numel(), generator=gen).to(device)]
        m[source + ', beliefs permuted, η = 1'] = phase2(lp.xor_scores(graph_dev, shuffled), full)
    q_pi = lp.xor_scores(graph_dev, pi_oof.to(device))
    m['warm-up only, η = 1'] = phase2(q_pi, full)
    rec['edge']['warm-up only'] = held.metrics(q_pi, 1.0)
    known_dev = known.to(device)
    ybar = 2.0 * labels_dev.float() - 1.0
    ones = torch.ones(src.numel(), device=device)
    m['true signs (oracle)'] = from_weights(torch.where(known_dev[src] & known_dev[dst] & ~loop, ybar[src] * ybar[dst], ones))
    rec['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    g = lambda key: m[key]['test']['AUPRC']
    print('{} split {}: AUPRC BWGNN {:.4f} | ESO-GAD {:.4f} | LP {:.4f} / {:.4f} (η=1) | warm-up+LP {:.4f} / {:.4f} | warm-up only {:.4f} | oracle {:.4f} || '
          'belief AUROC: LP {:.3f} (α {:g}), warm-up {:.3f}, warm-up+LP {:.3f} (α {:g})'.format(
              name, split, g('BWGNN'), g('ESO-GAD'), g('LP, learned η'), g('LP, η = 1'), g('warm-up + LP, learned η'), g('warm-up + LP, η = 1'),
              g('warm-up only, η = 1'), g('true signs (oracle)'), rec['beliefs']['LP']['AUROC'], rec['beliefs']['LP']['alpha'],
              rec['beliefs']['warm-up only']['AUROC'], rec['beliefs']['warm-up + LP']['AUROC'], rec['beliefs']['warm-up + LP']['alpha']), flush=True)
    return rec


def summarize(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# Label propagation as the warm-up Phase 1 (ESO-LP)', '',
             'GADBench semi-supervised protocol, shipped splits. Every run is repeated with identical seeds and the test score is averaged per split over the repeats before the paired test (Wilcoxon over the splits). '
             'Belief and edge numbers: analysis with all labels.', '']
    shown = ('ESO-GAD', 'LP, learned η', 'LP, η = 1', 'LP, hard signs', 'warm-up + LP, learned η', 'warm-up + LP, η = 1', 'warm-up + LP, hard signs',
             'warm-up only, η = 1', 'true signs (oracle)')
    overview = ['## Overview: test AUPRC (percent), difference to BWGNN (wins / losses over the splits, p)', '',
                '| Graph | BWGNN | ' + ' | '.join(shown) + ' |', '| --- | --- |' + ' --- |' * len(shown)]
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        splits = sorted({r['split'] for r in allr})
        reps = sorted({r.get('repeat', 0) for r in allr})
        by = {(r['split'], r.get('repeat', 0)): r for r in allr}
        full = [p for p in reps if all((s, p) in by for s in splits)]         # an interrupted run: keep the complete repeats
        reps = full or reps
        splits = [s for s in splits if all((s, p) in by for p in reps)]
        first = [by[(s, reps[0])] for s in splits]

        def per_split(f):                                         # [splits], averaged over the repeats
            return np.array([np.mean([f(by[(s, p)]) for p in reps]) for s in splits], float)

        def rep_spread(f):                                        # range over the repeats of the mean over the splits
            v = [np.mean([f(by[(s, p)]) for s in splits]) for p in reps]
            return 100 * (max(v) - min(v))
        ms = lambda v, s=100.0, d=2: '{:.{d}f} ± {:.{d}f}'.format(s * np.nanmean(v), s * np.nanstd(v), d=d)
        name = first[0]['dataset']
        lines += ['## {} ({} splits, {} repeats)'.format(name, len(splits), len(reps)), '', '**Detection** (test, percent).', '',
                  '| Method | AUROC | AUPRC | η | negative edges | Δ AUPRC vs BWGNN (wins / losses, p) | Δ AUPRC vs ESO-GAD (wins / losses, p) | range of the mean over the repeats |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        auprc = {key: per_split(lambda r, key=key: r['methods'][key]['test']['AUPRC']) for key in METHODS}
        for key in METHODS:
            g = lambda f: per_split(lambda r: f(r['methods'][key]))
            cell = lambda ref: '{:+.2f} ({} / {}, {:.3f})'.format(*_paired(auprc[ref], auprc[key]))
            lines.append('| {} | {} | {} | {} | {} | {} | {} | {:.2f} |'.format(
                key, ms(g(lambda m: m['test']['AUROC'])), ms(auprc[key]), ms(g(lambda m: m['eta']), 1.0, 2), ms(g(lambda m: m['r_minus'])) + '%',
                '' if key == 'BWGNN' else cell('BWGNN'), '' if key in ('BWGNN', 'ESO-GAD') else cell('ESO-GAD'),
                rep_spread(lambda r: r['methods'][key]['test']['AUPRC'])))
        cellb = lambda key: '{} ({:+.2f}, {} / {}, p = {:.3f})'.format('{:.2f}'.format(100 * auprc[key].mean()), *_paired(auprc['BWGNN'], auprc[key]))
        overview.append('| {} | {:.2f} | '.format(name, 100 * auprc['BWGNN'].mean()) + ' | '.join(cellb(k) for k in shown) + ' |')
        for a, b in (('LP, η = 1', 'LP, beliefs permuted, η = 1'), ('LP, η = 1', 'LP, magnitudes only'),
                     ('warm-up + LP, η = 1', 'warm-up + LP, beliefs permuted, η = 1'), ('warm-up + LP, η = 1', 'warm-up + LP, magnitudes only'),
                     ('warm-up + LP, η = 1', 'warm-up only, η = 1')):
            lines.append('')
            lines.append('{} minus {}: {:+.2f} ({} / {}, p = {:.3f}).'.format(a, b, *_paired(auprc[b], auprc[a])))
        lines += ['', 'Epoch of the selected model in the first repeat (0 = after one gradient step): BWGNN {}; LP, η = 1 {}.'.format(
            [r['methods']['BWGNN']['epoch'] for r in first], [r['methods']['LP, η = 1']['epoch'] for r in first])]
        lines += ['', '**The belief as an anomaly score on the test nodes** (first repeat). The trained BWGNN for comparison: AUROC {}, AUPRC {}.'.format(
            ms(per_split(lambda r: r['methods']['BWGNN']['test']['AUROC'])), ms(auprc['BWGNN'])), '',
            '| Belief | AUROC | AUPRC | α chosen on validation (count per value) | splits with a negative calibration slope | test nodes believed anomalous (belief above 1/2) | of them anomalous | anomalies among them (recall) |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for key in ['LP, α = {:g}'.format(a) for a in ALPHAS] + ['LP', 'warm-up only'] + ['warm-up + LP, α = {:g}'.format(a) for a in ALPHAS] + ['warm-up + LP']:
            col = lambda f: np.array([r['beliefs'][key][f] for r in first], float)
            picked = ', '.join('{:g}: {}'.format(a, sum(1 for r in first if r['beliefs'][key]['alpha'] == a)) for a in ALPHAS) if key in SOURCES else ''
            own = key in SOURCES
            lines.append('| {} | {} | {} | {} | {} | {} | {} | {} |'.format(
                key, ms(col('AUROC'), 1.0, 3), ms(col('AUPRC'), 100.0, 2), picked, int((col('slope') < 0).sum()) if key != 'warm-up only' else '',
                ms(col('believed_anomalous'), 100.0, 1) + '%' if own else '', '{:.1f}%'.format(100 * np.nanmean(col('pseudo_precision'))) if own else '',
                '{:.1f}%'.format(100 * np.nanmean(col('pseudo_recall'))) if own else ''))
        c = first[0]['contrast']
        lines += ['', 'Class contrast when the true labels are propagated k hops (all labels): c₁ = {:+.3f}, c₂ = {:+.4f}, c₃ = {:+.4f}; a two-class block model gives c₁² = {:.4f}, c₁³ = {:+.5f}. '
                  'Test nodes with a labeled neighbour: {:.1f}%.'.format(c[0], c[1], c[2], c[0] ** 2, c[0] ** 3, 100 * np.mean([r['test_nodes_with_a_labeled_neighbour'] for r in first])), '',
                  '**Edge scores on held-out edges** (first repeat). "Wrong-sign share": share of a node\'s edge weight whose sign under W = 1 − 2q disagrees with the truth (with W = 1 it is the heterophily of the node).', '',
                  '| Source of q | edge AUROC | mean q on NN / AA / AN | P(AN > AA) | wrong-sign share at anomalies / normal nodes (η = 1) | negative edges at η = 1 |', '| --- | --- | --- | --- | --- | --- |']
        for key in ('ESO-GAD', 'LP', 'warm-up + LP', 'warm-up only'):
            g = lambda f: np.array([r['edge'][key][f] for r in first], float)
            lines.append('| {} | {} | {:.3f} / {:.3f} / {:.3f} | {} | {:.3f} / {:.3f} | {}% |'.format(
                key, ms(g('auroc'), 1.0, 3), np.nanmean(g('mean_nn')), np.nanmean(g('mean_aa')), np.nanmean(g('mean_an')), ms(g('p_an_gt_aa'), 1.0, 3),
                np.nanmean(g('wrong_share_anomaly_eta1')), np.nanmean(g('wrong_share_normal_eta1')), ms(g('negative_share_eta1'))))
        t = lambda f: np.mean([f(r) for r in allr])
        lines += ['', '**Time per split** (s): warm-up posterior {:.2f}; label propagation (2 sources × {} values of α × 5 folds) {:.2f}; the paper\'s calibrator {:.2f}; '
                  'one Phase 2 run {:.2f}. Peak {:.1f} GB.'.format(t(lambda r: r['warmup_time_s']), len(ALPHAS), t(lambda r: r['lp_time_s']), t(lambda r: r['calibrator_time_s']),
                                                                  t(lambda r: np.mean([v['time_s'] for v in r['methods'].values()])), max(r['peak_gpu_gb'] for r in allr)), '']
    text = '\n'.join(lines[:3] + overview + [''] + lines[3:])
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def theory_check():
    """CPU checks of z2/lp_warmup.md on the synthetic camouflage graph."""
    from z2_real_check import laplacian
    graph, _ = load('synthetic')
    labels = graph.ndata['label']
    n = graph.num_nodes()
    src, dst = graph.edges()
    loop = src == dst
    train_mask = gadbench.split_masks(graph, 0)[0].cpu()
    ok = []

    def check(label, passed, detail):
        ok.append(bool(passed))
        print('[{}] {}: {}'.format('ok' if passed else 'FAIL', label, detail))

    # leakage: labels outside the training set do not enter the beliefs
    fold_of = stratified_fold_assignment(labels, train_mask, 5, 5)
    pi_folds, _ = cross_fitted_node_posterior(graph.ndata['feature'], labels, train_mask, fold_of, 5)
    flipped = torch.where(train_mask, labels, 1 - labels)
    same = []
    for warm in (None, pi_folds):
        a = lp.platt(lp.cross_fitted_beliefs(graph, labels, train_mask, fold_of, 5, 0.9, STEPS, warm)[1], labels, train_mask)[0]
        b = lp.platt(lp.cross_fitted_beliefs(graph, flipped, train_mask, fold_of, 5, 0.9, STEPS, warm)[1], flipped, train_mask)[0]
        same.append(bool(torch.equal(a, b)))
    check('leak', all(same), 'beliefs identical after flipping every label outside the training set: {}'.format(same))

    # L2: the XOR signature of the beliefs is of product form, and L_W = T L_|W| T
    a = lp.platt(lp.cross_fitted_beliefs(graph, labels, train_mask, fold_of, 5, 0.9, STEPS)[1], labels, train_mask)[0].double()
    b = 1.0 - 2.0 * a
    q = lp.xor_scores(graph, a)
    w = torch.where(loop, torch.ones_like(q), 1.0 - 2.0 * q)
    dense = lambda v: torch.zeros(n, n, dtype=torch.float64).index_put_((dst, src), v.double())
    t = torch.where(b >= 0, torch.ones_like(b), -torch.ones_like(b))
    l_signed, _ = laplacian(dense(w))
    l_abs, _ = laplacian(dense(w.abs()))
    err_form = float((w - torch.where(loop, torch.ones_like(q), b[src] * b[dst])).abs().max())
    err_gauge = float((l_signed - t.unsqueeze(1) * l_abs * t.unsqueeze(0)).abs().max())
    check('L2', err_form < 1e-12 and err_gauge < 1e-12, '1 - 2q = b_u b_v to {:.1e}; L_W = T L_|W| T to {:.1e}'.format(err_form, err_gauge))

    # L3: every extension s of the seed labels is a fixed point of "propagate on the signed graph, read the signs"
    gen = torch.Generator().manual_seed(0)
    ybar = 2.0 * labels.double() - 1.0
    agree = []
    for _ in range(20):
        s = torch.where(train_mask, ybar, torch.where(torch.rand(n, generator=gen) < 0.5, 1.0, -1.0).double())
        w_s = torch.where(loop, torch.ones(src.numel(), dtype=torch.float64), s[src] * s[dst])
        x = lp.signed_propagate(graph, w_s, ybar * train_mask.double(), 6)
        reached = x != 0
        agree.append(float((torch.sign(x[reached]) == s[reached]).double().mean()))
    check('L3', min(agree) == 1.0, '20 random extensions of the 100 seed labels: the signs of the propagated labels reproduce the extension on {:.4f} of the reached nodes (worst case)'.format(min(agree)))

    # L4: each such extension propagates the seeds' labels to the seeds without error, although it is wrong on about half of the other nodes;
    # a signature that is not balanced does not
    x_true = lp.signed_propagate(graph, torch.where(loop, torch.ones(src.numel(), dtype=torch.float64), ybar[src] * ybar[dst]), ybar * train_mask.double(), 6)
    fit, wrong_nodes = [], []
    for _ in range(20):
        s = torch.where(train_mask, ybar, torch.where(torch.rand(n, generator=gen) < 0.5, 1.0, -1.0).double())
        w_s = torch.where(loop, torch.ones(src.numel(), dtype=torch.float64), s[src] * s[dst])
        x = lp.signed_propagate(graph, w_s, ybar * train_mask.double(), 6)
        hit = train_mask & (x != 0)
        fit.append(float((torch.sign(x[hit]) == ybar[hit]).double().mean()))
        wrong_nodes.append(float((s[~train_mask] != ybar[~train_mask]).double().mean()))
    hit = train_mask & (x_true != 0)
    pair = mg.undirected_pair_index(graph)
    flip = (torch.rand(int(pair.max()) + 1, generator=gen) < 0.3)[pair] & ~loop
    w_f = torch.where(loop, torch.ones(src.numel(), dtype=torch.float64), ybar[src] * ybar[dst] * torch.where(flip, -1.0, 1.0).double())
    x_f = lp.signed_propagate(graph, w_f, ybar * train_mask.double(), 6)
    hit_f = train_mask & (x_f != 0)
    unbalanced = float((torch.sign(x_f[hit_f]) == ybar[hit_f]).double().mean())
    check('L4', min(fit) == 1.0 and float((torch.sign(x_true[hit]) == ybar[hit]).double().mean()) == 1.0 and unbalanced < 1.0,
          'seed labels reproduced at the seeds: true signature 1.000, 20 random extensions {:.3f} (they mislabel {:.1f}% of the other nodes), '
          'true signs with 30% independent flips {:.3f}'.format(min(fit), 100 * np.mean(wrong_nodes), unbalanced))

    # L1: the class contrast of propagated true labels decays as r^k in a two-class block model
    rng = np.random.RandomState(0)
    nb, rate, p_aa, p_na, deg = 6000, 0.1, 0.4, 0.05, 40
    y = (rng.rand(nb) < rate).astype(np.int64)
    idx1, idx0 = np.where(y == 1)[0], np.where(y == 0)[0]
    u = np.repeat(np.arange(nb), deg)
    to_anomaly = rng.rand(u.size) < np.where(y[u] == 1, p_aa, p_na)
    v = np.where(to_anomaly, rng.choice(idx1, u.size), rng.choice(idx0, u.size))
    import dgl
    g = dgl.graph((torch.tensor(v), torch.tensor(u)), num_nodes=nb)              # in-edges of u = u's own draws: one row of P per node
    c = contrast_decay(g, torch.tensor(y), torch.ones(nb, dtype=torch.bool), torch.device('cpu'), hops=3)
    r = p_aa - p_na
    check('L1', abs(c[0] - r) < 0.02 and abs(c[1] - r ** 2) < 0.02 and abs(c[2] - r ** 3) < 0.02,
          'block model with r = {:.2f}: contrast after 1, 2, 3 hops {:.3f}, {:.3f}, {:.3f}; r, r^2, r^3 = {:.3f}, {:.3f}, {:.3f}'.format(r, c[0], c[1], c[2], r, r ** 2, r ** 3))
    print('\n{} of {} checks pass'.format(sum(ok), len(ok)))
    assert all(ok)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='reddit,weibo,tolokers,questions,amazon,yelp')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--repeats', type=int, default=3, help='identical reruns, averaged per split (Phase 2 is not deterministic on the GPU)')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/lp_warmup')
    p.add_argument('--summarize', type=str, default=None)
    p.add_argument('--check', type=str, default=None, choices=('theory',))
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    if args.check == 'theory':
        return theory_check()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        graph, known = load(name)
        labels = graph.ndata['label']
        cache = {}
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {(r['split'], r['repeat']) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        t0 = time.time()
        for repeat in range(args.repeats):
            for split in mg.parse_trials(args.splits):
                if (split, repeat) in done:
                    continue
                rec = run_split(name, graph, labels, known, split, device, cache)
                rec['repeat'] = repeat
                with open(path, 'a') as f:
                    f.write(json.dumps(rec) + '\n')
        print('{}: {:.1f} min'.format(name, (time.time() - t0) / 60), flush=True)
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
