"""Four Phase 1 sources, each with the learned eta and with the eta grid, against BWGNN.

Sources of the edge heterophily q (all frozen before Phase 2, all from training labels only):
    ESO-GAD        the paper's cross-fitted edge calibrator
    ESO-GAD-C      the same calibrator with the eight off-manifold edge columns (offmanifold.py)
    LP             label propagation from the training labels, XOR rule (lp_warmup.py)
    warm-up + LP   warm-up node posterior, then label propagation, XOR rule

Rules for the strength eta of W = 1 - 2 eta q:
    learned eta    trained with the node loss from 0.5 (the paper's setting)
    grid eta       eta fixed, one Phase 2 run per value of 0, 0.25, 0.5, 0.75, 1 with the same seed, the value with the
                   best validation AUPRC is reported, ties to the smaller eta (main_gadbench.select_eta)
    learned-grid   (--starts) eta trained with the node loss from each start of a grid, same seed; the run with the best
                   validation AUPRC is reported, ties to the smaller start. Reported for 3 starts (0.25, 0.5, 0.75), for
                   5 starts (0.1, 0.25, 0.5, 0.75, 0.9), and for the 5 starts with BWGNN as a sixth member. The ends are
                   0.1 and 0.9, not 0 and 1: eta = sigmoid(raw), so a start at 0 or 1 has no gradient and stays fixed.

The reference is BWGNN (eta = 0) in the same code, graph version, split and seed. Reported per graph: the difference
to BWGNN with a paired Wilcoxon test over the splits; over the graphs: the number of graphs above BWGNN and the average
rank among the nine methods. A run is repeated as separate processes (--rerun) and averaged per split, because
Phase 1 and Phase 2 are not deterministic on the GPU between processes.

    python run_eta_compare.py --datasets synthetic --splits 0-1 --out_dir /tmp/eta_compare          # check
    python run_eta_compare.py --datasets reddit,weibo,tolokers,questions --rerun 0 --out_dir ../../output/z2/eta_compare
    python run_eta_compare.py --summarize ../../output/z2/eta_compare
    python run_eta_compare.py --sources "LP,warm-up + LP" --starts 0.1,0.25,0.5,0.75,0.9 --rerun 0 --out_dir ../../output/z2/learned_grid
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

import gadbench
import lp_warmup as lp
import main_gadbench as mg
import offmanifold as om
from edge_calibration import cross_fitted_node_posterior, stratified_fold_assignment
from run_esogad_c import HeldOut, _paired, load
from run_lp_warmup import ALPHAS, STEPS

SOURCES = ('ESO-GAD', 'ESO-GAD-C', 'LP', 'warm-up + LP')
RULES = ('learned η', 'grid η', 'learned from 3 starts', 'learned from 5 starts', 'learned from 5 starts or BWGNN')
METHODS = ('BWGNN',) + tuple('{}, {}'.format(s, r) for s in SOURCES for r in RULES)
THREE = (0.25, 0.5, 0.75)
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def run_split(name, graph, labels, known, split, device, cache, sources=SOURCES, starts=()):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split)
    train_mask, val_mask = masks[0].cpu(), masks[1].cpu()
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    learned = mg.default_config(learn_eta=True)
    base = mg.default_config(fix_eta=True, eta_init=0.0)
    grid_cfg = mg.default_config()
    held = HeldOut(graph, labels.cpu(), known.cpu(), train_mask, seed)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    rec = {'dataset': name, 'split': split, 'methods': {}, 'phase1_time_s': {}, 'edge': {}, 'grid': {}, 'starts': {}}
    k = learned.edge_folds
    fold_of = stratified_fold_assignment(labels.cpu(), train_mask, k, seed)
    y_val = labels[val_mask].numpy()
    q = {}

    # ---- Phase 1, four sources
    if 'ESO-GAD' in sources:
        gadbench.set_seed(seed)
        t0 = time.time()
        q['ESO-GAD'], _, _ = mg.calibrate(graph, labels.cpu(), train_mask, learned, seed, device, known)
        rec['phase1_time_s']['ESO-GAD'] = time.time() - t0

    if 'ESO-GAD-C' in sources:
        if 'charts' not in cache:
            cache['charts'] = om.fit_charts(graph, graph.ndata['feature'], device)
        t0 = time.time()
        cols, _ = om.fold_columns(graph, cache['charts'], labels, train_mask, fold_of, k)
        gadbench.set_seed(seed)
        q['ESO-GAD-C'], _, _ = mg.calibrate(graph, labels.cpu(), train_mask, learned, seed, device, known, fold_columns=cols)
        rec['phase1_time_s']['ESO-GAD-C'] = time.time() - t0
        del cols

    t0 = time.time()
    gadbench.set_seed(seed)
    pi_folds, _ = cross_fitted_node_posterior(graph.ndata['feature'], labels, train_mask, fold_of, k, device=device)
    warm_time = time.time() - t0
    rec['alpha'] = {}
    for source in [x for x in ('LP', 'warm-up + LP') if x in sources]:
        t0 = time.time()
        best = None
        for alpha in ALPHAS:
            _, a = lp.cross_fitted_beliefs(graph_dev, labels_dev, train_mask, fold_of, k, alpha, STEPS,
                                           warm_folds=None if source == 'LP' else pi_folds, device=device)
            a, _ = lp.platt(a, labels_dev, train_mask)
            val = float(average_precision_score(y_val, a.cpu()[val_mask].numpy()))
            if best is None or val > best[0] + 1e-12:
                best = (val, alpha, a)
        q[source] = lp.xor_scores(graph_dev, best[2])
        rec['alpha'][source] = best[1]
        rec['phase1_time_s'][source] = time.time() - t0 + (warm_time if source != 'LP' else 0.0)

    # ---- Phase 2
    def keep(r):
        return {'test': r['test'], 'val': r['val'], 'eta': r['eta'], 'r_minus': r['r_minus'], 'epoch': r['epoch']}

    m = rec['methods']
    gadbench.set_seed(seed)
    t0 = time.time()
    m['BWGNN'] = keep(mg.train_node_model(graph_dev, labels_dev, masks, torch.zeros(graph_dev.num_edges(), device=device), base, device))
    m['BWGNN']['time_s'] = time.time() - t0

    def best_of(runs):                                            # best validation AUPRC, ties to the earlier (smaller) member
        chosen = runs[0]
        for r in runs[1:]:
            if r['val']['AUPRC'] > chosen['val']['AUPRC']:
                chosen = r
        return chosen

    for source in sources:
        gadbench.set_seed(seed)
        t0 = time.time()
        r = mg.train_node_model(graph_dev, labels_dev, masks, q[source], learned, device)
        m[source + ', learned η'] = dict(keep(r), time_s=time.time() - t0)
        t0 = time.time()
        g = mg.select_eta(graph_dev, labels_dev, masks, q[source], grid_cfg, seed, device, grid=GRID)
        m[source + ', grid η'] = dict(keep(g), time_s=time.time() - t0)
        rec['grid'][source] = [{'eta': x['eta'], 'val': x['val']['AUPRC'], 'AUPRC': x['test']['AUPRC'], 'AUROC': x['test']['AUROC']} for x in g['grid']]
        rec['edge'][source] = held.metrics(q[source], m[source + ', learned η']['eta'])
        if starts:
            t0 = time.time()
            runs = []
            for start in sorted(starts):
                gadbench.set_seed(seed)
                r = keep(mg.train_node_model(graph_dev, labels_dev, masks, q[source], mg.default_config(learn_eta=True, eta_init=float(start)), device))
                runs.append(dict(r, start=float(start)))
            spent = time.time() - t0
            three = [r for r in runs if any(abs(r['start'] - x) < 1e-9 for x in THREE)]
            m[source + ', learned from 3 starts'] = dict(best_of(three), time_s=spent * len(three) / len(runs))
            m[source + ', learned from 5 starts'] = dict(best_of(runs), time_s=spent)
            m[source + ', learned from 5 starts or BWGNN'] = dict(best_of([dict(m['BWGNN'], start=0.0)] + runs), time_s=spent + m['BWGNN']['time_s'])
            rec['starts'][source] = [{'start': r['start'], 'eta': r['eta'], 'val': r['val']['AUPRC'], 'AUPRC': r['test']['AUPRC'], 'AUROC': r['test']['AUROC'],
                                      'r_minus': r['r_minus']} for r in runs]
    rec['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    print('{} split {}: AUPRC BWGNN {:.4f} | '.format(name, split, m['BWGNN']['test']['AUPRC']) + ' | '.join(
        '{} {:.4f} / {:.4f} (η {:g})'.format(s, m[s + ', learned η']['test']['AUPRC'], m[s + ', grid η']['test']['AUPRC'], m[s + ', grid η']['eta']) +
        (' / from 5 starts {:.4f} (start {:g} -> η {:.2f})'.format(m[s + ', learned from 5 starts']['test']['AUPRC'], m[s + ', learned from 5 starts']['start'],
                                                                   m[s + ', learned from 5 starts']['eta']) if starts else '') for s in sources), flush=True)
    return rec


def _load(out_dir):
    """{graph: (splits, reruns, {(split, rerun): record})} with the complete reruns only."""
    data = {}
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        by = {(r['split'], r.get('rerun', 0)): r for r in allr}
        splits = sorted({r['split'] for r in allr})
        reruns = sorted({r.get('rerun', 0) for r in allr})
        full = [p for p in reruns if all((s, p) in by for s in splits)]
        reruns = full or reruns
        splits = [s for s in splits if all((s, p) in by for p in reruns)]
        data[allr[0]['dataset']] = (splits, reruns, by)
    return data


def summarize(out_dir):
    import warnings
    from scipy.stats import rankdata
    warnings.simplefilter('ignore')
    data = _load(out_dir)
    graphs = list(data)
    any_rec = next(iter(data[graphs[0]][2].values()))
    METHODS = tuple(k for k in globals()['METHODS'] if k in any_rec['methods'])
    SOURCES = tuple(x for x in globals()['SOURCES'] if x in any_rec['grid'])
    lines = ['# Phase 1 sources with the learned η and with the η grid, against BWGNN', '',
             'GADBench semi-supervised protocol, shipped splits. Each run is repeated as separate processes and averaged per split before the paired Wilcoxon test over the splits. '
             'Grid η: fixed η chosen from 0, 0.25, 0.5, 0.75, 1 by validation AUPRC, ties to the smaller value.', '']
    mean = {metric: {} for metric in ('AUROC', 'AUPRC')}          # [metric][method][graph] = per-split values (percent)
    sections = []
    for g in graphs:
        splits, reruns, by = data[g]
        per = lambda f: np.array([np.mean([f(by[(s, p)]) for p in reruns]) for s in splits], float)
        spread = lambda f: (lambda v: max(v) - min(v))([np.mean([f(by[(s, p)]) for s in splits]) for p in reruns])
        ms = lambda v, d=2: '{:.{d}f} ± {:.{d}f}'.format(np.nanmean(v), np.nanstd(v), d=d)
        for metric in mean:
            for key in METHODS:
                mean[metric].setdefault(key, {})[g] = 100 * per(lambda r: r['methods'][key]['test'][metric])
        sec = ['## {} ({} splits, {} reruns)'.format(g, len(splits), len(reruns)), '',
               '| Method | AUROC | AUPRC | Rec@K | η | negative edges | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) | range of the mean AUPRC over the reruns |',
               '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for key in METHODS:
            cell = lambda metric: '' if key == 'BWGNN' else '{:+.2f} ({} / {}, {:.3f})'.format(*_paired(mean[metric]['BWGNN'][g] / 100, mean[metric][key][g] / 100))
            sec.append('| {} | {} | {} | {} | {} | {}% | {} | {} | {:.2f} |'.format(
                key, ms(mean['AUROC'][key][g]), ms(mean['AUPRC'][key][g]), ms(100 * per(lambda r: r['methods'][key]['test']['RecK'])),
                ms(per(lambda r: r['methods'][key]['eta'])), ms(100 * per(lambda r: r['methods'][key]['r_minus'])), cell('AUROC'), cell('AUPRC'),
                100 * spread(lambda r: r['methods'][key]['test']['AUPRC'])))
        sec += ['', 'Fixed η, test AUPRC (mean over splits and reruns), and how often the grid chose each value:', '',
                '| Source | ' + ' | '.join('η = {:g}'.format(e) for e in GRID) + ' | chosen: ' + ' / '.join('{:g}'.format(e) for e in GRID) + ' |',
                '| --- |' + ' --- |' * (len(GRID) + 1)]
        for source in SOURCES:
            cells = ['{:.2f}'.format(100 * np.mean([by[(s, p)]['grid'][source][i]['AUPRC'] for s in splits for p in reruns])) for i in range(len(GRID))]
            picked = [sum(1 for s in splits for p in reruns if abs(by[(s, p)]['methods'][source + ', grid η']['eta'] - e) < 1e-6) for e in GRID]
            sec.append('| {} | {} | {} |'.format(source, ' | '.join(cells), ' / '.join(str(x) for x in picked)))
        first = [by[(s, reruns[0])] for s in splits]
        if any_rec.get('starts'):
            order = [x['start'] for x in any_rec['starts'][SOURCES[0]]]
            sec += ['', 'η learned from each start: test AUPRC, the η at the selected epoch, and how often the 5-start rule chose the start (mean over splits and reruns):', '',
                    '| Source | ' + ' | '.join('start {:g}'.format(e) for e in order) + ' | chosen: ' + ' / '.join('{:g}'.format(e) for e in order) + ' |',
                    '| --- |' + ' --- |' * (len(order) + 1)]
            for source in SOURCES:
                cells = ['{:.2f} (η {:.2f})'.format(100 * np.mean([by[(s, p)]['starts'][source][i]['AUPRC'] for s in splits for p in reruns]),
                                                    np.mean([by[(s, p)]['starts'][source][i]['eta'] for s in splits for p in reruns])) for i in range(len(order))]
                picked = [sum(1 for s in splits for p in reruns if abs(by[(s, p)]['methods'][source + ', learned from 5 starts']['start'] - e) < 1e-9) for e in order]
                sec.append('| {} | {} | {} |'.format(source, ' | '.join(cells), ' / '.join(str(x) for x in picked)))
        sec += ['', 'Edge scores on held-out edges (first rerun, all labels): ' + '; '.join(
            '{} edge AUROC {:.3f}, wrong-sign share at anomalies at η = 1 {:.3f}'.format(src, np.mean([r['edge'][src]['auroc'] for r in first]),
                                                                                         np.mean([r['edge'][src]['wrong_share_anomaly_eta1'] for r in first])) for src in SOURCES) + '.',
                '', 'Time per split (s): Phase 1 ' + ', '.join('{} {:.2f}'.format(src, np.mean([r['phase1_time_s'][src] for r in first])) for src in SOURCES) +
                '; Phase 2 learned η {:.2f}, grid η {:.2f}, BWGNN {:.2f}. Peak {:.1f} GB.'.format(
                    np.mean([r['methods'][s + ', learned η']['time_s'] for r in first for s in SOURCES]), np.mean([r['methods'][s + ', grid η']['time_s'] for r in first for s in SOURCES]),
                    np.mean([r['methods']['BWGNN']['time_s'] for r in first]), max(r['peak_gpu_gb'] for r in first)), '']
        sections += sec

    over = ['## Over the graphs ({})'.format(', '.join(graphs)), '']
    for metric in ('AUPRC', 'AUROC'):
        table = np.array([[mean[metric][key][g].mean() for g in graphs] for key in METHODS])          # [methods, graphs]
        ranks = np.array([rankdata(-table[:, j]) for j in range(len(graphs))]).T
        over += ['**{}** (test, percent; difference to BWGNN per graph).'.format(metric), '',
                 '| Method | ' + ' | '.join(graphs) + ' | graphs above BWGNN | mean Δ | average rank of {} | splits won / lost against BWGNN (all graphs) |'.format(len(METHODS)),
                 '| --- |' + ' --- |' * (len(graphs) + 4)]
        order = np.argsort(ranks.mean(1))
        for i in order:
            key = METHODS[i]
            if key == 'BWGNN':
                over.append('| BWGNN | ' + ' | '.join('{:.2f}'.format(v) for v in table[i]) + ' | | | {:.2f} | |'.format(ranks[i].mean()))
                continue
            d = table[i] - table[0]
            diffs = np.concatenate([mean[metric][key][g] - mean[metric]['BWGNN'][g] for g in graphs])
            over.append('| {} | {} | {} of {} | {:+.2f} | {:.2f} | {} / {} |'.format(
                key, ' | '.join('{:+.2f}'.format(v) for v in d), int((d > 1e-9).sum()), len(graphs), d.mean(), ranks[i].mean(), int((diffs > 1e-9).sum()), int((diffs < -1e-9).sum())))
        over.append('')
    text = '\n'.join(lines + over + sections)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='reddit,weibo,tolokers,questions')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--rerun', type=int, default=0, help='index of this process among identical reruns')
    p.add_argument('--sources', type=str, default=','.join(SOURCES), help='Phase 1 sources, separated by commas')
    p.add_argument('--starts', type=str, default='', help='starts of the learned-grid rule, e.g. 0.1,0.25,0.5,0.75,0.9 (empty: rule not run)')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/eta_compare')
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        graph, known = load(name)
        labels = graph.ndata['label']
        cache = {}
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {(r['split'], r.get('rerun', 0)) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        t0 = time.time()
        for split in mg.parse_trials(args.splits):
            if (split, args.rerun) in done:
                continue
            rec = run_split(name, graph, labels, known, split, device, cache, sources=tuple(x for x in SOURCES if x in args.sources.split(',')),
                            starts=tuple(float(x) for x in args.starts.split(',') if x))
            rec['rerun'] = args.rerun
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        print('{} rerun {}: {:.1f} min'.format(name, args.rerun, (time.time() - t0) / 60), flush=True)
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
