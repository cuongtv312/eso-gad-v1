"""The signed operator with hard edge predictions: q_hat = 1[q > threshold] from the paper's Phase 1, against BWGNN.

Rows per split (same seed, same graph, same Phase 1 scores q):
    BWGNN                          eta = 0
    ESO-GAD, learned eta           the soft scores q, eta learned from 0.5 (the paper's setting)
    hard, eta = 1                  W = -1 on the pairs with q > threshold, +1 elsewhere
    hard, learned eta              the same q_hat with eta learned from 0.5 (W = 1 - 2 eta on the flagged pairs)
    hard, grid eta                 eta fixed, chosen from 0, 0.25, 0.5, 0.75, 1 by validation AUPRC, ties to the smaller
    hard permuted, eta = 1         control: the same number of flagged pairs, placed on other pairs

With eta <= 1 the soft operator W = 1 - 2 eta q is negative only where q > 1 / (2 eta) >= 0.5; the hard prediction
moves that cut-off to the threshold. On a split where no score passes the threshold the hard rows equal BWGNN.
Precision and recall of the flagged pairs use all labels (analysis only). Runs are repeated as separate processes
(--rerun) and averaged per split.

    python run_hard_threshold.py --datasets synthetic --splits 0-1 --out_dir /tmp/hard                       # check
    python run_hard_threshold.py --datasets reddit --threshold 0.4 --rerun 0 --out_dir ../../output/z2/hard_threshold
    python run_hard_threshold.py --summarize ../../output/z2/hard_threshold
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import gadbench
import main_gadbench as mg
from run_esogad_c import _paired, load

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
NAN = float('nan')


def run_split(name, graph, labels, known, split, device, threshold):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split)
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    learned = mg.default_config(learn_eta=True)
    base = mg.default_config(fix_eta=True, eta_init=0.0)
    full = mg.default_config(fix_eta=True, eta_init=1.0)
    src, dst = graph_dev.edges()
    loop = src == dst
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    def phase2(q, cfg):
        gadbench.set_seed(seed)
        t0 = time.time()
        r = mg.train_node_model(graph_dev, labels_dev, masks, q, cfg, device)
        return {'test': r['test'], 'val': r['val'], 'eta': r['eta'], 'r_minus': r['r_minus'], 'epoch': r['epoch'], 'time_s': time.time() - t0}

    gadbench.set_seed(seed)
    t0 = time.time()
    q, _, _ = mg.calibrate(graph, labels.cpu(), masks[0].cpu(), learned, seed, device, known)
    rec = {'dataset': name, 'split': split, 'threshold': threshold, 'phase1_time_s': time.time() - t0, 'methods': {}}
    hard = ((q > threshold) & ~loop).float()

    # the flagged pairs against the truth (all labels; pairs counted once)
    pair = (src < dst).cpu()
    truth = (known[src.cpu()] & known[dst.cpu()] & pair)
    t = (labels[src.cpu()] != labels[dst.cpu()])
    flag = hard.cpu().bool()
    tp = int((flag & t & truth).sum())
    rec.update(pairs=int(pair.sum()), flagged=int((flag & pair).sum()), flagged_truth=int((flag & truth).sum()), correct=tp,
               true_hetero=int((t & truth).sum()),
               precision=tp / int((flag & truth).sum()) if (flag & truth).any() else NAN, recall=tp / max(int((t & truth).sum()), 1),
               wrong_at_anomaly=NAN, max_q=float(q.max()))
    at_anomaly = truth | (known[src.cpu()] & known[dst.cpu()] & (src > dst).cpu())           # both directions, by the receiving node
    recv = at_anomaly & (labels[dst.cpu()] == 1)
    if recv.any():                                                # share of an anomaly's edges with the wrong sign at eta = 1
        rec['wrong_at_anomaly'] = float((flag != t)[recv].float().mean())
        rec['wrong_at_anomaly_unsigned'] = float(t[recv].float().mean())

    m = rec['methods']
    m['BWGNN'] = phase2(torch.zeros_like(q), base)
    m['ESO-GAD, learned η'] = phase2(q, learned)
    m['hard, η = 1'] = phase2(hard, full)
    m['hard, learned η'] = phase2(hard, learned)
    t0 = time.time()
    g = mg.select_eta(graph_dev, labels_dev, masks, hard, mg.default_config(), seed, device, grid=GRID)
    m['hard, grid η'] = {'test': g['test'], 'val': g['val'], 'eta': g['eta'], 'r_minus': g['r_minus'], 'epoch': g['epoch'], 'time_s': time.time() - t0}
    rec['grid'] = [{'eta': x['eta'], 'val': x['val']['AUPRC'], 'AUPRC': x['test']['AUPRC'], 'AUROC': x['test']['AUROC']} for x in g['grid']]
    index = mg.undirected_pair_index(graph).to(device)
    num = int(index.max()) + 1
    per_pair = torch.zeros(num, device=device).scatter_(0, index, hard)
    ok = torch.zeros(num, dtype=torch.bool, device=device).scatter_(0, index, ~loop)
    ids = ok.nonzero(as_tuple=True)[0]
    shuffled = per_pair.clone()
    shuffled[ids] = per_pair[ids[torch.randperm(ids.numel(), generator=torch.Generator().manual_seed(seed + 3)).to(device)]]
    m['hard permuted, η = 1'] = phase2(shuffled[index], full)
    rec['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    print('{} split {}: flagged {} of {} pairs (precision {:.3f}) | '.format(name, split, rec['flagged'], rec['pairs'], rec['precision'])
          + ' | '.join('{} {:.4f}'.format(k, v['test']['AUPRC']) for k, v in m.items()), flush=True)
    return rec


def summarize(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# The signed operator with hard edge predictions', '',
             'GADBench semi-supervised protocol, shipped splits. Runs repeated as separate processes and averaged per split; paired Wilcoxon over the splits.', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        by = {(r['split'], r.get('rerun', 0)): r for r in allr}
        splits, reruns = sorted({r['split'] for r in allr}), sorted({r.get('rerun', 0) for r in allr})
        reruns = [p for p in reruns if all((s, p) in by for s in splits)] or reruns
        splits = [s for s in splits if all((s, p) in by for p in reruns)]
        per = lambda f: np.array([np.nanmean([f(by[(s, p)]) for p in reruns]) for s in splits], float)
        ms = lambda v, s=100.0: '{:.2f} ± {:.2f}'.format(s * np.nanmean(v), s * np.nanstd(v))
        methods = list(allr[0]['methods'])
        metric = lambda key, name: per(lambda r: r['methods'][key]['test'][name])
        flagged = per(lambda r: r['flagged'])
        lines += ['## {} (q_hat = 1 where q > {}; {} splits, {} reruns)'.format(allr[0]['dataset'], allr[0]['threshold'], len(splits), len(reruns)), '',
                  '| Method | AUROC | AUPRC | Rec@K | η | negative edges | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) | range of the mean AUPRC over the reruns |', '| --- |' + ' --- |' * 8]
        for key in methods:
            cell = lambda name: '' if key == 'BWGNN' else '{:+.2f} ({} / {}, {:.3f})'.format(*_paired(metric('BWGNN', name), metric(key, name)))
            means = [np.mean([by[(s, p)]['methods'][key]['test']['AUPRC'] for s in splits]) for p in reruns]
            lines.append('| {} | {} | {} | {} | {:.2f} | {}% | {} | {} | {:.2f} |'.format(
                key, ms(metric(key, 'AUROC')), ms(metric(key, 'AUPRC')), ms(metric(key, 'RecK')), per(lambda r: r['methods'][key]['eta']).mean(),
                ms(per(lambda r: r['methods'][key]['r_minus'])), cell('AUROC'), cell('AUPRC'), 100 * (max(means) - min(means))))
        lines += ['', 'Hard predictions against the same number of flags on other pairs, η = 1 (AUPRC): {:+.2f} ({} / {}, p = {:.3f}).'.format(
                      *_paired(metric('hard permuted, η = 1', 'AUPRC'), metric('hard, η = 1', 'AUPRC'))),
                  '', 'Flagged pairs per split (first rerun; precision and recall with all labels):', '',
                  '| Split | flagged pairs (share) | truly heterophilic among them | precision | recall | highest q | BWGNN AUPRC | hard, η = 1 | hard, learned η | hard, grid η (η chosen) | permuted, η = 1 |', '| --- |' + ' --- |' * 10]
        first = reruns[0]
        for i, s in enumerate(splits):
            r = by[(s, first)]
            a = lambda key: '{:.2f}'.format(100 * metric(key, 'AUPRC')[i])
            lines.append('| {} | {:,} ({:.1f}%) | {:,} | {} | {:.1f}% | {:.3f} | {} | {} | {} | {} ({:.2f}) | {} |'.format(
                s, r['flagged'], 100 * r['flagged'] / r['pairs'], r['correct'], 'n/a' if r['precision'] != r['precision'] else '{:.1f}%'.format(100 * r['precision']),
                100 * r['recall'], r['max_q'], a('BWGNN'), a('hard, η = 1'), a('hard, learned η'), a('hard, grid η'), r['methods']['hard, grid η']['eta'], a('hard permuted, η = 1')))
        some = flagged > 0
        lines += ['', 'Splits with flagged pairs: {} of {}. On these, hard at η = 1 minus BWGNN (AUPRC): {}.'.format(
                      int(some.sum()), len(splits), '{:+.2f} ({} / {}, p = {:.3f})'.format(*_paired(metric('BWGNN', 'AUPRC')[some], metric('hard, η = 1', 'AUPRC')[some])) if some.any() else 'n/a'),
                  'Share of an anomaly\'s edges with the wrong sign: unsigned graph {:.3f}, hard predictions at η = 1 {:.3f}.'.format(
                      np.nanmean(per(lambda r: r.get('wrong_at_anomaly_unsigned', NAN))), np.nanmean(per(lambda r: r['wrong_at_anomaly']))), '',
                  'Fixed η with the hard predictions, test AUPRC (mean over splits and reruns): ' + ', '.join(
                      'η = {} {:.2f}'.format(e, 100 * np.mean([x['AUPRC'] for r in allr for x in r['grid'] if abs(x['eta'] - e) < 1e-9])) for e in GRID) + '.',
                  '', 'Time per split {:.1f} s, peak {:.1f} GB.'.format(np.mean([sum(v['time_s'] for v in r['methods'].values()) + r['phase1_time_s'] for r in allr]),
                                                                    max(r['peak_gpu_gb'] for r in allr)), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='reddit')
    p.add_argument('--threshold', type=float, default=0.4)
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--rerun', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/hard_threshold')
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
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
            rec = run_split(name, graph, labels, known, split, device, args.threshold)
            rec['rerun'] = args.rerun
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        print('{} rerun {}: {:.1f} min'.format(name, args.rerun, (time.time() - t0) / 60), flush=True)
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
