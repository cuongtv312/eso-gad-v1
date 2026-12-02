"""The signed operator with OBSERVED pair evidence, against BWGNN and ESO-GAD (graphs: elliptic, bitcoin_otc,
bitcoin_otc_clean; setup and data notes in z2/todo_z2.md, section 16).

Rows per split (same seed; splits are the columns 10-19 of the graph file):
    BWGNN                          eta = 0
    ESO-GAD                        the paper's calibrator (signs learned from node features), learned eta from 0.5
  and, where the graph records ratings (pair_evidence.RATED):
    rating signs, eta = 1          W = +1 / -1 by the sign of the pair's observed rating
    rating signs, learned eta      the same scores with the paper's learned eta
    rating values, eta = 1         W = the pair rating in [-1, 1]
    rating signs permuted, eta = 1 control: the same signs given to other pairs

bitcoin_otc contains the ratings that define its labels (a positive control, not a benchmark); bitcoin_otc_clean does
not. Elliptic records the direction of payment, which the audit of Dec 2 found to carry no label information beyond the
edge itself, so it has the two reference rows only.

    python run_pair_evidence.py --datasets bitcoin_otc,bitcoin_otc_clean,elliptic --splits 0 --out_dir /tmp/pe    # smoke test
    python run_pair_evidence.py --datasets bitcoin_otc,bitcoin_otc_clean,elliptic --rerun 0 --out_dir ../../output/z2/pair_evidence
    python run_pair_evidence.py --summarize ../../output/z2/pair_evidence
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import gadbench
import main_gadbench as mg
import pair_evidence
from run_esogad_c import _paired

SIGNED = ('rating signs, η = 1', 'rating signs, learned η', 'rating values, η = 1', 'rating signs permuted, η = 1')


def run_split(name, graph, labels, known, split, device, cache):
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
    rec = {'dataset': name, 'split': split, 'methods': {}, 'train': int(masks[0].sum()), 'train_anomalies': int(labels[masks[0]].sum()), 'test': int(masks[2].sum())}

    def phase2(q, cfg):
        gadbench.set_seed(seed)
        t0 = time.time()
        r = mg.train_node_model(graph_dev, labels_dev, masks, q, cfg, device)
        return {'test': r['test'], 'val': r['val'], 'eta': r['eta'], 'r_minus': r['r_minus'], 'epoch': r['epoch'], 'time_s': time.time() - t0}

    m = rec['methods']
    m['BWGNN'] = phase2(torch.zeros(src.numel(), device=device), base)
    gadbench.set_seed(seed)
    t0 = time.time()
    q_cal, _, _ = mg.calibrate(graph, labels.cpu(), masks[0].cpu(), learned, seed, device, known)
    rec['calibrator_time_s'] = time.time() - t0
    m['ESO-GAD'] = phase2(q_cal, learned)
    if name in pair_evidence.RATED:
        if 'pair' not in cache:
            cache['pair'] = pair_evidence.ratings(name, graph)[2].to(device)
            cache['index'] = mg.undirected_pair_index(graph).to(device)
        pair = cache['pair']
        rated = ~pair.isnan()
        value = torch.where(rated, pair, torch.ones_like(pair))                  # unrated pairs and self-loops: weight +1
        sign = torch.where(value < 0, -torch.ones_like(value), torch.ones_like(value))
        q_of = lambda w: torch.where(loop, torch.zeros_like(w), (1.0 - w) / 2.0)
        m['rating signs, η = 1'] = phase2(q_of(sign), full)
        m['rating signs, learned η'] = phase2(q_of(sign), learned)
        m['rating values, η = 1'] = phase2(q_of(value), full)
        index = cache['index']
        num = int(index.max()) + 1
        per_pair = torch.zeros(num, device=device).scatter_(0, index, sign)
        ok = torch.zeros(num, dtype=torch.bool, device=device).scatter_(0, index, ~loop)
        ids = ok.nonzero(as_tuple=True)[0]
        shuffled = per_pair.clone()
        shuffled[ids] = per_pair[ids[torch.randperm(ids.numel(), generator=torch.Generator().manual_seed(seed + 3)).to(device)]]
        m['rating signs permuted, η = 1'] = phase2(q_of(shuffled[index]), full)
        rec['negative_pairs'] = float((sign[~loop] < 0).float().mean())
    rec['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    print('{} split {}: '.format(name, split) + ' | '.join('{} AUPRC {:.4f} AUROC {:.4f}'.format(k, v['test']['AUPRC'], v['test']['AUROC']) for k, v in m.items()), flush=True)
    return rec


def summarize(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# The signed operator with observed pair evidence', '',
             'Runs repeated as separate processes and averaged per split; paired Wilcoxon over the splits. bitcoin_otc contains the ratings that define its labels (positive control).', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        by = {(r['split'], r.get('rerun', 0)): r for r in allr}
        splits, reruns = sorted({r['split'] for r in allr}), sorted({r.get('rerun', 0) for r in allr})
        reruns = [p for p in reruns if all((s, p) in by for s in splits)] or reruns
        splits = [s for s in splits if all((s, p) in by for p in reruns)]
        per = lambda f: np.array([np.mean([f(by[(s, p)]) for p in reruns]) for s in splits], float)
        ms = lambda v, s=100.0: '{:.2f} ± {:.2f}'.format(s * np.nanmean(v), s * np.nanstd(v))
        methods = list(allr[0]['methods'])
        metric = lambda key, name: per(lambda r: r['methods'][key]['test'][name])
        lines += ['## {} ({} splits, {} reruns; {} training labels with {} anomalies, {} test nodes{})'.format(
            allr[0]['dataset'], len(splits), len(reruns), allr[0]['train'], allr[0]['train_anomalies'], allr[0]['test'],
            '; {:.1f}% of the pairs rated negatively'.format(100 * allr[0]['negative_pairs']) if 'negative_pairs' in allr[0] else ''), '',
            '| Method | AUROC | AUPRC | Rec@K | η | negative edges | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) |', '| --- |' + ' --- |' * 7]
        for key in methods:
            cell = lambda name: '' if key == 'BWGNN' else '{:+.2f} ({} / {}, {:.3f})'.format(*_paired(metric('BWGNN', name), metric(key, name)))
            lines.append('| {} | {} | {} | {} | {:.2f} | {}% | {} | {} |'.format(
                key, ms(metric(key, 'AUROC')), ms(metric(key, 'AUPRC')), ms(metric(key, 'RecK')), per(lambda r: r['methods'][key]['eta']).mean(),
                ms(per(lambda r: r['methods'][key]['r_minus'])), cell('AUROC'), cell('AUPRC')))
        if SIGNED[0] in methods:
            lines += ['', 'Observed signs minus the same signs given to other pairs (AUPRC): {:+.2f} ({} / {}, p = {:.3f}).'.format(*_paired(metric(SIGNED[3], 'AUPRC'), metric(SIGNED[0], 'AUPRC')))]
        lines += ['', 'Time per split {:.1f} s, peak {:.1f} GB.'.format(np.mean([sum(v['time_s'] for v in r['methods'].values()) + r['calibrator_time_s'] for r in allr]),
                                                                    max(r['peak_gpu_gb'] for r in allr)), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='bitcoin_otc,bitcoin_otc_clean,elliptic')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--rerun', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/pair_evidence')
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        graph = gadbench.load_graph(name, verbose=False)
        known = gadbench.known_label_mask(graph)
        labels = graph.ndata['label']
        cache = {}
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {(r['split'], r.get('rerun', 0)) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        for split in mg.parse_trials(args.splits):
            if (split, args.rerun) in done:
                continue
            rec = run_split(name, graph, labels, known, split, device, cache)
            rec['rerun'] = args.rerun
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
