"""The eta grid as channels of one network: one signed operator per eta in 0, 0.25, 0.5, 0.75, 1, each with BWGNN's
wavelet bank on the same encoder output, the channels of all operators concatenated before the output layers, trained
end to end in one run (multi_eta_bank.MultiEtaBank, mode 'concat', strengths fixed). Against BWGNN.

Rows per split (same seed, same graph, same Phase 1 scores q of the paper's calibrator):
    BWGNN                              eta = 0
    ESO-GAD, learned eta               one operator, eta learned from 0.5 (the paper's setting)
    ESO-GAD, grid eta                  one operator per run, the eta with the best validation AUPRC (five runs)
    eta channels, soft q               the five operators in one network, W = 1 - 2 eta q
    eta channels, hard q_hat           the same with q_hat = 1[q > threshold]
    eta channels, logits averaged      soft q, one head per operator, the logits averaged in place of the concatenation
  controls:
    channels all at eta = 0            the same network with five copies of the unsigned operator (what the width is worth)
    eta channels, permuted q           the soft scores given to other pairs

W(eta) = (1 - eta) W(0) + eta W(1): before normalization the five operators are combinations of two, so the concatenation
lets the head form any strength of the family without a strength being selected or trained.

    python run_eta_channels.py --datasets synthetic --splits 0-1 --out_dir /tmp/eta_channels                 # check
    python run_eta_channels.py --datasets reddit,questions --rerun 0 --out_dir ../../output/z2/eta_channels
    python run_eta_channels.py --summarize ../../output/z2/eta_channels
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import gadbench
import main_gadbench as mg
from multi_eta_bank import fit
from run_esogad_c import _paired, load

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
CHANNELS = ('η channels, soft q', 'η channels, hard q̂', 'η channels, logits averaged', 'channels all at η = 0', 'η channels, permuted q')


def run_split(name, graph, labels, known, split, device, threshold):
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
    rec = {'dataset': name, 'split': split, 'threshold': threshold, 'phase1_time_s': time.time() - t0, 'methods': {}}
    hard = ((q > threshold) & ~loop).float()
    index = mg.undirected_pair_index(graph).to(device)
    num = int(index.max()) + 1
    per_pair = torch.zeros(num, device=device).scatter_(0, index, q)
    ok = torch.zeros(num, dtype=torch.bool, device=device).scatter_(0, index, ~loop)
    ids = ok.nonzero(as_tuple=True)[0]
    shuffled = per_pair.clone()
    shuffled[ids] = per_pair[ids[torch.randperm(ids.numel(), generator=torch.Generator().manual_seed(seed + 3)).to(device)]]
    permuted = shuffled[index]
    rec['flagged_share'] = float(hard[~loop].mean())

    m = rec['methods']

    def single(scores, cfg):
        gadbench.set_seed(seed)
        t0 = time.time()
        r = mg.train_node_model(graph_dev, labels_dev, masks, scores, cfg, device)
        return {'AUPRC': r['test']['AUPRC'], 'AUROC': r['test']['AUROC'], 'val': r['val']['AUPRC'], 'epoch': r['epoch'], 'eta': r['eta'], 'time_s': time.time() - t0}

    def bank(scores, etas, mode):
        t0 = time.time()
        r = fit(graph_dev, labels_dev, masks, scores, seed, device, list(etas), mode, False)
        out = {'AUPRC': r['AUPRC'], 'AUROC': r['AUROC'], 'val': r['val'], 'epoch': r['epoch'], 'parameters': r['parameters'], 'time_s': time.time() - t0}
        if 'branch_weight_share' in r:
            out['weight_share'] = r['branch_weight_share']
        if 'branch_AUPRC' in r:
            out['branch_AUPRC'] = r['branch_AUPRC']
        return out

    m['BWGNN'] = single(torch.zeros_like(q), mg.default_config(fix_eta=True, eta_init=0.0))
    m['ESO-GAD, learned η'] = single(q, learned)
    t0 = time.time()
    g = mg.select_eta(graph_dev, labels_dev, masks, q, mg.default_config(), seed, device, grid=GRID)
    m['ESO-GAD, grid η'] = {'AUPRC': g['test']['AUPRC'], 'AUROC': g['test']['AUROC'], 'val': g['val']['AUPRC'], 'epoch': g['epoch'], 'eta': g['eta'], 'time_s': time.time() - t0}
    m['η channels, soft q'] = bank(q, GRID, 'concat')
    m['η channels, hard q̂'] = bank(hard, GRID, 'concat')
    m['η channels, logits averaged'] = bank(q, GRID, 'heads')
    m['channels all at η = 0'] = bank(q, [0.0] * len(GRID), 'concat')
    m['η channels, permuted q'] = bank(permuted, GRID, 'concat')
    rec['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    print('{} split {}: '.format(name, split) + ' | '.join('{} {:.4f}'.format(k, v['AUPRC']) for k, v in m.items()), flush=True)
    return rec


def summarize(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# The η grid as channels of one network, against BWGNN', '',
             'GADBench semi-supervised protocol, shipped splits. Runs repeated as separate processes and averaged per split; paired Wilcoxon over the splits. '
             'Channels: one signed operator per η in 0, 0.25, 0.5, 0.75, 1, all channels concatenated before the output layers, one run, end to end.', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        by = {(r['split'], r.get('rerun', 0)): r for r in allr}
        splits, reruns = sorted({r['split'] for r in allr}), sorted({r.get('rerun', 0) for r in allr})
        reruns = [p for p in reruns if all((s, p) in by for s in splits)] or reruns
        splits = [s for s in splits if all((s, p) in by for p in reruns)]
        per = lambda f: np.array([np.mean([f(by[(s, p)]) for p in reruns]) for s in splits], float)
        ms = lambda v, s=100.0: '{:.2f} ± {:.2f}'.format(s * np.nanmean(v), s * np.nanstd(v))
        methods = list(allr[0]['methods'])
        metric = lambda key, name: per(lambda r: r['methods'][key][name])
        lines += ['## {} ({} splits, {} reruns; hard q̂ = 1 where q > {}, {:.1f}% of the pairs on average)'.format(
                      allr[0]['dataset'], len(splits), len(reruns), allr[0]['threshold'], 100 * np.mean([r['flagged_share'] for r in allr])), '',
                  '| Method | AUROC | AUPRC | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) | validation AUPRC | selected epoch | weights | time per split (s) | range of the mean AUPRC over the reruns |',
                  '| --- |' + ' --- |' * 9]
        for key in methods:
            cell = lambda name: '' if key == 'BWGNN' else '{:+.2f} ({} / {}, {:.3f})'.format(*_paired(metric('BWGNN', name), metric(key, name)))
            means = [np.mean([by[(s, p)]['methods'][key]['AUPRC'] for s in splits]) for p in reruns]
            params = allr[0]['methods'][key].get('parameters')
            lines.append('| {} | {} | {} | {} | {} | {:.2f} | {:.0f} | {} | {:.1f} | {:.2f} |'.format(
                key, ms(metric(key, 'AUROC')), ms(metric(key, 'AUPRC')), cell('AUROC'), cell('AUPRC'), 100 * metric(key, 'val').mean(), metric(key, 'epoch').mean(),
                '' if params is None else '{:,}'.format(params), metric(key, 'time_s').mean(), 100 * (max(means) - min(means))))
        pairs = [('η channels, soft q', 'channels all at η = 0'), ('η channels, soft q', 'η channels, permuted q'), ('η channels, soft q', 'ESO-GAD, grid η'),
                 ('η channels, hard q̂', 'channels all at η = 0'), ('η channels, soft q', 'η channels, logits averaged')]
        lines += ['', 'Paired differences in AUPRC (first minus second; wins / losses, p):', '']
        lines += ['- {} minus {}: {:+.2f} ({} / {}, p = {:.3f})'.format(a, b, *_paired(metric(b, 'AUPRC'), metric(a, 'AUPRC'))) for a, b in pairs]
        share = lambda key: np.mean([r['methods'][key]['weight_share'] for r in allr], axis=0)
        lines += ['', 'Share of the first output layer\'s weight norm on the channels of each η (0 / 0.25 / 0.5 / 0.75 / 1; 0.20 each = no preference): ' + '; '.join(
                      '{} {}'.format(k, ' / '.join('{:.3f}'.format(x) for x in share(k))) for k in ('η channels, soft q', 'η channels, hard q̂', 'η channels, permuted q')) + '.',
                  'Logits averaged, test AUPRC of each operator\'s own head (η = 0 / 0.25 / 0.5 / 0.75 / 1): ' + ' / '.join(
                      '{:.2f}'.format(100 * x) for x in np.mean([r['methods']['η channels, logits averaged']['branch_AUPRC'] for r in allr], axis=0)) + '.',
                  '', 'Peak {:.1f} GB.'.format(max(r['peak_gpu_gb'] for r in allr)), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='reddit,questions')
    p.add_argument('--threshold', type=float, default=0.4, help='cut-off of the hard prediction q_hat')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--rerun', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/eta_channels')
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
