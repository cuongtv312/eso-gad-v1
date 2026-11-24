"""ESO-GAD with eta as a fixed hyperparameter selected on validation.

For every dataset and shipped split: Phase 1 once (the paper's calibrator,
frozen), then Phase 2 once per eta in {0, 0.25, 0.5, 0.75, 1} with eta fixed,
the same seed, split, scores and settings (main_gadbench.select_eta). The eta
with the best validation AUPRC is the reported model; ties go to the smaller
eta. eta = 0 is the unsigned backbone (BWGNN's operator in this code) and is
the baseline every row is compared with. Test labels are only used to score
the finished models.

As a reference the earlier behaviour (eta trained with the node loss from
0.5) is run on the same scores and seed; --no_learned skips it.

    python run_eta_grid.py --datasets amazon,yelp --out_dir ../../output/phase1/eta_grid
    python run_eta_grid.py --summarize ../../output/phase1/eta_grid

One JSON line per (dataset, split) goes to <out_dir>/<dataset>.jsonl; a run
that is started again skips the splits already there. --summarize writes
<out_dir>/summary.md and summary.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import gadbench
import main_gadbench as mg

METRICS = ('AUROC', 'AUPRC', 'RecK')


def run_dataset(name, out_dir, trials, cfg, device, learned=True):
    path = os.path.join(out_dir, name + '.jsonl')
    done = set()
    if os.path.exists(path):
        done = {json.loads(line)['trial'] for line in open(path)}
    todo = [t for t in trials if t not in done]
    if not todo:
        print('{}: all {} split(s) already in {}'.format(name, len(trials), path), flush=True)
        return
    graph = gadbench.load_graph(name, symmetrize=not cfg.no_symmetrize)
    labels = graph.ndata['label']
    known = gadbench.known_label_mask(graph)
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    for trial in todo:
        masks = gadbench.split_masks(graph, trial)
        seed = gadbench.trial_seed(trial)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        gadbench.set_seed(seed)
        t0 = time.time()
        q, edge_diag, _ = mg.calibrate(graph, labels.cpu(), masks[0].cpu(), cfg, seed, device, known)
        phase1 = time.time() - t0

        result = mg.select_eta(graph_dev, labels_dev, masks, q, cfg, seed, device)
        row = {'dataset': name, 'trial': trial, 'seed': seed, 'eta_selected': result['eta_selected'],
               'selected': {'val': result['val'], 'test': result['test'], 'epoch': result['epoch']},
               'grid': result['grid'], 'phase1_time_s': phase1, 'grid_time_s': result['train_time_s'],
               'edge': edge_diag, 'num_nodes': graph.num_nodes(), 'num_edges': graph.num_edges(),
               'train_labels': int(masks[0].sum()), 'val_labels': int(masks[1].sum()),
               'config': {k: v for k, v in vars(cfg).items() if k not in ('out', 'save_q', 'device')}}
        if learned:
            learned_cfg = argparse.Namespace(**vars(cfg))
            learned_cfg.fix_eta, learned_cfg.learn_eta = False, True
            gadbench.set_seed(seed)
            r = mg.train_node_model(graph_dev, labels_dev, masks, q, learned_cfg, device)
            row['learned'] = {'val': r['val'], 'test': r['test'], 'epoch': r['epoch'], 'eta': r['eta'],
                              'eta_start': learned_cfg.eta_init, 'train_time_s': r['train_time_s']}
        row['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
        del q

        base = mg.grid_member(result, 0.0)
        print('{} split {}: selected eta {:g} | test AUROC {:.2f} AUPRC {:.2f} | eta = 0: AUROC {:.2f} AUPRC {:.2f} | '
              'val AUPRC by eta: {} | phase 1 {:.1f}s, grid {:.1f}s, peak {:.1f} GB'.format(
                  name, trial, row['eta_selected'], 100 * result['test']['AUROC'], 100 * result['test']['AUPRC'],
                  100 * base['test']['AUROC'] if base else float('nan'),
                  100 * base['test']['AUPRC'] if base else float('nan'),
                  ' '.join('{:g}:{:.1f}'.format(m['eta'], 100 * m['val']['AUPRC']) for m in result['grid']),
                  phase1, row['grid_time_s'], row['peak_gpu_gb']), flush=True)
        os.makedirs(out_dir, exist_ok=True)
        with open(path, 'a') as f:
            f.write(json.dumps(row) + '\n')


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def _ms(values):
    v = np.asarray(values, dtype=float) * 100
    return float(v.mean()), float(v.std())          # population std, as GADBench reports it


def _fmt(pair):
    return '{:.2f} ± {:.2f}'.format(*pair)


def _wilcoxon(diff):
    from scipy.stats import wilcoxon
    diff = np.asarray(diff, dtype=float)
    if np.allclose(diff, 0):
        return float('nan')
    try:
        return float(wilcoxon(diff).pvalue)
    except ValueError:
        return float('nan')


def _paired(a, b, metric):
    """Test metric of model a minus model b over the splits, in points."""
    diff = np.array([x['test'][metric] - y['test'][metric] for x, y in zip(a, b)]) * 100
    return {'mean': float(diff.mean()), 'std': float(diff.std()), 'wins': int((diff > 1e-9).sum()),
            'ties': int((np.abs(diff) <= 1e-9).sum()), 'losses': int((diff < -1e-9).sum()), 'p': _wilcoxon(diff)}


def summarize(out_dir):
    files = sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl'))
    order = [d for d in gadbench.DATASETS if d + '.jsonl' in files] + \
            [f[:-6] for f in files if f[:-6] not in gadbench.DATASETS]
    lines, summary = [], {}
    add = lines.append
    add('# ESO-GAD with η fixed and selected on validation AUPRC\n')
    add('GADBench semi-supervised protocol (100 training labels, 100 validation labels, shipped splits, at most 200 '
        'epochs, early stopping on validation AUPRC). Phase 1 runs once per split; Phase 2 runs once per η with η '
        'fixed, from the same seed and with the same frozen scores. The reported model is the η with the best '
        'validation AUPRC of that split (ties to the smaller η). η = 0 is the unsigned backbone. Scores in percent, '
        'mean ± population standard deviation over the splits.\n')

    per = {}
    for name in order:
        rows = sorted((json.loads(line) for line in open(os.path.join(out_dir, name + '.jsonl'))), key=lambda r: r['trial'])
        etas = [m['eta'] for m in rows[0]['grid']]
        member = {e: [next(m for m in r['grid'] if abs(m['eta'] - e) < 1e-9) for r in rows] for e in etas}
        selected = [r['selected'] for r in rows]
        picks = [r['eta_selected'] for r in rows]
        mean_val = {e: float(np.mean([m['val']['AUPRC'] for m in member[e]])) for e in etas}
        eta_dataset = max(etas, key=lambda e: (mean_val[e], -e))          # one value per dataset, by mean validation AUPRC
        s = {'splits': len(rows), 'etas': etas, 'picks': picks, 'eta_per_dataset': eta_dataset,
             'by_eta': {str(e): {'val_AUPRC': _ms([m['val']['AUPRC'] for m in member[e]]),
                                 'times_selected': picks.count(e),
                                 **{k: _ms([m['test'][k] for m in member[e]]) for k in METRICS}} for e in etas},
             'selected': {'val_AUPRC': _ms([x['val']['AUPRC'] for x in selected]),
                          **{k: _ms([x['test'][k] for x in selected]) for k in METRICS}},
             'selected_minus_eta0': {k: _paired(selected, member[0.0], k) for k in METRICS} if 0.0 in member else None,
             'per_dataset_minus_eta0': {k: _paired(member[eta_dataset], member[0.0], k) for k in METRICS}
             if 0.0 in member else None,
             'phase1_time_s': float(np.mean([r['phase1_time_s'] for r in rows])),
             'grid_time_s': float(np.mean([r['grid_time_s'] for r in rows])),
             'peak_gpu_gb': float(np.max([r['peak_gpu_gb'] for r in rows])),
             'total_time_s': float(np.sum([r['phase1_time_s'] + r['grid_time_s'] +
                                           r.get('learned', {}).get('train_time_s', 0.0) for r in rows]))}
        if all('learned' in r for r in rows):
            learned = [r['learned'] for r in rows]
            s['learned'] = {'val_AUPRC': _ms([x['val']['AUPRC'] for x in learned]),
                            'eta_end': float(np.mean([x['eta'] for x in learned])),
                            **{k: _ms([x['test'][k] for x in learned]) for k in METRICS}}
            s['selected_minus_learned'] = {k: _paired(selected, learned, k) for k in METRICS}
            s['learned_minus_eta0'] = {k: _paired(learned, member[0.0], k) for k in METRICS} if 0.0 in member else None
        summary[name] = s
        per[name] = rows

    def pstr(p):
        return 'n/a' if p != p else '{:.2f}'.format(p)

    add('## Comparison with η = 0\n')
    add('| Dataset | Splits | η = 0: AUROC | η = 0: AUPRC | Selected η: AUROC | Selected η: AUPRC | Δ AUROC | Δ AUPRC | '
        'AUPRC wins / ties / losses | Wilcoxon p (AUPRC) | Selected η (count) |')
    add('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for name in order:
        s = summary[name]
        b, d = s['by_eta']['0.0'], s['selected_minus_eta0']
        add('| {} | {} | {} | {} | {} | {} | {:+.2f} | {:+.2f} | {} / {} / {} | {} | {} |'.format(
            name, s['splits'], _fmt(b['AUROC']), _fmt(b['AUPRC']), _fmt(s['selected']['AUROC']),
            _fmt(s['selected']['AUPRC']), d['AUROC']['mean'], d['AUPRC']['mean'], d['AUPRC']['wins'],
            d['AUPRC']['ties'], d['AUPRC']['losses'], pstr(d['AUPRC']['p']),
            ', '.join('{:g} ×{}'.format(e, s['picks'].count(e)) for e in sorted(set(s['picks'])))))
    add('\nΔ is the selected model minus η = 0 on the same split, averaged. A tie is a split where η = 0 was selected. '
        'The Wilcoxon test is paired and two-sided over the splits.\n')

    add('## Every η, and two other ways to set it\n')
    add('"One η per dataset" takes the η with the best mean validation AUPRC over the splits. "Learned" is the earlier '
        'behaviour (η trained with the node loss from 0.5) on the same scores and seed; it is a reference.\n')
    add('| Dataset | η | Validation AUPRC | Test AUROC | Test AUPRC | Test Rec@K | Selected in |')
    add('| --- | --- | --- | --- | --- | --- | --- |')
    for name in order:
        s = summary[name]
        for e in s['etas']:
            b = s['by_eta'][str(e)]
            add('| {} | {:g} | {} | {} | {} | {} | {} of {} |'.format(
                name, e, _fmt(b['val_AUPRC']), _fmt(b['AUROC']), _fmt(b['AUPRC']), _fmt(b['RecK']),
                b['times_selected'], s['splits']))
        x = s['selected']
        add('| {} | **selected per split** | {} | {} | {} | {} | |'.format(
            name, _fmt(x['val_AUPRC']), _fmt(x['AUROC']), _fmt(x['AUPRC']), _fmt(x['RecK'])))
        b = s['by_eta'][str(s['eta_per_dataset'])]
        add('| {} | one η per dataset ({:g}) | {} | {} | {} | {} | |'.format(
            name, s['eta_per_dataset'], _fmt(b['val_AUPRC']), _fmt(b['AUROC']), _fmt(b['AUPRC']), _fmt(b['RecK'])))
        if 'learned' in s:
            x = s['learned']
            add('| {} | learned from 0.5 (ends at {:.2f}) | {} | {} | {} | {} | |'.format(
                name, x['eta_end'], _fmt(x['val_AUPRC']), _fmt(x['AUROC']), _fmt(x['AUPRC']), _fmt(x['RecK'])))

    if all('learned' in summary[n] for n in order):
        add('\n## Against the learned η\n')
        add('| Dataset | Selected − learned: Δ AUROC | Δ AUPRC | wins / ties / losses | Wilcoxon p | Learned − (η = 0): Δ AUPRC | '
            'Wilcoxon p |')
        add('| --- | --- | --- | --- | --- | --- | --- |')
        for name in order:
            d, l0 = summary[name]['selected_minus_learned'], summary[name]['learned_minus_eta0']
            add('| {} | {:+.2f} | {:+.2f} | {} / {} / {} | {} | {:+.2f} | {} |'.format(
                name, d['AUROC']['mean'], d['AUPRC']['mean'], d['AUPRC']['wins'], d['AUPRC']['ties'], d['AUPRC']['losses'],
                pstr(d['AUPRC']['p']), l0['AUPRC']['mean'], pstr(l0['AUPRC']['p'])))

    add('\n## Does the validation gain carry to the test set?\n')
    add('Per split, the best signed value (η > 0) against η = 0: gain in validation AUPRC and gain in test AUPRC.\n')
    add('| Dataset | Mean validation gain | Mean test gain | Correlation over splits | Splits with validation gain > 0 | '
        'of those, test gain > 0 |')
    add('| --- | --- | --- | --- | --- | --- |')
    for name in order:
        gv, gt = [], []
        for r in per[name]:
            base = next(m for m in r['grid'] if m['eta'] == 0.0)
            signed = max((m for m in r['grid'] if m['eta'] > 0), key=lambda m: (m['val']['AUPRC'], -m['eta']))
            gv.append(100 * (signed['val']['AUPRC'] - base['val']['AUPRC']))
            gt.append(100 * (signed['test']['AUPRC'] - base['test']['AUPRC']))
        gv, gt = np.array(gv), np.array(gt)
        corr = float(np.corrcoef(gv, gt)[0, 1]) if gv.std() > 0 and gt.std() > 0 else float('nan')
        summary[name]['validation_to_test'] = {'val_gain': float(gv.mean()), 'test_gain': float(gt.mean()), 'corr': corr}
        add('| {} | {:+.2f} | {:+.2f} | {} | {} of {} | {} |'.format(
            name, gv.mean(), gt.mean(), pstr(corr), int((gv > 0).sum()), len(gv), int(((gv > 0) & (gt > 0)).sum())))

    add('\n## Cost\n')
    add('| Dataset | Phase 1 per split (s) | Phase 2, whole grid, per split (s) | Peak GPU memory (GB) | Total (min) |')
    add('| --- | --- | --- | --- | --- |')
    for name in order:
        s = summary[name]
        add('| {} | {:.1f} | {:.1f} | {:.1f} | {:.1f} |'.format(
            name, s['phase1_time_s'], s['grid_time_s'], s['peak_gpu_gb'], s['total_time_s'] / 60))
    total = sum(s['total_time_s'] for s in summary.values())
    add('\nTraining time in total: {:.1f} minutes ({:.2f} GPU-hours), without data loading.'.format(total / 60, total / 3600))

    text = '\n'.join(lines) + '\n'
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text)
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(text)
    return summary


def main():
    parser = mg.build_parser()
    parser.description = __doc__
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument('--datasets', type=str, default='amazon,yelp')
    parser.add_argument('--out_dir', type=str, default='../../output/phase1/eta_grid')
    parser.add_argument('--no_learned', action='store_true', help='Skip the learned-eta reference run')
    parser.add_argument('--summarize', type=str, default=None, help='Only write the summary of this folder')
    cfg = parser.parse_args()
    if cfg.summarize:
        return summarize(cfg.summarize)
    if cfg.fix_eta or cfg.learn_eta:
        parser.error('run_eta_grid.py compares fixed values of eta; use main_gadbench.py for --fix_eta / --learn_eta')
    device = torch.device(cfg.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    trials = mg.parse_trials(cfg.trials)
    for name in cfg.datasets.split(','):
        run_dataset(name, cfg.out_dir, trials, cfg, device, learned=not cfg.no_learned)
    summarize(cfg.out_dir)


if __name__ == '__main__':
    main()
