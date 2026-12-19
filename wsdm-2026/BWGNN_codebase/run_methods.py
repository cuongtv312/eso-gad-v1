"""BWGNN, ESO-GAD and ESO-GAD edge-wise on any of the graphs, GADBench semi-supervised protocol (shipped splits, early
stopping on validation AUPRC, test AUROC / AUPRC / Rec@K). One script to run by hand, with every hyperparameter on the
command line.

Methods (--methods, comma-separated):
    bwgnn      the unsigned backbone: the same code with eta = 0
    esogad     the paper's cross-fitted edge calibrator and ONE strength, W = 1 - 2 eta q
               --eta_mode learned (default; trained with the node loss from --eta_init, range [0, --eta_max]),
               grid (one run per value of --eta_grid, chosen by validation AUPRC) or fixed (at --eta_init)
    edgewise   the same calibrator and a strength per edge, eta_uv = ew_eta_max * sigmoid(b + a^T LeakyReLU(P u_uv)),
               with the slope loss ew_beta * mean (eta_uv q_uv - t_uv)^2 on the supervised edges (run_attn_eta.AttnEta);
               --ew_mode region gives the per-region variant

esogad and edgewise share the Phase 1 scores of a split. The seed of a split is gadbench.trial_seed(split) + --seed.
Phase 1 and Phase 2 are not deterministic on the GPU between processes, so repeat a run as separate processes
(--reruns N starts N of them one after the other) and read the averages.

Results: one JSON line per (dataset, split, rerun, method) in <out_dir>/<dataset>.jsonl; finished lines are skipped, so a
stopped run resumes and a method can be added later. The settings are stored in <out_dir>/config.json, and a run with
other hyperparameters into the same folder is refused.

    python run_methods.py --datasets synthetic --splits 0-1 --device cpu --out_dir /tmp/run_methods          # check
    python run_methods.py --datasets reddit,questions --methods bwgnn,esogad,edgewise --reruns 3 --out_dir ../../output/runs/default
    python run_methods.py --datasets amazon --methods bwgnn,esogad --eta_mode grid --out_dir ../../output/runs/amazon_grid
    python run_methods.py --datasets bitcoin_otc --methods bwgnn,edgewise --ew_beta 0.5 --ew_att_dim 32 --hid_dim 64 --lr 0.005 --out_dir ../../output/runs/otc
    python run_methods.py --summarize ../../output/runs/default
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

METHODS = ('bwgnn', 'esogad', 'edgewise')
PROTOCOL_KEYS = ('datasets', 'methods', 'splits', 'reruns', 'rerun', 'device', 'out_dir', 'summarize')   # not part of the stored settings
NAN = float('nan')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group('what to run')
    g.add_argument('--datasets', type=str, default='reddit', help='comma-separated: reddit, weibo, tolokers, questions, amazon, yelp, tfinance, elliptic, bitcoin_otc, bitcoin_otc_clean, synthetic')
    g.add_argument('--methods', type=str, default='bwgnn,esogad,edgewise', help='comma-separated subset of ' + ', '.join(METHODS))
    g.add_argument('--splits', type=str, default='0-9', help="shipped splits, e.g. '0', '0-9', '0,3,5'")
    g.add_argument('--reruns', type=int, default=1, help='number of identical runs, each as a separate process')
    g.add_argument('--rerun', type=int, default=None, help='index of this process among the reruns (set by --reruns; give it to run one by hand)')
    g.add_argument('--seed', type=int, default=0, help='added to the seed of every split')
    g.add_argument('--device', type=str, default=None, help='cuda, cuda:0 or cpu (default: cuda if available)')
    g.add_argument('--out_dir', type=str, default='../../output/runs/default')
    g.add_argument('--summarize', type=str, default=None, help='print the summary of an output folder and exit')
    g.add_argument('--no_symmetrize', action='store_true', help='keep Weibo / Tolokers / Questions directed, as shipped')

    g = p.add_argument_group('Phase 2, all methods')
    g.add_argument('--hid_dim', type=int, default=64)
    g.add_argument('--order', type=int, default=2, help='Beta-wavelet order P')
    g.add_argument('--lr', type=float, default=0.01)
    g.add_argument('--epochs', type=int, default=200)
    g.add_argument('--patience', type=int, default=50)
    g.add_argument('--lambda_g', type=float, default=0.01, help='weight alpha of the gate KL term')
    g.add_argument('--gate_mode', type=str, default='learnable', choices=('learnable', 'uniform'))

    g = p.add_argument_group('Phase 1, the edge calibrator (esogad and edgewise)')
    g.add_argument('--edge_target', type=str, default='e1e2', choices=('e2', 'e1e2', 'soft'))
    g.add_argument('--edge_folds', type=int, default=5)
    g.add_argument('--edge_hidden', type=int, default=32)
    g.add_argument('--edge_epochs', type=int, default=150)
    g.add_argument('--edge_lr', type=float, default=1e-2)
    g.add_argument('--edge_wd', type=float, default=1e-5)
    g.add_argument('--edge_pos_weight', type=int, default=0, help='1 = class-weighted BCE in the calibrator loss')
    g.add_argument('--max_edges_cn', type=int, default=5_000_000, help='above this many edges the Salton / Jaccard statistics are zero')
    g.add_argument('--exact_overlap', action='store_true', help='exact Salton / Jaccard above --max_edges_cn')

    g = p.add_argument_group('esogad: one strength')
    g.add_argument('--eta_mode', type=str, default='learned', choices=('learned', 'grid', 'fixed'))
    g.add_argument('--eta_init', type=float, default=0.5, help='start of the learned eta, or the value of the fixed one')
    g.add_argument('--eta_max', type=float, default=1.0, help='upper end of the range of the learned eta')
    g.add_argument('--eta_grid', type=str, default='0,0.25,0.5,0.75,1', help='values compared with --eta_mode grid')
    g.add_argument('--eta_lr', type=float, default=None, help='separate learning rate of the learned eta (default: --lr)')

    g = p.add_argument_group('edgewise: a strength per edge')
    g.add_argument('--ew_mode', type=str, default='edge', choices=('edge', 'region'), help='edge attention, or attention over the labeled nodes within --ew_hops')
    g.add_argument('--ew_eta_max', type=float, default=2.0, help='upper end of the range of eta_uv')
    g.add_argument('--ew_eta_init', type=float, default=0.5, help='uniform value the strengths start from')
    g.add_argument('--ew_beta', type=float, default=1.0, help='weight of the slope loss (0: node loss only)')
    g.add_argument('--ew_att_dim', type=int, default=16, help='width of the attention')
    g.add_argument('--ew_eta_lr', type=float, default=None, help='learning rate of the scalar offset b (default: --lr)')
    g.add_argument('--ew_hops', type=int, default=2, help='radius of a region (region mode)')
    return p


def settings(args):
    return {k: v for k, v in sorted(vars(args).items()) if k not in PROTOCOL_KEYS}


def method_label(method, cfg):
    if method == 'bwgnn':
        return 'BWGNN'
    if method == 'esogad':
        return 'ESO-GAD, ' + {'learned': 'learned η', 'grid': 'grid η', 'fixed': 'η = {}'.format(cfg['eta_init'])}[cfg['eta_mode']]
    return 'ESO-GAD edge-wise ({}, β = {})'.format(cfg['ew_mode'], cfg['ew_beta'])


def run(args):
    import torch

    import gadbench
    import main_gadbench as mg
    from run_attn_eta import fit
    from run_esogad_c import load

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise SystemExit('unknown method(s) {}; choose from {}'.format(unknown, ', '.join(METHODS)))
    rerun = args.rerun or 0
    os.makedirs(args.out_dir, exist_ok=True)
    cfg_path = os.path.join(args.out_dir, 'config.json')
    mine = settings(args)
    if os.path.exists(cfg_path):
        stored = json.load(open(cfg_path))
        diff = {k: (stored.get(k), v) for k, v in mine.items() if stored.get(k) != v}
        if diff:
            raise SystemExit('{} was written with other settings: {}\nUse another --out_dir for this run.'.format(
                args.out_dir, ', '.join('{}: {} there, {} now'.format(k, a, b) for k, (a, b) in diff.items())))
    else:
        json.dump(mine, open(cfg_path, 'w'), indent=1)

    shared = dict(hid_dim=args.hid_dim, order=args.order, lr=args.lr, epochs=args.epochs, patience=args.patience, lambda_g=args.lambda_g,
                  gate_mode=args.gate_mode, edge_target=args.edge_target, edge_folds=args.edge_folds, edge_hidden=args.edge_hidden,
                  edge_epochs=args.edge_epochs, edge_lr=args.edge_lr, edge_wd=args.edge_wd, edge_pos_weight=args.edge_pos_weight,
                  max_edges_cn=args.max_edges_cn, exact_overlap=args.exact_overlap)
    base_cfg = mg.default_config(fix_eta=True, eta_init=0.0, **shared)
    eso_cfg = {'learned': lambda: mg.default_config(learn_eta=True, eta_init=args.eta_init, eta_max=args.eta_max, eta_lr=args.eta_lr, **shared),
               'fixed': lambda: mg.default_config(fix_eta=True, eta_init=args.eta_init, **shared),
               'grid': lambda: mg.default_config(eta_grid=args.eta_grid, **shared)}[args.eta_mode]()
    ew_cfg = mg.default_config(**shared)

    print('device {} | rerun {} | methods {} | settings: {}'.format(device, rerun, ', '.join(methods), json.dumps(mine)), flush=True)
    for name in args.datasets.split(','):
        name = name.strip()
        if name == 'synthetic' or not args.no_symmetrize:
            graph, known = load(name)
        else:
            graph = gadbench.load_graph(name, symmetrize=False, verbose=False)
            known = gadbench.known_label_mask(graph)
        labels = graph.ndata['label']
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {(r['split'], r['rerun'], r['method']) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        graph_dev, labels_dev = graph.to(device), labels.to(device)
        t_data = time.time()
        for split in mg.parse_trials(args.splits):
            todo = [m for m in methods if (split, rerun, m) not in done]
            if not todo:
                continue
            seed = gadbench.trial_seed(split) + args.seed
            masks = gadbench.split_masks(graph, split)
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            q, phase1 = None, 0.0
            if any(m != 'bwgnn' for m in todo):
                gadbench.set_seed(seed)
                t0 = time.time()
                q, _, _ = mg.calibrate(graph, labels.cpu(), masks[0].cpu(), eso_cfg, seed, device, known)
                phase1 = time.time() - t0
                if device.type == 'cuda':
                    torch.cuda.empty_cache()      # DGL allocates outside PyTorch's cache: release what Phase 1 left (T-Finance)
            for method in todo:
                t0 = time.time()
                if method == 'edgewise':
                    r = fit(graph_dev, labels_dev, masks, q, seed, device, args.ew_mode, lambda_e=args.ew_beta, eta_max=args.ew_eta_max,
                            eta_lr=args.ew_eta_lr, hops=args.ew_hops, cfg=ew_cfg, eta_init=args.ew_eta_init, att_dim=args.ew_att_dim)
                    out = {'AUROC': r['AUROC'], 'AUPRC': r['AUPRC'], 'RecK': r['RecK'], 'val': r['val'], 'epoch': r['epoch'],
                           'eta': r['eta_mean'], 'eta_std': r['eta_std'], 'eta_min': r['eta_min'], 'eta_max': r['eta_max'], 'negative': r['negative']}
                else:
                    gadbench.set_seed(seed)
                    if method == 'bwgnn':
                        r = mg.train_node_model(graph_dev, labels_dev, masks, torch.zeros(graph_dev.num_edges(), device=device), base_cfg, device)
                    elif args.eta_mode == 'grid':
                        r = mg.select_eta(graph_dev, labels_dev, masks, q, eso_cfg, seed, device)
                    else:
                        r = mg.train_node_model(graph_dev, labels_dev, masks, q, eso_cfg, device)
                    out = {'AUROC': r['test']['AUROC'], 'AUPRC': r['test']['AUPRC'], 'RecK': r['test']['RecK'], 'val': r['val']['AUPRC'],
                           'epoch': r['epoch'], 'eta': r['eta'], 'eta_std': 0.0, 'negative': r['r_minus']}
                out.update(dataset=name, split=split, rerun=rerun, method=method, seed=seed, time_s=time.time() - t0,
                           phase1_time_s=0.0 if method == 'bwgnn' else phase1,
                           peak_gpu_gb=torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0)
                with open(path, 'a') as f:
                    f.write(json.dumps(out) + '\n')
                print('{} split {} rerun {} | {:<9} AUROC {:.4f}  AUPRC {:.4f}  Rec@K {:.4f}  η {:.3f}  negative {:.2%}  epoch {}  {:.1f}s'.format(
                    name, split, rerun, method, out['AUROC'], out['AUPRC'], out['RecK'], out['eta'], out['negative'], out['epoch'], out['time_s']), flush=True)
        print('{} rerun {}: {:.1f} min'.format(name, rerun, (time.time() - t_data) / 60), flush=True)


def paired(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(b, float) - np.asarray(a, float)
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = NAN
    return 100 * d.mean(), int((d > 1e-9).sum()), int((d < -1e-9).sum()), p


def summarize(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    cfg = json.load(open(os.path.join(out_dir, 'config.json')))
    lines = ['# BWGNN, ESO-GAD and ESO-GAD edge-wise', '',
             'GADBench semi-supervised protocol, shipped splits; test scores at the best validation AUPRC, in percent, mean ± std over the splits. '
             'Reruns are averaged per split before the paired Wilcoxon test over the splits.', '',
             'Settings: ' + ', '.join('{} = {}'.format(k, v) for k, v in cfg.items()) + '.', '']
    overall = {}
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        recs = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        name = recs[0]['dataset']
        methods = [m for m in METHODS if any(r['method'] == m for r in recs)]
        per = {}                                                  # method -> {split: mean over reruns of each field}
        for m in methods:
            by = {}
            for r in (x for x in recs if x['method'] == m):
                by.setdefault(r['split'], []).append(r)
            per[m] = {s: {k: float(np.mean([x[k] for x in v])) for k in ('AUROC', 'AUPRC', 'RecK', 'eta', 'negative', 'epoch', 'time_s', 'phase1_time_s')} for s, v in by.items()}
            per[m]['_reruns'] = sorted({len(v) for v in by.values()})
        ms = lambda v: '{:.2f} ± {:.2f}'.format(100 * np.mean(v), 100 * np.std(v))
        lines += ['## {}'.format(name), '',
                  '| Method | splits (reruns) | AUROC | AUPRC | Rec@K | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) | η | negative edges | epoch | time per split (s) |',
                  '| --- |' + ' --- |' * 10]
        for m in methods:
            splits = sorted(s for s in per[m] if s != '_reruns')
            col = lambda k: np.array([per[m][s][k] for s in splits])
            cells = ['', '']
            if m != 'bwgnn' and 'bwgnn' in per:
                common = [s for s in splits if s in per['bwgnn']]
                if common:
                    cells = ['{:+.2f} ({} / {}, {:.3f})'.format(*paired([per['bwgnn'][s][k] for s in common], [per[m][s][k] for s in common])) for k in ('AUROC', 'AUPRC')]
                    overall.setdefault(m, {})[name] = tuple(100 * (np.mean([per[m][s][k] for s in common]) - np.mean([per['bwgnn'][s][k] for s in common])) for k in ('AUROC', 'AUPRC'))
            lines.append('| {} | {} ({}) | {} | {} | {} | {} | {} | {:.2f} | {:.2f}% | {:.0f} | {:.1f} |'.format(
                method_label(m, cfg), len(splits), '/'.join(str(x) for x in per[m]['_reruns']), ms(col('AUROC')), ms(col('AUPRC')), ms(col('RecK')), cells[0], cells[1],
                col('eta').mean(), 100 * col('negative').mean(), col('epoch').mean(), (col('time_s') + col('phase1_time_s')).mean()))
        lines += ['', 'Peak GPU memory {:.1f} GB.'.format(max(r.get('peak_gpu_gb', 0.0) for r in recs)), '']
    if overall:
        graphs = sorted({g for v in overall.values() for g in v})
        lines += ['## Over the graphs: difference to BWGNN', '', '| Method | metric | ' + ' | '.join(graphs) + ' | graphs above BWGNN | mean Δ |', '| --- |' + ' --- |' * (len(graphs) + 3)]
        for m, v in overall.items():
            for i, metric in enumerate(('AUROC', 'AUPRC')):
                d = [v[g][i] for g in graphs if g in v]
                lines.append('| {} | {} | {} | {} of {} | {:+.2f} |'.format(method_label(m, cfg), metric, ' | '.join('{:+.2f}'.format(v[g][i]) if g in v else '' for g in graphs),
                                                                            sum(x > 1e-9 for x in d), len(d), float(np.mean(d))))
        lines.append('')
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    args = build_parser().parse_args()
    if args.summarize:
        return summarize(args.summarize)
    if args.rerun is None and args.reruns > 1:                    # one process per rerun
        argv, skip = [], False
        for a in sys.argv[1:]:
            if skip:
                skip = False
            elif a == '--reruns':
                skip = True
            elif not a.startswith('--reruns='):
                argv.append(a)
        for k in range(args.reruns):
            code = subprocess.call([sys.executable, os.path.abspath(__file__)] + argv + ['--rerun', str(k)])
            if code != 0:
                raise SystemExit('rerun {} stopped with exit code {}'.format(k, code))
        return summarize(args.out_dir)
    run(args)
    if args.rerun is None:
        summarize(args.out_dir)


if __name__ == '__main__':
    main()
