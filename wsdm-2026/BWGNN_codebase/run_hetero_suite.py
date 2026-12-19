"""Six-step check of a graph before ESO-GAD is claimed on it, with the graph's STANDARD splits (split columns 0-9:
GADBench's fully supervised splits for Tolokers / Questions, the shipped or LINKX-style 50 / 25 / 25 splits for the
graphs built by prepare_hetero_graphs.py). Test AUROC, AUPRC and Rec@K at the best validation AUPRC.

    floor       BWGNN (eta = 0), MLP on the features, MLP on [x, P x, P^2 x]
    audit       edge heterophily, by class, adjusted homophily, reciprocity where the raw graph is directed (--audit)
    headroom    oracle signs at eta = 1, and with 20% of the pairs flipped (uses all labels; analysis only)
    pair signal the paper's calibrator on held-out pairs: edge AUROC, and AUROC inside cells of the two node beliefs
                (cross-fitted MLP on the propagated features); 0.5 inside the cells = a node score
    ESO-GAD     learned eta, eta = 1, and the scores permuted over pairs at eta = 1

ESO-GAD has BWGNN's architecture (one extra scalar), so the permuted scores are also its capacity control.
Features wider than 512 columns are reduced by a fixed Gaussian projection to 64 for the edge descriptor only.

    python run_hetero_suite.py --datasets synthetic --splits 0-1 --device cpu --out_dir /tmp/hetero       # check
    python run_hetero_suite.py --audit --datasets minesweeper,tolokers,questions,genius,penn94,twitch_gamers
    python run_hetero_suite.py --datasets minesweeper,tolokers,questions,genius,penn94,twitch_gamers --rerun 0 --out_dir ../../output/sr/hetero
    python run_hetero_suite.py --summarize ../../output/sr/hetero
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import gadbench
import main_gadbench as mg
from edge_calibration import cross_fitted_edge_calibration, cross_fitted_node_posterior, stratified_fold_assignment
from run_esogad_c import _paired, load
from run_sr_gates import inside_cells_auc, teacher_features

ROWS = ('BWGNN', 'MLP, features', 'MLP, propagated features', 'oracle signs, η = 1', 'oracle signs, 20% flipped, η = 1',
        'ESO-GAD, learned η', 'ESO-GAD, η = 1', 'ESO-GAD scores permuted over pairs, η = 1')


def audit(name):
    import dgl
    from dataset import GADBENCH_DATASETS_DIR
    graph, known = load(name)
    y = graph.ndata['label']
    src, dst = graph.edges()
    m = (src != dst) & known[src] & known[dst]
    s, d = src[m], dst[m]
    t = (y[s] != y[d]).float()
    pos = y[s] == 1
    deg = torch.zeros(graph.num_nodes()).index_add_(0, s, torch.ones(s.numel()))
    share = torch.stack([deg[known & (y == c)].sum() for c in (0, 1)]) / deg[known].sum()
    h_edge = 1 - float(t.mean())
    adj = (h_edge - float((share ** 2).sum())) / (1 - float((share ** 2).sum()))
    line = '| {} | {:,} | {:,} | {:.1f}% | {:.3f} | {:.3f} | {:.3f} | {:+.3f} | {:.1f} |'.format(
        name, int(known.sum()), int(m.sum()) // 2, 100 * float(y[known].float().mean()), float(t.mean()), float(t[pos].mean()), float(t[~pos].mean()), adj, float(deg[known].mean()))
    extra = ''
    raw = dgl.load_graphs(os.path.join(GADBENCH_DATASETS_DIR, name))[0][0]
    if 'recip' in raw.edata and 0 < float(raw.edata['recip'].float().mean()) < 1:
        rs, rd = raw.edges()
        rt = (raw.ndata['label'][rs] != raw.ndata['label'][rd]).float()
        rp, r = raw.ndata['label'][rs] == 1, raw.edata['recip'].bool()        # stored as uint8: without .bool() the negation is not a mask
        extra = '{}: reciprocal pairs are {:.1f}% of the pairs; heterophilic share reciprocal / one-way {:.3f} / {:.3f}; at a positive node {:.3f} / {:.3f}; at a negative node {:.3f} / {:.3f}.'.format(
            name, 100 * float(r.float().mean()), float(rt[r].mean()), float(rt[~r].mean()), float(rt[r & rp].mean()), float(rt[~r & rp].mean()), float(rt[r & ~rp].mean()), float(rt[~r & ~rp].mean()))
    return line, extra


def fit_mlp(x, labels_dev, masks, seed, device, hidden=64, epochs=200, patience=50, lr=0.01):
    train_mask, val_mask, test_mask = (m.to(device) for m in masks)
    gadbench.set_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y_train = labels_dev[train_mask]
    w = torch.tensor([1.0, (1 - y_train).sum().item() / max(y_train.sum().item(), 1)], device=device)
    y_val, y_test = labels_dev[val_mask].cpu().numpy(), labels_dev[test_mask].cpu().numpy()
    best, wait = {'val': -1.0}, 0
    for epoch in range(epochs):
        model.train()
        loss = F.cross_entropy(model(x[train_mask]), y_train, weight=w)
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            probs = model(x).softmax(1)[:, 1]
        val = gadbench.evaluate(y_val, probs[val_mask])['AUPRC']
        if val > best['val']:
            best, wait = dict(gadbench.evaluate(y_test, probs[test_mask]), val=val, epoch=epoch), 0
        else:
            wait += 1
            if wait > patience:
                break
    return best


def run_split(name, graph, labels, known, split, device, cache):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split, semi_supervised=False)
    train_mask = masks[0].cpu()
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    cfg = mg.default_config(learn_eta=True)
    full, base = mg.default_config(fix_eta=True, eta_init=1.0), mg.default_config(fix_eta=True, eta_init=0.0)
    src, dst = graph.edges()
    loop = src == dst
    if 'tx' not in cache:
        feat = graph.ndata['feature'].float()
        cache['x'] = ((feat - feat.mean(0, keepdim=True)) / feat.std(0, keepdim=True).clamp(min=1e-6)).to(device)
        cache['tx'] = teacher_features(graph, device).to(device)
        cache['pair'] = mg.undirected_pair_index(graph)
        cache['p1'] = feat if feat.shape[1] <= 512 else feat @ (torch.randn(feat.shape[1], 64, generator=torch.Generator().manual_seed(0)) / 8.0)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    rec = {'dataset': name, 'split': split, 'rows': {}, 'train': int(train_mask.sum()), 'train_pos': int(labels[train_mask].sum())}

    def phase2(scores, c):
        gadbench.set_seed(seed)
        r = mg.train_node_model(graph_dev, labels_dev, masks, scores.to(device), c, device)
        return dict(r['test'], eta=r['eta'], negative=r['r_minus'])

    R = rec['rows']
    R['BWGNN'] = phase2(torch.zeros(graph.num_edges()), base)
    R['MLP, features'] = fit_mlp(cache['x'], labels_dev, masks, seed, device)
    R['MLP, propagated features'] = fit_mlp(cache['tx'], labels_dev, masks, seed, device)
    for key, flip in (('oracle signs, η = 1', 0.0), ('oracle signs, 20% flipped, η = 1', 0.2)):
        q_or, _, _ = mg.calibrate(graph, labels.cpu(), train_mask, mg.default_config(q_mode='oracle', oracle_flip=flip), seed, device, known)
        R[key] = phase2(q_or, full)

    # the paper's calibrator and the node beliefs
    k = cfg.edge_folds
    gadbench.set_seed(seed)
    t1 = time.time()
    q, diag, _ = cross_fitted_edge_calibration(
        graph, cache['p1'], labels.cpu(), train_mask, k=k, hidden_dim=cfg.edge_hidden, epochs=cfg.edge_epochs, lr=cfg.edge_lr, weight_decay=cfg.edge_wd,
        seed=seed, max_edges_for_common_neighbors=cfg.max_edges_cn, device=device, edge_target=cfg.edge_target, pos_weight=False, train_on_self_loops=False, return_extras=True)
    rec['phase1_s'] = time.time() - t1
    fold_of = stratified_fold_assignment(labels.cpu(), train_mask, k, seed)
    gadbench.set_seed(seed)
    _, pi = cross_fitted_node_posterior(cache['tx'], labels, train_mask, fold_of, k, device=device)
    pi = pi.cpu()
    held = ((src < dst) & known[src] & known[dst] & ~train_mask[src] & ~train_mask[dst]).nonzero(as_tuple=True)[0]
    if held.numel() > 1_000_000:
        held = held[torch.randperm(held.numel(), generator=torch.Generator().manual_seed(seed))[:1_000_000]]
    t = (labels[src[held]] != labels[dst[held]]).numpy()
    s = q.cpu()[held].numpy()
    pu, pv = pi[src[held]].numpy(), pi[dst[held]].numpy()
    xor = pu + pv - 2 * pu * pv
    rec['edge'] = {'pairs': int(held.numel()), 'hetero': float(t.mean()), 'auroc': float(roc_auc_score(t, s)), 'cells': float(inside_cells_auc(s, t, pu, pv)),
                   'node_product_auroc': float(roc_auc_score(t, xor)), 'e2': int(diag.get('num_E_LL', 0)), 'e1': int(diag.get('num_E_LU', 0))}
    R['ESO-GAD, learned η'] = phase2(q, cfg)
    R['ESO-GAD, η = 1'] = phase2(q, full)
    pair = cache['pair']
    num = int(pair.max()) + 1
    shuffled = torch.zeros(num).index_copy_(0, pair, q.cpu())[torch.randperm(num, generator=torch.Generator().manual_seed(seed + 3))][pair]
    shuffled[loop] = 0.0
    R['ESO-GAD scores permuted over pairs, η = 1'] = phase2(shuffled, full)
    rec['time_s'] = time.time() - t0
    rec['peak_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    print('{} split {}: '.format(name, split) + ' | '.join('{} {:.4f}'.format(key.split(',')[0][:14] + key[-6:], R[key]['AUPRC']) for key in ROWS)
          + ' | cells {:.3f} | {:.0f}s'.format(rec['edge']['cells'], rec['time_s']), flush=True)
    return rec


def summarize(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# Six-step check, standard splits', '', 'Reruns averaged per split; paired Wilcoxon over the splits; scores in percent.', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        splits = sorted({r['split'] for r in allr})
        per = lambda f: np.array([np.mean([f(r) for r in allr if r['split'] == s]) for s in splits], float)
        e = lambda key: per(lambda r: r['edge'][key])
        lines += ['## {} ({} splits, {} reruns; {:,} training labels, {:,} positive)'.format(allr[0]['dataset'], len(splits), len(allr) // len(splits), allr[0]['train'], allr[0]['train_pos']), '',
                  '| Method | AUROC | AUPRC | Rec@K | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) | η | negative edges |', '| --- |' + ' --- |' * 7]
        for key in ROWS:
            met = lambda f: per(lambda r: r['rows'][key][f])
            d = ['', ''] if key == 'BWGNN' else ['{:+.2f} ({} / {}, {:.3f})'.format(*_paired(per(lambda r: r['rows']['BWGNN'][f]), met(f))) for f in ('AUROC', 'AUPRC')]
            tail = '{:.2f} | {:.1f}%'.format(met('eta').mean(), 100 * met('negative').mean()) if 'eta' in allr[0]['rows'][key] else ' | '
            lines.append('| {} | {:.2f} ± {:.2f} | {:.2f} ± {:.2f} | {:.2f} ± {:.2f} | {} | {} | {} |'.format(
                key, 100 * met('AUROC').mean(), 100 * met('AUROC').std(), 100 * met('AUPRC').mean(), 100 * met('AUPRC').std(), 100 * met('RecK').mean(), 100 * met('RecK').std(), d[0], d[1], tail))
        a, b = per(lambda r: r['rows']['ESO-GAD scores permuted over pairs, η = 1']['AUPRC']), per(lambda r: r['rows']['ESO-GAD, η = 1']['AUPRC'])
        lines += ['', 'Calibrator on {:,.0f} held-out pairs ({:.1f}% heterophilic): edge AUROC {:.3f} ± {:.3f}; inside cells of the node beliefs {:.3f} ± {:.3f}; product of the node beliefs alone {:.3f}. '
                  'Training pairs with two labels {:,.0f}, with one {:,.0f}.'.format(e('pairs').mean(), 100 * e('hetero').mean(), e('auroc').mean(), e('auroc').std(), e('cells').mean(), e('cells').std(),
                                                                                  e('node_product_auroc').mean(), e('e2').mean() / 2, e('e1').mean() / 2),
                  'ESO-GAD at η = 1 minus its permuted scores (AUPRC): {:+.2f} ({} / {}, p = {:.3f}). Time per split {:.0f} s (Phase 1 {:.0f} s), peak {:.1f} GB.'.format(
                      *_paired(a, b), np.mean([r['time_s'] for r in allr]), np.mean([r['phase1_s'] for r in allr]), max(r['peak_gb'] for r in allr)), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='minesweeper,tolokers,questions,genius,penn94,twitch_gamers')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--rerun', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/sr/hetero')
    p.add_argument('--audit', action='store_true')
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    if args.audit:
        print('| Graph | labeled nodes | pairs with known labels | positive | edge heterophily | at a positive node | at a negative node | adjusted homophily | mean degree |\n| --- |' + ' --- |' * 8)
        notes = []
        for name in args.datasets.split(','):
            line, extra = audit(name)
            print(line, flush=True)
            notes.append(extra)
        print('\n' + '\n'.join(x for x in notes if x))
        return
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        graph, known = load(name)
        labels = graph.ndata['label']
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {(r['split'], r.get('rerun', 0)) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        cache = {}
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
