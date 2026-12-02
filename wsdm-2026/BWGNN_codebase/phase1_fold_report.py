"""Phase 1 of ESO-GAD, fold by fold: the training setting, and for each of the K fold models of the paper's edge
calibrator how many edges it calls heterophilic and how often it is right (analysis only: the truth uses all labels).

An edge is called heterophilic when its score is above 0.5, the value from which W = 1 - 2 eta q is negative at eta = 1.
Edges are counted as undirected pairs without self-loops. Two sets of pairs are scored for fold model j:
    held-out   pairs with an endpoint in fold j (the pairs this model scores in the final q)
    unlabeled  pairs with no training label at either end (the bulk of the graph; the final q averages the K models)
The last row is the final q of Phase 1 on all pairs whose truth is known.

    python phase1_fold_report.py --datasets synthetic --splits 0-1 --out_dir /tmp/folds        # check, CPU
    python phase1_fold_report.py --datasets reddit,questions,bitcoin_otc --out_dir ../../output/z2/phase1_folds
    python phase1_fold_report.py --datasets reddit --sweep --detail '' --out_dir ../../output/z2/phase1_folds_sweep   # other cut-offs
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import gadbench
import main_gadbench as mg
from edge_calibration import build_pseudo_lu_targets, cross_fitted_edge_calibration
from run_esogad_c import load

NAN = float('nan')
THRESHOLDS = (0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05)
SHARES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def stats(q, t, mask):
    q, t = q[mask].numpy(), t[mask].numpy().astype(bool)
    pred = q > 0.5
    n, tp = int(t.size), int((pred & t).sum())
    return {'n': n, 'true': int(t.sum()), 'pred': int(pred.sum()), 'tp': tp,
            'precision': tp / pred.sum() if pred.any() else NAN, 'recall': tp / t.sum() if t.any() else NAN,
            'accuracy': float((pred == t).mean()) if n else NAN,
            'auroc': float(roc_auc_score(t, q)) if 0 < t.sum() < n else NAN,
            'mean_q': float(q.mean()) if n else NAN}


def run_split(name, graph, labels, known, split, device, cfg):
    seed = gadbench.trial_seed(split)
    train_mask = gadbench.split_masks(graph, split)[0].cpu()
    src, dst = graph.edges()
    pair = src < dst                                              # one entry per undirected pair, no self-loops
    gadbench.set_seed(seed)
    t0 = time.time()
    q, diag, ex = cross_fitted_edge_calibration(                  # the call of main_gadbench.calibrate, plus the fold outputs
        graph, graph.ndata['feature'], labels, train_mask, k=cfg.edge_folds, hidden_dim=cfg.edge_hidden, epochs=cfg.edge_epochs,
        lr=cfg.edge_lr, weight_decay=cfg.edge_wd, seed=seed, max_edges_for_common_neighbors=cfg.max_edges_cn, lambda_p=0.0,
        device=device, edge_target=cfg.edge_target, pos_weight=bool(cfg.edge_pos_weight),
        train_on_self_loops=bool(cfg.train_on_self_loops), exact_overlap=cfg.exact_overlap, return_extras=True, return_fold_probs=True)
    seconds = time.time() - t0
    q, probs, fold_of = q.cpu(), ex['fold_probs'], ex['fold_of']
    fu, fv = fold_of[src], fold_of[dst]
    both, one = (fu >= 0) & (fv >= 0), (fu >= 0) ^ (fv >= 0)
    t = (labels[src] != labels[dst]).float()
    truth = known[src] & known[dst] & pair                        # pairs whose true heterophily is known
    pseudo = build_pseudo_lu_targets(labels, fu >= 0, fv >= 0, src, dst)
    target = torch.where(both, t, pseudo)                         # e1e2: the true target on E_2, the labeled endpoint's label on E_1
    labeled_fold = torch.where(fu >= 0, fu, fv)
    unlabeled = truth & (fu < 0) & (fv < 0)
    k = cfg.edge_folds
    rec = {'dataset': name, 'split': split, 'seed': seed, 'seconds': seconds, 'folds': [],
           'nodes': graph.num_nodes(), 'pairs': int(pair.sum()), 'features': graph.ndata['feature'].shape[1],
           'input_width': 2 * graph.ndata['feature'].shape[1] + 5, 'overlap_stats': graph.num_edges() <= cfg.max_edges_cn or bool(cfg.exact_overlap),
           'known_nodes': int(known.sum()), 'anomaly_rate': float(labels[known].float().mean()),
           'truth_pairs': int(truth.sum()), 'truth_hetero': int(t[truth].sum()),
           'train': int(train_mask.sum()), 'train_anomalies': int(labels[train_mask].sum()),
           'e2': int((both & pair).sum()), 'e2_hetero': int(t[both & pair].sum()),
           'e1': int((one & pair).sum()), 'e1_target_hetero': int(pseudo[one & pair].sum()),
           'e1_target_accuracy': float((pseudo == t)[one & truth].float().mean()) if (one & truth).any() else NAN,
           'e1_true_hetero': int(t[one & truth].sum()), 'e1_truth_pairs': int((one & truth).sum())}
    for j in range(k):
        p = probs[j]
        used = ((both & (fu != j) & (fv != j)) | (one & (labeled_fold != j))) & pair      # the training pairs of fold model j
        held = ((fu == j) | (fv == j)) & truth
        rec['folds'].append({
            'fold': j, 'trained': bool(ex['fold_trained'][j]),
            'nodes': int((fold_of == j).sum()), 'anomalies': int(labels[fold_of == j].sum()),
            'train_e2': int((used & both).sum()), 'train_e1': int((used & one).sum()), 'train_target_hetero': int(target[used].sum()),
            'train_fit': float(((p[used] > 0.5) == (target[used] > 0.5)).float().mean()) if used.any() else NAN,
            'graph_pred': int((p[pair] > 0.5).sum()),
            'held': stats(p, t, held), 'unlabeled': stats(p, t, unlabeled)})
    rec['final'] = dict(stats(q, t, truth), graph_pred=int((q[pair] > 0.5).sum()), unlabeled=stats(q, t, unlabeled),
                        held=stats(q, t, truth & ((fu >= 0) | (fv >= 0))))
    rec['edge_auc_oof'] = diag.get('edge_auc', NAN)
    # the same final q read at other cut-offs: fixed thresholds, and the top share of the pairs by score
    qt, tt = q[truth].numpy(), t[truth].numpy().astype(bool)
    order = np.argsort(-qt, kind='stable')
    def cut(pred):
        tp = int((pred & tt).sum())
        return {'pred': int(pred.sum()), 'tp': tp, 'precision': tp / pred.sum() if pred.any() else NAN, 'recall': tp / max(tt.sum(), 1),
                'accuracy': float((pred == tt).mean())}
    def top(share):
        pred = np.zeros(tt.size, bool)
        pred[order[:int(round(share * tt.size))]] = True
        return pred
    rec['sweep'] = {'threshold': {str(c): cut(qt > c) for c in THRESHOLDS}, 'top': {str(c): cut(top(c)) for c in SHARES}}
    rec['q_quantiles'] = {str(c): float(np.quantile(qt, c)) for c in (0.5, 0.9, 0.99, 1.0)}
    rec['q_mean_hetero'], rec['q_mean_homo'] = float(qt[tt].mean()), float(qt[~tt].mean())
    return rec


def pct(x):
    return 'n/a' if x != x else '{:.1f}%'.format(100 * x)


def num(x):
    return 'n/a' if x != x else '{:.3f}'.format(x)


def block(s):
    return '{:,} | {:,} | {:,} | {:,} | {} | {} | {} | {}'.format(s['n'], s['true'], s['pred'], s['tp'], pct(s['precision']), pct(s['recall']), pct(s['accuracy']), num(s['auroc']))


HEAD = 'pairs | truly heterophilic | predicted heterophilic | of these correct | precision | recall | accuracy | AUROC'


def report(recs, cfg, detail, sweep=False):
    r0 = recs[0]
    name = r0['dataset']
    lines = ['## {}'.format(name), '', '**Training setting**', '',
             '- Graph: {:,} nodes, {:,} undirected pairs (self-loops excluded, their score is fixed to 0), {} node features; {:,} nodes with a known label, {:.1f}% anomalies.'.format(
                 r0['nodes'], r0['pairs'], r0['features'], r0['known_nodes'], 100 * r0['anomaly_rate']),
             '- Truth (analysis only): {:,} pairs have a known label at both ends, {:,} of them heterophilic ({:.1f}%); calling every pair homophilic is {:.1f}% accurate.'.format(
                 r0['truth_pairs'], r0['truth_hetero'], 100 * r0['truth_hetero'] / max(r0['truth_pairs'], 1), 100 * (1 - r0['truth_hetero'] / max(r0['truth_pairs'], 1))),
             '- Model per fold: MLP {} -> {} -> {} -> 1 on z_uv = [|x_u - x_v|, x_u * x_v, cosine, log-degree sum, log-degree difference, Salton, Jaccard]{}.'.format(
                 r0['input_width'], cfg.edge_hidden, cfg.edge_hidden // 2, '' if r0['overlap_stats'] else ' (Salton and Jaccard set to zero: graph above the size guard)'),
             '- Optimizer: Adam, full batch, {} epochs, learning rate {}, weight decay {}; loss BCE + Brier, {}; no validation set, no early stopping.'.format(
                 cfg.edge_epochs, cfg.edge_lr, cfg.edge_wd, 'class-weighted' if cfg.edge_pos_weight else 'no class weight'),
             '- Targets (`--edge_target {}`): on a pair with two training labels the true 1[y_u != y_v]; on a pair with one training label the label of that endpoint (the other end is assumed normal).'.format(cfg.edge_target),
             '- Cross-fitting: {} folds of the training nodes, stratified by label; fold model j is trained on the pairs that have no endpoint in fold j. A pair is scored by the models of the folds its endpoints are in, a pair without training labels by the mean of all {}.'.format(cfg.edge_folds, cfg.edge_folds), '']
    for r in [x for x in recs if x['split'] in detail]:
        lines += ['**Split {}** (seed {}; {} training labels, {} anomalies; Phase 1 took {:.1f} s)'.format(r['split'], r['seed'], r['train'], r['train_anomalies'], r['seconds']), '',
                  '- Training pairs: {:,} with two labels ({:,} heterophilic) and {:,} with one label ({:,} with target 1{}).'.format(
                      r['e2'], r['e2_hetero'], r['e1'], r['e1_target_hetero'],
                      '' if r['e1_target_accuracy'] != r['e1_target_accuracy'] else '; where the truth is known, {:,} of {:,} are truly heterophilic and the target is right on {}'.format(
                          r['e1_true_hetero'], r['e1_truth_pairs'], pct(r['e1_target_accuracy']))), '',
                  'Training of each fold model:', '',
                  '| Fold | held-out nodes (anomalies) | training pairs: two labels + one label | targets equal to 1 | fit on its training pairs | pairs of the whole graph called heterophilic |', '| --- |' + ' --- |' * 5]
        for f in r['folds']:
            n = f['train_e2'] + f['train_e1']
            lines.append('| {} | {} ({}) | {:,} + {:,} | {:,} ({}) | {} | {:,} ({}) |'.format(
                f['fold'] if f['trained'] else '{} (not trained)'.format(f['fold']), f['nodes'], f['anomalies'], f['train_e2'], f['train_e1'],
                f['train_target_hetero'], pct(f['train_target_hetero'] / max(n, 1)), pct(f['train_fit']), f['graph_pred'], pct(f['graph_pred'] / r['pairs'])))
        lines += ['', 'Output on the held-out pairs (an endpoint in the fold, truth known):', '', '| Fold | ' + HEAD + ' |', '| --- |' + ' --- |' * 8]
        lines += ['| {} | {} |'.format(f['fold'], block(f['held'])) for f in r['folds']]
        lines.append('| final q | {} |'.format(block(r['final']['held'])))
        lines += ['', 'Output on the pairs without a training label at either end (truth known):', '', '| Fold | ' + HEAD + ' |', '| --- |' + ' --- |' * 8]
        lines += ['| {} | {} |'.format(f['fold'], block(f['unlabeled'])) for f in r['folds']]
        lines.append('| final q (mean of the folds) | {} |'.format(block(r['final']['unlabeled'])))
        lines += ['', 'Final q on all pairs with known truth: {}. In the whole graph it calls {:,} of {:,} pairs heterophilic ({}).'.format(
            ', '.join('{} {}'.format(a, b) for a, b in zip(HEAD.split(' | '), block(r['final']).split(' | '))), r['final']['graph_pred'], r['pairs'], pct(r['final']['graph_pred'] / r['pairs'])), '']
    if len(recs) > 1:
        col = lambda f: np.array([f(r) for r in recs], float)
        ms = lambda v, s=1.0, d=1: ('{:.%df} ± {:.%df}' % (d, d)).format(s * np.nanmean(v), s * np.nanstd(v)) if np.isfinite(v).any() else 'n/a'
        lines += ['**Final q over splits {}** (mean ± std; pairs with known truth)'.format(', '.join(str(r['split']) for r in recs)), '',
                  '| truly heterophilic | predicted heterophilic | of these correct | precision | recall | accuracy | AUROC | splits with no pair predicted |', '| --- |' * 1 + ' --- |' * 7,
                  '| {} | {} | {} | {}% | {}% | {}% | {} | {} of {} |'.format(
                      ms(col(lambda r: r['final']['true'])), ms(col(lambda r: r['final']['pred'])), ms(col(lambda r: r['final']['tp'])),
                      ms(col(lambda r: r['final']['precision']), 100), ms(col(lambda r: r['final']['recall']), 100), ms(col(lambda r: r['final']['accuracy']), 100),
                      ms(col(lambda r: r['final']['auroc']), 1, 3), int((col(lambda r: r['final']['pred']) == 0).sum()), len(recs)), '']
    if sweep:
        col = lambda f: np.array([f(r) for r in recs], float)
        mean = lambda f: np.nanmean(col(f)) if np.isfinite(col(f)).any() else NAN
        base = r0['truth_hetero'] / max(r0['truth_pairs'], 1)
        lines += ['**Other cut-offs on the final q** (mean over {} splits; pairs with known truth; base rate {}, so a score without information has precision {} and a recall equal to the share predicted)'.format(
                      len(recs), pct(base), pct(base)), '',
                  'Scores: median {:.3f}, 90% quantile {:.3f}, 99% quantile {:.3f}, maximum {:.3f}; mean on truly heterophilic pairs {:.3f}, on homophilic pairs {:.3f}.'.format(
                      *[mean(lambda r, c=c: r['q_quantiles'][c]) for c in ('0.5', '0.9', '0.99', '1.0')], mean(lambda r: r['q_mean_hetero']), mean(lambda r: r['q_mean_homo'])), '',
                  '| Cut-off | share of pairs predicted | predicted heterophilic | of these correct | precision | recall | recall / share (1 = chance) | accuracy |', '| --- |' + ' --- |' * 7]
        for kind, label in (('threshold', 'q > {}'), ('top', 'top {:.0%} by q')):
            for c in (THRESHOLDS if kind == 'threshold' else SHARES):
                g = lambda key: mean(lambda r: r['sweep'][kind][str(c)][key])
                share = g('pred') / r0['truth_pairs']
                lines.append('| {} | {} | {:,.0f} | {:,.0f} | {} | {} | {} | {} |'.format(
                    label.format(c), pct(share), g('pred'), g('tp'), pct(g('precision')), pct(g('recall')), 'n/a' if share == 0 else '{:.2f}'.format(g('recall') / share), pct(g('accuracy'))))
        lines.append('')
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='reddit,questions,bitcoin_otc')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--detail', type=str, default='0', help='splits printed fold by fold')
    p.add_argument('--sweep', action='store_true', help='also read the final q at other thresholds and at top shares of the pairs')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/phase1_folds')
    args = p.parse_args()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = mg.default_config(learn_eta=True)                       # Phase 1 does not depend on the eta rule
    detail = set(mg.parse_trials(args.detail)) if args.detail else set()
    lines = ['# Phase 1 of ESO-GAD fold by fold', '', 'A pair is called heterophilic when its score is above 0.5. The truth uses all labels (analysis only).', '']
    for name in args.datasets.split(','):
        graph, known = load(name)
        labels = graph.ndata['label'].cpu()
        recs = [run_split(name, graph, labels, known.cpu(), s, device, cfg) for s in mg.parse_trials(args.splits)]
        with open(os.path.join(args.out_dir, name + '.jsonl'), 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in recs)
        lines += report(recs, cfg, detail, args.sweep)
    text = '\n'.join(lines)
    with open(os.path.join(args.out_dir, 'report.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
