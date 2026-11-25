"""Extending the radius of the signed operator: does a weak edge predictor get amplified?

With the true signs the signed Laplacian is the unsigned one in another gauge (Theorem 1 of the paper), and the label
vector sits at frequency 0. BWGNN's low-pass kernel is (I - L/2)^P: on the UNSIGNED operator a larger P smooths the
labels away; on a SIGNED operator with signs that are right more often than wrong it moves towards the label vector.
The radius P is therefore the number of steps over which sign evidence is pooled.

Part A, no training. Start from the labeled nodes only (x0 = +1/n_a on labeled anomalies, -1/n_n on labeled normal
nodes, 0 elsewhere), apply (I - L/2) k times and use x_k as the anomaly score on the test nodes. Operators:
    unsigned                       W = 1
    flips eps                      true signs, each unordered pair flipped independently with probability eps
                                   (an edge predictor that is right with probability 1 - eps, errors independent)
    node noise eps                 signs from node beliefs that are wrong with probability eps: sign = b_u * b_v
                                   (an edge predictor whose errors come from its endpoints: the echo case)
    calibrated / shuffled          Phase 1 scores, W = 1 - 2 q; the same permuted over the pairs
Part B, trained. The Phase 2 model with Beta order P in {2, 4, 8} at eta = 0 and eta = 1, and the eta = 0 model
with x_k (k = 16) as one extra input feature.

    python radius_extension.py --datasets synthetic --out_dir /tmp/radius           # CPU / GPU check, 3 minutes
    python radius_extension.py --datasets amazon,yelp --out_dir ../../output/phase1/radius
"""
import argparse
import json
import os
import time

import dgl
import numpy as np
import torch

import gadbench
import main_gadbench as mg

KS = (1, 2, 4, 8, 16, 32, 64)
ORDERS = (2, 4, 8)


def synthetic(seed, n=1500, m=8, rate=0.08, d=8, signal=0.25):
    """Camouflage graph with weak features; m out-edges per node (mean degree about 2m)."""
    rng = np.random.RandomState(seed)
    y = (rng.rand(n) < rate).astype(np.int64)
    src, dst = [], []
    for u in range(n):
        for _ in range(m):
            if y[u] == 1 and rng.rand() < 0.25:
                v = rng.choice(np.where(y == 1)[0])
            else:
                v = rng.choice(np.where(y == 0)[0]) if rng.rand() < 0.9 else rng.randint(n)
            if v != u:
                src.append(u); dst.append(v)
    g = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=n)
    g = dgl.add_self_loop(dgl.to_bidirected(dgl.remove_self_loop(g)))
    g.ndata['feature'] = torch.tensor(np.outer(2 * y - 1, rng.randn(d) * signal) + rng.randn(n, d), dtype=torch.float32)
    g.ndata['label'] = torch.tensor(y)
    return g


def lowpass_powers(graph, w, x0, ks=KS):
    """x_k = (I - L/2)^k x0 with L = I - D^-1/2 W D^-1/2, D_u = sum_v |W_uv| (self-loops included in w)."""
    src, dst = graph.edges()
    n = graph.num_nodes()
    deg = torch.zeros(n, device=w.device).index_add_(0, dst, w.abs()).clamp(min=1e-6)
    wn = w * deg[src].pow(-0.5) * deg[dst].pow(-0.5)
    x, out = x0.clone(), {}
    for k in range(1, max(ks) + 1):
        x = 0.5 * (x + torch.zeros_like(x).index_add_(0, dst, wn * x[src]))
        x = x / x.abs().max().clamp(min=1e-30)               # scale only; the ranking is what is used
        if k in ks:
            out[k] = x.clone()
    return out


def seed_vector(labels, train_mask):
    y = labels[train_mask].float()
    x0 = torch.zeros(labels.shape[0], device=labels.device)
    x0[train_mask] = torch.where(y > 0.5, 1.0 / y.sum().clamp(min=1), -1.0 / (1 - y).sum().clamp(min=1))
    return x0


def operators(graph, labels, known, train_mask, seed, device, eps_list):
    """Per-edge weights of every operator of part A (self-loops 1)."""
    src, dst = graph.edges()
    loop = (src == dst).to(device)
    ybar = (2.0 * labels.float() - 1.0).to(device)
    pair = mg.undirected_pair_index(graph).to(device)
    num = int(pair.max()) + 1
    valid = (known[src] & known[dst]).to(device) & ~loop          # Amazon: nodes without a label have no true sign
    true_sign = torch.where(valid, ybar[src.to(device)] * ybar[dst.to(device)], torch.ones(src.shape[0], device=device))
    ops = {'unsigned': torch.ones_like(true_sign), 'true signs': torch.where(loop, torch.ones_like(true_sign), true_sign)}
    gen = torch.Generator().manual_seed(seed)
    for eps in eps_list:
        flip = (torch.rand(num, generator=gen) < eps).to(device)[pair] & valid
        ops['flips {:g}'.format(eps)] = torch.where(loop, torch.ones_like(true_sign), torch.where(flip, -true_sign, true_sign))
        wrong = (torch.rand(labels.shape[0], generator=gen) < eps).to(device)
        belief = torch.where(wrong, -ybar, ybar)
        ops['node noise {:g}'.format(eps)] = torch.where(valid, belief[src.to(device)] * belief[dst.to(device)], torch.ones_like(true_sign))
    gadbench.set_seed(seed)
    q, _, _ = mg.calibrate(graph, labels.cpu(), train_mask.cpu(), mg.default_config(), seed, device, known)
    per_pair = torch.zeros(num, device=device).scatter_(0, pair, q)
    q_sh = torch.where(loop, torch.zeros_like(q), per_pair[torch.randperm(num, generator=gen).to(device)][pair])
    ops['calibrated'] = torch.where(loop, torch.ones_like(q), 1.0 - 2.0 * q)
    ops['shuffled'] = torch.where(loop, torch.ones_like(q), 1.0 - 2.0 * q_sh)
    edge_acc = {name: float(((w[valid] > 0) == (true_sign[valid] > 0)).float().mean()) for name, w in ops.items()}
    return ops, edge_acc, {'calibrated': q, 'shuffled': q_sh}


def run_split(name, graph, labels, known, split, device, args, tag=''):
    seed = gadbench.trial_seed(split)
    masks = gadbench.random_split(labels, known, np.random.RandomState(split)) if name.startswith('synthetic') else gadbench.split_masks(graph, split)
    train_mask, val_mask, test_mask = (m.to(device) for m in masks)
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    y_test = labels[masks[2].cpu()].numpy()
    t0 = time.time()
    ops, edge_acc, scores = operators(graph, labels, known, masks[0], seed, device, args.eps)
    x0 = seed_vector(labels_dev, train_mask)
    src, dst = graph.edges()
    mean_degree = float(((src != dst).sum()) / graph.num_nodes())
    rec = {'dataset': name + tag, 'split': split, 'mean_degree': mean_degree, 'edge_sign_accuracy': edge_acc, 'A': {}, 'B': {}}

    # ---- part A: label spreading through the operator, radius k ---------------------------------------------------
    sync = {}
    for op, w in ops.items():
        xs = lowpass_powers(graph_dev, w, x0)
        rec['A'][op] = {str(k): {m: v for m, v in gadbench.evaluate(y_test, x[test_mask]).items() if m != 'RecK'} for k, x in xs.items()}
        sync[op] = xs[16]

    # ---- part B: the trained model at Beta order P, and the eta = 0 model with x_16 as a feature ------------------
    def train(q, eta, order, extra=None):
        cfg = mg.default_config(fix_eta=True, eta_init=float(eta), order=order)
        feat = graph_dev.ndata['feature']
        if extra is not None:
            graph_dev.ndata['feature'] = torch.cat([feat, ((extra - extra.mean()) / extra.std().clamp(min=1e-6)).unsqueeze(-1)], 1)
        try:
            gadbench.set_seed(seed)
            r = mg.train_node_model(graph_dev, labels_dev, masks, q, cfg, device)
        finally:
            graph_dev.ndata['feature'] = feat
        return {'AUPRC': r['test']['AUPRC'], 'AUROC': r['test']['AUROC'], 'time_s': r['train_time_s']}

    pair = mg.undirected_pair_index(graph).to(device)
    loop = (src == dst).to(device)
    as_score = lambda w: torch.where(loop, torch.zeros_like(w), (1.0 - w) / 2.0)        # W = 1 - 2 q  ->  q
    any_q = scores['calibrated']
    rec['B']['eta0'] = {str(p): train(any_q, 0.0, p) for p in ORDERS}
    rec['B']['eta0 + x16 of the unsigned operator'] = train(any_q, 0.0, 2, sync['unsigned'])
    for op in args.trained:
        q = scores[op] if op in scores else as_score(ops[op])
        rec['B'][op] = {str(p): train(q, 1.0, p) for p in ORDERS}
        rec['B'][op + ' | eta0 + x16'] = train(any_q, 0.0, 2, sync[op])
    rec['time_s'] = time.time() - t0
    a = rec['A']
    first = args.trained[0]
    print('{} split {} (degree {:.0f}): spreading AUROC at k = 1 / 16 | unsigned {:.3f} / {:.3f} | {} {:.3f} / {:.3f} | calibrated {:.3f} / {:.3f} '
          '| trained AUPRC eta0 P2 {:.4f}; {} P2 {:.4f} P8 {:.4f} | {:.0f}s'.format(
              name + tag, split, mean_degree, a['unsigned']['1']['AUROC'], a['unsigned']['16']['AUROC'], first, a[first]['1']['AUROC'],
              a[first]['16']['AUROC'], a['calibrated']['1']['AUROC'], a['calibrated']['16']['AUROC'], rec['B']['eta0']['2']['AUPRC'],
              first, rec['B'][first]['2']['AUPRC'], rec['B'][first]['8']['AUPRC'], rec['time_s']), flush=True)
    return rec


def summarize(out_dir):
    lines = ['# Radius of the signed operator', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        rs = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        col = lambda f: np.array([f(r) for r in rs], float)
        lines += ['## {} ({} splits, mean degree {:.0f})'.format(rs[0]['dataset'], len(rs), col(lambda r: r['mean_degree']).mean()), '',
                  'A. Label spreading from the 100 labeled nodes, no training: test AUROC (AUPRC) of x_k = (I − L/2)^k x_0.', '',
                  '| Operator | edges with the right sign | ' + ' | '.join('k = {}'.format(k) for k in KS) + ' |',
                  '| --- | --- | ' + ' | '.join('---' for _ in KS) + ' |']
        for op in rs[0]['A']:
            lines.append('| {} | {:.1f}% | '.format(op, 100 * col(lambda r: r['edge_sign_accuracy'][op]).mean()) + ' | '.join(
                '{:.3f} ({:.2f})'.format(col(lambda r, k=k: r['A'][op][str(k)]['AUROC']).mean(), col(lambda r, k=k: r['A'][op][str(k)]['AUPRC']).mean())
                for k in KS) + ' |')
        base = col(lambda r: r['B']['eta0']['2']['AUPRC'])
        lines += ['', 'B. Trained model, test AUPRC in percent (Δ against η = 0 at order 2, {:.2f}).'.format(100 * base.mean()), '',
                  '| Scores | η | ' + ' | '.join('order {}'.format(p) for p in ORDERS) + ' | η = 0, order 2, with x_16 as a feature |',
                  '| --- | --- | ' + ' | '.join('---' for _ in ORDERS) + ' | --- |']
        cell = lambda f: '{:.2f} ({:+.2f})'.format(100 * col(f).mean(), 100 * (col(f) - base).mean())
        lines.append('| (none) | 0 | ' + ' | '.join(cell(lambda r, p=p: r['B']['eta0'][str(p)]['AUPRC']) for p in ORDERS) + ' | '
                     + cell(lambda r: r['B']['eta0 + x16 of the unsigned operator']['AUPRC']) + ' |')
        for op in [k for k in rs[0]['B'] if k not in ('eta0', 'eta0 + x16 of the unsigned operator') and '|' not in k]:
            lines.append('| {} | 1 | '.format(op) + ' | '.join(cell(lambda r, p=p: r['B'][op][str(p)]['AUPRC']) for p in ORDERS) + ' | '
                         + cell(lambda r: r['B'][op + ' | eta0 + x16']['AUPRC']) + ' |')
        lines += ['', 'Time: order 2 {:.1f} s, order 8 {:.1f} s per run.'.format(
            col(lambda r: r['B']['eta0']['2']['time_s']).mean(), col(lambda r: r['B']['eta0']['8']['time_s']).mean()), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='amazon,yelp')
    p.add_argument('--splits', type=str, default='0-4')
    p.add_argument('--eps', type=float, nargs='+', default=[0.2, 0.3, 0.4, 0.45])
    p.add_argument('--trained', type=str, nargs='+', default=['flips 0.3', 'flips 0.4', 'node noise 0.3', 'calibrated', 'shuffled'])
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/phase1/radius')
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    jobs = []
    for name in args.datasets.split(','):
        jobs += [(name, '-deg16', 8), (name, '-deg64', 32)] if name == 'synthetic' else [(name, '', None)]
    for name, tag, m in jobs:
        path = os.path.join(args.out_dir, name + tag + '.jsonl')
        done = {json.loads(l)['split'] for l in open(path)} if os.path.exists(path) else set()
        graph = None if name == 'synthetic' else gadbench.load_graph(name)
        for split in mg.parse_trials(args.splits):
            if split in done:
                continue
            g = synthetic(split, m=m) if name == 'synthetic' else graph
            labels = g.ndata['label']
            known = torch.ones(g.num_nodes(), dtype=torch.bool) if name == 'synthetic' else gadbench.known_label_mask(g)
            rec = run_split(name, g, labels, known, split, device, args, tag)
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
