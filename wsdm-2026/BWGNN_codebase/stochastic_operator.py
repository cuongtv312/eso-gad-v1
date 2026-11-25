"""A stochastic signed operator for Phase 2: eta and the edge scores are drawn at random.

The frozen Phase 1 score q_uv is read as the probability that the edge is heterophilic. An operator draw is
    eta ~ U(0, 1)   and   q~_uv = q_uv ('mean')  or  q~_uv ~ Bernoulli(q_uv), one draw per unordered pair ('bernoulli'),
    W_uv = 1 - 2 eta q~_uv.
Nothing about eta is trained with the node loss.

Variants (same scores, split, architecture and protocol; early stopping on validation AUPRC):

  eta0            one run with eta = 0, the unsigned backbone
  eta0 x K        K runs with eta = 0 and different seeds, probabilities averaged. THE reference for every
                  K-run variant: averaging K models helps by itself
  multi           K runs; run k has its own seed, its own eta_k and (bernoulli) its own draw of the scores, all
                  fixed during the run. Outputs: `best` (highest validation AUPRC), `average` (mean probability of
                  the K runs), `top half` (mean of the better half by validation AUPRC)
  within          ONE run; a new eta and a new draw of the scores at every epoch, so the weights cannot fit one
                  operator. The trained model is then evaluated with the mean scores on a grid of eta. Outputs:
                  `average` (mean probability over the grid) and `selected` (the eta with the best validation AUPRC)

Score sets: calibrated (Phase 1), oracle with 20% of the pairs flipped (positive control), calibrated scores
permuted over the pairs (negative control).

    python stochastic_operator.py --datasets synthetic --splits 0-4 --out_dir /tmp/stoch     # CPU check
    python stochastic_operator.py --datasets amazon,yelp --out_dir ../../output/phase1/stochastic
    python stochastic_operator.py --summarize ../../output/phase1/stochastic
"""
import argparse
import json
import os
import time

import dgl
import numpy as np
import torch
import torch.nn.functional as F

import gadbench
import main_gadbench as mg
from ec_sbwgnn import EC_SBWGNN

PROFILE = (0.0, 0.25, 0.5, 0.75, 1.0)


def synthetic_graph(seed, n=1500, rate=0.08, d=8, signal=0.25):
    """Camouflage graph with weak features (for a CPU check, not a benchmark)."""
    rng = np.random.RandomState(seed)
    y = (rng.rand(n) < rate).astype(np.int64)
    src, dst = [], []
    for u in range(n):
        for _ in range(8):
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


class Sampler:
    """Draws of the scores. One Bernoulli draw per unordered pair, so the sampled operator stays symmetric."""

    def __init__(self, graph, q):
        self.q = q
        self.pair = mg.undirected_pair_index(graph).to(q.device)
        self.num_pairs = int(self.pair.max()) + 1
        src, dst = graph.edges()
        self.loop = (src == dst).to(q.device)
        self.per_pair = torch.zeros(self.num_pairs, device=q.device).scatter_(0, self.pair, q)

    def draw(self, mode, gen):
        if mode == 'mean':
            return self.q
        u = torch.rand(self.num_pairs, generator=gen).to(self.q.device)
        hard = (u < self.per_pair).float()[self.pair]
        return torch.where(self.loop, torch.zeros_like(hard), hard)


def fit(graph_dev, labels_dev, masks, q, seed, device, draw, evaluate_with, epochs=200, patience=50, lr=0.01, lambda_g=0.01):
    """One Phase 2 run of the GADBench loop with the operator supplied from outside.
    draw(epoch) -> (eta, scores) for the training step; evaluate_with: list of (eta, scores) whose probabilities are
    averaged for validation. Returns the probabilities of all nodes for every member of `evaluate_with` at the best
    validation epoch."""
    train_mask, val_mask, _ = (m.to(device) for m in masks)
    feat = graph_dev.ndata['feature']
    gadbench.set_seed(seed)
    model = EC_SBWGNN(feat.shape[1], 64, 2, graph_dev, q, d=2, eta_init=0.5, learn_eta=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y_train = labels_dev[train_mask]
    ce_weight = torch.tensor([1.0, (1 - y_train).sum().item() / max(y_train.sum().item(), 1)], device=device)
    y_val = labels_dev[val_mask].cpu().numpy()
    best = {'val': -1.0}
    wait = 0
    for epoch in range(epochs):
        model.train()
        eta, scores = draw(epoch)
        logits = model(feat, eta=torch.tensor(float(eta), device=device), q=scores)
        loss = F.cross_entropy(logits[train_mask], y_train, weight=ce_weight) + lambda_g * model.gate_kl_regularizer()
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            probs = [model(feat, eta=torch.tensor(float(e), device=device), q=s).softmax(1)[:, 1] for e, s in evaluate_with]
        val = gadbench.evaluate(y_val, torch.stack(probs).mean(0)[val_mask])['AUPRC']
        if val > best['val']:
            best = {'val': val, 'epoch': epoch, 'probs': [p.cpu() for p in probs]}
            wait = 0
        else:
            wait += 1
            if wait > patience:
                break
    return best


def run_split(name, graph, labels, known, split, device, args):
    seed = gadbench.trial_seed(split)
    if name == 'synthetic':
        masks = gadbench.random_split(labels, known, np.random.RandomState(split))
    else:
        masks = gadbench.split_masks(graph, split)
    train_mask = masks[0].cpu()
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    val_mask, test_mask = masks[1].cpu(), masks[2].cpu()
    y_val, y_test = labels[val_mask].numpy(), labels[test_mask].numpy()
    score = lambda p: {'AUPRC': gadbench.evaluate(y_test, p[test_mask])['AUPRC'], 'AUROC': gadbench.evaluate(y_test, p[test_mask])['AUROC'],
                       'val': gadbench.evaluate(y_val, p[val_mask])['AUPRC']}
    K = args.members
    t0 = time.time()

    gadbench.set_seed(seed)
    q, _, _ = mg.calibrate(graph, labels.cpu(), train_mask, mg.default_config(), seed, device, known)
    q_or, _, _ = mg.calibrate(graph, labels.cpu(), train_mask, mg.default_config(q_mode='oracle', oracle_flip=0.2), seed, device, known)
    sets = {'calibrated': q, 'oracle20': q_or}
    perm_sampler = Sampler(graph, q)
    order = torch.randperm(perm_sampler.num_pairs, generator=torch.Generator().manual_seed(seed)).to(q.device)
    shuffled = perm_sampler.per_pair[order][perm_sampler.pair]
    sets['shuffled'] = torch.where(perm_sampler.loop, torch.zeros_like(shuffled), shuffled)

    rec = {'dataset': name, 'split': split, 'members': K}
    fixed = lambda eta, scores: (lambda epoch: (eta, scores), [(eta, scores)])
    # the references do not depend on the scores
    base = [fit(graph_dev, labels_dev, masks, q, seed + k, device, *fixed(0.0, q)) for k in range(K)]
    rec['eta0'] = score(base[0]['probs'][0])
    rec['eta0 x K'] = score(torch.stack([b['probs'][0] for b in base]).mean(0))

    etas = np.random.RandomState(seed).uniform(0.0, 1.0, K)
    rec['etas'] = etas.tolist()
    for tag, scores in sets.items():
        sampler = Sampler(graph, scores)
        out = {}
        for mode in ('mean', 'bernoulli'):
            gen = torch.Generator().manual_seed(seed + 17)
            runs = [fit(graph_dev, labels_dev, masks, scores, seed + k, device, *fixed(float(etas[k]), sampler.draw(mode, gen)))
                    for k in range(K)]
            vals = np.array([r['val'] for r in runs])
            probs = torch.stack([r['probs'][0] for r in runs])
            top = np.argsort(-vals)[:(K + 1) // 2]
            out['multi ' + mode] = {'best': score(probs[int(vals.argmax())]), 'average': score(probs.mean(0)),
                                    'top half': score(probs[torch.tensor(top.copy())].mean(0)),
                                    'eta of best': float(etas[int(vals.argmax())]), 'member_val': vals.tolist(),
                                    'member_test': [score(p)['AUPRC'] for p in probs]}
        for mode in ('mean', 'bernoulli'):
            gen = torch.Generator().manual_seed(seed + 29)
            rng = np.random.RandomState(seed + 31)
            draw = lambda epoch: (rng.uniform(0.0, 1.0), sampler.draw(mode, gen))
            r = fit(graph_dev, labels_dev, masks, scores, seed, device, draw, [(e, scores) for e in PROFILE])
            probs = torch.stack(r['probs'])
            vals = np.array([gadbench.evaluate(y_val, p[val_mask])['AUPRC'] for p in probs])
            out['within ' + mode] = {'average': score(probs.mean(0)), 'selected': score(probs[int(vals.argmax())]),
                                     'eta selected': float(PROFILE[int(vals.argmax())]),
                                     'profile_val': vals.tolist(), 'profile_test': [score(p)['AUPRC'] for p in probs]}
        # the grid of separately trained models at the same etas as the profile, for comparison with `within`
        grid = [fit(graph_dev, labels_dev, masks, scores, seed, device, *fixed(e, scores)) for e in PROFILE]
        gv = np.array([g['val'] for g in grid])
        out['grid'] = {'selected': score(grid[int(gv.argmax())]['probs'][0]), 'eta selected': float(PROFILE[int(gv.argmax())]),
                       'average': score(torch.stack([g['probs'][0] for g in grid]).mean(0)),
                       'test': [score(g['probs'][0])['AUPRC'] for g in grid], 'val': gv.tolist()}
        rec[tag] = out
    rec['time_s'] = time.time() - t0
    c = rec['calibrated']
    print('{} split {}: eta0 {:.4f}, eta0xK {:.4f} | calibrated: multi best {:.4f} avg {:.4f}, bernoulli avg {:.4f}, within avg {:.4f} '
          'sel {:.4f} | oracle20: multi best {:.4f} avg {:.4f}, within sel {:.4f} | {:.0f}s'.format(
              name, split, rec['eta0']['AUPRC'], rec['eta0 x K']['AUPRC'], c['multi mean']['best']['AUPRC'],
              c['multi mean']['average']['AUPRC'], c['multi bernoulli']['average']['AUPRC'], c['within bernoulli']['average']['AUPRC'],
              c['within bernoulli']['selected']['AUPRC'], rec['oracle20']['multi mean']['best']['AUPRC'],
              rec['oracle20']['multi mean']['average']['AUPRC'], rec['oracle20']['within bernoulli']['selected']['AUPRC'],
              rec['time_s']), flush=True)
    return rec


def _paired(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(b, float) - np.asarray(a, float)
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = float('nan')
    return 100 * d.mean(), int((d > 1e-9).sum()), int((d < -1e-9).sum()), p


def summarize(out_dir):
    lines = ['# Stochastic signed operator', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        rs = sorted((json.loads(l) for l in open(os.path.join(out_dir, fname))), key=lambda r: r['split'])
        col = lambda f: np.array([f(r) for r in rs], float)
        ms = lambda v: '{:.2f} ± {:.2f}'.format(100 * np.mean(v), 100 * np.std(v))
        single, ens = col(lambda r: r['eta0']['AUPRC']), col(lambda r: r['eta0 x K']['AUPRC'])
        K = rs[0]['members']
        lines += ['## {} ({} splits, K = {})'.format(rs[0]['dataset'], len(rs), K), '',
                  'Test AUPRC in percent. One run with η = 0: {}. {} runs with η = 0 averaged: {} ({:+.2f}).'.format(
                      ms(single), K, ms(ens), 100 * (ens - single).mean()), '',
                  '| Scores | Variant | Output | Runs | AUPRC | Δ vs its reference (wins / losses, p) | AUROC |',
                  '| --- | --- | --- | --- | --- | --- | --- |']
        for tag in ('calibrated', 'oracle20', 'shuffled'):
            rows = [('multi mean', 'best', K, ens), ('multi mean', 'average', K, ens), ('multi mean', 'top half', K, ens),
                    ('multi bernoulli', 'best', K, ens), ('multi bernoulli', 'average', K, ens),
                    ('within mean', 'average', 1, single), ('within mean', 'selected', 1, single),
                    ('within bernoulli', 'average', 1, single), ('within bernoulli', 'selected', 1, single),
                    ('grid', 'selected', len(PROFILE), single), ('grid', 'average', len(PROFILE), ens)]
            for variant, output, runs, ref in rows:
                v = col(lambda r: r[tag][variant][output]['AUPRC'])
                d, w, l, p = _paired(ref, v)
                lines.append('| {} | {} | {} | {} | {} | {:+.2f} ({} / {}, {:.2f}) | {} |'.format(
                    tag, variant, output, runs, ms(v), d, w, l, p, ms(col(lambda r: r[tag][variant][output]['AUROC']))))
        lines += ['', 'The reference is the η = 0 average of K runs for the K-run variants and for the grid average, and one η = 0 run '
                  'for the one-run variants and the grid selection.', '']
        chosen = lambda tag, variant, key: '{} / {}: {:.2f} ± {:.2f}'.format(
            tag, variant, col(lambda r: r[tag][variant][key]).mean(), col(lambda r: r[tag][variant][key]).std())
        lines += ['η chosen. ' + '; '.join(chosen(tag, variant, key) for tag in ('calibrated', 'oracle20', 'shuffled')
                                           for variant, key in (('multi mean', 'eta of best'), ('within bernoulli', 'eta selected'),
                                                                ('grid', 'eta selected'))) + '.', '']
        lines += ['Test AUPRC along η for one model trained with a new η and new scores every epoch (within, bernoulli), '
                  'against separately trained models (grid):', '', '| Scores | Model | ' + ' | '.join('η = {:g}'.format(e) for e in PROFILE) + ' |',
                  '| --- | --- | ' + ' | '.join('---' for _ in PROFILE) + ' |']
        for tag in ('calibrated', 'oracle20', 'shuffled'):
            lines.append('| {} | one stochastic model | '.format(tag) + ' | '.join(
                '{:.2f}'.format(100 * col(lambda r, i=i: r[tag]['within bernoulli']['profile_test'][i]).mean()) for i in range(len(PROFILE))) + ' |')
            lines.append('| {} | separate models | '.format(tag) + ' | '.join(
                '{:.2f}'.format(100 * col(lambda r, i=i: r[tag]['grid']['test'][i]).mean()) for i in range(len(PROFILE))) + ' |')
        corr = lambda tag: np.mean([np.corrcoef(r[tag]['multi mean']['member_val'], r[tag]['multi mean']['member_test'])[0, 1] for r in rs])
        lines += ['', 'Correlation between validation and test AUPRC over the K members of a split (multi, mean scores): ' +
                  ', '.join('{} {:.2f}'.format(tag, corr(tag)) for tag in ('calibrated', 'oracle20', 'shuffled')) +
                  '. Time per split: {:.0f} s.'.format(col(lambda r: r['time_s']).mean()), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='amazon,yelp')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--members', type=int, default=8, help='K: number of operator draws (runs) per variant')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/phase1/stochastic')
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {json.loads(l)['split'] for l in open(path)} if os.path.exists(path) else set()
        graph = None if name == 'synthetic' else gadbench.load_graph(name)
        for split in mg.parse_trials(args.splits):
            if split in done:
                continue
            g = synthetic_graph(split) if name == 'synthetic' else graph
            labels = g.ndata['label']
            known = torch.ones(g.num_nodes(), dtype=torch.bool) if name == 'synthetic' else gadbench.known_label_mask(g)
            rec = run_split(name, g, labels, known, split, device, args)
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
