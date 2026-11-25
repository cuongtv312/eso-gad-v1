"""BWGNN plus B signed operators with their own strengths, trained end to end.

One network, one run. Branch 0 is the unsigned operator (eta = 0, BWGNN). Branches 1..B use the signed operator
W = 1 - 2 eta_b q with eta_b started at random values and trained with the node loss ("moving"), or kept fixed.
Every branch applies BWGNN's Beta-wavelet bank to the same encoder output. Three ways of combining the branches:

    shared   one head for all branches; the logits of the branches are averaged. Same number of weights as BWGNN,
             and with every eta at 0 it IS the eta = 0 model of this code.
    heads    one head per branch; the logits are averaged.
    concat   the channels of all branches go into one head.

Controls. `heads` and `concat` have more weights than BWGNN, so each is also run with every branch at eta = 0
("all zero"): what the extra capacity is worth without any signed operator.

Why a few branches are enough: W(eta) = (1 - eta) W(0) + eta W(1), so before normalization every operator of the family
is a combination of two, and its polynomials of degree P of P + 1. Branches at different strengths therefore span the
family; a head can form any strength from them without a strength being trained.

    python multi_eta_bank.py --datasets synthetic --splits 0-4 --device cpu --out_dir /tmp/bank     # CPU check
    python multi_eta_bank.py --datasets amazon,yelp --out_dir ../../output/phase1/multi_eta
    python multi_eta_bank.py --summarize ../../output/phase1/multi_eta
"""
import argparse
import json
import os
import time

import dgl.function as fn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import gadbench
import main_gadbench as mg
from BWGNN import calculate_theta2
from ec_sbwgnn import build_signed_normalized_weight
from stochastic_operator import synthetic_graph

MODES = ('shared', 'heads', 'concat')


class MultiEtaBank(nn.Module):
    def __init__(self, in_feats, h_feats, graph, q, etas, learn_eta=True, mode='shared', d=2):
        super().__init__()
        self.g = graph
        src, dst = graph.edges()
        self.register_buffer('q', q)
        self.register_buffer('self_loop_mask', src == dst)
        self.thetas = calculate_theta2(d=d)
        self.num_channels = len(self.thetas)
        self.mode = mode
        etas = [float(e) for e in etas]
        self.num_branches = len(etas)
        # a branch that starts at 0 is the unsigned operator and stays there
        self.moving = [b for b, e in enumerate(etas) if e > 0 and learn_eta]
        self.register_buffer('eta_fixed', torch.tensor(etas))
        if self.moving:
            start = torch.tensor([min(max(etas[b], 1e-3), 1 - 1e-3) for b in self.moving])
            self.eta_raw = nn.Parameter(torch.logit(start))

        self.linear = nn.Linear(in_feats, h_feats)
        self.linear2 = nn.Linear(h_feats, h_feats)
        width = h_feats * self.num_channels
        if mode == 'concat':
            self.linear3 = nn.ModuleList([nn.Linear(width * self.num_branches, h_feats)])
            self.linear4 = nn.ModuleList([nn.Linear(h_feats, 2)])
        else:
            heads = 1 if mode == 'shared' else self.num_branches
            self.linear3 = nn.ModuleList([nn.Linear(width, h_feats) for _ in range(heads)])
            self.linear4 = nn.ModuleList([nn.Linear(h_feats, 2) for _ in range(heads)])
        self.act = nn.ReLU()
        self.gate_logits = nn.Parameter(torch.zeros(self.num_channels))

    def etas(self):
        eta = self.eta_fixed.clone()
        if self.moving:
            eta[torch.tensor(self.moving, device=eta.device)] = torch.sigmoid(self.eta_raw)
        return eta

    def gate_kl_regularizer(self):
        g = torch.softmax(self.gate_logits, dim=-1)
        prior = torch.full_like(g, 1.0 / self.num_channels)
        return F.kl_div(torch.log(prior), g, reduction='sum')

    def channels(self, h, w_norm):
        with self.g.local_scope():
            self.g.edata['w_norm'] = w_norm
            powers = [h]
            for _ in range(len(self.thetas[0]) - 1):
                self.g.ndata['h'] = powers[-1]
                self.g.update_all(fn.u_mul_e('h', 'w_norm', 'm'), fn.sum('m', 'h'))
                powers.append(powers[-1] - self.g.ndata['h'])
        g = torch.softmax(self.gate_logits, dim=-1)
        return torch.cat([torch.sqrt(g[k].clamp(min=1e-12)) * sum(theta[j] * powers[j] for j in range(len(theta)))
                          for k, theta in enumerate(self.thetas)], dim=-1)

    def forward(self, in_feat, return_branches=False):
        h = self.act(self.linear2(self.act(self.linear(in_feat))))
        eta = self.etas()
        feats = []
        for b in range(self.num_branches):
            w_norm, _, _ = build_signed_normalized_weight(self.g, self.q, eta[b], self.self_loop_mask)
            feats.append(self.channels(h, w_norm))
        if self.mode == 'concat':
            logits = self.linear4[0](self.act(self.linear3[0](torch.cat(feats, dim=-1))))
            return (logits, None) if return_branches else logits
        head = lambda b: 0 if self.mode == 'shared' else b
        branch = torch.stack([self.linear4[head(b)](self.act(self.linear3[head(b)](feats[b]))) for b in range(self.num_branches)])
        logits = branch.mean(0)
        return (logits, branch) if return_branches else logits


def fit(graph_dev, labels_dev, masks, q, seed, device, etas, mode, learn_eta, epochs=200, patience=50, lr=0.01, lambda_g=0.01):
    """The GADBench loop of main_gadbench.train_node_model for the multi-branch model."""
    train_mask, val_mask, test_mask = (m.to(device) for m in masks)
    feat = graph_dev.ndata['feature']
    gadbench.set_seed(seed)
    model = MultiEtaBank(feat.shape[1], 64, graph_dev, q, etas, learn_eta, mode).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y_train = labels_dev[train_mask]
    ce_weight = torch.tensor([1.0, (1 - y_train).sum().item() / max(y_train.sum().item(), 1)], device=device)
    y_val, y_test = labels_dev[val_mask].cpu().numpy(), labels_dev[test_mask].cpu().numpy()
    best = {'val': -1.0}
    wait, t0 = 0, time.time()
    for epoch in range(epochs):
        model.train()
        logits = model(feat)
        loss = F.cross_entropy(logits[train_mask], y_train, weight=ce_weight) + lambda_g * model.gate_kl_regularizer()
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            logits, branch = model(feat, return_branches=True)
            probs = logits.softmax(1)[:, 1]
        val = gadbench.evaluate(y_val, probs[val_mask])['AUPRC']
        if val > best['val']:
            test = gadbench.evaluate(y_test, probs[test_mask])
            best = {'val': val, 'AUPRC': test['AUPRC'], 'AUROC': test['AUROC'], 'epoch': epoch, 'etas': model.etas().tolist()}
            if branch is not None:
                best['branch_AUPRC'] = [gadbench.evaluate(y_test, b.softmax(1)[:, 1][test_mask])['AUPRC'] for b in branch]
                # the better half of the branches by their own validation AUPRC, averaged (selection uses validation labels only)
                branch_val = [gadbench.evaluate(y_val, b.softmax(1)[:, 1][val_mask])['AUPRC'] for b in branch]
                keep = np.argsort(-np.array(branch_val))[:(len(branch_val) + 1) // 2]
                half = branch[torch.tensor(keep.copy(), device=branch.device)].mean(0).softmax(1)[:, 1]
                best['half_AUPRC'] = gadbench.evaluate(y_test, half[test_mask])['AUPRC']
                best['half_keeps_branch0'] = bool(0 in keep)
                best['branch_val'] = branch_val
            if mode == 'concat':            # share of the first-layer weight norm that each branch's block receives
                w = model.linear3[0].weight.detach()
                block = w.shape[1] // model.num_branches
                norms = torch.stack([w[:, b * block:(b + 1) * block].norm() for b in range(model.num_branches)])
                best['branch_weight_share'] = (norms / norms.sum()).tolist()
            wait = 0
        else:
            wait += 1
            if wait > patience:
                break
    best.update({'etas_start': [float(e) for e in etas], 'etas_end': model.etas().tolist(), 'epochs_run': epoch + 1,
                 'train_time_s': time.time() - t0, 'parameters': sum(p.numel() for p in model.parameters())})
    return best


def run_split(name, graph, labels, known, split, device, args):
    seed = gadbench.trial_seed(split)
    masks = gadbench.random_split(labels, known, np.random.RandomState(split)) if name == 'synthetic' else gadbench.split_masks(graph, split)
    train_mask = masks[0].cpu()
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    B = args.branches
    t0 = time.time()
    gadbench.set_seed(seed)
    q, _, _ = mg.calibrate(graph, labels.cpu(), train_mask, mg.default_config(), seed, device, known)
    q_or, _, _ = mg.calibrate(graph, labels.cpu(), train_mask, mg.default_config(q_mode='oracle', oracle_flip=0.2), seed, device, known)
    pair = mg.undirected_pair_index(graph).to(q.device)
    num = int(pair.max()) + 1
    src, dst = graph.edges()
    loop = (src == dst).to(q.device)
    per_pair = torch.zeros(num, device=q.device).scatter_(0, pair, q)
    order = torch.randperm(num, generator=torch.Generator().manual_seed(seed)).to(q.device)
    shuffled = torch.where(loop, torch.zeros_like(q), per_pair[order][pair])
    sets = {'calibrated': q, 'oracle20': q_or, 'shuffled': shuffled}

    random_etas = [0.0] + sorted(np.random.RandomState(seed).uniform(0.05, 1.0, B).tolist())
    even_etas = [0.0] + [(b + 1) / B for b in range(B)]
    zeros = [0.0] * (B + 1)
    run = lambda scores, etas, mode, learn: fit(graph_dev, labels_dev, masks, scores, seed, device, etas, mode, learn)
    rec = {'dataset': name, 'split': split, 'branches': B, 'random_etas': random_etas}
    # references that do not depend on the scores
    rec['eta0'] = run(q, [0.0], 'shared', False)
    rec['heads, all zero'] = run(q, zeros, 'heads', False)
    rec['concat, all zero'] = run(q, zeros, 'concat', False)
    for tag, scores in sets.items():
        rec[tag] = {'shared, moving': run(scores, random_etas, 'shared', True),
                    'shared, fixed': run(scores, random_etas, 'shared', False),
                    'heads, moving': run(scores, random_etas, 'heads', True),
                    'heads, fixed, even': run(scores, even_etas, 'heads', False),
                    'concat, moving': run(scores, random_etas, 'concat', True),
                    'concat, fixed': run(scores, random_etas, 'concat', False)}
    rec['time_s'] = time.time() - t0
    c, o, s = rec['calibrated'], rec['oracle20'], rec['shuffled']
    print('{} split {}: eta0 {:.4f} | heads 0 {:.4f}, concat 0 {:.4f} | calibrated shared {:.4f}, heads {:.4f}, concat {:.4f} | oracle20 '
          'shared {:.4f}, heads {:.4f}, concat {:.4f} | shuffled shared {:.4f}, heads {:.4f}, concat {:.4f} | {:.0f}s'.format(
              name, split, rec['eta0']['AUPRC'], rec['heads, all zero']['AUPRC'], rec['concat, all zero']['AUPRC'],
              c['shared, moving']['AUPRC'], c['heads, moving']['AUPRC'], c['concat, moving']['AUPRC'],
              o['shared, moving']['AUPRC'], o['heads, moving']['AUPRC'], o['concat, moving']['AUPRC'],
              s['shared, moving']['AUPRC'], s['heads, moving']['AUPRC'], s['concat, moving']['AUPRC'], rec['time_s']), flush=True)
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
    lines = ['# BWGNN plus signed branches with their own strengths, trained end to end', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        rs = sorted((json.loads(l) for l in open(os.path.join(out_dir, fname))), key=lambda r: r['split'])
        col = lambda f: np.array([f(r) for r in rs], float)
        ms = lambda v: '{:.2f} ± {:.2f}'.format(100 * np.mean(v), 100 * np.std(v))
        ref = {'shared': col(lambda r: r['eta0']['AUPRC']), 'heads': col(lambda r: r['heads, all zero']['AUPRC']),
               'concat': col(lambda r: r['concat, all zero']['AUPRC'])}
        lines += ['## {} ({} splits, {} signed branches)'.format(rs[0]['dataset'], len(rs), rs[0]['branches']), '',
                  'Test AUPRC in percent, one run each. References without any signed operator: one η = 0 model {} ({:,} weights); '
                  'one head per branch, every branch at η = 0: {} ({:,} weights); all channels into one head, every branch at η = 0: {} ({:,} weights).'.format(
                      ms(ref['shared']), rs[0]['eta0']['parameters'], ms(ref['heads']), rs[0]['heads, all zero']['parameters'],
                      ms(ref['concat']), rs[0]['concat, all zero']['parameters']), '',
                  '| Scores | Model | AUPRC | Δ vs η = 0 (wins / losses, p) | Δ vs the same model with every branch at 0 | AUROC | mean move of a strength | epoch selected |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for tag in ('calibrated', 'oracle20', 'shuffled'):
            for variant in rs[0][tag]:
                v = col(lambda r: r[tag][variant]['AUPRC'])
                d0, w0, l0, p0 = _paired(ref['shared'], v)
                d1, w1, l1, p1 = _paired(ref[variant.split(',')[0]], v)
                move = col(lambda r: np.mean(np.abs(np.array(r[tag][variant]['etas'][1:]) - np.array(r[tag][variant]['etas_start'][1:]))))
                lines.append('| {} | {} | {} | {:+.2f} ({} / {}, {:.2f}) | {:+.2f} ({} / {}, {:.2f}) | {} | {:.3f} | {:.0f} |'.format(
                    tag, variant, ms(v), d0, w0, l0, p0, d1, w1, l1, p1, ms(col(lambda r: r[tag][variant]['AUROC'])), move.mean(),
                    col(lambda r: r[tag][variant]['epoch']).mean()))
        lines += ['', 'A strength "moves" by the absolute difference between its start and its value at the selected epoch, averaged over the signed branches.', '']
        lines += ['Test AUPRC of single branches inside the `heads, moving` model, ordered by strength (branch 0 is η = 0):', '',
                  '| Scores | ' + ' | '.join('branch {}'.format(b) for b in range(rs[0]['branches'] + 1)) + ' | all branches averaged |',
                  '| --- | ' + ' | '.join('---' for _ in range(rs[0]['branches'] + 2)) + ' |']
        for tag in ('calibrated', 'oracle20', 'shuffled'):
            lines.append('| {} | '.format(tag) + ' | '.join('{:.2f}'.format(100 * col(lambda r, b=b: r[tag]['heads, moving']['branch_AUPRC'][b]).mean())
                                                           for b in range(rs[0]['branches'] + 1))
                         + ' | {:.2f} |'.format(100 * col(lambda r: r[tag]['heads, moving']['AUPRC']).mean()))
        lines += ['', 'Better half of the branches by their own validation AUPRC, averaged (`heads, moving` / `heads, fixed, even`), with Δ vs η = 0:', '']
        for tag in ('calibrated', 'oracle20', 'shuffled'):
            parts = []
            for variant in ('heads, moving', 'heads, fixed, even'):
                v = col(lambda r: r[tag][variant]['half_AUPRC'])
                d, w, l, pv = _paired(ref['shared'], v)
                parts.append('{} ({:+.2f}; {} / {}, {:.2f}; keeps the η = 0 branch in {:.0f}% of the splits)'.format(
                    ms(v), d, w, l, pv, 100 * col(lambda r: r[tag][variant]['half_keeps_branch0']).mean()))
            lines.append('- {}: '.format(tag) + ' / '.join(parts))
        lines += ['', 'Share of the first-layer weight norm on each branch in the `concat, moving` model (equal shares would be {:.3f}):'.format(
            1.0 / (rs[0]['branches'] + 1)), '']
        for tag in ('calibrated', 'oracle20', 'shuffled'):
            lines.append('- {}: '.format(tag) + ' / '.join('{:.3f}'.format(col(lambda r, b=b: r[tag]['concat, moving']['branch_weight_share'][b]).mean())
                                                         for b in range(rs[0]['branches'] + 1)))
        lines += ['', 'Mean strengths at the start: ' + ' / '.join('{:.2f}'.format(col(lambda r, b=b: r['random_etas'][b]).mean())
                                                                 for b in range(rs[0]['branches'] + 1))
                  + '. Time per split {:.0f} s; one multi-branch run {:.1f} s against {:.1f} s for η = 0.'.format(
                      col(lambda r: r['time_s']).mean(), col(lambda r: r['calibrated']['heads, moving']['train_time_s']).mean(),
                      col(lambda r: r['eta0']['train_time_s']).mean()), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='amazon,yelp')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--branches', type=int, default=5, help='Number of signed branches next to the eta = 0 branch')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/phase1/multi_eta')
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
