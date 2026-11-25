"""A learnable bank of signed operators, calibrated against the noise of the edge scores.

One network, one run. Branch 0 is the unsigned operator (BWGNN). Every other branch applies BWGNN's Beta wavelets to a
fixed signed operator built from the frozen scores q; each branch has its own head. Two families of branches:

    strength    W_b = 1 - 2 eta_b q                eta_b evenly spaced in (0, 1]
    threshold   W_b = 1 - 2 * 1[q > tau_b]         hard signs above a quantile tau_b of the scores

What is learned, and from which loss:

  * the network weights, from the node loss on the average of the branches plus an AUXILIARY loss on every branch
    alone (weight --aux). The auxiliary loss makes every branch a predictor of its own, so that the branches can be
    compared and mixed afterwards;
  * the mixing weights alpha (softmax, one per branch), from the loss of the mixture on HELD-OUT labels. The
    training loss cannot teach them: every branch fits the 100 training labels. They are fitted once, at the selected
    epoch, on the validation labels (which the protocol already uses for selection), with a pull towards uniform.

Calibration reading. For the threshold family the mixture of operators is 1 - 2 G(q) with G(q) = sum of alpha_b over
the thresholds below q: a monotone step function, i.e. a calibration curve for the scores. A score range that is mostly
noise gets little weight, because the branches that sign it do not help on held-out labels.

Outputs per model: `average` (uniform mixture), `better half` (the better half of the branches by their own
validation AUPRC), `learned` (the fitted alpha).

    python calibrated_bank.py --datasets synthetic --splits 0-4 --out_dir /tmp/cbank          # check, 2 minutes
    python calibrated_bank.py --datasets amazon,yelp --out_dir ../../output/phase1/calibrated_bank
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
from stochastic_operator import synthetic_graph

QUANTILES = (0.70, 0.85, 0.92, 0.96, 0.99)


def strength_bank(q, loop, branches=5):
    etas = [(b + 1) / branches for b in range(branches)]
    return [torch.ones_like(q)] + [torch.where(loop, torch.ones_like(q), 1.0 - 2.0 * e * q) for e in etas], etas


def threshold_bank(q, loop, quantiles=QUANTILES):
    off = q[~loop]
    sample = off[torch.randperm(off.numel(), generator=torch.Generator().manual_seed(0))[:1_000_000].to(off.device)]
    taus = [float(torch.quantile(sample, x)) for x in quantiles]
    return [torch.ones_like(q)] + [torch.where(loop | (q <= t), torch.ones_like(q), -torch.ones_like(q)) for t in taus], taus


class OperatorBank(nn.Module):
    def __init__(self, in_feats, h_feats, graph, weights, d=2):
        super().__init__()
        self.g = graph
        src, dst = graph.edges()
        n = graph.num_nodes()
        norm = []
        for w in weights:                                   # fixed operators: normalize once
            deg = torch.zeros(n, device=w.device).index_add_(0, dst, w.abs()).clamp(min=1e-6)
            norm.append((w * deg[src].pow(-0.5) * deg[dst].pow(-0.5)).unsqueeze(-1))
        self.register_buffer('w_norm', torch.stack(norm))
        self.thetas = calculate_theta2(d=d)
        self.num_branches = len(weights)
        c = len(self.thetas)
        self.linear = nn.Linear(in_feats, h_feats)
        self.linear2 = nn.Linear(h_feats, h_feats)
        self.linear3 = nn.ModuleList([nn.Linear(h_feats * c, h_feats) for _ in weights])
        self.linear4 = nn.ModuleList([nn.Linear(h_feats, 2) for _ in weights])
        self.act = nn.ReLU()
        self.gate_logits = nn.Parameter(torch.zeros(c))

    def gate_kl_regularizer(self):
        g = torch.softmax(self.gate_logits, dim=-1)
        return F.kl_div(torch.log(torch.full_like(g, 1.0 / g.numel())), g, reduction='sum')

    def forward(self, in_feat):
        """Logits of every branch: [branches, nodes, 2]."""
        h = self.act(self.linear2(self.act(self.linear(in_feat))))
        g = torch.softmax(self.gate_logits, dim=-1)
        out = []
        for b in range(self.num_branches):
            with self.g.local_scope():
                self.g.edata['w'] = self.w_norm[b]
                powers = [h]
                for _ in range(len(self.thetas[0]) - 1):
                    self.g.ndata['h'] = powers[-1]
                    self.g.update_all(fn.u_mul_e('h', 'w', 'm'), fn.sum('m', 'h'))
                    powers.append(powers[-1] - self.g.ndata['h'])
            feats = torch.cat([torch.sqrt(g[k].clamp(min=1e-12)) * sum(t[j] * powers[j] for j in range(len(t)))
                               for k, t in enumerate(self.thetas)], dim=-1)
            out.append(self.linear4[b](self.act(self.linear3[b](feats))))
        return torch.stack(out)


def fit_mixture(logits_val, y_val, ce_weight, ridge=0.05):
    """alpha = softmax(a) minimizing the class-weighted loss of the mixed logits on held-out labels, pulled to uniform."""
    a = torch.zeros(logits_val.shape[0], dtype=torch.double, requires_grad=True)
    z, y, w = logits_val.double(), y_val, ce_weight.double()
    opt = torch.optim.LBFGS([a], lr=0.5, max_iter=100, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy((torch.softmax(a, 0)[:, None, None] * z).sum(0), y, weight=w) + ridge * (a ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return torch.softmax(a.detach(), 0).float()


def fit(graph_dev, labels_dev, masks, weights, seed, device, aux, epochs=200, patience=50, lr=0.01, lambda_g=0.01, ridge=0.05,
        extra_alpha=None):
    train_mask, val_mask, test_mask = (m.to(device) for m in masks)
    feat = graph_dev.ndata['feature']
    gadbench.set_seed(seed)
    model = OperatorBank(feat.shape[1], 64, graph_dev, weights).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y_train = labels_dev[train_mask]
    ce_weight = torch.tensor([1.0, (1 - y_train).sum().item() / max(y_train.sum().item(), 1)], device=device)
    y_val_t = labels_dev[val_mask]
    y_val, y_test = y_val_t.cpu().numpy(), labels_dev[test_mask].cpu().numpy()
    best = {'val': -1.0}
    wait, t0 = 0, time.time()
    for epoch in range(epochs):
        model.train()
        z = model(feat)
        loss = F.cross_entropy(z.mean(0)[train_mask], y_train, weight=ce_weight) + lambda_g * model.gate_kl_regularizer()
        if aux > 0:                                          # the auxiliary loss: every branch on its own
            loss = loss + aux * torch.stack([F.cross_entropy(zb[train_mask], y_train, weight=ce_weight) for zb in z]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            z = model(feat)
        val = gadbench.evaluate(y_val, z.mean(0).softmax(1)[:, 1][val_mask])['AUPRC']
        if val > best['val']:
            best = {'val': val, 'epoch': epoch, 'z': z.detach().clone()}
            wait = 0
        else:
            wait += 1
            if wait > patience:
                break
    z = best.pop('z')
    prob = lambda logits: logits.softmax(1)[:, 1]
    test = lambda logits: gadbench.evaluate(y_test, prob(logits)[test_mask])
    branch_val = np.array([gadbench.evaluate(y_val, prob(zb)[val_mask])['AUPRC'] for zb in z])
    keep = np.argsort(-branch_val)[:(len(branch_val) + 1) // 2]
    alpha = fit_mixture(z[:, val_mask].cpu(), y_val_t.cpu(), ce_weight.cpu(), ridge).to(device)
    out = {'average': test(z.mean(0)), 'better half': test(z[torch.tensor(keep.copy(), device=device)].mean(0)),
           'learned': test((alpha[:, None, None] * z).sum(0)), 'alpha': alpha.tolist(), 'branch_val': branch_val.tolist(),
           'branch_test': [test(zb)['AUPRC'] for zb in z], 'epoch': best['epoch'], 'train_time_s': time.time() - t0}
    if extra_alpha is not None:                          # a mixture given from outside (edge-level calibration)
        out['edge calibrated'] = test((torch.tensor(extra_alpha, device=device, dtype=z.dtype)[:, None, None] * z).sum(0))
    return out


def run_split(name, graph, labels, known, split, device, args):
    seed = gadbench.trial_seed(split)
    masks = gadbench.random_split(labels, known, np.random.RandomState(split)) if name == 'synthetic' else gadbench.split_masks(graph, split)
    train_mask = masks[0].cpu()
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    t0 = time.time()
    gadbench.set_seed(seed)
    q, _, _ = mg.calibrate(graph, labels.cpu(), train_mask, mg.default_config(), seed, device, known)
    q_or, _, _ = mg.calibrate(graph, labels.cpu(), train_mask, mg.default_config(q_mode='oracle', oracle_flip=0.2), seed, device, known)
    pair = mg.undirected_pair_index(graph).to(q.device)
    num = int(pair.max()) + 1
    src, dst = graph.edges()
    loop = (src == dst).to(q.device)
    per_pair = torch.zeros(num, device=q.device).scatter_(0, pair, q)
    shuffled = torch.where(loop, torch.zeros_like(q), per_pair[torch.randperm(num, generator=torch.Generator().manual_seed(seed)).to(q.device)][pair])
    t_true = (labels[src] != labels[dst]).float().to(q.device)
    valid = (known[src] & known[dst]).to(q.device) & ~loop

    run = lambda weights, aux, **kw: fit(graph_dev, labels_dev, masks, weights, seed, device, aux, ridge=args.ridge, **kw)
    ones = torch.ones_like(q)
    rec = {'dataset': name, 'split': split,
           'eta0': run([ones], 0.0), 'all zero': run([ones] * 6, 0.0), 'all zero, aux': run([ones] * 6, args.aux)}
    for tag, scores in (('calibrated', q), ('oracle20', q_or), ('shuffled', shuffled)):
        sw, etas = strength_bank(scores, loop)
        tw, taus = threshold_bank(scores, loop)
        # analysis (all labels): the calibrated edge weight 1 - 2 P(het) per range of the score, and the mixture it implies:
        # alpha_b = rise of P(het) at threshold b (monotone part only), the rest on the unsigned branch
        edges = [0.0] + taus + [1.0 + 1e-6]
        target, share, rate = [], [], []
        for i in range(len(edges) - 1):
            in_bin = valid & (scores > edges[i] if i else scores >= 0.0) & (scores <= edges[i + 1])
            rate.append(float(t_true[in_bin].mean()) if int(in_bin.sum()) else float('nan'))
            target.append(1.0 - 2.0 * rate[-1])
            share.append(float(in_bin.sum()) / float(valid.sum()))
        filled = [r if r == r else rate[max(j for j in range(i + 1) if rate[j] == rate[j])] for i, r in enumerate(rate)]
        steps = [max(filled[i] - max(filled[:i]), 0.0) for i in range(1, len(filled))]
        alpha_edge = [1.0 - sum(steps)] + steps
        block = {'strength': run(sw, 0.0), 'strength, aux': run(sw, args.aux), 'threshold': run(tw, 0.0, extra_alpha=alpha_edge),
                 'threshold, aux': run(tw, args.aux, extra_alpha=alpha_edge)}
        alpha = torch.tensor(block['threshold, aux']['alpha'], device=q.device)
        implied = [float(1.0 - 2.0 * alpha[1:i + 1].sum()) for i in range(len(edges) - 1)]   # branches below the bin sign it
        block['alpha_edge'] = alpha_edge
        block['curve'] = {'taus': taus, 'implied_weight': implied, 'calibrated_weight': target, 'share_of_edges': share}
        rec[tag] = block
    rec['time_s'] = time.time() - t0
    c = rec['calibrated']
    print('{} split {}: eta0 {:.4f} | calibrated: strength avg {:.4f}, aux avg {:.4f} / half {:.4f} / learned {:.4f}; threshold aux '
          'avg {:.4f} / learned {:.4f} | shuffled learned {:.4f} / {:.4f} | {:.0f}s'.format(
              name, split, rec['eta0']['average']['AUPRC'], c['strength']['average']['AUPRC'], c['strength, aux']['average']['AUPRC'],
              c['strength, aux']['better half']['AUPRC'], c['strength, aux']['learned']['AUPRC'], c['threshold, aux']['average']['AUPRC'],
              c['threshold, aux']['learned']['AUPRC'], rec['shuffled']['strength, aux']['learned']['AUPRC'],
              rec['shuffled']['threshold, aux']['learned']['AUPRC'], rec['time_s']), flush=True)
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
    lines = ['# Learnable bank of signed operators', '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        rs = sorted((json.loads(l) for l in open(os.path.join(out_dir, fname))), key=lambda r: r['split'])
        col = lambda f: np.array([f(r) for r in rs], float)
        ms = lambda v: '{:.2f} ± {:.2f}'.format(100 * np.mean(v), 100 * np.std(v))
        base = col(lambda r: r['eta0']['average']['AUPRC'])
        lines += ['## {} ({} splits)'.format(rs[0]['dataset'], len(rs)), '',
                  'Test AUPRC in percent, one run each; Δ against one η = 0 model ({}). Six branches all at η = 0: average {}, with the '
                  'auxiliary loss {} (learned mixture {}).'.format(ms(base), ms(col(lambda r: r['all zero']['average']['AUPRC'])),
                                                                   ms(col(lambda r: r['all zero, aux']['average']['AUPRC'])),
                                                                   ms(col(lambda r: r['all zero, aux']['learned']['AUPRC']))), '',
                  '| Scores | Bank | average | better half | learned mixture | Δ learned (wins / losses, p) | weight of the η = 0 branch | best single branch |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for tag in ('calibrated', 'oracle20', 'shuffled'):
            for variant in ('strength', 'strength, aux', 'threshold', 'threshold, aux'):
                g = lambda out: col(lambda r: r[tag][variant][out]['AUPRC'])
                d, w, l, p = _paired(base, g('learned'))
                lines.append('| {} | {} | {} | {} | {} | {:+.2f} ({} / {}, {:.2f}) | {:.2f} | {:.2f} |'.format(
                    tag, variant, ms(g('average')), ms(g('better half')), ms(g('learned')), d, w, l, p,
                    col(lambda r: r[tag][variant]['alpha'][0]).mean(), 100 * col(lambda r: max(r[tag][variant]['branch_test'])).mean()))
        lines += ['', 'Threshold family mixed with weights computed from the calibration curve of the scores (true edge labels, analysis; '
                  'an upper bound for an edge-level estimate): ' + '; '.join('{} {} (Δ {:+.2f}), weight on the unsigned branch {:.2f}'.format(
                      tag, ms(col(lambda r, tag=tag: r[tag]['threshold']['edge calibrated']['AUPRC'])),
                      100 * (col(lambda r, tag=tag: r[tag]['threshold']['edge calibrated']['AUPRC']) - base).mean(),
                      col(lambda r, tag=tag: r[tag]['alpha_edge'][0]).mean()) for tag in ('calibrated', 'oracle20', 'shuffled')) + '.']
        lines += ['', 'Test AUPRC of the η = 0 branch inside the bank (strength family): without the auxiliary loss ' +
                  ' / '.join('{} {:.2f}'.format(tag, 100 * col(lambda r, tag=tag: r[tag]['strength']['branch_test'][0]).mean()) for tag in ('calibrated', 'oracle20', 'shuffled')) +
                  '; with it ' + ' / '.join('{} {:.2f}'.format(tag, 100 * col(lambda r, tag=tag: r[tag]['strength, aux']['branch_test'][0]).mean())
                                            for tag in ('calibrated', 'oracle20', 'shuffled')) + '.', '']
        lines += ['Learned mixing weights, branch 0 (η = 0) to branch 5 (strongest signing):', '']
        for tag in ('calibrated', 'oracle20', 'shuffled'):
            for variant in ('strength, aux', 'threshold, aux'):
                lines.append('- {}, {}: '.format(tag, variant) + ' / '.join('{:.2f}'.format(col(lambda r, b=b: r[tag][variant]['alpha'][b]).mean()) for b in range(6)))
        lines += ['', 'Threshold family as a calibration curve (analysis, all labels). Per range of the score: share of the edges, the edge weight '
                  'implied by the learned mixture, and the calibrated weight 1 − 2 P(heterophilic):', '',
                  '| Scores | | lowest scores | | | | | highest scores |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for tag in ('calibrated', 'oracle20', 'shuffled'):
            for key, label in (('share_of_edges', 'share'), ('implied_weight', 'implied'), ('calibrated_weight', 'calibrated')):
                lines.append('| {} | {} | '.format(tag, label) + ' | '.join(
                    '{:.2f}'.format(np.nanmean([r[tag]['curve'][key][i] for r in rs])) for i in range(6)) + ' |')
        lines += ['', 'Time per split {:.0f} s; one six-branch run {:.1f} s.'.format(
            col(lambda r: r['time_s']).mean(), col(lambda r: r['calibrated']['strength, aux']['train_time_s']).mean()), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='amazon,yelp')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--aux', type=float, default=1.0, help='Weight of the auxiliary loss on the single branches')
    p.add_argument('--ridge', type=float, default=0.05, help='Pull of the mixing weights towards uniform')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/phase1/calibrated_bank')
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
