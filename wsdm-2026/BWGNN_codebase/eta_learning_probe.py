"""Why does the learned eta not move? A probe of Phase 2.

For each dataset and shipped split, Phase 1 runs once (the paper's rule) and
Phase 2 is then trained with a loop that logs, at every epoch: eta, the
training loss, d(train loss)/d(eta), d(validation loss)/d(eta), the step the
optimiser takes on eta, and the gradient norm of all other parameters. At a
few checkpoints the weights are frozen and the training loss, the validation
loss and the validation / test AUPRC are evaluated on a grid of eta (the loss
landscape in eta as the model sees it at that moment).

Conditions, each from the starts 0.2, 0.5 and 0.8:

    default     the paper's setting (Adam, lr 0.01 on everything)
    eta_lr      lr 0.1 on eta only
    sgd         plain gradient descent on eta (lr 1), Adam on the rest
    lowpass     only the low-pass Beta channel reaches the head, so the
                feature-only shortcut (the channels sum to a multiple of the
                identity for every eta) is gone
    val         eta takes its step on the validation loss, the weights on the
                training loss (a diagnostic, not a proposal)
    oracle      true heterophily as scores (analysis only): the loss should
                want eta = 1 if anything can make it
    oracle20    oracle scores with 20% of the pairs flipped
    labels1000  1000 training labels (200 anomalies), random draw, own Phase 1
    oracle_lr   oracle scores and lr 0.1 on eta (not in the default list): is
                the step size the only obstacle once the scores are informative?
and three references with eta fixed at 0 and at 1 and with no graph at all.

Every run also logs the gradient on eta split into the part that comes from the
training anomalies and the part that comes from the training normal nodes, and
each split writes one `operator` row: how much the normalized operator changes
between eta = 0 and eta = 1 for each set of scores.

Uses all labels for `oracle` and nothing else.

    python eta_learning_probe.py --datasets amazon,yelp --out ../../output/phase1/eta_probe/probe.jsonl
    python eta_learning_probe.py --summarize ../../output/phase1/eta_probe/probe.jsonl
"""
import argparse
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

import gadbench
import main_gadbench as mg
from ec_sbwgnn import EC_SBWGNN, build_signed_normalized_weight

STARTS = (0.2, 0.5, 0.8)
GRID = tuple(float(x) for x in np.round(np.arange(0.0, 1.0001, 0.125), 3))
CHECKPOINTS = (0, 5, 10, 20, 50, 100, 199)
REFERENCES = ('fixed_eta0', 'fixed_eta1', 'no_graph')
CONDITIONS = ('default', 'eta_lr', 'sgd', 'lowpass', 'val', 'oracle', 'oracle20', 'labels1000') + REFERENCES
EXTRA = ('oracle_lr',)


@torch.no_grad()
def operator_change(graph_dev, q):
    """How far eta can move the operator for these scores: the relative L1
    change of the normalized off-diagonal weights between eta = 0 and eta = 1
    (and 0.5). A common factor on all of a node's edges cancels in the
    normalization, so only the contrast of q inside neighbourhoods counts."""
    src, dst = graph_dev.edges()
    loop = src == dst
    q = q.to(graph_dev.device)
    w = {e: build_signed_normalized_weight(graph_dev, q, e, loop)[0].squeeze(-1)[~loop] for e in (0.0, 0.5, 1.0)}
    base = w[0.0].abs().sum()
    qo = q[~loop]
    return {'change_0_to_1': float((w[1.0] - w[0.0]).abs().sum() / base),
            'change_0_to_half': float((w[0.5] - w[0.0]).abs().sum() / base),
            'q_mean': float(qo.mean()), 'q_above_half': float((qo > 0.5).float().mean()),
            'q_above_quarter': float((qo > 0.25).float().mean())}


def train_probe(graph_dev, labels_dev, masks, q, seed, device, eta_init=0.5, epochs=200, lr=0.01, eta_lr=None,
                eta_opt='adam', lowpass_only=False, eta_on_val=False, fix_eta=False, variant='sign',
                lambda_g=0.01, checkpoints=CHECKPOINTS, grid=GRID):
    """One Phase 2 run with per-epoch logging. The record of epoch t describes
    the parameters before the t-th step. The model has no dropout, so the
    training forward pass is also the evaluation pass."""
    train_mask, val_mask, test_mask = (m.to(device) for m in masks)
    feat = graph_dev.ndata['feature']
    gadbench.set_seed(seed)
    model = EC_SBWGNN(feat.shape[1], 64, 2, graph_dev, q, d=2, eta_init=eta_init, learn_eta=not fix_eta,
                      variant=variant, gate_mode='uniform' if lowpass_only else 'learnable').to(device)
    if lowpass_only:                       # channel 0 is (I - L/2)^P; the others are scaled by 1e-6
        model.gate_logits.copy_(torch.tensor([30.0] + [-30.0] * (model.num_channels - 1), device=device))
    learn = not fix_eta
    others = [p for n, p in model.named_parameters() if n != 'eta_raw']
    opt = torch.optim.Adam(others, lr=lr)
    if learn:
        opt_eta = (torch.optim.SGD([model.eta_raw], lr=eta_lr or 1.0) if eta_opt == 'sgd'
                   else torch.optim.Adam([model.eta_raw], lr=eta_lr or lr))

    y_train, y_val = labels_dev[train_mask], labels_dev[val_mask]
    w = (1 - y_train).sum().item() / max(y_train.sum().item(), 1)
    ce_weight = torch.tensor([1.0, w], device=device)
    y_val_np, y_test_np = y_val.cpu().numpy(), labels_dev[test_mask].cpu().numpy()

    log = defaultdict(list)
    profiles = {}
    best = {'val': -1.0}
    for epoch in range(epochs):
        if epoch in checkpoints:
            prof = {'train_loss': [], 'val_loss': [], 'val_auprc': [], 'test_auprc': []}
            with torch.no_grad():
                for e in grid:
                    lg = model(feat, eta=torch.tensor(e, device=device))
                    pr = lg.softmax(1)[:, 1]
                    prof['train_loss'].append(float(F.cross_entropy(lg[train_mask], y_train, weight=ce_weight)))
                    prof['val_loss'].append(float(F.cross_entropy(lg[val_mask], y_val, weight=ce_weight)))
                    prof['val_auprc'].append(gadbench.evaluate(y_val_np, pr[val_mask])['AUPRC'])
                    prof['test_auprc'].append(gadbench.evaluate(y_test_np, pr[test_mask])['AUPRC'])
            profiles[str(epoch)] = prof

        logits = model(feat)
        ce = F.cross_entropy(logits[train_mask], y_train, weight=ce_weight)
        val_ce = F.cross_entropy(logits[val_mask], y_val, weight=ce_weight)
        loss = ce + lambda_g * model.gate_kl_regularizer()
        eta = float(model.eta)
        g_val = float(torch.autograd.grad(val_ce, model.eta_raw, retain_graph=True)[0]) if learn else 0.0
        g_anom = g_norm = 0.0
        if learn:                          # the two class parts of the weighted cross-entropy; they sum to its gradient
            per = F.cross_entropy(logits[train_mask], y_train, weight=ce_weight, reduction='none') / ce_weight[y_train].sum()
            g_anom = float(torch.autograd.grad(per[y_train == 1].sum(), model.eta_raw, retain_graph=True)[0])
            g_norm = float(torch.autograd.grad(per[y_train == 0].sum(), model.eta_raw, retain_graph=True)[0])
        opt.zero_grad()
        if learn:
            opt_eta.zero_grad()
        loss.backward()
        g_train = float(model.eta_raw.grad) if learn else 0.0
        scale = max(eta * (1.0 - eta), 1e-12)            # d eta / d eta_raw for eta = sigmoid(eta_raw)
        probs = logits.detach().softmax(1)[:, 1]
        val_ap = gadbench.evaluate(y_val_np, probs[val_mask])['AUPRC']
        test_ap = gadbench.evaluate(y_test_np, probs[test_mask])['AUPRC']
        if val_ap > best['val']:
            best = {'val': val_ap, 'test': test_ap, 'epoch': epoch, 'eta': eta}
        log['eta'].append(eta)
        log['train_loss'].append(float(ce))
        log['val_loss'].append(float(val_ce))
        log['g_eta_train'].append(g_train / scale)
        log['g_eta_val'].append(g_val / scale)
        log['g_eta_anom'].append(g_anom / scale)
        log['g_eta_norm'].append(g_norm / scale)
        log['g_other'].append(math.sqrt(sum(float((p.grad ** 2).sum()) for p in others if p.grad is not None)))
        log['val_auprc'].append(val_ap)
        log['test_auprc'].append(test_ap)
        raw_before = float(model.eta_raw) if learn else 0.0
        opt.step()
        if learn:
            if eta_on_val:
                model.eta_raw.grad = torch.tensor(g_val, device=device)
            opt_eta.step()
        log['raw_step'].append((float(model.eta_raw) - raw_before) if learn else 0.0)
    return {'log': dict(log), 'profiles': profiles, 'best': best, 'eta_end': float(model.eta),
            'gate_end': model.gate().tolist()}


def run_split(name, graph, labels, known, split, device, epochs, conditions):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split)
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    cfg = mg.default_config()
    gadbench.set_seed(seed)
    q, _, _ = mg.calibrate(graph, labels, masks[0], cfg, seed, device, known)
    scores = {'calibrated': q}
    for key, flip in (('oracle', 0.0), ('oracle20', 0.2)):
        if key in conditions or (key == 'oracle' and 'oracle_lr' in conditions):
            scores[key], _, _ = mg.calibrate(graph, labels, masks[0], mg.default_config(q_mode='oracle', oracle_flip=flip),
                                             seed, device, known)
    rows = [{'dataset': name, 'split': split, 'condition': 'operator',
             'scores': {key: operator_change(graph_dev, value) for key, value in scores.items()}}]
    print('{} split {} operator change eta 0 -> 1: {}'.format(name, split, ', '.join(
        '{} {:.3f}'.format(key, value['change_0_to_1']) for key, value in rows[0]['scores'].items())), flush=True)

    def add(condition, start, masks_, q_, **kw):
        t0 = time.time()
        r = train_probe(graph_dev, labels_dev, masks_, q_, seed, device, eta_init=start, epochs=epochs, **kw)
        r.update({'dataset': name, 'split': split, 'condition': condition, 'start': start, 'time_s': time.time() - t0})
        rows.append(r)
        print('{} split {} {:<11} start {:.1f}: eta end {:.3f} | train loss {:.4f} | test AUPRC at best val {:.3f} '
              '(epoch {}, eta {:.3f}) | {:.1f}s'.format(name, split, condition, start, r['eta_end'], r['log']['train_loss'][-1],
                                                        r['best']['test'], r['best']['epoch'], r['best']['eta'],
                                                        r['time_s']), flush=True)

    settings = {'default': dict(), 'eta_lr': dict(eta_lr=0.1), 'sgd': dict(eta_opt='sgd'),
                'lowpass': dict(lowpass_only=True), 'val': dict(eta_on_val=True), 'oracle': dict(), 'oracle20': dict(),
                'oracle_lr': dict(eta_lr=0.1)}
    use = {'oracle_lr': 'oracle'}
    for condition in conditions:
        if condition == 'labels1000' or condition in REFERENCES:
            continue
        for start in STARTS:
            add(condition, start, masks, scores.get(use.get(condition, condition), q), **settings[condition])
    if 'labels1000' in conditions:
        big = gadbench.random_split(labels, known, np.random.RandomState(split), n_train=1000, n_train_anomalies=200)
        gadbench.set_seed(seed)
        q_big, _, _ = mg.calibrate(graph, labels, big[0], cfg, seed, device, known)
        for start in STARTS:
            add('labels1000', start, big, q_big)
        del q_big
    if 'fixed_eta0' in conditions:
        add('fixed_eta0', 0.0, masks, q, fix_eta=True)
    if 'fixed_eta1' in conditions:
        add('fixed_eta1', 1.0, masks, q, fix_eta=True)
    if 'no_graph' in conditions:
        add('no_graph', 0.0, masks, q, fix_eta=True, variant='none')
    return rows


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def _first_below(values, threshold):
    for i, v in enumerate(values):
        if v < threshold:
            return i
    return len(values)


def summarize(path):
    rows = [json.loads(line) for line in open(path)]
    med = lambda xs: float(np.median(xs))
    for name in sorted({r['dataset'] for r in rows}):
        rs = [r for r in rows if r['dataset'] == name]
        splits = sorted({r['split'] for r in rs})
        print('\n## {} ({} splits)\n'.format(name, len(splits)))
        print('| Condition | final eta from 0.2 / 0.5 / 0.8 | spread over starts | mean move | share of the move made in the '
              'first 20 epochs | steps in one direction | epoch at which train loss < 0.01 | test AUPRC at best val |')
        print('| --- | --- | --- | --- | --- | --- | --- | --- |')
        for cond in CONDITIONS + EXTRA:
            cr = [r for r in rs if r['condition'] == cond]
            if not cr or cond in REFERENCES:
                continue
            ends = {s: [r['eta_end'] for r in cr if r['start'] == s] for s in STARTS}
            spread = [max(r['eta_end'] for r in cr if r['split'] == sp) - min(r['eta_end'] for r in cr if r['split'] == sp)
                      for sp in splits]
            move = [abs(r['eta_end'] - r['start']) for r in cr]
            early, direction = [], []
            for r in cr:
                steps = np.array(r['log']['raw_step'])
                path = np.abs(steps).sum()
                if path > 0:
                    early.append(np.abs(steps[:20]).sum() / path)
                    direction.append(abs(steps.sum()) / path)
            fit = [_first_below(r['log']['train_loss'], 0.01) for r in cr]
            ap = [r['best']['test'] for r in cr]
            print('| {} | {} | {:.3f} | {:.3f} | {:.0f}% | {:.0f}% | {:.0f} | {:.3f} ± {:.3f} |'.format(
                cond, ' / '.join('{:.3f}'.format(np.mean(ends[s])) for s in STARTS), np.mean(spread), np.mean(move),
                100 * np.mean(early), 100 * np.mean(direction), med(fit), np.mean(ap), np.std(ap)))

        print('\nReferences with eta fixed (test AUPRC at best val; training loss at epoch 20 / 50 / 199):\n')
        for cond in ('fixed_eta0', 'fixed_eta1', 'no_graph'):
            cr = [r for r in rs if r['condition'] == cond]
            if cr:
                print('- {}: {:.3f} ± {:.3f}; {:.4f} / {:.4f} / {:.5f}'.format(
                    cond, np.mean([r['best']['test'] for r in cr]), np.std([r['best']['test'] for r in cr]),
                    *[np.mean([r['log']['train_loss'][e] for r in cr]) for e in (20, 50, 199)]))

        ops = [r for r in rs if r['condition'] == 'operator']
        if ops:
            print('\nRelative change of the normalized operator between eta = 0 and eta = 1 (and 0.5), mean over splits:\n')
            for key in ops[0]['scores']:
                m = lambda field: np.mean([r['scores'][key][field] for r in ops if key in r['scores']])
                print('- {}: {:.3f} ({:.3f}); mean score {:.3f}, share of pairs with score above 0.5: {:.4f}, above 0.25: '
                      '{:.4f}'.format(key, m('change_0_to_1'), m('change_0_to_half'), m('q_mean'), m('q_above_half'),
                                      m('q_above_quarter')))

        if any('g_eta_anom' in r.get('log', {}) for r in rs):
            print('\nGradient on eta by class of the training nodes, all starts. A negative value asks for a larger eta:\n')
            print('| Condition | epochs | anomalies ask for a larger eta | normal nodes ask for a larger eta | the two '
                  'disagree | median abs sum / (abs anomaly part + abs normal part) |')
            print('| --- | --- | --- | --- | --- | --- |')
            for cond in CONDITIONS + EXTRA:
                cr = [r for r in rs if r['condition'] == cond and 'g_eta_anom' in r.get('log', {}) and cond not in REFERENCES]
                for a, b in ((0, 10), (10, 20), (20, 50), (50, 200)):
                    if not cr:
                        continue
                    ga = np.concatenate([r['log']['g_eta_anom'][a:b] for r in cr])
                    gn = np.concatenate([r['log']['g_eta_norm'][a:b] for r in cr])
                    print('| {} | {}-{} | {:.0f}% | {:.0f}% | {:.0f}% | {:.2f} |'.format(
                        cond, a, b - 1, 100 * np.mean(ga < 0), 100 * np.mean(gn < 0), 100 * np.mean(np.sign(ga) != np.sign(gn)),
                        np.median(np.abs(ga + gn) / (np.abs(ga) + np.abs(gn) + 1e-30))))

        print('\nSize of the gradient on eta and of the step, median over runs (start 0.5):\n')
        print('| Condition | epoch | train loss | abs d train/d eta | abs d val/d eta | gradient norm of the other parameters | '
              'abs step on eta |')
        print('| --- | --- | --- | --- | --- | --- | --- |')
        for cond in ('default', 'lowpass', 'oracle', 'oracle_lr', 'labels1000'):
            cr = [r for r in rs if r['condition'] == cond and r['start'] == 0.5]
            if not cr:
                continue
            for e in (0, 5, 10, 20, 50, 100, 199):
                step = [abs(r['log']['raw_step'][e]) * r['log']['eta'][e] * (1 - r['log']['eta'][e]) for r in cr]
                print('| {} | {} | {:.4f} | {:.2e} | {:.2e} | {:.2e} | {:.2e} |'.format(
                    cond, e, med([r['log']['train_loss'][e] for r in cr]), med([abs(r['log']['g_eta_train'][e]) for r in cr]),
                    med([abs(r['log']['g_eta_val'][e]) for r in cr]), med([r['log']['g_other'][e] for r in cr]), med(step)))

        print('\nLoss landscape in eta with the weights frozen (start 0.5), mean over splits. Each cell: at eta = 0 / 0.5 / 1:\n')
        print('| Condition | epoch | train loss | val loss | val AUPRC | test AUPRC | range of the train loss over the whole grid |')
        print('| --- | --- | --- | --- | --- | --- | --- |')
        at = [GRID.index(0.0), GRID.index(0.5), GRID.index(1.0)]
        for cond in ('default', 'lowpass', 'oracle', 'oracle_lr', 'labels1000'):
            cr = [r for r in rs if r['condition'] == cond and r['start'] == 0.5]
            if not cr:
                continue
            for e in sorted(cr[0]['profiles'], key=int):
                cell = lambda key, fmt: ' / '.join(fmt.format(np.mean([r['profiles'][e][key][i] for r in cr])) for i in at)
                rng = np.mean([max(r['profiles'][e]['train_loss']) - min(r['profiles'][e]['train_loss']) for r in cr])
                print('| {} | {} | {} | {} | {} | {} | {:.4f} |'.format(
                    cond, e, cell('train_loss', '{:.4f}'), cell('val_loss', '{:.3f}'), cell('val_auprc', '{:.3f}'),
                    cell('test_auprc', '{:.3f}'), rng))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='amazon,yelp')
    p.add_argument('--splits', type=int, default=5)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--conditions', type=str, default=','.join(CONDITIONS))
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out', type=str, default=None)
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    for name in args.datasets.split(','):
        graph = gadbench.load_graph(name)
        labels, known = graph.ndata['label'], gadbench.known_label_mask(graph)
        for split in range(args.splits):
            rows = run_split(name, graph, labels, known, split, device, args.epochs, args.conditions.split(','))
            if args.out:
                os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                with open(args.out, 'a') as f:
                    for r in rows:
                        f.write(json.dumps(r) + '\n')
    if args.out:
        summarize(args.out)


if __name__ == '__main__':
    main()
