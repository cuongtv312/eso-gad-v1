"""The signed operator as a regularizer of BWGNN (theory and predictions: z2/signed_regularizer.md).

The prediction model is BWGNN throughout: the test scores of the regularized rows are computed with the unsigned
operator. The heterophily scores q (warm-up + label propagation, XOR rule; lp_warmup.py) only enter the training loss.

Rows per split (same seed, same initial weights, GADBench semi-supervised protocol):
    BWGNN                              reference
    warm-up + LP, learned eta          the signed operator used as the operator (the earlier best variant)
    uniform shrink                     every edge weight 1 - mean(q): the operator of the regularized rows "on average"
    DropEdge                           each undirected edge dropped with probability mean(q) per epoch; full graph at test
    random eta, LP scores              PRIMARY: one eta ~ U(0, 1) per epoch, W = 1 - 2 eta q; unsigned at test
    random eta, permuted scores        control: the same scores given to other nodes
    consistency (lambda 1 / 10)        loss = (CE_unsigned + CE_view) / 2 + lambda * symmetric KL(unsigned, view) over ALL
        LP scores | permuted | DropEdge  nodes; the view is the signed operator at a random eta, or a DropEdge graph

Diagnostics of the selected model (all with the unsigned operator): cross-entropy on the training and validation nodes
(the gap), sharpness (rise of the training cross-entropy under multiplicative Gaussian weight noise, sigma = 0.5),
and the sensitivity the theory says is penalized: the mean squared change of the anomaly probability on the test nodes
when the operator moves to the signed one (eta = 1, LP scores) and to a DropEdge graph.

    python run_signed_regularizer.py --check theory                                            # CPU
    python run_signed_regularizer.py --datasets synthetic --splits 0-1 --out_dir /tmp/sr       # check
    python run_signed_regularizer.py --datasets questions,tolokers --rerun 0 --out_dir ../../output/z2/signed_regularizer
    python run_signed_regularizer.py --summarize ../../output/z2/signed_regularizer
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

import gadbench
import lp_warmup as lp
import main_gadbench as mg
from ec_sbwgnn import EC_SBWGNN
from edge_calibration import cross_fitted_node_posterior, stratified_fold_assignment
from run_esogad_c import _paired, load
from run_lp_warmup import ALPHAS, STEPS

LAMBDAS = (1.0, 10.0)
METHODS = ('BWGNN', 'warm-up + LP, learned η', 'uniform shrink', 'DropEdge', 'random η, LP scores', 'random η, permuted scores') + tuple(
    'consistency λ = {:g}, {}'.format(l, v) for l in LAMBDAS for v in ('LP scores', 'permuted scores', 'DropEdge view'))
PRIMARY = 'random η, LP scores'


def _sym_kl(a, b):
    la, lb = F.log_softmax(a, 1), F.log_softmax(b, 1)
    return 0.5 * ((la.exp() * (la - lb)).sum(1) + (lb.exp() * (lb - la)).sum(1)).mean()


def train(graph, labels, masks, cfg, device, view=None, eval_view=None, consistency=0.0):
    """GADBench's loop of main_gadbench.train_node_model with a training view.
    view(epoch) -> (eta, q) of the training forward (None: the unsigned operator). eval_view = (eta, q) of every
    evaluation (None: unsigned). consistency > 0: the loss is (CE_unsigned + CE_view) / 2 + consistency * symmetric KL
    over all nodes. Returns (result, model at the selected epoch)."""
    train_mask, val_mask, test_mask = (m.to(device) for m in masks)
    feat = graph.ndata['feature']
    zeros = torch.zeros(graph.num_edges(), device=device)
    model = EC_SBWGNN(feat.shape[1], cfg.hid_dim, 2, graph, zeros, d=cfg.order, eta_init=0.0, learn_eta=False, eta_max=cfg.eta_max,
                      variant=cfg.variant, tau=cfg.tau, gate_mode=cfg.gate_mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    y_train = labels[train_mask]
    ce_weight = torch.tensor([1., (1 - y_train).sum().item() / max(y_train.sum().item(), 1)], device=device)
    y_val, y_test = labels[val_mask].cpu().numpy(), labels[test_mask].cpu().numpy()
    forward = lambda v: model(feat) if v is None else model(feat, eta=v[0], q=v[1])
    best, best_state, patience_count = {'val': {'AUPRC': -1.0}}, None, 0
    for epoch in range(cfg.epochs):
        model.train()
        v = None if view is None else view(epoch)
        if consistency > 0:
            plain, other = forward(None), forward(v)
            loss = 0.5 * (F.cross_entropy(plain[train_mask], y_train, weight=ce_weight) + F.cross_entropy(other[train_mask], y_train, weight=ce_weight)) \
                + consistency * _sym_kl(plain, other)
        else:
            loss = F.cross_entropy(forward(v)[train_mask], y_train, weight=ce_weight)
        loss = loss + cfg.lambda_g * model.gate_kl_regularizer()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            probs = forward(eval_view).softmax(1)[:, 1]
        val = gadbench.evaluate(y_val, probs[val_mask])
        if val['AUPRC'] > best['val']['AUPRC']:
            patience_count = 0
            best = {'val': val, 'test': gadbench.evaluate(y_test, probs[test_mask]), 'epoch': epoch}
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            patience_count += 1
            if patience_count > cfg.patience:
                break
    model.load_state_dict(best_state)
    return best, model


@torch.no_grad()
def diagnose(model, labels, masks, q_lp, drop_views, gen, device, sigma=0.5, draws=10):
    """Properties of a trained model, all under the UNSIGNED operator."""
    model.eval()
    feat = model.g.ndata['feature']
    train_mask, val_mask, test_mask = (m.to(device) for m in masks)
    logits = model(feat, eta=0.0)
    ce = lambda lg, mask: float(F.cross_entropy(lg[mask], labels[mask]))
    out = {'ce_train': ce(logits, train_mask), 'ce_val': ce(logits, val_mask)}
    p0 = logits.softmax(1)[:, 1]
    out['sens_signed'] = float(((model(feat, eta=1.0, q=q_lp).softmax(1)[:, 1] - p0)[test_mask] ** 2).mean())
    out['sens_dropedge'] = float(np.mean([float(((model(feat, eta=1.0, q=v).softmax(1)[:, 1] - p0)[test_mask] ** 2).mean()) for v in drop_views]))
    state = {k: t.clone() for k, t in model.state_dict().items()}
    rises = []
    for _ in range(draws):
        for name, p in model.named_parameters():
            p.mul_(1.0 + sigma * torch.randn(p.shape, generator=gen).to(device))
        rises.append(ce(model(feat, eta=0.0), train_mask) - out['ce_train'])
        model.load_state_dict(state)
    out['sharpness'] = float(np.mean(rises))
    return out


def lp_scores(graph, graph_dev, labels, labels_dev, masks, cfg, seed, device):
    """Warm-up + LP beliefs (alpha by validation AUPRC, recalibrated) and their XOR scores."""
    train_mask, val_mask = masks[0].cpu(), masks[1].cpu()
    k = cfg.edge_folds
    fold_of = stratified_fold_assignment(labels.cpu(), train_mask, k, seed)
    gadbench.set_seed(seed)
    pi_folds, _ = cross_fitted_node_posterior(graph.ndata['feature'], labels, train_mask, fold_of, k, device=device)
    y_val, best = labels[val_mask].numpy(), None
    for alpha in ALPHAS:
        _, a = lp.cross_fitted_beliefs(graph_dev, labels_dev, train_mask, fold_of, k, alpha, STEPS, warm_folds=pi_folds, device=device)
        a, _ = lp.platt(a, labels_dev, train_mask)
        val = float(average_precision_score(y_val, a.cpu()[val_mask].numpy()))
        if best is None or val > best[0] + 1e-12:
            best = (val, alpha, a)
    return best[2], lp.xor_scores(graph_dev, best[2])


def run_split(name, graph, labels, known, split, device, cache):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split)
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    cfg = mg.default_config(fix_eta=True, eta_init=0.0)
    learned = mg.default_config(learn_eta=True)
    src, dst = graph_dev.edges()
    loop = src == dst
    if 'pair' not in cache:
        cache['pair'] = mg.undirected_pair_index(graph).to(device)
    pair = cache['pair']
    num_pairs = int(pair.max()) + 1
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    belief, q_lp = lp_scores(graph, graph_dev, labels, labels_dev, masks, learned, seed, device)
    gen = torch.Generator().manual_seed(seed + 21)
    q_perm = lp.xor_scores(graph_dev, belief[torch.randperm(belief.numel(), generator=gen).to(device)])
    rate = float(q_lp[~loop].mean())
    rec = {'dataset': name, 'split': split, 'methods': {}, 'mean_q': rate, 'phase1_time_s': time.time() - t0}

    def dropedge_scores():                                        # W = 0 on a dropped pair (q = 1/2 at eta = 1), 1 elsewhere
        drop = (torch.rand(num_pairs, generator=gen) < rate).to(device)[pair] & ~loop
        return 0.5 * drop.float()

    eval_drops = [dropedge_scores() for _ in range(5)]
    random_eta = lambda scores: (lambda epoch: (float(torch.rand(1, generator=gen)), scores))
    plans = {'BWGNN': {},
             'uniform shrink': dict(view=lambda epoch: (0.5, torch.where(loop, torch.zeros_like(q_lp), torch.full_like(q_lp, rate))),
                                    eval_view=(0.5, torch.where(loop, torch.zeros_like(q_lp), torch.full_like(q_lp, rate)))),
             'DropEdge': dict(view=lambda epoch: (1.0, dropedge_scores())),
             'random η, LP scores': dict(view=random_eta(q_lp)),
             'random η, permuted scores': dict(view=random_eta(q_perm))}
    for lam in LAMBDAS:
        plans['consistency λ = {:g}, LP scores'.format(lam)] = dict(view=random_eta(q_lp), consistency=lam)
        plans['consistency λ = {:g}, permuted scores'.format(lam)] = dict(view=random_eta(q_perm), consistency=lam)
        plans['consistency λ = {:g}, DropEdge view'.format(lam)] = dict(view=lambda epoch: (1.0, dropedge_scores()), consistency=lam)

    m = rec['methods']
    for key in METHODS:
        gadbench.set_seed(seed)
        t0 = time.time()
        if key == 'warm-up + LP, learned η':
            r, model = mg.train_node_model(graph_dev, labels_dev, masks, q_lp, learned, device, return_model=True)
            m[key] = {'test': r['test'], 'val': r['val'], 'epoch': r['epoch'], 'time_s': time.time() - t0}
        else:
            r, model = train(graph_dev, labels_dev, masks, cfg, device, **plans[key])
            m[key] = dict(r, time_s=time.time() - t0)
        m[key]['diag'] = diagnose(model, labels_dev, masks, q_lp, eval_drops, torch.Generator().manual_seed(seed + 22), device)
        del model
    gadbench.set_seed(seed)
    ref = mg.train_node_model(graph_dev, labels_dev, masks, torch.zeros_like(q_lp), cfg, device)
    rec['bwgnn_matches_main_gadbench'] = abs(ref['test']['AUPRC'] - m['BWGNN']['test']['AUPRC'])
    rec['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    g = lambda key: m[key]['test']['AUPRC']
    print('{} split {}: AUPRC BWGNN {:.4f} (differs from main_gadbench by {:.1e}) | learned η {:.4f} | shrink {:.4f} | DropEdge {:.4f} | random η {:.4f} (permuted {:.4f}) | '
          'consistency λ=1 {:.4f} / {:.4f} / {:.4f} | λ=10 {:.4f} / {:.4f} / {:.4f} | mean q {:.3f}'.format(
              name, split, g('BWGNN'), rec['bwgnn_matches_main_gadbench'], g('warm-up + LP, learned η'), g('uniform shrink'), g('DropEdge'), g(PRIMARY),
              g('random η, permuted scores'), *[g('consistency λ = {:g}, {}'.format(l, v)) for l in LAMBDAS for v in ('LP scores', 'permuted scores', 'DropEdge view')], rate), flush=True)
    return rec


def summarize(out_dir):
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# The signed operator as a regularizer of BWGNN', '',
             'GADBench semi-supervised protocol, shipped splits; runs repeated as separate processes and averaged per split before the paired Wilcoxon test. '
             'Every regularized row is scored with the unsigned operator; "uniform shrink" and "warm-up + LP, learned η" are scored with their own operator. '
             'Primary comparison, fixed before the run: "{}" against BWGNN and against its three controls.'.format(PRIMARY), '']
    for fname in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        allr = [json.loads(l) for l in open(os.path.join(out_dir, fname))]
        by = {(r['split'], r.get('rerun', 0)): r for r in allr}
        splits, reruns = sorted({r['split'] for r in allr}), sorted({r.get('rerun', 0) for r in allr})
        reruns = [p for p in reruns if all((s, p) in by for s in splits)] or reruns
        splits = [s for s in splits if all((s, p) in by for p in reruns)]
        per = lambda f: np.array([np.mean([f(by[(s, p)]) for p in reruns]) for s in splits], float)
        spread = lambda f: (lambda v: max(v) - min(v))([np.mean([f(by[(s, p)]) for s in splits]) for p in reruns])
        ms = lambda v, s=100.0, d=2: '{:.{d}f} ± {:.{d}f}'.format(s * np.nanmean(v), s * np.nanstd(v), d=d)
        metric = lambda key, name: per(lambda r: r['methods'][key]['test'][name])
        lines += ['## {} ({} splits, {} reruns; mean score q {:.3f}; BWGNN of this loop differs from main_gadbench by at most {:.1e})'.format(
            allr[0]['dataset'], len(splits), len(reruns), np.mean([r['mean_q'] for r in allr]), max(r['bwgnn_matches_main_gadbench'] for r in allr)), '',
            '| Method | AUROC | AUPRC | Δ AUROC vs BWGNN (wins / losses, p) | Δ AUPRC vs BWGNN (wins / losses, p) | selected epoch | CE train | CE val − CE train | sharpness | '
            'sensitivity to the signed operator | sensitivity to DropEdge | range of the mean AUPRC over reruns |', '| --- |' + ' --- |' * 11]
        for key in METHODS:
            d = lambda f: per(lambda r: r['methods'][key]['diag'][f])
            cell = lambda name: '' if key == 'BWGNN' else '{:+.2f} ({} / {}, {:.3f})'.format(*_paired(metric('BWGNN', name), metric(key, name)))
            lines.append('| {} | {} | {} | {} | {} | {:.1f} | {:.3f} | {:.3f} | {:.3f} | {:.2e} | {:.2e} | {:.2f} |'.format(
                key, ms(metric(key, 'AUROC')), ms(metric(key, 'AUPRC')), cell('AUROC'), cell('AUPRC'), per(lambda r: r['methods'][key]['epoch']).mean(),
                d('ce_train').mean(), (d('ce_val') - d('ce_train')).mean(), d('sharpness').mean(), d('sens_signed').mean(), d('sens_dropedge').mean(),
                100 * spread(lambda r: r['methods'][key]['test']['AUPRC'])))
        lines += ['', 'Content of the scores (AUPRC, paired over the splits):']
        for a, b in ((PRIMARY, 'random η, permuted scores'), (PRIMARY, 'DropEdge'), (PRIMARY, 'uniform shrink'), (PRIMARY, 'warm-up + LP, learned η')) + tuple(
                ('consistency λ = {:g}, LP scores'.format(l), 'consistency λ = {:g}, {}'.format(l, v)) for l in LAMBDAS for v in ('permuted scores', 'DropEdge view')):
            lines.append('- {} minus {}: {:+.2f} ({} / {}, p = {:.3f})'.format(a, b, *_paired(metric(b, 'AUPRC'), metric(a, 'AUPRC'))))
        lines += ['', 'Time per split: Phase 1 {:.1f} s, all twelve rows {:.1f} s. Peak {:.1f} GB.'.format(
            np.mean([r['phase1_time_s'] for r in allr]), np.mean([sum(v['time_s'] for v in r['methods'].values()) for r in allr]), max(r['peak_gpu_gb'] for r in allr)), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def theory_check():
    """CPU checks of the statements R1-R7 of z2/signed_regularizer.md."""
    from scipy.stats import norm
    ok = []

    def check(label, passed, detail):
        ok.append(bool(passed))
        print('[{}] {}: {}'.format('ok' if passed else 'FAIL', label, detail))

    rng = np.random.default_rng(0)
    n = 300
    A = np.triu(rng.random((n, n)) < 0.06, 1)
    A = (A | A.T).astype(float)
    np.fill_diagonal(A, 1.0)                                      # one self-loop per node
    Q = np.triu(rng.random((n, n)), 1)
    Q = (Q + Q.T) * (A > 0)
    np.fill_diagonal(Q, 0.0)                                      # scores in [0, 1], self-loops 0
    g = rng.normal(size=n)

    def P_of(eta):
        W = A * (1.0 - 2.0 * eta * Q)
        return W / np.abs(W).sum(1, keepdims=True)

    def S_of(eta):
        W = A * (1.0 - 2.0 * eta * Q)
        d = np.abs(W).sum(1)
        return W / np.sqrt(np.outer(d, d))

    P0, S0 = P_of(0.0), S_of(0.0)
    rho = (P0 * Q).sum(1)
    cov = (P0 * Q * g).sum(1) - rho * (P0 @ g)                    # covariance over the closed neighbourhood

    # R1: derivative of the two normalized operators
    h = 1e-6
    dP = (P_of(h) - P_of(-h)) / (2 * h)
    dS = (S_of(h) - S_of(-h)) / (2 * h)
    G = rho[:, None] + rho[None, :] - 2.0 * Q
    e1 = np.abs(dP - 2.0 * P0 * (rho[:, None] - Q)).max()
    e2 = np.abs(dS - S0 * G).max()
    check('R1', e1 < 1e-7 and e2 < 1e-7 and np.abs(dP.sum(1)).max() < 1e-7,
          'dP/deta = 2 P o (rho_u - q_uv) to {:.1e}, dS/deta = S o (rho_u + rho_v - 2 q_uv) to {:.1e}, rows of dP sum to {:.1e}'.format(e1, e2, np.abs(dP.sum(1)).max()))

    # R2: exact one-hop identity for every eta in the non-negative regime, and the form with signs
    errs = [np.abs((P_of(eta) @ g - P0 @ g) + 2.0 * eta * cov / (1.0 - 2.0 * eta * rho)).max() for eta in (0.1, 0.3, 0.5)]
    eta = 1.0
    signed = ((P0 * g).sum(1) - 2.0 * eta * (P0 * Q * g).sum(1)) / (P0 * np.abs(1.0 - 2.0 * eta * Q)).sum(1)
    check('R2', max(errs) < 1e-12 and np.abs(P_of(eta) @ g - signed).max() < 1e-12,
          '(P(eta) g - P g)_u = -2 eta Cov_u(q, g) / (1 - 2 eta rho_u) at eta = 0.1, 0.3, 0.5 to {:.1e}; the signed form at eta = 1 to {:.1e}'.format(
              max(errs), np.abs(P_of(eta) @ g - signed).max()))

    # R3: the consistency loss is the Fisher-metric penalty; one-hop logistic model z = beta * (P(eta) g)
    beta, small = 1.7, 0.02
    z0, z1 = beta * (P0 @ g), beta * (P_of(small) @ g)
    p0, p1 = 1 / (1 + np.exp(-z0)), 1 / (1 + np.exp(-z1))
    kl = p0 * np.log(p0 / p1) + (1 - p0) * np.log((1 - p0) / (1 - p1))
    quad = 0.5 * p0 * (1 - p0) * (2.0 * small * beta * cov) ** 2
    ratio = kl.sum() / quad.sum()
    check('R3', abs(ratio - 1.0) < 0.05, 'KL(p(0) || p(eta)) summed over the nodes = {:.4f} x the quadratic form 2 eta^2 beta^2 p(1-p) Cov_u(q, g)^2 at eta = {}'.format(ratio, small))

    # R4: targeted against generic. Cauchy-Schwarz per node, and the DropEdge variance of the renormalized mean
    var_q = (P0 * Q ** 2).sum(1) - rho ** 2
    var_g = (P0 * g ** 2).sum(1) - (P0 @ g) ** 2
    cs = bool((cov ** 2 <= var_q * var_g + 1e-12).all())
    p_drop, u = 0.3, int(np.argmax((A > 0).sum(1)))
    nb = np.where(A[u] > 0)[0]
    nb = nb[nb != u]
    draws = []
    for _ in range(40000):
        keep = rng.random(nb.size) > p_drop
        draws.append((g[u] + g[nb][keep].sum()) / (1 + keep.sum()))
    d_u = nb.size + 1
    predicted = p_drop / (1 - p_drop) * var_g[u] / d_u
    check('R4', cs and 0.7 < np.var(draws) / predicted < 1.3,
          'Cov_u(q, g)^2 <= Var_u(q) Var_u(g) at every node: {}; DropEdge at rate {}: variance of the renormalized mean at a node of degree {} is {:.2f} x p/(1-p) Var_u(g)/d_u'.format(
              cs, p_drop, d_u, np.var(draws) / predicted))

    # R5: with XOR scores from node beliefs the covariance is b_u Cov_u(a, g) plus an ego term
    a = rng.random(n) * 0.8
    b = 1.0 - 2.0 * a
    Qx = (a[:, None] + a[None, :] - 2.0 * np.outer(a, a)) * (A > 0)
    np.fill_diagonal(Qx, 0.0)
    rho_x = (P0 * Qx).sum(1)
    cov_x = (P0 * Qx * g).sum(1) - rho_x * (P0 @ g)
    cov_a = (P0 * a[None, :] * g[None, :]).sum(1) - (P0 @ a) * (P0 @ g)
    xor_self = 2.0 * a * (1.0 - a)                                # the XOR value the self-loop would have
    ego = np.diag(P0) * xor_self * (P0 @ g - g)
    e5 = np.abs(cov_x - (b * cov_a + ego)).max()
    check('R5', e5 < 1e-12, 'Cov_u(q, g) = (1 - 2 a_u) Cov_u(a, g) + P_uu 2 a_u (1 - a_u) ((P g)_u - g_u) to {:.1e}'.format(e5))

    # R6: what the neighbourhood is worth in a Gaussian block model: error with the ego feature, and with the neighbourhood mean added
    worst = 0.0
    rows = []
    for r, d in ((0.05, 50), (0.3, 50), (0.05, 800), (0.8, 50)):
        m_sig, N = 1.0, 200000
        y = rng.choice([-1.0, 1.0], N)
        ego = m_sig * y + rng.normal(size=N)
        same = rng.binomial(d, (1 + r) / 2, N)
        nb_mean = (m_sig * y * (2 * same - d) + np.sqrt(d) * rng.normal(size=N)) / d
        gain = r ** 2 * d / (1 + m_sig ** 2 * (1 - r ** 2))
        w_nb = r * m_sig / ((1 + m_sig ** 2 * (1 - r ** 2)) / d)   # LDA weights: mean difference over variance
        err_both = float(np.mean(np.sign(m_sig * ego + w_nb * nb_mean) != y))
        err_ego = float(np.mean(np.sign(ego) != y))
        pred_ego, pred_both = norm.cdf(-m_sig), norm.cdf(-m_sig * np.sqrt(1 + gain))
        worst = max(worst, abs(err_ego - pred_ego), abs(err_both - pred_both))
        rows.append('r = {}, d = {} (r sqrt(d) = {:.2f}): {:.3f} -> {:.3f} (formula {:.3f} -> {:.3f})'.format(r, d, r * np.sqrt(d), err_ego, err_both, pred_ego, pred_both))
    check('R6', worst < 0.01, 'error with the ego feature -> with the neighbourhood mean added; ' + '; '.join(rows))

    # R7: a balanced signature has smallest eigenvalue 0 (no contraction), an unbalanced one has it positive
    s = rng.choice([-1.0, 1.0], n)
    comp = A > 0
    Wb = A * np.outer(s, s)
    flip = np.triu(rng.random((n, n)) < 0.2, 1)
    Wu = Wb * np.where(flip | flip.T, -1.0, 1.0)
    lam = lambda W: float(np.linalg.eigvalsh(np.eye(n) - W / np.sqrt(np.outer(np.abs(W).sum(1), np.abs(W).sum(1))))[0])
    lb, lu = lam(Wb), lam(Wu)
    check('R7', abs(lb) < 1e-10 and lu > 1e-3 and comp.any(), 'smallest eigenvalue of L_W: balanced signature {:.1e}, 20% of the edges flipped {:.3f}'.format(lb, lu))
    print('\n{} of {} checks pass'.format(sum(ok), len(ok)))
    assert all(ok)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='questions,tolokers')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--rerun', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/signed_regularizer')
    p.add_argument('--summarize', type=str, default=None)
    p.add_argument('--check', type=str, default=None, choices=('theory',))
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    if args.check == 'theory':
        return theory_check()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.datasets.split(','):
        graph, known = load(name)
        labels = graph.ndata['label']
        cache = {}
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {(r['split'], r.get('rerun', 0)) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        t0 = time.time()
        for split in mg.parse_trials(args.splits):
            if (split, args.rerun) in done:
                continue
            rec = run_split(name, graph, labels, known, split, device, cache)
            rec['rerun'] = args.rerun
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        print('{} rerun {}: {:.1f} min'.format(name, args.rerun, (time.time() - t0) / 60), flush=True)
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
