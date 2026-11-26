"""The Z2-synchronization statements (z2/z2_theory.md) on a real graph. Written for Amazon.

All sign patterns below are built from the TRUE labels (with controlled errors), so every number is an ORACLE-ONLY
diagnostic of the operator; none is a semi-supervised result. The one exception is `posterior XOR`, which uses the
cross-fitted node posterior of the training labels only.

Part `spectral` (dense algebra on the GPU, no training). On the largest connected component of the subgraph of the
nodes with a known label:
    Z1  gauge identity, kernel, spectrum; lambda_2 of the unsigned operator
    Z2  soft product signature from a real node posterior: L_b = T L_|b| T
    Z3  independent flips of rate eps: degrees unchanged, ||L - E L|| against the heuristic and the Bernstein bound
    Z4  smallest eigenvalue against 2 eps; alignment of its eigenvector with D^1/2 ybar; the Davis-Kahan bound;
        AUROC of that eigenvector as an anomaly score (oriented without labels: the majority is normal)
    Z5  node-driven errors of rate eps: kernel = D^1/2 belief, alignment in closed form, AUROC

Part `trained` (GADBench protocol, shipped splits, one seed per split, Beta order 2). Phase 2 at eta = 1 with
    true signs; independent flips; node-driven errors;
    posterior XOR (signs from the cross-fitted node posterior) and its magnitude-only graph |b_u| |b_v| (Z2: the two
    carry the same information)
against eta = 0, and against eta = 0 with the node belief / posterior as one extra input feature (Z5: a node-driven
signature gives the model the belief and nothing else). Edges with an endpoint without a label stay unsigned.

    python z2_real_check.py --dataset amazon --part spectral --out_dir ../../output/z2/amazon     # 5 min
    python z2_real_check.py --dataset amazon --part trained  --out_dir ../../output/z2/amazon     # 15 min, resumes
    python z2_real_check.py --summarize ../../output/z2/amazon
"""
import argparse
import json
import math
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score, roc_auc_score

import gadbench
import main_gadbench as mg

FLIP_EPS = (0.1, 0.2, 0.3, 0.4, 0.45)
NODE_EPS = (0.05, 0.1, 0.2, 0.3, 0.4)


# --------------------------------------------------------------------------
# Spectral part
# --------------------------------------------------------------------------

def laplacian(w):
    d = w.abs().sum(1)
    s = d.pow(-0.5)
    return torch.eye(w.shape[0], dtype=w.dtype, device=w.device) - s.unsqueeze(1) * w * s.unsqueeze(0), d


def spectral(name, graph, known, device, out_dir, seed=0):
    t_start = time.time()
    src, dst = graph.edges()
    labels = graph.ndata['label']
    keep = known[src] & known[dst] & (src != dst)
    n_all = graph.num_nodes()
    adj = sp.coo_matrix((np.ones(int(keep.sum())), (src[keep].numpy(), dst[keep].numpy())), shape=(n_all, n_all)).tocsr()
    adj = adj.maximum(adj.T)
    num, comp = connected_components(adj, directed=False)
    sizes = np.bincount(comp[known.numpy()], minlength=num)
    nodes = torch.tensor(np.where((comp == sizes.argmax()) & known.numpy())[0])
    n = nodes.numel()
    a = torch.tensor(adj[nodes.numpy()][:, nodes.numpy()].toarray(), dtype=torch.double, device=device)
    a = (a > 0).double()
    y = labels[nodes].double().to(device)
    ybar = 2 * y - 1
    eye = torch.eye(n, dtype=torch.double, device=device)
    out = {'dataset': name, 'nodes_known': int(known.sum()), 'component_nodes': n, 'components_of_known_subgraph': int((sizes > 0).sum()),
           'anomaly_rate': float(y.mean()), 'checks': [], 'flips': [], 'node': []}

    def check(label, ok, detail):
        out['checks'].append({'name': label, 'pass': bool(ok), 'detail': detail})
        print('[{}] {}: {}'.format('ok' if ok else 'FAIL', label, detail), flush=True)

    L, d = laplacian(a + eye)
    out.update({'mean_degree': float(d.mean()) - 1, 'median_degree': float(d.median()) - 1, 'd_min': float(d.min()) - 1})
    v_max = float(((a / d.unsqueeze(0)).sum(1) / d).max())                      # max_u sum_v A_uv / (d_u d_v)
    out['variance_proxy'] = v_max
    ev = torch.linalg.eigvalsh(L)
    lam2 = float(ev[1])
    out.update({'lambda_2': lam2, 'lambda_max': float(ev[-1]), 'zero_modes': int((ev < 1e-9).sum())})
    out['unsigned_modes_below'] = {str(t): int((ev < t).sum()) for t in (0.2, 0.4, 0.5, 0.6, 0.8, 0.9)}
    print('{}: {} nodes with a label, largest component {} ({} components); mean degree {:.1f}, median {:.0f}, minimum {:.0f}; '
          'lambda_2 = {:.4f}, lambda_max = {:.4f}'.format(name, out['nodes_known'], n, out['components_of_known_subgraph'], out['mean_degree'],
                                                           out['median_degree'], out['d_min'], lam2, out['lambda_max']), flush=True)

    # Z1
    L_true, _ = laplacian(a * torch.outer(ybar, ybar) + eye)
    res = float((L_true - ybar.unsqueeze(1) * L * ybar.unsqueeze(0)).abs().max())
    check('Z1 gauge identity L_sigma = S L S', res < 1e-9, 'max entry difference {:.1e}'.format(res))
    target = d.sqrt() * ybar
    res = float((L_true @ target).norm() / target.norm())
    check('Z1 D^1/2 ybar in the kernel', res < 1e-9, 'relative residual {:.1e}'.format(res))
    res = float((torch.linalg.eigvalsh(L_true) - ev).abs().max())
    check('Z1 spectrum of the oracle operator = spectrum of the unsigned one', res < 1e-8, 'max eigenvalue difference {:.1e}'.format(res))

    # Z2 with a real node posterior (cross-fitted on the training labels of split 0)
    masks = gadbench.split_masks(graph, 0)
    gadbench.set_seed(gadbench.trial_seed(0))
    _, _, extras = mg.calibrate(graph, labels.cpu(), masks[0].cpu(), mg.default_config(q_mode='product'), gadbench.trial_seed(0), device, known)
    post = extras['pi_oof'][nodes].double().to(device).clamp(1e-6, 1 - 1e-6)
    b = 1 - 2 * post
    L_b, _ = laplacian(a * torch.outer(b, b) + eye)
    L_abs, _ = laplacian(a * torch.outer(b.abs(), b.abs()) + eye)
    sign = torch.sign(b)
    res = float((L_b - sign.unsqueeze(1) * L_abs * sign.unsqueeze(0)).abs().max())
    check('Z2 posterior XOR operator = T L_|b| T', res < 1e-9, 'max entry difference {:.1e}; {:.1%} of the nodes have a posterior above 1/2'.format(res, float((post > 0.5).float().mean())))
    out['posterior_auroc'] = float(roc_auc_score(y.cpu().numpy(), post.cpu().numpy()))
    del L_b, L_abs

    # Z3, Z4: independent flips
    gen = torch.Generator().manual_seed(seed)
    d_min, delta = float(d.min()), 0.01
    ok_deg, ok_bern, ok_weyl, ok_dk = True, True, True, True
    for eps in FLIP_EPS:
        flip = torch.triu((torch.rand(n, n, generator=gen) < eps), 1).to(device)
        flip = (flip | flip.T).double()
        L_e, d_e = laplacian(a * torch.outer(ybar, ybar) * (1 - 2 * flip) + eye)
        del flip
        ok_deg &= bool(torch.equal(d_e, d))
        expected = (1 - 2 * eps) * L_true + 2 * eps * (eye - torch.diag(1 / d))
        dev_ev = torch.linalg.eigvalsh(L_e - expected)
        dn = float(dev_ev.abs().max())
        del expected
        vals, vecs = torch.linalg.eigh(L_e)
        del L_e
        v0 = vecs[:, 0]
        align = float((v0 @ target) ** 2 / (target @ target))
        log = math.log(2 * n / delta)
        bern = math.sqrt(8 * eps * (1 - eps) * log / d_min) + 4 * log / (3 * d_min)
        pert, gap = dn + 2 * eps / d_min, (1 - 2 * eps) * lam2
        sin, dk = math.sqrt(max(1 - align, 0.0)), 2 * pert / gap
        ok_bern &= dn <= bern
        ok_weyl &= abs(float(vals[0]) - 2 * eps) <= pert + 1e-12
        ok_dk &= sin <= dk + 1e-12
        score = (v0 * torch.sign(-v0.sum())).cpu().numpy()
        # where is the label mode when it is not the slowest one? (uses the labels: a diagnostic)
        overlaps = (vecs.T @ target) ** 2 / (target @ target)
        best = int(overlaps.argmax())
        vb = vecs[:, best]
        window = (vals - 2 * eps).abs() <= 0.05
        located = {'best_alignment': float(overlaps[best]), 'best_eigenvalue': float(vals[best]), 'modes_below_best': best,
                   'alignment_within_0.05_of_2eps': float(overlaps[window].sum()), 'modes_in_window': int(window.sum()),
                   'best_auroc': float(roc_auc_score(y.cpu().numpy(), (vb * torch.sign(-vb.sum())).cpu().numpy())),
                   'slowest_participation': float(1.0 / ((v0 ** 4).sum() * n))}          # share of the nodes the slowest mode lives on
        # Z6: the label vector as an approximate eigenvector. Rayleigh quotient and residual against their expectations,
        # and the share of its energy inside a band around the quotient against the Chebyshev bound 1 - (r / a)^2.
        tt = float(target @ target)
        Lt = (vecs * vals.unsqueeze(0)) @ (vecs.T @ target)
        theta = float(target @ Lt) / tt
        resid = float((Lt - theta * target).norm()) / math.sqrt(tt)
        theta_pred = 2 * eps * (1 - n / float(d.sum()))
        resid_pred = math.sqrt((4 * eps * (1 - eps) * float((1 - 1 / d).sum())
                                + 4 * eps ** 2 * float((d * (1 / d - n / d.sum()) ** 2).sum())) / float(d.sum()))
        located.update({'rayleigh': theta, 'rayleigh_predicted': theta_pred, 'residual': resid, 'residual_predicted': resid_pred})
        for band in (0.05, 0.1):
            located['energy_within_{:g}'.format(band)] = float(overlaps[(vals - theta).abs() <= band].sum())
            located['energy_bound_{:g}'.format(band)] = max(1 - (resid / band) ** 2, 0.0)
        row = {'eps': eps, 'edge_accuracy': 1 - eps, 'delta_norm': dn, 'heuristic_mean_degree': 4 * math.sqrt(eps * (1 - eps) / float(d.mean())),
               'heuristic_variance_proxy': 4 * math.sqrt(eps * (1 - eps) * v_max), 'bernstein': bern, 'lambda_min': float(vals[0]),
               'gap_to_next': float(vals[1] - vals[0]), 'population_gap': gap, 'alignment': align, 'sin_theta': sin, 'davis_kahan': dk,
               'auroc': float(roc_auc_score(y.cpu().numpy(), score)), 'auprc': float(average_precision_score(y.cpu().numpy(), score))}
        row.update(located)
        out['flips'].append(row)
        print('  label mode: best alignment {:.4f} at eigenvalue {:.4f} with {} modes below it; slowest mode lives on {:.2%} of the nodes'.format(
            located['best_alignment'], located['best_eigenvalue'], best, located['slowest_participation']), flush=True)
        print('  flips eps {:.2f}: ||Delta|| {:.4f} (heuristic {:.4f} / {:.4f}, Bernstein {:.2f}); lambda_min {:.4f} (2 eps = {:.2f}); '
              'alignment {:.4f}; AUROC {:.4f} AUPRC {:.4f}'.format(eps, dn, row['heuristic_mean_degree'], row['heuristic_variance_proxy'], bern,
                                                                  row['lambda_min'], 2 * eps, align, row['auroc'], row['auprc']), flush=True)
        del vecs
    check('Z3 the degrees do not depend on the flips', ok_deg, '{} error rates'.format(len(FLIP_EPS)))
    check('Z3 ||L - E L|| below the Bernstein bound', ok_bern, 'minimum degree {:.0f}: the bound is {:.1f} to {:.1f}'.format(d_min - 1, min(r['bernstein'] for r in out['flips']), max(r['bernstein'] for r in out['flips'])))
    check('Z4 |lambda_min - 2 eps| <= ||Delta|| + 2 eps / d_min', ok_weyl, '{} error rates'.format(len(FLIP_EPS)))
    check('Z4 sin(theta) below the Davis-Kahan bound', ok_dk, ', '.join('eps {:g}: {:.3f} <= {:.3f}'.format(r['eps'], r['sin_theta'], r['davis_kahan']) for r in out['flips']))

    # Z5: node-driven errors
    ok_kernel, ok_align = True, True
    for eps in NODE_EPS:
        wrong = (torch.rand(n, generator=gen) < eps).to(device)
        belief = torch.where(wrong, -ybar, ybar)
        L_n, _ = laplacian(a * torch.outer(belief, belief) + eye)
        vals, vecs = torch.linalg.eigh(L_n)
        del L_n
        v0, kern = vecs[:, 0], d.sqrt() * belief
        ok_kernel &= float(vals[0]) < 1e-8 and float((v0 @ kern) ** 2 / (kern @ kern)) > 1 - 1e-8
        align = float((v0 @ target) ** 2 / (target @ target))
        predicted = float((d * belief * ybar).sum() / d.sum()) ** 2
        ok_align &= abs(align - predicted) < 1e-8
        score = (v0 * torch.sign(-v0.sum())).cpu().numpy()
        edge_acc = float(((torch.outer(belief, belief) == torch.outer(ybar, ybar)) & (a > 0)).sum() / a.sum())
        row = {'eps': eps, 'edge_accuracy': edge_acc, 'alignment': align, 'predicted_alignment': predicted,
               'auroc': float(roc_auc_score(y.cpu().numpy(), score)), 'auprc': float(average_precision_score(y.cpu().numpy(), score))}
        out['node'].append(row)
        print('  node-driven eps {:.2f} (edge accuracy {:.3f}): alignment {:.4f} (closed form {:.4f}); AUROC {:.4f} AUPRC {:.4f}'.format(
            eps, edge_acc, align, predicted, row['auroc'], row['auprc']), flush=True)
        del vecs
    check('Z5 node-driven signs: kernel = D^1/2 belief', ok_kernel, '{} error rates'.format(len(NODE_EPS)))
    check('Z5 alignment = (degree-weighted 1 - 2 error)^2', ok_align, '{} error rates'.format(len(NODE_EPS)))
    out['time_s'] = time.time() - t_start
    out['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    print('{} of {} checks pass; {:.0f} s, peak {:.1f} GB'.format(sum(c['pass'] for c in out['checks']), len(out['checks']), out['time_s'], out['peak_gpu_gb']))
    with open(os.path.join(out_dir, 'spectral.json'), 'w') as f:
        json.dump(out, f, indent=1)


# --------------------------------------------------------------------------
# Trained part
# --------------------------------------------------------------------------

def run_split(name, graph, labels, known, split, device):
    seed = gadbench.trial_seed(split)
    masks = gadbench.split_masks(graph, split)
    graph_dev, labels_dev = graph.to(device), labels.to(device)
    src, dst = graph_dev.edges()
    loop = src == dst
    known_dev = known.to(device)
    valid = known_dev[src] & known_dev[dst] & ~loop
    ybar = (2.0 * labels.float() - 1.0).to(device)
    pair = mg.undirected_pair_index(graph).to(device)
    num = int(pair.max()) + 1
    ones = torch.ones(src.numel(), device=device)
    true_sign = torch.where(valid, ybar[src] * ybar[dst], ones)
    gen = torch.Generator().manual_seed(seed + 77)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    def train(w, eta, extra=None):
        """Phase 2 with W = 1 - 2 eta q, q = (1 - w) / 2, self-loops 1."""
        q = torch.where(loop, torch.zeros_like(w), (1.0 - w) / 2.0)
        cfg = mg.default_config(fix_eta=True, eta_init=float(eta))
        feat = graph_dev.ndata['feature']
        if extra is not None:
            graph_dev.ndata['feature'] = torch.cat([feat, ((extra - extra.mean()) / extra.std().clamp(min=1e-6)).unsqueeze(-1).to(feat.dtype)], 1)
        try:
            gadbench.set_seed(seed)
            r = mg.train_node_model(graph_dev, labels_dev, masks, q, cfg, device)
        finally:
            graph_dev.ndata['feature'] = feat
        return {'AUPRC': r['test']['AUPRC'], 'AUROC': r['test']['AUROC']}

    accuracy = lambda w: float(((w[valid] > 0) == (true_sign[valid] > 0)).float().mean())
    rec = {'dataset': name, 'split': split, 'runs': {}, 'edge_accuracy': {}}
    runs = rec['runs']
    runs['unsigned'] = train(ones, 0.0)
    runs['true signs'] = train(true_sign, 1.0)
    for eps in FLIP_EPS:
        flip = (torch.rand(num, generator=gen) < eps).to(device)[pair] & valid
        w = torch.where(flip, -true_sign, true_sign)
        key = 'flips {:g}'.format(eps)
        rec['edge_accuracy'][key] = accuracy(w)
        runs[key] = train(w, 1.0)
    y_test = labels[masks[2].cpu()].numpy()
    for eps in NODE_EPS:
        wrong = (torch.rand(labels.shape[0], generator=gen) < eps).to(device)
        belief = torch.where(wrong, -ybar, ybar)
        w = torch.where(valid, belief[src] * belief[dst], ones)
        key = 'node-driven {:g}'.format(eps)
        rec['edge_accuracy'][key] = accuracy(w)
        runs[key] = train(w, 1.0)
        feature = torch.where(known_dev, belief, torch.zeros_like(belief))               # +1 = believed anomalous
        runs[key + ' | as a feature, unsigned'] = train(ones, 0.0, feature)
        rec.setdefault('belief_alone', {})[key] = {'AUPRC': float(average_precision_score(y_test, belief[masks[2].to(device)].cpu().numpy())),
                                                   'AUROC': float(roc_auc_score(y_test, belief[masks[2].to(device)].cpu().numpy()))}
    # signs from the cross-fitted node posterior (training labels only): the XOR score, exactly b_u b_v with b = 1 - 2 a
    gadbench.set_seed(seed)
    q_xor, _, extras = mg.calibrate(graph, labels.cpu(), masks[0].cpu(), mg.default_config(q_mode='product'), seed, device, known)
    post = extras['pi_oof'].to(device)
    b = 1.0 - 2.0 * post
    w = torch.where(loop, ones, b[src] * b[dst])
    rec['edge_accuracy']['posterior XOR'] = accuracy(w)
    rec['product_identity_error'] = float((torch.where(loop, ones, 1.0 - 2.0 * q_xor) - w).abs().max())
    runs['posterior XOR'] = train(w, 1.0)
    runs['posterior XOR, magnitude only'] = train(torch.where(loop, ones, (b[src] * b[dst]).abs()), 1.0)
    runs['posterior as a feature, unsigned'] = train(ones, 0.0, post)
    rec['posterior_alone'] = {'AUPRC': float(average_precision_score(y_test, post[masks[2].to(device)].cpu().numpy())),
                              'AUROC': float(roc_auc_score(y_test, post[masks[2].to(device)].cpu().numpy()))}
    rec['time_s'] = time.time() - t0
    rec['peak_gpu_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0
    print('{} split {}: AUPRC unsigned {:.4f} | true {:.4f} | flips '.format(name, split, runs['unsigned']['AUPRC'], runs['true signs']['AUPRC']) +
          ' '.join('{:g}: {:.4f}'.format(e, runs['flips {:g}'.format(e)]['AUPRC']) for e in FLIP_EPS) + ' | node-driven ' +
          ' '.join('{:g}: {:.4f}'.format(e, runs['node-driven {:g}'.format(e)]['AUPRC']) for e in NODE_EPS) +
          ' | posterior XOR {:.4f} | {:.0f}s'.format(runs['posterior XOR']['AUPRC'], rec['time_s']), flush=True)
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
    import warnings
    warnings.simplefilter('ignore')
    lines = ['# Z2 statements on a real graph', '', 'Sign patterns are built from the true labels with controlled errors: oracle-only diagnostics of the operator, not semi-supervised results (except `posterior XOR`).', '']
    path = os.path.join(out_dir, 'spectral.json')
    if os.path.exists(path):
        s = json.load(open(path))
        lines += ['## Spectral part: {}'.format(s['dataset']), '',
                  '{} nodes with a label, largest connected component {} ({} components), anomaly rate {:.3f}. Mean degree {:.1f}, median {:.0f}, minimum {:.0f}. '
                  'λ₂ = {:.4f}, λ_max = {:.4f}. Cross-fitted node posterior of split 0: AUROC {:.3f}.'.format(
                      s['nodes_known'], s['component_nodes'], s['components_of_known_subgraph'], s['anomaly_rate'], s['mean_degree'], s['median_degree'],
                      s['d_min'], s['lambda_2'], s['lambda_max'], s['posterior_auroc']), '',
                  'Checks: {} of {} pass.'.format(sum(c['pass'] for c in s['checks']), len(s['checks'])), '']
        lines += ['- [{}] {}: {}'.format('ok' if c['pass'] else 'FAIL', c['name'], c['detail']) for c in s['checks']]
        lines += ['', 'Independent flips (one draw per rate). The slowest mode is scored against the labels of all nodes of the component.', '',
                  '| ε | edge accuracy | ‖Δ‖ | heuristic, mean degree | heuristic, variance proxy | Bernstein | λ_min (2ε) | gap to the next mode (population) | alignment | sin θ ≤ Davis–Kahan | AUROC | AUPRC |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in s['flips']:
            lines.append('| {:g} | {:.2f} | {:.4f} | {:.4f} | {:.4f} | {:.2f} | {:.4f} ({:.2f}) | {:.4f} ({:.4f}) | {:.4f} | {:.3f} ≤ {:.3f} | {:.4f} | {:.4f} |'.format(
                r['eps'], r['edge_accuracy'], r['delta_norm'], r['heuristic_mean_degree'], r['heuristic_variance_proxy'], r['bernstein'], r['lambda_min'], 2 * r['eps'],
                r['gap_to_next'], r['population_gap'], r['alignment'], r['sin_theta'], r['davis_kahan'], r['auroc'], r['auprc']))
        if 'best_alignment' in s['flips'][0]:
            lines += ['', 'Where the label mode is (found with the labels). The unsigned operator has ' +
                      ', '.join('{} eigenvalues below {}'.format(v, k) for k, v in s['unsigned_modes_below'].items()) + '.', '',
                      '| ε | 2ε | eigenvalue of the best-aligned mode | its alignment | modes below it | alignment within ±0.05 of 2ε (modes) | AUROC of the best-aligned mode | share of nodes carrying the slowest mode |',
                      '| --- | --- | --- | --- | --- | --- | --- | --- |']
            for r in s['flips']:
                lines.append('| {:g} | {:.2f} | {:.4f} | {:.4f} | {} | {:.4f} ({}) | {:.4f} | {:.2%} |'.format(
                    r['eps'], 2 * r['eps'], r['best_eigenvalue'], r['best_alignment'], r['modes_below_best'], r['alignment_within_0.05_of_2eps'],
                    r['modes_in_window'], r['best_auroc'], r['slowest_participation']))
        if 'rayleigh' in s['flips'][0]:
            lines += ['', 'The label vector as an approximate eigenvector (Z6): Rayleigh quotient θ and residual r = ‖(L − θ) D^½ȳ‖ / ‖D^½ȳ‖, measured and expected; share of its energy at eigenvalues within a of θ, with the bound 1 − (r/a)².', '',
                      '| ε | θ measured / expected | r measured / expected | energy within 0.05 (bound) | energy within 0.1 (bound) |', '| --- | --- | --- | --- | --- |']
            for r in s['flips']:
                lines.append('| {:g} | {:.4f} / {:.4f} | {:.4f} / {:.4f} | {:.4f} ({:.3f}) | {:.4f} ({:.3f}) |'.format(
                    r['eps'], r['rayleigh'], r['rayleigh_predicted'], r['residual'], r['residual_predicted'], r['energy_within_0.05'], r['energy_bound_0.05'],
                    r['energy_within_0.1'], r['energy_bound_0.1']))
        lines += ['', 'Node-driven errors.', '', '| ε (nodes) | edge accuracy | alignment | closed form | AUROC | AUPRC |', '| --- | --- | --- | --- | --- | --- |']
        for r in s['node']:
            lines.append('| {:g} | {:.3f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |'.format(r['eps'], r['edge_accuracy'], r['alignment'], r['predicted_alignment'], r['auroc'], r['auprc']))
        lines += ['', 'Time {:.0f} s, peak {:.1f} GB.'.format(s['time_s'], s['peak_gpu_gb']), '']
    path = os.path.join(out_dir, 'trained.jsonl')
    if os.path.exists(path):
        rs = sorted((json.loads(l) for l in open(path)), key=lambda r: r['split'])
        col = lambda f: np.array([f(r) for r in rs], float)
        ms = lambda v: '{:.2f} ± {:.2f}'.format(100 * np.nanmean(v), 100 * np.nanstd(v))
        base = col(lambda r: r['runs']['unsigned']['AUPRC'])
        lines += ['## Trained part: {} ({} splits, Beta order 2, η = 1 unless stated)'.format(rs[0]['dataset'], len(rs)), '',
                  '| Operator | edge sign accuracy | AUROC | AUPRC | Δ AUPRC vs unsigned (wins / losses, p) |', '| --- | --- | --- | --- | --- |']
        for key in rs[0]['runs']:
            v = col(lambda r: r['runs'][key]['AUPRC'])
            d, w, l, pv = _paired(base, v)
            acc = '{:.3f}'.format(np.mean([r['edge_accuracy'][key] for r in rs])) if key in rs[0]['edge_accuracy'] else ('1.000' if key == 'true signs' else '')
            lines.append('| {} | {} | {} | {} | {} |'.format(key, acc, ms(col(lambda r: r['runs'][key]['AUROC'])), ms(v),
                                                             '' if key == 'unsigned' else '{:+.2f} ({} / {}, {:.3f})'.format(d, w, l, pv)))
        lines += ['', 'The node belief by itself as a score on the test nodes (no model): ' + '; '.join(
            '{}: AUROC {:.3f}, AUPRC {:.3f}'.format(k, np.mean([r['belief_alone'][k]['AUROC'] for r in rs]), np.mean([r['belief_alone'][k]['AUPRC'] for r in rs])) for k in rs[0]['belief_alone']) +
            '. The cross-fitted posterior by itself: AUROC {:.3f}, AUPRC {:.3f}.'.format(np.mean([r['posterior_alone']['AUROC'] for r in rs]), np.mean([r['posterior_alone']['AUPRC'] for r in rs])), '',
            'Paired comparisons (first minus second, AUPRC points):', '']
        pairs = [('posterior XOR', 'posterior XOR, magnitude only'), ('posterior XOR', 'posterior as a feature, unsigned')]
        pairs += [('node-driven {:g}'.format(e), 'node-driven {:g} | as a feature, unsigned'.format(e)) for e in NODE_EPS]
        pairs += [('flips 0.3', 'node-driven 0.2'), ('flips 0.4', 'node-driven 0.3')]
        for a_, b_ in pairs:
            d, w, l, pv = _paired(col(lambda r: r['runs'][b_]['AUPRC']), col(lambda r: r['runs'][a_]['AUPRC']))
            lines.append('- {} minus {}: {:+.2f} ({} wins / {} losses, p = {:.3f})'.format(a_, b_, d, w, l, pv))
        lines += ['', 'Largest |1 − 2 q_xor − b_u b_v| over the edges and splits: {:.1e}. Time per split {:.0f} s, peak {:.1f} GB.'.format(
            max(r['product_identity_error'] for r in rs), col(lambda r: r['time_s']).mean(), max(r['peak_gpu_gb'] for r in rs)), '']
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=str, default='amazon')
    p.add_argument('--part', type=str, default='all', choices=('spectral', 'trained', 'all'))
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/z2/amazon')
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out_dir, exist_ok=True)
    if args.dataset == 'synthetic':
        from radius_extension import synthetic
        graph = synthetic(0, n=1200, m=8)
        n = graph.num_nodes()
        tm, vm, sm = [torch.zeros(n, 20, dtype=torch.bool) for _ in range(3)]
        for c in range(20):
            tm[:, c], vm[:, c], sm[:, c] = gadbench.random_split(graph.ndata['label'], torch.ones(n, dtype=torch.bool), np.random.RandomState(c))
        graph.ndata['train_masks'], graph.ndata['val_masks'], graph.ndata['test_masks'] = tm, vm, sm
        known = torch.ones(n, dtype=torch.bool)
    else:
        graph = gadbench.load_graph(args.dataset)
        known = gadbench.known_label_mask(graph)
    labels = graph.ndata['label']
    if args.part in ('spectral', 'all'):
        spectral(args.dataset, graph, known, device, args.out_dir)
    if args.part in ('trained', 'all'):
        path = os.path.join(args.out_dir, 'trained.jsonl')
        done = {json.loads(l)['split'] for l in open(path)} if os.path.exists(path) else set()
        for split in mg.parse_trials(args.splits):
            if split in done:
                continue
            rec = run_split(args.dataset, graph, labels, known, split, device)
            with open(path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
