"""Numerical checks of the Z2-synchronization statements (z2/z2_theory.md, Z1-Z5). CPU, synthetic graphs, dense algebra.

Setting. Undirected graph with self-loops, spins ybar = 2 y - 1, a signature W on the edges (self-loops 1),
D_u = sum_v |W_uv| and L_W = I - D^-1/2 W D^-1/2 (the operator of ESO-GAD).

    Z1  true signs W = ybar_u ybar_v:  L_W = S L S with S = diag(ybar); D^1/2 ybar spans the kernel.
    Z2  product-form signs W = b_u b_v from ANY node quantity b in [-1, 1]^n (self-loops 1):
        L_W = T L_|b| T with T = diag(sign b) and L_|b| the Laplacian of the nonnegative weights |b_u| |b_v|;
        every polynomial filter obeys p(L_W) x = T p(L_|b|) T x.
    Z3  true signs with each unordered pair flipped independently with probability eps: the degrees do not change,
        E[L_W] = (1 - 2 eps) S L S + 2 eps (I - D^-1), and ||L_W - E L_W|| obeys the matrix Bernstein bound.
    Z4  consequently the smallest eigenvalue is 2 eps up to ||Delta|| + 2 eps / d_min, and the angle between its
        eigenvector and D^1/2 ybar obeys sin(theta) <= 2 (||Delta|| + 2 eps / d_min) / ((1 - 2 eps) lambda_2(L)).
    Z5  node-driven errors (signs b_u b_v from beliefs b = +-ybar, wrong with probability eps): the kernel is D^1/2 b
        at every degree; its alignment with the labels is the degree-weighted accuracy of the beliefs and does not
        improve with the degree, while the alignment under independent flips tends to 1.

    python z2_sync_check.py                       # about a minute on the CPU
    python z2_sync_check.py --out ../../output/z2/sync_check.json
"""
import argparse
import json
import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from radius_extension import synthetic

TOL = 1e-9


def dense(graph):
    """Off-diagonal 0/1 adjacency (symmetric) as a dense double matrix."""
    src, dst = graph.edges()
    n = graph.num_nodes()
    a = torch.zeros(n, n, dtype=torch.double)
    off = src != dst
    a[src[off], dst[off]] = 1.0
    return torch.maximum(a, a.T)


def laplacian(w):
    """L = I - D^-1/2 W D^-1/2 with D_u = sum_v |W_uv|; w includes the self-loops."""
    d = w.abs().sum(1)
    s = d.pow(-0.5)
    return torch.eye(w.shape[0], dtype=torch.double) - s.unsqueeze(1) * w * s.unsqueeze(0), d


def with_loops(w_off):
    return w_off + torch.eye(w_off.shape[0], dtype=torch.double)


def flip_signature(a, ybar, eps, gen):
    """True signs, every unordered pair flipped independently with probability eps."""
    n = a.shape[0]
    flip = torch.triu((torch.rand(n, n, generator=gen, dtype=torch.double) < eps).double(), 1)
    flip = flip + flip.T
    return a * torch.outer(ybar, ybar) * (1.0 - 2.0 * flip)


def cos2(u, v):
    return float((u @ v) ** 2 / ((u @ u) * (v @ v)))


def run(args):
    checks, table = [], []

    def check(name, ok, detail):
        checks.append({'name': name, 'pass': bool(ok), 'detail': detail})
        print('[{}] {}: {}'.format('ok' if ok else 'FAIL', name, detail), flush=True)

    # ---- Z1, Z2: exact identities ---------------------------------------------------------------------------------
    g = synthetic(0, n=args.n, m=8)
    a = dense(g)
    n = a.shape[0]
    y = g.ndata['label'].double()
    ybar = 2.0 * y - 1.0
    eye = torch.eye(n, dtype=torch.double)
    L, d = laplacian(with_loops(a))
    S = torch.diag(ybar)
    L_true, d_true = laplacian(with_loops(a * torch.outer(ybar, ybar)))
    check('Z1 gauge identity', float((L_true - S @ L @ S).abs().max()) < TOL, 'max |L_sigma - S L S| = {:.1e}'.format(float((L_true - S @ L @ S).abs().max())))
    kernel = d.sqrt() * ybar
    check('Z1 label vector in the kernel', float((L_true @ kernel).norm() / kernel.norm()) < TOL, '||L_sigma D^1/2 ybar|| / ||.|| = {:.1e}'.format(float((L_true @ kernel).norm() / kernel.norm())))
    ev, ev_true = torch.linalg.eigvalsh(L), torch.linalg.eigvalsh(L_true)
    check('Z1 same spectrum as the unsigned operator', float((ev - ev_true).abs().max()) < 1e-8, 'max eigenvalue difference {:.1e}; lambda_2(L) = {:.4f}'.format(float((ev - ev_true).abs().max()), float(ev[1])))

    gen = torch.Generator().manual_seed(1)
    b = torch.tanh(0.8 * ybar + torch.randn(n, generator=gen, dtype=torch.double))          # soft node beliefs in (-1, 1)
    L_b, _ = laplacian(with_loops(a * torch.outer(b, b)))
    T = torch.diag(torch.sign(b))
    L_abs, _ = laplacian(with_loops(a * torch.outer(b.abs(), b.abs())))
    check('Z2 soft product signature is a gauge of a nonnegative graph', float((L_b - T @ L_abs @ T).abs().max()) < TOL,
          'max |L_b - T L_|b| T| = {:.1e}'.format(float((L_b - T @ L_abs @ T).abs().max())))
    x = torch.randn(n, 4, generator=gen, dtype=torch.double)
    worst = 0.0
    for p in (lambda M: M @ M / 4.0, lambda M: M @ (2 * eye - M) / 2.0, lambda M: (2 * eye - M) @ (2 * eye - M) / 4.0):   # the order-2 Beta bank
        worst = max(worst, float((p(L_b) @ x - T @ (p(L_abs) @ (T @ x))).abs().max()))
    check('Z2 filter identity p(L_b) x = T p(L_|b|) T x (order-2 Beta bank)', worst < TOL, 'max difference {:.1e}'.format(worst))
    q_xor = 0.5 * (1 - b)                                                                    # a = P(anomaly) = (1 + b) / 2 has 1 - 2 XOR = b_u b_v
    au = 0.5 * (1 + b)
    xor = au.unsqueeze(1) * (1 - au.unsqueeze(0)) + au.unsqueeze(0) * (1 - au.unsqueeze(1))
    check('Z2 the XOR score of node posteriors is the product signature', float((a * (1 - 2 * xor) - a * torch.outer(b, b)).abs().max()) < TOL,
          'max |1 - 2 q_xor - b_u b_v| on the edges = {:.1e}'.format(float((a * (1 - 2 * xor) - a * torch.outer(b, b)).abs().max())))
    del q_xor

    # ---- Z3: expectation and concentration (one configuration, Monte Carlo) -----------------------------------------
    eps = 0.3
    expected = (1 - 2 * eps) * L_true + 2 * eps * (eye - torch.diag(1.0 / d))
    mean, same_degree, norms = torch.zeros_like(L), True, []
    gen = torch.Generator().manual_seed(2)
    for _ in range(args.draws):
        L_e, d_e = laplacian(with_loops(flip_signature(a, ybar, eps, gen)))
        same_degree &= bool(torch.equal(d_e, d))
        mean += L_e / args.draws
        norms.append(float(torch.linalg.matrix_norm(L_e - expected, ord=2)) if len(norms) < 5 else norms[-1])
    check('Z3 the degrees do not depend on the flips', same_degree, 'D identical in {} draws'.format(args.draws))
    d_min = float(d.min())
    entry_sd = 2 * math.sqrt(eps * (1 - eps)) / d_min                                        # largest standard deviation of an entry
    err = float((mean - expected).abs().max())
    check('Z3 expectation E[L] = (1 - 2 eps) S L S + 2 eps (I - D^-1)', err < 6 * entry_sd / math.sqrt(args.draws),
          'max entry error of the mean over {} draws {:.2e} (6 standard errors: {:.2e})'.format(args.draws, err, 6 * entry_sd / math.sqrt(args.draws)))

    # ---- Z3-Z5 across degrees and error rates -----------------------------------------------------------------------
    delta = 0.01
    z6 = []
    all_bernstein, all_weyl, all_dk, all_node_kernel, all_node_align = True, True, True, True, True
    for m in args.degrees:
        for seed in range(args.seeds):
            g = synthetic(seed, n=args.n, m=m)
            a = dense(g)
            y = g.ndata['label'].double()
            ybar = 2.0 * y - 1.0
            L, d = laplacian(with_loops(a))
            L_true, _ = laplacian(with_loops(a * torch.outer(ybar, ybar)))
            lam2 = float(torch.linalg.eigvalsh(L)[1])
            d_min = float(d.min())
            target = d.sqrt() * ybar
            gen = torch.Generator().manual_seed(100 + seed)
            for eps in args.eps:
                # independent flips
                L_e, _ = laplacian(with_loops(flip_signature(a, ybar, eps, gen)))
                expected = (1 - 2 * eps) * L_true + 2 * eps * (torch.eye(a.shape[0], dtype=torch.double) - torch.diag(1.0 / d))
                dn = float(torch.linalg.matrix_norm(L_e - expected, ord=2))
                v, big = 4 * eps * (1 - eps) / d_min, 2.0 / d_min
                log = math.log(2 * a.shape[0] / delta)
                bernstein = math.sqrt(2 * v * log) + 2 * big * log / 3
                vals, vecs = torch.linalg.eigh(L_e)
                align = cos2(vecs[:, 0], target)
                pert = dn + 2 * eps / d_min
                gap = (1 - 2 * eps) * lam2
                dk = 2 * pert / gap
                sin = math.sqrt(max(1 - align, 0.0))
                all_bernstein &= dn <= bernstein
                all_weyl &= abs(float(vals[0]) - 2 * eps) <= pert + 1e-12
                all_dk &= sin <= dk + 1e-12
                # Z6: the label vector as an approximate eigenvector
                tt = float(target @ target)
                Lt = L_e @ target
                theta = float(target @ Lt) / tt
                resid = float((Lt - theta * target).norm()) / math.sqrt(tt)
                nn = a.shape[0]
                theta_pred = 2 * eps * (1 - nn / float(d.sum()))
                resid_pred = math.sqrt((4 * eps * (1 - eps) * float((1 - 1 / d).sum()) + 4 * eps ** 2 * float((d * (1 / d - nn / d.sum()) ** 2).sum())) / float(d.sum()))
                overlaps = (vecs.T @ target) ** 2 / tt
                band = 2 * resid
                inside = float(overlaps[(vals - theta).abs() <= band].sum())
                z6.append((abs(theta - theta_pred), resid / resid_pred, inside))
                score = vecs[:, 0] * torch.sign(-vecs[:, 0].sum())                            # orientation without labels: the majority is normal
                auc_flip = roc_auc_score(y.numpy(), score.numpy())
                # node-driven errors: beliefs wrong with probability eps
                wrong = torch.rand(a.shape[0], generator=gen, dtype=torch.double) < eps
                belief = torch.where(wrong, -ybar, ybar)
                L_n, _ = laplacian(with_loops(a * torch.outer(belief, belief)))
                vals_n, vecs_n = torch.linalg.eigh(L_n)
                kern = d.sqrt() * belief
                all_node_kernel &= float(vals_n[0]) < 1e-8 and cos2(vecs_n[:, 0], kern) > 1 - 1e-8
                align_n = cos2(vecs_n[:, 0], target)
                predicted = float((d * belief * ybar).sum() / d.sum()) ** 2
                all_node_align &= abs(align_n - predicted) < 1e-8
                score_n = vecs_n[:, 0] * torch.sign(-vecs_n[:, 0].sum())
                auc_node = roc_auc_score(y.numpy(), score_n.numpy())
                table.append({'m': m, 'mean_degree': float(d.mean()) - 1, 'd_min': d_min - 1, 'seed': seed, 'eps': eps, 'lambda2': lam2,
                              'delta_norm': dn, 'bernstein': bernstein, 'heuristic': 4 * math.sqrt(eps * (1 - eps) / float(d.mean())),
                              'lambda_min': float(vals[0]), 'align_flips': align, 'sin_theta': sin, 'davis_kahan': dk,
                              'auroc_flips': auc_flip, 'align_node': align_n, 'auroc_node': auc_node})
    check('Z3 ||L - E L|| below the matrix Bernstein bound (delta = 0.01)', all_bernstein, '{} configurations'.format(len(table)))
    check('Z4 |lambda_min - 2 eps| <= ||Delta|| + 2 eps / d_min', all_weyl, '{} configurations'.format(len(table)))
    check('Z4 sin(theta) below the Davis-Kahan bound', all_dk, '{} configurations'.format(len(table)))
    check('Z6 Rayleigh quotient of the label vector = 2 eps (1 - n / sum d)', max(z[0] for z in z6) < 0.03, 'largest deviation {:.4f}'.format(max(z[0] for z in z6)))
    check('Z6 residual of the label vector matches its expectation', 0.85 < min(z[1] for z in z6) and max(z[1] for z in z6) < 1.15,
          'measured / expected between {:.3f} and {:.3f}'.format(min(z[1] for z in z6), max(z[1] for z in z6)))
    check('Z6 at least 3/4 of the label energy within 2 r of the quotient (Chebyshev)', min(z[2] for z in z6) >= 0.75, 'smallest share {:.3f}'.format(min(z[2] for z in z6)))
    check('Z5 node-driven signs: kernel = D^1/2 belief, eigenvalue 0', all_node_kernel, '{} configurations'.format(len(table)))
    check('Z5 node-driven signs: alignment with the labels = (degree-weighted 1 - 2 error)^2', all_node_align, '{} configurations'.format(len(table)))

    # the dichotomy with the degree
    print('\nAlignment cos^2 of the slowest mode with D^1/2 ybar, and AUROC of that mode as an anomaly score (mean over {} graphs)'.format(args.seeds))
    print('{:>6} {:>8} {:>5} | {:>9} {:>9} {:>9} | {:>11} {:>11} | {:>11} {:>11}'.format(
        'm', 'degree', 'eps', '||Delta||', 'heuristic', 'Bernstein', 'align flips', 'AUROC flips', 'align node', 'AUROC node'))
    rows = {}
    for m in args.degrees:
        for eps in args.eps:
            sel = [r for r in table if r['m'] == m and r['eps'] == eps]
            avg = lambda k: float(np.mean([r[k] for r in sel]))
            rows[(m, eps)] = {k: avg(k) for k in ('mean_degree', 'delta_norm', 'heuristic', 'bernstein', 'align_flips', 'auroc_flips', 'align_node', 'auroc_node', 'lambda_min', 'sin_theta', 'davis_kahan')}
            r = rows[(m, eps)]
            print('{:>6} {:>8.1f} {:>5.2f} | {:>9.3f} {:>9.3f} {:>9.3f} | {:>11.3f} {:>11.3f} | {:>11.3f} {:>11.3f}'.format(
                m, r['mean_degree'], eps, r['delta_norm'], r['heuristic'], r['bernstein'], r['align_flips'], r['auroc_flips'], r['align_node'], r['auroc_node']))
    lo, hi = min(args.degrees), max(args.degrees)
    grows = all(rows[(hi, e)]['align_flips'] > rows[(lo, e)]['align_flips'] - 1e-6 for e in args.eps)
    flat = all(abs(rows[(hi, e)]['align_node'] - rows[(lo, e)]['align_node']) < 0.05 for e in args.eps)
    beats = all(rows[(hi, e)]['align_flips'] > rows[(hi, e)]['align_node'] for e in args.eps if e <= 0.4)
    print()
    check('Z5 independent flips: the alignment grows with the degree', grows, ', '.join('eps {:g}: {:.3f} -> {:.3f}'.format(e, rows[(lo, e)]['align_flips'], rows[(hi, e)]['align_flips']) for e in args.eps))
    check('Z5 node-driven errors: the alignment does not change with the degree', flat, ', '.join('eps {:g}: {:.3f} -> {:.3f}'.format(e, rows[(lo, e)]['align_node'], rows[(hi, e)]['align_node']) for e in args.eps))
    check('Z5 at the largest degree independent errors beat node-driven errors of the same rate', beats, ', '.join('eps {:g}: {:.3f} vs {:.3f}'.format(e, rows[(hi, e)]['align_flips'], rows[(hi, e)]['align_node']) for e in args.eps))
    passed = sum(c['pass'] for c in checks)
    print('\n{} of {} checks pass'.format(passed, len(checks)))
    if args.out:
        import os
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump({'checks': checks, 'rows': [{'m': m, 'eps': e, **v} for (m, e), v in rows.items()], 'table': table}, f, indent=1)
    return passed == len(checks)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n', type=int, default=1500)
    p.add_argument('--degrees', type=int, nargs='+', default=[4, 8, 16, 32, 64], help='out-edges per node; the mean degree is about twice that')
    p.add_argument('--eps', type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.4])
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--draws', type=int, default=200)
    p.add_argument('--out', type=str, default=None)
    args = p.parse_args()
    raise SystemExit(0 if run(args) else 1)


if __name__ == '__main__':
    main()
