"""The controlled graph of the theory version of the paper (icml-paper/icml-theory, Appendix F).

A synthetic two-class graph with four node roles, class-centred features (Assumption 1) and edge scores whose
quality is set by hand. Everything here is synthetic; no benchmark graph is read.

    roles      ordinary normal, victim normal (normal, many anomalous neighbours), camouflaged anomaly (mostly normal
               neighbours), ring anomaly (mostly anomalous neighbours)
    features   x_u = ybar_u mu + N(0, I), |mu| = --snr
    scores     oracle                 q = t*
               hard signs             t* flipped with probability --flip, independently over the pairs
               calibrated pair scores c_uv = delta t* + N(0, 1) per pair, q = Pr[t* = 1 | c_uv]   (Assumption 2 holds)
               node-driven            q = pi_u (1 - pi_v) + pi_v (1 - pi_u), pi_u the posterior of u given its own features
                                      (a function of the endpoint features: Assumption 2 fails)

What is printed, with the table of Appendix F it belongs to:

    Table "roles"     node factor chi_u of one step with oracle edge information, by role     (Theorem 2(b); theory
                      version numbering, = Theorem 3(b) of icml_ESO_GAD)
    Table "readout"   error of the one-step readout against the Gaussian tail of chi_u         (Theorem 2(a))
                      and the trained model with the same operators
    Table "trained"   trained model by score source and by sign / reweight / prune, with the carrier control
                      (unsigned operator, node mean of the scores as an extra feature)        (Theorem 3)
    Table "Brier"     local Brier score of the camouflaged anomalies, share below 1/4, share on the correct side
                                                                                              (Theorem 4, Corollary 1)

    python toy_gad.py --check                      # the exact quantities and their identities, CPU, seconds
    python toy_gad.py                              # all tables, 3 draws (the numbers of Appendix F), about 2 minutes
    python toy_gad.py --draws 10 --out ../../output/toy/toy.json

The random numbers are drawn in a fixed order (graph, split, flips, pair covariates), so a draw is the same graph and
the same scores whatever else is switched on. The trained numbers move slightly between runs on a GPU.
"""
import argparse
import json
import math
import os
import time

import dgl
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import gadbench
import main_gadbench as mg

ROLES = ('ordinary normal', 'victim normal', 'camouflaged anomaly', 'ring anomaly')
SIZES = (0.828, 0.092, 0.048, 0.032)
# DEGREES[r][s]: expected number of edges a node of role r starts towards role s (the graph is then symmetrized)
DEGREES = ((14, 0, 0, 0), (1, 1, 0, 0), (3, 10, 1, 1), (4, 0, 0, 10))
DELTAS = (1.0, 2.0, 3.0)
CAMOUFLAGED = 2


def toy_graph(seed, n=3000, snr=0.5, d=16, sizes=SIZES, deg=DEGREES):
    """Returns (graph with self-loops and 'feature' / 'label', role of every node, class direction mu)."""
    rng = np.random.RandomState(seed)
    cnt = [int(round(n * s)) for s in sizes]
    cnt[0] = n - sum(cnt[1:])
    role = np.repeat(np.arange(4), cnt)
    idx = [np.where(role == r)[0] for r in range(4)]
    src, dst = [], []
    for r in range(4):
        for s in range(4):
            if deg[r][s] == 0:
                continue
            k = rng.poisson(deg[r][s], size=cnt[r])
            u = np.repeat(idx[r], k)
            v = rng.choice(idx[s], size=u.size)
            src.append(u)
            dst.append(v)
    src, dst = np.concatenate(src), np.concatenate(dst)
    keep = src != dst
    g = dgl.graph((torch.tensor(src[keep]), torch.tensor(dst[keep])), num_nodes=n)
    g = dgl.add_self_loop(dgl.to_bidirected(g))
    y = (role >= 2).astype(np.int64)
    mu = rng.randn(d)
    mu = mu / np.linalg.norm(mu) * snr
    x = np.outer(2 * y - 1, mu) + rng.randn(n, d)
    g.ndata['feature'] = torch.tensor(x, dtype=torch.float32)
    g.ndata['label'] = torch.tensor(y)
    return g, torch.tensor(role), torch.tensor(mu, dtype=torch.float32)


def node_sum(g, values):
    """sum over the edges of u (self-loop included) of a per-edge value."""
    return torch.zeros(g.num_nodes(), dtype=values.dtype).index_add_(0, g.edges()[1], values)


def node_factor(g, w, t):
    """chi_u = sum_v W_uv s*_uv / ||W_u.||_2 for one propagation step (Eq. of the node factor, Section 5)."""
    return node_sum(g, w * (1 - 2 * t)) / node_sum(g, w * w).sqrt().clamp(min=1e-12)


def local_brier(g, r, t):
    """b_u = mean over the edges of u of (r_uv - t*_uv)^2, r the recalibrated score (Definition 2)."""
    return node_sum(g, (r - t) ** 2) / node_sum(g, torch.ones_like(t))


def label_frequency(g, w, y):
    """ytilde^T L ytilde / ytilde^T ytilde with ytilde = D^1/2 ybar, D the absolute degree of the weights w."""
    src, dst = g.edges()
    ybar = (2 * y - 1).float()
    return float(1.0 - (w * ybar[src] * ybar[dst]).sum() / w.abs().sum())


def pair_index(g):
    """(number of unordered pairs, index of the pair of every edge): one random number per pair keeps scores symmetric."""
    src, dst = g.edges()
    key = torch.minimum(src, dst) * g.num_nodes() + torch.maximum(src, dst)
    uniq, inv = torch.unique(key, return_inverse=True)
    return uniq.numel(), inv


def score_sources(g, mu, rng, flip=0.3, deltas=DELTAS):
    """The edge scores of Appendix F, all symmetric with q_uu = 0. Consumes rng in a fixed order."""
    src, dst = g.edges()
    y = g.ndata['label']
    loop = src == dst
    off = (~loop).float()
    t = (y[src] != y[dst]).float()
    pairs, inv = pair_index(g)

    flipped = (torch.tensor(rng.rand(pairs)) < flip)[inv] & ~loop
    hard = (t + flipped.float()) % 2 * off

    prior_e = float(t[~loop].mean())
    soft = {}
    for delta in deltas:
        c = delta * t + torch.tensor(rng.randn(pairs), dtype=torch.float32)[inv]
        soft[delta] = torch.sigmoid(delta * c - delta ** 2 / 2 + math.log(prior_e / (1 - prior_e))) * off

    # posterior of a node given its own features, with the true direction mu and the true class prior
    pi = torch.sigmoid(2 * (g.ndata['feature'] @ mu))
    prior = y.float().mean()
    pi = pi * prior / (pi * prior + (1 - pi) * (1 - prior))
    xor = (pi[src] * (1 - pi[dst]) + pi[dst] * (1 - pi[src])) * off

    sources = [('oracle', t), ('hard signs, flips %.2f' % flip, hard)]
    sources += [('pair scores, delta %g' % d_, soft[d_]) for d_ in deltas]
    sources += [('node-driven', xor)]
    return t, sources


def exact_quantities(g, role, mu, t, sources, flip):
    """Level A: everything that needs no training. Returns (dict of numbers, list of (name, ok, value) checks)."""
    src, dst = g.edges()
    y = g.ndata['label']
    n = g.num_nodes()
    loop = src == dst
    deg = node_sum(g, torch.ones_like(t))
    h = node_sum(g, t) / deg
    ybar = (2 * y - 1).float()
    x = g.ndata['feature']
    q = dict(sources)
    out, checks = {}, []

    out['graph'] = {'nodes': n, 'ordered_edges': int(src.numel()), 'anomaly_rate': float(y.float().mean()),
                    'H_over_M': float(t.mean()), 'edge_heterophily_no_self_loops': float(t[~loop].mean()),
                    'feature_auroc': float(roc_auc_score(y.numpy(), (x @ mu).numpy()))}

    oracle = {'unsigned': torch.ones_like(t), 'pruned': 1 - t, 'signed': 1 - 2 * t}
    chi = {k: node_factor(g, w, t) for k, w in oracle.items()}
    out['roles'] = [{'role': ROLES[r], 'nodes': int((role == r).sum()), 'degree': float(deg[role == r].mean()),
                     'h': float(h[role == r].mean()), 'share_h_above_half': float((h[role == r] > 0.5).float().mean()),
                     **{k: float(c[role == r].mean()) for k, c in chi.items()}} for r in range(4)]
    closed = {'unsigned': (1 - 2 * h) * deg.sqrt(), 'pruned': ((1 - h) * deg).sqrt(), 'signed': deg.sqrt()}
    gap = max(float((chi[k] - closed[k]).abs().max()) for k in chi)
    checks.append(('Theorem 2(b): chi_u = (1-2h) sqrt(d), sqrt((1-h) d), sqrt(d) for unsigned / pruned / signed', gap < 1e-4, gap))

    out['readout'] = []
    for k, w in oracle.items():
        z = torch.zeros(n, x.shape[1]).index_add_(0, dst, w[:, None] * x[src])
        wrong = torch.sign(z @ mu) != ybar
        predicted = 0.5 * torch.erfc(chi[k] * mu.norm() / math.sqrt(2))
        out['readout'].append({'operator': k, 'anomalies_measured': float(wrong[y == 1].float().mean()),
                               'anomalies_predicted': float(predicted[y == 1].mean()),
                               'normals_measured': float(wrong[y == 0].float().mean()),
                               'normals_predicted': float(predicted[y == 0].mean())})
        se = math.sqrt(float((predicted * (1 - predicted)).sum())) / n
        z_score = abs(float(wrong.float().mean() - predicted.mean())) / max(se, 1e-12)
        checks.append(('Theorem 2(a): one-step readout error = Gaussian tail of chi_u, %s (deviation in s.e.)' % k, z_score < 4.0, z_score))

    rho0, rho_oracle, rho_hard = (label_frequency(g, w, y) for w in (oracle['unsigned'], oracle['signed'], 1 - 2 * q['hard signs, flips %.2f' % flip]))
    eps_all = float((q['hard signs, flips %.2f' % flip] != t).float().mean())
    out['label_frequency'] = {'unsigned': rho0, 'oracle_signed': rho_oracle, 'hard_signs': rho_hard, 'hard_sign_error_rate': eps_all}
    checks.append(('label frequency of the unsigned operator = 2 H / M', abs(rho0 - 2 * float(t.mean())) < 1e-5, rho0))
    checks.append(('Theorem 1: label frequency of the oracle signed operator = 0', abs(rho_oracle) < 1e-5, rho_oracle))
    checks.append(('Corollary 1(ii): label frequency of hard signs = 2 x error rate', abs(rho_hard - 2 * eps_all) < 1e-5, rho_hard))

    hard = q['hard signs, flips %.2f' % flip]
    eps_u = node_sum(g, (hard != t).float()) / deg
    gap = float((node_factor(g, 1 - 2 * hard, t) - (1 - 2 * eps_u) * deg.sqrt()).abs().max())
    checks.append(('Corollary 1(ii): chi_u = (1 - 2 eps_u) sqrt(d_u) for hard signs', gap < 1e-4, gap))
    gap = float((local_brier(g, hard, t) - eps_u).abs().max())
    checks.append(('Corollary 1(ii): local Brier score of hard signs = eps_u', gap < 1e-6, gap))

    out['brier'], worst, repaired_ok = [], -1.0, True
    cam = role == CAMOUFLAGED
    for name, score in [('none (unsigned)', torch.zeros_like(t))] + sources:
        b = local_brier(g, score, t)                              # eta = 1: the recalibrated score is the score
        c = node_factor(g, 1 - 2 * score, t)
        worst = max(worst, float(((1 - c ** 2 / deg) - 4 * b).max()))
        repaired_ok &= bool((c[b < 0.25] > 0).all())
        row = {'source': name, 'edge_auroc': None if name == 'none (unsigned)' else float(roc_auc_score(t[~loop].numpy(), score[~loop].numpy())),
               'brier_by_role': [float(b[role == r].mean()) for r in range(4)],
               'camouflaged_brier': float(b[cam].mean()), 'camouflaged_below_quarter': float((b[cam] < 0.25).float().mean()),
               'camouflaged_correct_side': float((c[cam] > 0).float().mean())}
        out['brier'].append(row)
    checks.append(('Theorem 4(ii): 1 - chi_u^2 / d_u <= 4 b_u at every node, every source (largest violation)', worst < 1e-5, worst))
    checks.append(('Corollary 1(i): b_u < 1/4 puts the node on the correct side', repaired_ok, float(repaired_ok)))
    return out, checks


def print_exact(a):
    g = a['graph']
    print('graph: %d nodes, %d ordered edges, anomaly rate %.3f, H/M %.3f (%.3f without self-loops), AUROC of a node\'s own features %.2f'
          % (g['nodes'], g['ordered_edges'], g['anomaly_rate'], g['H_over_M'], g['edge_heterophily_no_self_loops'], g['feature_auroc']))
    print('\nTable "roles": node factor of one step with oracle edge information (Theorem 2(b))')
    print('| Role | Nodes | degree | h | share h > 1/2 | Unsigned | Pruned | Signed |\n| --- | --- | --- | --- | --- | --- | --- | --- |')
    for r in a['roles']:
        print('| %s | %d | %.1f | %.2f | %.2f | %.2f | %.2f | %.2f |' % (r['role'], r['nodes'], r['degree'], r['h'], r['share_h_above_half'], r['unsigned'], r['pruned'], r['signed']))
    print('\nTable "readout": error of the one-step readout, measured against the prediction of Theorem 2(a)')
    print('| Operator | anomalies measured | predicted | normal nodes measured | predicted |\n| --- | --- | --- | --- | --- |')
    for r in a['readout']:
        print('| %s | %.3f | %.3f | %.3f | %.3f |' % (r['operator'], r['anomalies_measured'], r['anomalies_predicted'], r['normals_measured'], r['normals_predicted']))
    f = a['label_frequency']
    print('\nlabel frequency: unsigned %.3f, oracle signed %.3f, hard signs %.3f (error rate %.3f)' % (f['unsigned'], f['oracle_signed'], f['hard_signs'], f['hard_sign_error_rate']))
    print('\nTable "Brier": local Brier score at eta = 1 (Theorem 4, Corollary 1); the last three columns are the camouflaged anomalies')
    print('| Source | edge AUROC | mean b_u by role | mean b_u | share b_u < 1/4 | share on the correct side |\n| --- | --- | --- | --- | --- | --- |')
    for r in a['brier']:
        print('| %s | %s | %s | %.3f | %.2f | %.2f |' % (r['source'], '-' if r['edge_auroc'] is None else '%.2f' % r['edge_auroc'], ' / '.join('%.3f' % v for v in r['brier_by_role']),
                                                         r['camouflaged_brier'], r['camouflaged_below_quarter'], r['camouflaged_correct_side']))


def trained_rows(g, t, sources, masks, seed, device):
    """Level B: Phase 2 of the paper with each operator, and the carrier control. One row per (source, rule)."""
    y = g.ndata['label']
    deg = node_sum(g, torch.ones_like(t))
    gd, yd = g.to(device), y.to(device)
    zero = torch.zeros_like(t)
    runs = [('none', 'unsigned (BWGNN)', gd, zero, dict(fix_eta=True, eta_init=0.0))]
    for name, q in sources:
        runs.append((name, 'sign', gd, q, dict(fix_eta=True, eta_init=1.0)))
        if name == 'oracle' or name.startswith('pair scores'):
            runs.append((name, 'prune', gd, q, dict(fix_eta=True, eta_init=1.0, variant='prune', tau=0.5)))
        if name.startswith('pair scores'):
            runs.append((name, 'reweight', gd, q, dict(fix_eta=True, eta_init=1.0, variant='reweight')))
        carrier = g.clone()                                       # unsigned operator, node mean of the scores as a feature
        carrier.ndata['feature'] = torch.cat([g.ndata['feature'], 4 * (node_sum(g, q) / deg)[:, None]], 1)
        runs.append((name, 'carrier control', carrier.to(device), zero, dict(fix_eta=True, eta_init=0.0)))
    rows = []
    for name, rule, graph, q, kw in runs:
        gadbench.set_seed(3407 + seed)
        r = mg.train_node_model(graph, yd, masks, q.to(device), mg.default_config(**kw), device)
        rows.append({'draw': seed, 'source': name, 'rule': rule, 'AUROC': r['test']['AUROC'], 'AUPRC': r['test']['AUPRC'], 'RecK': r['test']['RecK']})
    return rows


def print_trained(rows):
    draws = len({r['draw'] for r in rows})
    cell = {}
    for r in rows:
        cell.setdefault((r['source'], r['rule']), []).append([r['AUROC'], r['AUPRC'], r['RecK']])
    stat = {k: (100 * np.array(v).mean(0), 100 * np.array(v).std(0)) for k, v in cell.items()}
    sources = []
    for r in rows:
        if r['source'] not in sources:
            sources.append(r['source'])
    print('\nTable "trained": test AUROC / AUPRC / Rec@K in percent, mean of %d draws (Theorem 3)' % draws)
    print('| Source | Sign | Reweight | Prune | Carrier control |\n| --- | --- | --- | --- | --- |')
    for s in sources:
        if s == 'none':
            m = stat[(s, 'unsigned (BWGNN)')][0]
            print('| none: unsigned (BWGNN) | %.1f / %.1f / %.1f | - | - | - |' % tuple(m))
            continue
        print('| %s | %s |' % (s, ' | '.join('%.1f / %.1f / %.1f' % tuple(stat[(s, rule)][0]) if (s, rule) in stat else '-'
                                              for rule in ('sign', 'reweight', 'prune', 'carrier control'))))
    spread = [v[1][1] for v in stat.values()]
    print('standard deviation of AUPRC over the draws: %.1f to %.1f points' % (min(spread), max(spread)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true', help='exact quantities and their identities on draw 0, no training (CPU, seconds)')
    p.add_argument('--draws', type=int, default=3, help='number of random graphs (Appendix F uses 3)')
    p.add_argument('--nodes', type=int, default=3000)
    p.add_argument('--snr', type=float, default=0.5, help='|mu| / sigma of the features')
    p.add_argument('--feat_dim', type=int, default=16)
    p.add_argument('--flip', type=float, default=0.3, help='error rate of the hard signs')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out', type=str, default=None, help='JSON file for all numbers')
    args = p.parse_args()

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() and not args.check else 'cpu'))
    t0, result, rows = time.time(), {'args': vars(args), 'draws': []}, []
    for seed in range(1 if args.check else args.draws):
        g, role, mu = toy_graph(seed, n=args.nodes, snr=args.snr, d=args.feat_dim)
        rng = np.random.RandomState(100 + seed)                   # split first, then flips, then pair covariates
        masks = gadbench.random_split(g.ndata['label'], torch.ones(g.num_nodes(), dtype=torch.bool), rng)
        t, sources = score_sources(g, mu, rng, flip=args.flip)
        exact, checks = exact_quantities(g, role, mu, t, sources, args.flip)
        result['draws'].append(exact)
        if seed == 0:
            print_exact(exact)
            print()
            for name, ok, value in checks:
                print('%s  %s  [%.3g]' % ('PASS' if ok else 'FAIL', name, value))
            print('%d of %d checks pass' % (sum(ok for _, ok, _ in checks), len(checks)))
            result['checks'] = [{'check': name, 'pass': bool(ok), 'value': float(value)} for name, ok, value in checks]
            if not all(ok for _, ok, _ in checks):
                raise SystemExit(1)
        if not args.check:
            rows += trained_rows(g, t, sources, masks, seed, device)
            print('draw %d trained (%.0f s)' % (seed, time.time() - t0), flush=True)
    if rows:
        result['trained'] = rows
        print_trained(rows)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=1)
    print('\n%.0f s on %s' % (time.time() - t0, device))


if __name__ == '__main__':
    main()
