"""A1: edge-type interaction audit. Does a mark on a pair carry evidence about the two labels beyond the two nodes?

ANALYSIS WITH ALL LABELS, CPU, no network is trained. For a mark with values r (relation pattern, reciprocity, rating,
attribute match, ...) and the labeled pairs {u, v}:

    J_r            log odds ratio of the 2 x 2 class table of the pairs with value r, log(n_AA n_NN / n_AN n_NA), each pair
                   counted in both orientations. J > 0: endpoints agree more than chance, J < 0: less. A node-level
                   propensity to carry the mark that depends on the class multiplies rows and columns and leaves J alone.
    marginal       one table per value
    inside cells   Mantel-Haenszel over cells of the two node beliefs (a_uv, a_vu), with the Robins-Breslow-Greenland
                   variance (doubled for the two orientations)
    homogeneity    Cochran's Q of the J_r over the values, chi-square p-value. Pairs share nodes, so this p-value is
                   too small; the calibrated one is the permutation p-value below.
    permutation    the mark is permuted within each node's incident edges (all of them, labeled or not; every node keeps
                   its mark counts); a pair then takes the mark that one of its two endpoints, chosen by a coin, assigns
                   to it, and the J_r are recomputed. Test statistic: the squared standardized distance of the observed
                   profile (J_r minus its mean over the values) from the permuted profiles, so it is two-sided: it also
                   detects a profile that is flatter than node-level mark habits alone produce. p_perm_Q is the
                   one-sided version on Q (is the observed spread larger than the permuted one?).

Node beliefs: a cross-fitted logistic regression (5 folds over the labeled nodes, torch L-BFGS on the CPU) on
[x, Px, log degree]; for the copy u -> v the feature of v is taken out of Px_u (out-of-edge belief). Two versions:
    features       as above
    + mark profile the node's share of incident edges with each mark value is added, so a mark that only reflects the
                   two nodes' own mark habits is absorbed by the cells. The permutation leaves the profiles unchanged.
A mark PASSES when the permutation p-value is at most 0.01 with both versions of the cells.

    python a1_interaction_audit.py --datasets synthetic --out_dir /tmp/a1            # check: 'type' passes, the others fail
    python a1_interaction_audit.py --datasets genius,yelp,amazon,bitcoin_otc,bitcoin_otc_clean,bitcoin_alpha,bitcoin_alpha_clean,elliptic,penn94,twitch_gamers --out_dir ../../output/sr/a1_audit
    python a1_interaction_audit.py --summarize ../../output/sr/a1_audit
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import chi2

MIN_PAIRS = 50


# ---------------------------------------------------------------- marks
def synthetic(seed=0, n=6000, m=60000, rate=0.2, d=8, signal=0.6):
    """Two latent edge types with J > 0 and J < 0 ('type', must pass), a mark drawn from the two nodes' own
    class-dependent habits ('node habit', must fail) and a coin ('coin', must fail)."""
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(n, generator=g) < rate).long()
    x = torch.randn(n, d, generator=g) + signal * (2 * y[:, None] - 1) * torch.linspace(1, 0, d)[None]
    pos, neg = y.nonzero().ravel(), (y == 0).nonzero().ravel()
    pick = lambda pool, k: pool[torch.randint(pool.numel(), (k,), generator=g)]
    us, vs, ts = [], [], []
    for t, (aa, an, nn) in enumerate(((0.10, 0.10, 0.80), (0.02, 0.60, 0.38))):       # class-pair shares per type
        k = m // 2
        c = torch.multinomial(torch.tensor([aa, an, nn]), k, replacement=True, generator=g)
        u = torch.where(c == 2, pick(neg, k), pick(pos, k))
        v = torch.where(c == 0, pick(pos, k), pick(neg, k))
        us.append(u), vs.append(v), ts.append(torch.full((k,), t))
    u, v, t = torch.cat(us), torch.cat(vs), torch.cat(ts)
    lo, hi = torch.minimum(u, v), torch.maximum(u, v)
    key, first = np.unique((lo * n + hi).numpy(), return_index=True)
    first = torch.from_numpy(first)[torch.from_numpy(key // n != key % n)]
    lo, hi, t = lo[first], hi[first], t[first]
    habit = torch.sigmoid(1.5 * (1 - 2 * y.float()) + torch.randn(n, generator=g))
    node = (torch.rand(lo.numel(), generator=g) < habit[lo] * habit[hi]).long()
    coin = (torch.rand(lo.numel(), generator=g) < 0.3).long()
    src, dst = torch.cat([lo, hi]), torch.cat([hi, lo])
    twice = lambda a: torch.cat([a, a])
    marks = {'type': (twice(t), ['J > 0', 'J < 0']), 'node habit': (twice(node), ['off', 'on']), 'coin': (twice(coin), ['off', 'on'])}
    return x, y, torch.ones(n, dtype=torch.bool), src, dst, marks


def _compact(value, names):
    """Renumber the values that occur to 0..R-1."""
    present = torch.unique(value).tolist()
    remap = torch.full((max(present) + 1,), -1, dtype=torch.long)
    remap[torch.tensor(present)] = torch.arange(len(present))
    return remap[value], [names[p] for p in present]


def penn94_attributes(x):
    """Decode the six one-hot blocks (status, major, second major, dorm, year, high school); 0 = missing in the raw file."""
    rows, cols = x.nonzero(as_tuple=True)
    assert rows.numel() == 6 * x.shape[0]
    cols = cols.view(-1, 6)
    start = cols.min(0).values
    return cols - start[None]


def load(name):
    """x, labels, known, src, dst (directed copies, no self-loops) and {mark: (value per directed copy, value names)}."""
    if name == 'synthetic':
        return synthetic()
    import gadbench
    import pair_evidence
    from z2_audit import RELATIONS, reciprocity_covariate, relation_covariate
    graph = gadbench.load_graph(name, verbose=False)
    src, dst = graph.edges()
    off = src != dst
    x, y, known = graph.ndata['feature'].float(), graph.ndata['label'].long(), gadbench.known_label_mask(graph)
    y = torch.where(known, y, torch.zeros_like(y))
    marks = {}
    if name in RELATIONS:
        pattern, names = relation_covariate(name, graph)
        marks['relation pattern'] = _compact(pattern[off], names)
        for i, letter in enumerate(RELATIONS[name][2]):
            marks['in relation ' + letter] = ((pattern[off] >> i) & 1, ['no', 'yes'])
    if name in pair_evidence.RATED:
        _, _, pair = pair_evidence.ratings(name, graph)
        pair = pair[off]
        marks['rating'] = _compact(torch.where(pair < 0, 0, torch.where(pair <= 0.2, 1, 2)), {0: 'negative', 1: '+1 to +2', 2: 'above +2'})
    if name in pair_evidence.RATED or name == 'elliptic':
        marks['reciprocity'] = ((pair_evidence.direction(name, graph)[off] == 3).long(), ['one-way', 'reciprocal'])
    if name in ('weibo', 'tolokers', 'questions'):
        value, _ = reciprocity_covariate(name, graph)
        marks['reciprocity'] = ((value[off] == 1).long(), ['one-way', 'reciprocal'])
    if 'recip' in graph.edata and name == 'genius':
        marks['reciprocity'] = (graph.edata['recip'].bool()[off].long(), ['one-way', 'reciprocal'])
    if name == 'penn94':
        attr = penn94_attributes(x)
        for col, label in ((3, 'dorm'), (4, 'year'), (1, 'major'), (5, 'high school'), (0, 'status')):
            a, b = attr[src[off], col], attr[dst[off], col]
            marks['same ' + label] = _compact(torch.where((a == 0) | (b == 0), 2, (a == b).long()), {0: 'differ', 1: 'match', 2: 'missing'})
    if name == 'twitch_gamers':
        lang = x[:, 5]
        marks['same language'] = ((lang[src[off]] == lang[dst[off]]).long(), ['differ', 'match'])
        rank = torch.argsort(torch.argsort(x[:, 2])).float() / x.shape[0]
        gap = (rank[src[off]] - rank[dst[off]]).abs()
        cut = torch.quantile(gap[torch.randperm(gap.numel(), generator=torch.Generator().manual_seed(0))[:1_000_000]], torch.tensor([1 / 3, 2 / 3]))
        marks['account-creation gap'] = (torch.bucketize(gap, cut), ['small', 'medium', 'large'])
    marks = {k: _compact(v[0], dict(enumerate(v[1]))) for k, v in marks.items()}
    marks = {k: v for k, v in marks.items() if len(v[1]) > 1}
    return x, y, known, src[off], dst[off], marks


# ---------------------------------------------------------------- beliefs
def fit_logreg(Z, y, l2=1e-4):
    w = torch.zeros(Z.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=100, history_size=10, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Z @ w + b, y) + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def edge_beliefs(x, y, known, src, dst, ps, pd, extra=None, folds=5, seed=0):
    """Out-of-fold, out-of-edge belief of ps[i] for the labeled directed copy ps[i] -> pd[i]."""
    n, f = x.shape
    deg = torch.bincount(src, minlength=n).float()
    A = torch.sparse_coo_tensor(torch.stack([src, dst]), 1.0 / deg[src], (n, n)).coalesce()
    px = torch.sparse.mm(A, x)
    std = lambda a: (a.mean(0), a.std(0).clamp(min=1e-6))
    (mx, sx), (mp, sp) = std(x), std(px)
    ld = torch.log1p(deg)[:, None]
    blocks = [(x - mx) / sx, (px - mp) / sp, (ld - ld.mean()) / ld.std().clamp(min=1e-6)]
    if extra is not None:
        blocks.append((extra - extra.mean(0)) / extra.std(0).clamp(min=1e-6))
    Z = torch.cat(blocks, 1)
    del blocks, px
    idx = known.nonzero().ravel()
    fold = torch.full((n,), -1, dtype=torch.long)
    fold[idx[torch.randperm(idx.numel(), generator=torch.Generator().manual_seed(seed))]] = torch.arange(idx.numel()) % folds
    logit = torch.zeros(ps.numel())
    yf = y.float()
    for k in range(folds):
        train = known & (fold != k)
        w, b = fit_logreg(Z[train], yf[train])
        node = Z @ w + b
        wp = w[f:2 * f]
        p_u = Z[:, f:2 * f] @ wp                                  # the Px part of the logit
        x_v = ((x - mp) / sp) @ wp                                # what one neighbour's feature contributes to it
        sel = fold[ps] == k
        u, v = ps[sel], pd[sel]
        d = deg[u]
        logit[sel] = torch.where(d > 1, node[u] + (p_u[u] - x_v[v]) / (d - 1).clamp(min=1), node[u] - p_u[u])
    return torch.sigmoid(logit)


# ---------------------------------------------------------------- statistics
def interaction(mark, cell, yu, yv, R, C):
    """Per mark value: Mantel-Haenszel log odds ratio over the cells, its variance, and the directed count."""
    t = np.bincount(((mark * C + cell) * 2 + yu) * 2 + yv, minlength=R * C * 4).reshape(R, C, 2, 2).astype(np.float64)
    a, d, b, c = t[..., 1, 1], t[..., 0, 0], t[..., 1, 0], t[..., 0, 1]
    T = np.maximum(a + b + c + d, 1.0)
    Rk, Sk, Pk, Qk = a * d / T, b * c / T, (a + d) / T, (b + c) / T
    Rs, Ss = Rk.sum(1), Sk.sum(1)
    ok = (Rs > 0) & (Ss > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        J = np.where(ok, np.log(Rs / Ss), np.nan)
        var = (Pk * Rk).sum(1) / (2 * Rs ** 2) + (Pk * Sk + Qk * Rk).sum(1) / (2 * Rs * Ss) + (Qk * Sk).sum(1) / (2 * Ss ** 2)
    return J, np.where(ok, 2.0 * var, np.nan), t.sum((1, 2, 3))            # each pair is counted twice: variance doubled


def cochran_q(J, var, use):
    use = use & np.isfinite(J) & np.isfinite(var) & (var > 0)
    if use.sum() < 2:
        return np.nan, 0
    w = 1.0 / var[use]
    mean = (w * J[use]).sum() / w.sum()
    return float((w * (J[use] - mean) ** 2).sum()), int(use.sum()) - 1


def audit(name, perms, seed, bins):
    t0 = time.time()
    x, y, known, src, dst, marks = load(name)
    n = x.shape[0]
    if not marks:
        return {'dataset': name, 'skipped': 'no mark with two values'}
    lab = (known[src] & known[dst]).nonzero().ravel()
    ps, pd = src[lab], dst[lab]
    key = ps * n + pd
    order = torch.argsort(key)
    rev = order[torch.searchsorted(key[order], pd * n + ps)]              # the copy v -> u of each copy u -> v
    assert bool((ps[rev] == pd).all() and (pd[rev] == ps).all())
    yu, yv = y[ps].numpy(), y[pd].numpy()
    pairs = lab.numel() // 2
    B = bins or (5 if pairs >= 20000 else 3 if pairs >= 2000 else 2)
    deg = torch.bincount(src, minlength=n).float().clamp(min=1)
    profile = torch.cat([torch.stack([torch.bincount(src[v == r], minlength=n).float() / deg for r in range(1, len(names))], 1)
                         for v, names in marks.values()], 1)
    cells = {}
    for version, extra in (('features', None), ('+ mark profile', profile)):
        a = edge_beliefs(x, y, known, src, dst, ps, pd, extra=extra, seed=seed)
        cut = torch.unique(torch.quantile(a[torch.randperm(a.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]].double(),
                                          torch.linspace(0, 1, B + 1, dtype=torch.double)[1:-1]))
        bu = torch.bucketize(a.double(), cut)
        cells[version] = ((bu * B + bu[rev]).numpy(), B * B)
        from sklearn.metrics import roc_auc_score
        node_first = np.unique(ps.numpy(), return_index=True)[1]
        cells[version + ' auc'] = float(roc_auc_score(yu[node_first], a.numpy()[node_first])) if 0 < yu[node_first].mean() < 1 else float('nan')
    rec = {'dataset': name, 'labeled_pairs': pairs, 'heterophily': float((yu != yv).mean()), 'bins': B,
           'belief_auc': {v: cells[v + ' auc'] for v in ('features', '+ mark profile')}, 'marks': {}}
    one = (np.zeros(lab.numel(), dtype=np.int64), 1)
    obs = {}
    for mname, (value, names) in marks.items():
        m = value[lab].numpy()
        R = len(names)
        Jm, vm, cnt = interaction(m, one[0], yu, yv, R, 1)
        use = cnt / 2 >= MIN_PAIRS
        het = np.array([(yu[m == r] != yv[m == r]).mean() if (m == r).any() else np.nan for r in range(R)])
        out = {'values': names, 'pairs': (cnt / 2).tolist(), 'heterophily': het.tolist(), 'J_marginal': Jm.tolist(), 'se_marginal': np.sqrt(vm).tolist(), 'used': use.tolist()}
        for version in ('features', '+ mark profile'):
            J, var, _ = interaction(m, cells[version][0], yu, yv, R, cells[version][1])
            q, df = cochran_q(J, var, use)
            out[version] = {'J': J.tolist(), 'se': np.sqrt(var).tolist(), 'Q': q, 'df': df, 'p_chi2': float(chi2.sf(q, df)) if df else float('nan')}
            obs[(mname, version)] = (q, use, R)
        rec['marks'][mname] = out
    # within-node permutation of the marks over all incident edges
    by_src = torch.argsort(src, stable=True).numpy()
    src_sorted = src.numpy()[by_src].astype(np.float64)
    inv = np.empty(by_src.size, dtype=np.int64)
    inv[by_src] = np.arange(by_src.size)
    pos = inv[lab.numpy()]                                                  # where each labeled copy sits in the sorted order
    rng = np.random.default_rng(seed)
    first, rev_np = (ps < pd).numpy(), rev.numpy()
    null = {k: [] for k in obs}
    nullJ = {k: [] for k in obs}
    sorted_marks = {mname: value.numpy()[by_src] for mname, (value, _) in marks.items()}
    for _ in range(perms):
        shuffle = np.argsort(src_sorted + rng.random(src_sorted.size))
        coin = rng.random(first.size) < 0.5
        own = np.where(first, coin, ~coin[rev_np])                         # exactly one endpoint of each pair assigns the mark
        for mname in marks:
            m = sorted_marks[mname][shuffle][pos]
            m = np.where(own, m, m[rev_np])
            for version in ('features', '+ mark profile'):
                q0, use, R = obs[(mname, version)]
                J, var, _ = interaction(m, cells[version][0], yu, yv, R, cells[version][1])
                null[(mname, version)].append(cochran_q(J, var, use)[0])
                nullJ[(mname, version)].append(J)
    for (mname, version), (q0, use, R) in obs.items():
        qs = np.array(null[(mname, version)], dtype=np.float64)
        qs = qs[np.isfinite(qs)]
        o = rec['marks'][mname][version]
        o['p_perm_Q'] = float((1 + (qs >= q0).sum()) / (1 + qs.size)) if np.isfinite(q0) and qs.size else float('nan')
        o['Q_null_mean'] = float(qs.mean()) if qs.size else float('nan')
        JN, Jo = np.array(nullJ[(mname, version)])[:, use], np.array(o['J'])[use]
        JN = JN[np.isfinite(JN).all(1)]
        o['p_perm'], o['J_null_mean'], o['J_null_sd'] = float('nan'), [float('nan')] * R, [float('nan')] * R
        if use.sum() >= 2 and np.isfinite(Jo).all() and JN.shape[0] >= 20:
            cN, co = JN - JN.mean(1, keepdims=True), Jo - Jo.mean()             # the profile of J over the values, centred
            mu, sd = cN.mean(0), cN.std(0, ddof=1).clip(min=1e-9)
            T0, TN = (((co - mu) / sd) ** 2).sum(), (((cN - mu) / sd) ** 2).sum(1)
            o['p_perm'] = float((1 + (TN >= T0).sum()) / (1 + TN.size))
            full = lambda a: [float(a[int(use[:i].sum())]) if use[i] else float('nan') for i in range(R)]
            o['J_null_mean'], o['J_null_sd'] = full(JN.mean(0)), full(JN.std(0, ddof=1))
    for mname, out in rec['marks'].items():
        ps_ = [out[v]['p_perm'] for v in ('features', '+ mark profile')]
        out['pass'] = bool(all(np.isfinite(p) and p <= 0.01 for p in ps_))
    rec['perms'], rec['time_s'] = perms, time.time() - t0
    return rec


# ---------------------------------------------------------------- report
def _num(v, fmt='{:+.2f}'):
    return 'n/a' if v is None or not np.isfinite(v) else fmt.format(v)


def _p(v):
    return 'n/a' if v is None or not np.isfinite(v) else ('< 0.001' if v < 0.001 else '{:.3f}'.format(v))


def summarize(out_dir):
    recs = [json.load(open(os.path.join(out_dir, f))) for f in sorted(os.listdir(out_dir)) if f.endswith('.json')]
    lines = ['# A1: edge-type interaction audit', '',
             'J = log odds ratio of the class table of the labeled pairs with that mark value (J < 0: endpoints agree less than chance). '
             'Cells: quantile bins of the two out-of-edge node beliefs. Permutation: marks permuted within each node. '
             'Pass: permutation p at most 0.01 with both versions of the cells. Values with fewer than {} labeled pairs are left out of the tests.'.format(MIN_PAIRS), '']
    head = ['| Dataset | Mark | Value | Labeled pairs | Heterophilic | J marginal | J inside feature cells (± SE) | J inside feature + profile cells | same, marks permuted | Homogeneity p (chi-square) | Permutation p, feature cells | Permutation p, + profile cells | Verdict |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    lines += head
    for rec in recs:
        if 'marks' not in rec:
            lines.append('| {} | none | | | | | | | | | | | skipped: {} |'.format(rec['dataset'], rec.get('skipped', '')))
            continue
        for mname, o in rec['marks'].items():
            f, g = o['features'], o['+ mark profile']
            for i, value in enumerate(o['values']):
                first = i == 0
                small = '' if o['used'][i] else ' (too few)'
                lines.append('| {} | {} | {} | {:,.0f}{} | {} | {} | {} ± {} | {} | {} | {} | {} | {} | {} |'.format(
                    rec['dataset'] if first else '', mname if first else '', value, o['pairs'][i], small, _num(o['heterophily'][i], '{:.3f}'), _num(o['J_marginal'][i]),
                    _num(f['J'][i]), _num(f['se'][i], '{:.2f}'), _num(g['J'][i]), _num(g['J_null_mean'][i]) if g['J_null_mean'] else 'n/a',
                    _p(f['p_chi2']) if first else '', _p(f['p_perm']) if first else '', _p(g['p_perm']) if first else '',
                    ('**pass**' if o['pass'] else 'fail') if first else ''))
    lines += ['', '| Dataset | Labeled pairs | Heterophilic | Belief cells per side | Node AUROC of the beliefs (features / + profile) | Permutations | Time |', '| --- | --- | --- | --- | --- | --- | --- |']
    for rec in recs:
        if 'marks' in rec:
            lines.append('| {} | {:,} | {:.3f} | {} | {:.3f} / {:.3f} | {} | {:.0f} s |'.format(rec['dataset'], rec['labeled_pairs'], rec['heterophily'], rec['bins'],
                                                                                    rec['belief_auc']['features'], rec['belief_auc']['+ mark profile'], rec['perms'], rec['time_s']))
    text = '\n'.join(lines) + '\n'
    open(os.path.join(out_dir, 'summary.md'), 'w').write(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='synthetic')
    p.add_argument('--out_dir', type=str, default='../../output/sr/a1_audit')
    p.add_argument('--perms', type=int, default=500)
    p.add_argument('--bins', type=int, default=0, help='belief bins per side; 0 = by the number of labeled pairs')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--summarize', type=str, default='')
    args = p.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    for name in args.datasets.split(','):
        rec = audit(name, args.perms, args.seed, args.bins)
        json.dump(rec, open(os.path.join(args.out_dir, name + '.json'), 'w'))
        print('{}: {} marks, {:.0f} s'.format(name, len(rec.get('marks', {})), rec.get('time_s', 0)), flush=True)
    summarize(args.out_dir)


if __name__ == '__main__':
    main()
