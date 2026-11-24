"""Toy check: a local eta learned around a global, off-manifold estimate. (synthetic, CPU, NOT a benchmark)

Everything is fitted on the label-free sign target of Proposition N16, s_hat_uv = 4 l_u l_v / (D_u^2 D_v^2), with the
scores taken from one block of whitened chart coordinates and the target from the other (both orientations pooled).
After centring, c = c_hat - mean and s = s_hat - mean, the model for an edge is  s ~ slope_uv * c, in four nested levels:

    level 0   slope = 0                                   BWGNN: the scores are not used
    level 1   slope = beta_g                              one global strength from the off-manifold target
    level 2   slope = beta_g + theta' phi_uv              the strength as a function of off-manifold properties of
                                                          the two balls (amortised: a few global coefficients)
    level 3   level 2 + (b_u + b_v) / 2                   a correction per ball, shrunk towards level 2:
                                                          b_u = sum_ball c r / (sum_ball c^2 + lambda), r = s - level 2

A level is adopted only if it lowers the HELD-OUT auxiliary loss (5 folds over nodes; an edge is tested when both of
its endpoints are held out, and fitted when neither is). No label enters this choice: by N16 the auxiliary loss is an
unbiased estimate of the squared error against the true signs, up to a constant. lambda is chosen the same way.

Planted truth: the anomalies of half of the communities are displaced by the full delta, those of the other half by
`weak` times delta, so the scores are less reliable in the second half and the right strength is lower there.

    python eta_local_toy.py                # a few minutes on the CPU
"""
import numpy as np
import scipy.sparse as sp

from eta_manifold_aux_toy import D, K, ball_matrix, evidence, fit_charts, posterior_het

LAMBDAS = (64.0, 16.0, 4.0, 1.0, 0.25)          # in units of the median ball's sum of c^2


def make_graph(seed, n=6000, csize=60, rate=0.08, lam=9.0, tau=2.0, dnorm=3.5, weak=0.4):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    comm = rng.permutation(n) // csize
    nc = comm.max() + 1
    strong = rng.permutation(nc) < nc // 2                       # communities whose anomalies are fully displaced
    members = [np.where((comm == c) & (y == 0))[0] for c in range(nc)]
    anomalies = np.where(y == 1)[0]
    rows, cols = [], []
    for u in range(n):
        for _ in range(8):
            if y[u] == 1 and rng.random() < 0.25:
                v = rng.choice(anomalies)
            elif rng.random() < 0.9 and len(members[comm[u]]):
                v = rng.choice(members[comm[u]])
            else:
                v = rng.integers(n)
            if v != u:
                rows += [u, v]; cols += [v, u]
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)); A.data[:] = 1.0
    delta = rng.normal(size=D); delta *= dnorm / np.linalg.norm(delta)
    scale = np.where(strong[comm], 1.0, weak)
    X = rng.normal(size=(nc, D))[comm] * tau + (y * scale)[:, None] * delta + rng.normal(size=(n, D))
    for c in range(nc):
        idx = np.where(comm == c)[0]
        T = np.linalg.qr(rng.normal(size=(D, K)))[0]
        X[idx] += (rng.normal(size=(len(idx), K)) * np.sqrt(lam)) @ T.T
    lab = np.r_[rng.choice(anomalies, 20, replace=False), rng.choice(np.where(y == 0)[0], 80, replace=False)]
    return A, X, y, lab, strong[comm], rng


def fit_charts_weighted(X, ball, w):
    """fit_charts with node weights: nodes that look anomalous count less in the origin and covariance of a ball."""
    n = X.shape[0]
    covs, origins, sizes = np.zeros((n, D, D)), np.zeros((n, D)), np.zeros(n)
    for u in range(n):
        nb = ball[u].indices; ww = w[nb] + 1e-6
        origins[u] = (ww[:, None] * X[nb]).sum(0) / ww.sum(); R = X[nb] - origins[u]
        covs[u] = (R * ww[:, None]).T @ R / ww.sum(); sizes[u] = ww.sum()
    pooled = (covs * sizes[:, None, None]).sum(0) / sizes.sum()
    whiten = np.zeros((n, D, D))
    for u in range(n):
        S = (sizes[u] * covs[u] + D * pooled) / (sizes[u] + D)
        ev, evec = np.linalg.eigh(S)
        s2 = max(ev[:-K].mean(), 1e-3)
        whiten[u] = (evec * (np.r_[np.full(D - K, s2), np.maximum(ev[-K:], s2)] ** -0.5)) @ evec.T
    return origins, whiten


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def posterior_types(lu, lv, pa):
    """Posterior of (aa, an, na, nn) under the independence prior."""
    a = np.stack([2 * np.log(pa) + lu + lv, np.log(pa * (1 - pa)) + lu, np.log(pa * (1 - pa)) + lv,
                  2 * np.log(1 - pa) + 0 * lu])
    a -= a.max(0); g = np.exp(a)
    return g / g.sum(0)


def run(seed, r_chart=2, r_fit=2, robust=False, weak=0.4, scores='posterior', props='ball'):
    """scores: 'posterior' (heterophily posterior of N1) or 'touch' (probability that the edge touches an anomaly,
    which is what the draft's target on singly-labeled edges estimates: it marks anomaly-anomaly edges as heterophilic).
    props: 'ball' (off-manifold statistics of the two balls) or 'pair' (off-manifold position of the pair itself)."""
    A, X, y, lab, strong, rng = make_graph(seed, weak=weak)
    props_kind = props
    n = len(y); U, V = sp.triu(A, 1).nonzero(); m = len(U)
    ball = ball_matrix(A, r_chart)
    origins, whiten = fit_charts(X, ball)
    anom = lab[y[lab] == 1]
    G = np.einsum('uij,ukj->uik', whiten, whiten)
    delta = np.linalg.solve(G[anom].sum(0), np.einsum('uij,uj->i', G[anom], X[anom] - origins[anom]))
    if robust:                                  # second pass: charts refitted with suspected anomalies down-weighted
        l_all, _ = evidence(X, origins, whiten, delta, np.arange(D))
        p_anom = 1 / (1 + np.exp(-(l_all + np.log(0.08 / 0.92))))
        origins, whiten = fit_charts_weighted(X, ball, 1 - p_anom)
        G = np.einsum('uij,ukj->uik', whiten, whiten)
        delta = np.linalg.solve(G[anom].sum(0), np.einsum('uij,uj->i', G[anom], X[anom] - origins[anom]))
    perm = rng.permutation(D); blocks = (perm[:D // 2], perm[D // 2:])
    fit_ball = ball if r_fit == r_chart else ball_matrix(A, r_fit)
    size = np.asarray(fit_ball.sum(1)).ravel()
    inc = sp.csr_matrix((np.ones(2 * m), (np.r_[U, V], np.r_[np.arange(m), np.arange(m)])), shape=(n, m))
    in_ball = (fit_ball @ inc).tocsr(); in_ball.data[:] = 1.0     # edges with an endpoint in the ball of u

    # ---- observations: one per edge and orientation of the split --------------------------------------------------
    obs = []
    s_true = (1 - 2 * (y[U] != y[V])).astype(float)
    for b_score, b_target in (blocks, blocks[::-1]):
        la, da = evidence(X, origins, whiten, delta, b_score)
        lb, db = evidence(X, origins, whiten, delta, b_target)
        types = posterior_types(la[U], la[V], 0.08)
        c_hat = 1 - 2 * ((types[1] + types[2]) if scores == 'posterior' else (1 - types[3]))
        s_hat = 4 * lb[U] * lb[V] / (db[U] * db[V])
        # off-manifold properties of a ball, from the score block only (independent of the target's noise):
        # mean evidence, its second moment in units of D^2, and the mean Mahalanobis scale
        props = np.stack([zscore(fit_ball @ la / size), zscore(fit_ball @ (la ** 2 / da) / size), zscore(fit_ball @ da / size)], 1)
        phi = (props[U] + props[V]) / 2 if props_kind == 'ball' else np.stack([types[0], zscore(la[U] + la[V])], 1)
        obs.append(dict(c=c_hat - c_hat.mean(), s=s_hat - s_hat.mean(), t=s_true - s_true.mean(),
                        phi=phi, c_mean=c_hat.mean(), s_mean=s_hat.mean(), t_mean=s_true.mean()))

    def fit_levels(train, target='s'):
        """Fits levels 1 to 3 on the observations selected by `train` (a boolean mask over edges)."""
        num = sum((o['c'] * o[target])[train].sum() for o in obs); den = sum((o['c'] ** 2)[train].sum() for o in obs)
        beta_g = num / den
        Z = np.concatenate([np.c_[o['c'], o['c'][:, None] * o['phi']][train] for o in obs])
        theta = np.linalg.lstsq(Z, np.concatenate([o[target][train] for o in obs]), rcond=None)[0]
        scc = np.zeros(n); scr = np.zeros(n); scg = np.zeros(n)
        for o in obs:
            resid = o[target] - (theta[0] + o['phi'] @ theta[1:]) * o['c']
            scc += in_ball @ (o['c'] ** 2 * train); scr += in_ball @ (o['c'] * resid * train)
            scg += in_ball @ (o['c'] * (o[target] - beta_g * o['c']) * train)
        return beta_g, theta, scc, scr, scg

    def slopes(fit, lam_scale=None):
        """Per observation: the slope of each level. Level 3 for every lambda of the grid."""
        beta_g, theta, scc, scr, scg = fit
        unit = np.median(scc[scc > 0])
        out = []
        for o in obs:
            amort = theta[0] + o['phi'] @ theta[1:]
            local = {lam: amort + (scr / (scc + lam * unit))[U] / 2 + (scr / (scc + lam * unit))[V] / 2 for lam in LAMBDAS}
            around_g = {lam: beta_g + (scg / (scc + lam * unit))[U] / 2 + (scg / (scc + lam * unit))[V] / 2 for lam in LAMBDAS}
            out.append({0: np.zeros(m), 1: np.full(m, beta_g), 2: amort, **{('3', lam): v for lam, v in local.items()},
                        **{('3g', lam): v for lam, v in around_g.items()}})
        return out

    # ---- held-out auxiliary loss (no labels) and, for analysis, the same error against the true signs --------------
    fold = rng.integers(0, 5, n)
    keys = [0, 1, 2] + [('3', lam) for lam in LAMBDAS] + [('3g', lam) for lam in LAMBDAS]
    aux = {k: 0.0 for k in keys}; err = {k: 0.0 for k in keys}; oracle = {k: 0.0 for k in keys}; count = 0
    for k in range(5):
        held = fold == k
        train = ~held[U] & ~held[V]; test = held[U] & held[V]
        sl = slopes(fit_levels(train)); sl_or = slopes(fit_levels(train, target='t'))
        for o, s_o, s_or in zip(obs, sl, sl_or):
            for key in keys:
                aux[key] += ((o['s'] - s_o[key] * o['c']) ** 2)[test].sum()
                err[key] += ((o['t'] - s_o[key] * o['c']) ** 2)[test].sum()
                oracle[key] += ((o['t'] - s_or[key] * o['c']) ** 2)[test].sum()      # the same levels fitted to the true signs
        count += 2 * test.sum()
    aux = {k: v / count for k, v in aux.items()}; err = {k: v / count for k, v in err.items()}
    oracle = {k: v / count for k, v in oracle.items()}
    best_lam = min(LAMBDAS, key=lambda lam: aux[('3', lam)])
    chosen = min([0, 1, 2, ('3', best_lam)], key=lambda k: aux[k])

    # ---- final fit on all edges; strength by region against the fit to the true signs (analysis) --------------------
    everything = np.ones(m, bool)
    sl = slopes(fit_levels(everything)); sl_true = slopes(fit_levels(everything, target='t'))
    def eta_of(slope, o, mean_key):
        alpha = o[mean_key] - slope * o['c_mean']                 # weights alpha + slope * c_hat, as 1 - 2 eta q_hat
        return np.clip(slope / np.maximum(alpha + slope, 1e-6), 0, 3)
    region = {name: mask for name, mask in (('strong', strong[U] & strong[V]), ('weak', ~strong[U] & ~strong[V]))}
    eta = {}
    for name, mask in region.items():
        for key, label in ((1, 'global'), (2, 'amortised'), (('3', best_lam), 'local')):
            eta[(name, label)] = np.mean([eta_of(s_o[key], o, 's_mean')[mask].mean() for o, s_o in zip(obs, sl)])
        o = obs[0]; num = sum((o2['c'] * o2['t'])[mask].sum() for o2 in obs); den = sum((o2['c'] ** 2)[mask].sum() for o2 in obs)
        eta[(name, 'truth')] = float(np.mean([eta_of(num / den, o2, 't_mean') for o2 in obs]))
    kinds = {'nn': (y[U] == 0) & (y[V] == 0), 'an': y[U] != y[V], 'aa': (y[U] == 1) & (y[V] == 1)}
    sign = {}                                                     # mean fitted sign by true edge type (analysis)
    for name, mask in kinds.items():
        for key, label in ((1, 'global'), (2, 'amortised')):
            sign[(name, label)] = np.mean([(o['s_mean'] + s_o[key] * o['c'])[mask].mean() for o, s_o in zip(obs, sl)])
            sign[(name, label + ', true signs')] = np.mean([(o['t_mean'] + s_o[key] * o['c'])[mask].mean() for o, s_o in zip(obs, sl_true)])
    corr = np.mean([np.corrcoef(s_o[('3', best_lam)], st[('3', LAMBDAS[-1])])[0, 1] for s_o, st in zip(sl, sl_true)])
    corr2 = np.mean([np.corrcoef(s_o[2], st[('3', LAMBDAS[-1])])[0, 1] for s_o, st in zip(sl, sl_true)])
    return dict(sign=sign, aux=aux, err=err, oracle=oracle, best_lam=best_lam, chosen=chosen, eta=eta, corr_local=corr, corr_amort=corr2,
                target_sd=float(np.mean([o['s'].std() for o in obs])), edges=m, ball=float(size.mean()))


def report(title, **kw):
    results = [run(seed, **kw) for seed in range(5)]
    print('\n=== {} ===  ({} edges, balls of about {:.0f} nodes, target standard deviation {:.1f})'.format(
        title, results[0]['edges'], np.mean([r['ball'] for r in results]), np.mean([r['target_sd'] for r in results])))
    names = [(0, 'level 0: BWGNN'), (1, 'level 1: global'), (2, 'level 2: amortised')] + \
            [(('3', lam), 'level 3 around level 2, lambda {:g}'.format(lam)) for lam in (16.0, 1.0)] + \
            [(('3g', lam), 'level 3 around level 1, lambda {:g}'.format(lam)) for lam in (64.0, 16.0, 4.0, 1.0)]
    base = {k: np.array([r[k][0] for r in results]) for k in ('aux', 'err', 'oracle')}
    print('{:36s} {:>24s} {:>26s} {:>30s}'.format('change against level 0, held out', 'auxiliary loss', 'error against true signs',
                                                   'same level fitted to true signs'))
    for key, name in names:
        d = {k: np.array([r[k][key] for r in results]) - base[k] for k in base}
        print('{:36s} {:>14.4f} ({:.4f}) {:>16.4f} ({:.4f}) {:>20.4f} ({:.4f})'.format(
            name, d['aux'].mean(), d['aux'].std(), d['err'].mean(), d['err'].std(), d['oracle'].mean(), d['oracle'].std()))
    if kw.get('props') == 'pair':
        print('mean fitted sign by true edge type (truth: nn +1, an -1, aa +1):')
        for lab in ('global', 'amortised', 'global, true signs', 'amortised, true signs'):
            print('   {:24s} '.format(lab) + '  '.join('{} {:+.2f}'.format(name, np.mean([r['sign'][(name, lab)] for r in results]))
                                                      for name in ('nn', 'an', 'aa')))
        return
    print('mean strength by region:  ' + ';  '.join('{} {}'.format(name, ' / '.join(
        '{} {:.2f}'.format(lab, np.mean([r['eta'][(name, lab)] for r in results])) for lab in ('global', 'amortised', 'local', 'truth')))
        for name in ('strong', 'weak')))


if __name__ == '__main__':
    report('anomalies of half the communities displaced by 0.4 delta')
    report('the same, charts refitted with suspected anomalies down-weighted', robust=True)
    report('all communities alike (nothing local to find)', weak=1.0)
    report('all communities alike, robust charts', weak=1.0, robust=True)
    report('"touches an anomaly" scores, strength as a function of the pair\'s off-manifold position, robust charts',
           weak=1.0, robust=True, scores='touch', props='pair')
    report('heterophily-posterior scores, same pair properties, robust charts', weak=1.0, robust=True, props='pair')
