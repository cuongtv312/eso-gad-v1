"""Toy check: can eta be learned from the local manifold with an auxiliary loss? (synthetic, CPU, NOT a benchmark)

Idea. Under the chart model the off-manifold evidence is class-centred, l_u ~ N(ybar_u D_u^2 / 2, D_u^2), so for an
edge the product  s_hat_uv = 4 l_u l_v / (D_u^2 D_v^2)  is an unbiased, label-free estimate of the true sign
ybar_u ybar_v. The auxiliary loss asks the operator weight to predict it,

    L_aux(alpha, beta) = sum over edges (alpha + beta * c_hat_uv - s_hat_uv)^2,     c_hat = 1 - 2 q_hat,

and eta = beta / (alpha + beta) is the strength of Theorem N7 (the weights 1 - 2 eta q_hat are proportional to
alpha + beta c_hat). The loss is quadratic in two numbers and is summed over all edges, so nothing can interpolate
it and it has no start value. Restricting the sum to the r-hop ball of a node gives a local strength eta_u.

The estimate is only unbiased if the scores and the target do not share feature noise. The whitened chart
coordinates are split into two blocks: scores from block A, target (and propagated signal) from block B.

Data. Communities of 60 nodes, each with its own origin and three high-variance tangent directions; 8% camouflaged
anomalies displaced by a common delta; 100 labels (20 anomalies) used only to estimate delta. Charts are fitted
label-free on r-hop balls, r = 1 or 2.

    python eta_manifold_aux_toy.py             # about a minute on the CPU
"""
import numpy as np
import scipy.sparse as sp

D, K = 16, 3


def make_graph(seed, n=3000, csize=60, rate=0.08, lam=9.0, tau=2.0, dnorm=2.5):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    comm = rng.permutation(n) // csize
    members = [np.where((comm == c) & (y == 0))[0] for c in range(comm.max() + 1)]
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
    X = rng.normal(size=(comm.max() + 1, D))[comm] * tau + y[:, None] * delta + rng.normal(size=(n, D))
    for c in range(comm.max() + 1):
        idx = np.where(comm == c)[0]
        T = np.linalg.qr(rng.normal(size=(D, K)))[0]
        X[idx] += (rng.normal(size=(len(idx), K)) * np.sqrt(lam)) @ T.T
    lab = np.r_[rng.choice(anomalies, 20, replace=False), rng.choice(np.where(y == 0)[0], 80, replace=False)]
    return A, X, y, lab, rng


def ball_matrix(A, r):
    B = (A + sp.eye(A.shape[0])).tocsr()
    M = B.copy()
    for _ in range(r - 1):
        M = M @ B
    M.data[:] = 1.0
    return M.tocsr()


def fit_charts(X, ball):
    """Label-free charts: ball mean, top-K local directions, isotropic remainder; small balls shrink to the pooled local covariance."""
    n = X.shape[0]
    covs, origins, sizes = np.zeros((n, D, D)), np.zeros((n, D)), np.zeros(n)
    for u in range(n):
        nb = ball[u].indices
        origins[u] = X[nb].mean(0); R = X[nb] - origins[u]
        covs[u] = R.T @ R / len(nb); sizes[u] = len(nb)
    pooled = (covs * sizes[:, None, None]).sum(0) / sizes.sum()
    whiten = np.zeros((n, D, D))
    for u in range(n):
        S = (sizes[u] * covs[u] + D * pooled) / (sizes[u] + D)
        ev, evec = np.linalg.eigh(S)
        s2 = max(ev[:-K].mean(), 1e-3)
        scale = np.r_[np.full(D - K, s2), np.maximum(ev[-K:], s2)] ** -0.5
        whiten[u] = (evec * scale) @ evec.T                      # Sigma_u^-1/2
    return origins, whiten


def evidence(X, origins, whiten, delta, block):
    """Off-manifold evidence restricted to a block of whitened coordinates, and its Mahalanobis scale D^2."""
    z = np.einsum('uij,uj->ui', whiten, X - origins)[:, block]
    w = (whiten @ delta)[:, block]
    return (w * (z - w / 2)).sum(1), (w * w).sum(1)


def posterior_het(lu, lv, pa):
    """Theorem N1 with the independence prior (paa, pan, pnn) = (pa^2, pa(1-pa), (1-pa)^2)."""
    a = np.stack([2 * np.log(pa) + lu + lv, np.log(pa * (1 - pa)) + lu, np.log(pa * (1 - pa)) + lv,
                  2 * np.log(1 - pa) + 0 * lu])
    a -= a.max(0); g = np.exp(a); g /= g.sum(0)
    return g[1] + g[2]


def strength(c_hat, s_hat, weight=None):
    """Minimizer of the auxiliary loss and the strength eta = beta / (alpha + beta), with beta clipped at 0."""
    w = np.ones_like(c_hat) if weight is None else weight
    mc, ms = np.average(c_hat, weights=w), np.average(s_hat, weights=w)
    beta = np.average((c_hat - mc) * (s_hat - ms), weights=w) / max(np.average((c_hat - mc) ** 2, weights=w), 1e-12)
    alpha = ms - beta * mc
    beta = max(beta, 0.0)
    return (beta / (alpha + beta) if alpha + beta > 1e-9 else np.inf), alpha, beta


def deflection(U, V, q, eta, signal, y, eta_node=None):
    """One signed step on the class-centred signal; separation of the classes over all nodes (analysis only)."""
    n = len(y)
    e = eta if eta_node is None else (eta_node[U] + eta_node[V]) / 2
    w = 1 - 2 * e * q
    num = np.bincount(U, w * signal[V], n) + np.bincount(V, w * signal[U], n) + signal
    den = np.bincount(U, np.abs(w), n) + np.bincount(V, np.abs(w), n) + 1
    z = num / den
    a, b = z[y == 1], z[y == 0]
    return (a.mean() - b.mean()) / np.sqrt((a.var() * len(a) + b.var() * len(b)) / n)


def deflection_chart_weights(U, V, q, l, d2, y, tau=1.0):
    """One step with the variance-aware weights of Proposition N8, kappa_v = tau * D_v^2 / 4 taken from the chart of
    the sending node, on the raw evidence l (mean ybar D^2 / 2, variance D^2). No strength parameter at tau = 1."""
    n = len(y); c = 1 - 2 * q
    w_from_v = c / (1 + tau * d2[V] / 4 * (1 - c ** 2)); w_from_u = c / (1 + tau * d2[U] / 4 * (1 - c ** 2))
    num = np.bincount(U, w_from_v * l[V], n) + np.bincount(V, w_from_u * l[U], n) + l
    den = np.bincount(U, np.abs(w_from_v), n) + np.bincount(V, np.abs(w_from_u), n) + 1
    z = num / den
    a, b = z[y == 1], z[y == 0]
    return (a.mean() - b.mean()) / np.sqrt((a.var() * len(a) + b.var() * len(b)) / n)


def run(seed, r):
    A, X, y, lab, rng = make_graph(seed)
    n = len(y); U, V = sp.triu(A, 1).nonzero()
    ball = ball_matrix(A, r)
    origins, whiten = fit_charts(X, ball)
    anom = lab[y[lab] == 1]
    G = np.einsum('uij,ukj->uik', whiten, whiten)                          # Sigma_u^-1
    delta = np.linalg.solve(G[anom].sum(0), np.einsum('uij,uj->i', G[anom], X[anom] - origins[anom]))
    perm = rng.permutation(D); blk_a, blk_b = perm[:D // 2], perm[D // 2:]
    s_true = (1 - 2 * (y[U] != y[V])).astype(float)
    grid = np.linspace(0, 3, 61)
    out = {}

    def target(lb, db, calibrate):
        """Label-free product target; with `calibrate`, the evidence is first shifted and scaled so that the
        labeled anomalies and labeled normal nodes have means +1 and -1 (two numbers from the training labels)."""
        if not calibrate:
            return 4 * lb[U] * lb[V] / (db[U] * db[V])
        m1, m0 = lb[lab][y[lab] == 1].mean(), lb[lab][y[lab] == 0].mean()
        t = (lb - (m1 + m0) / 2) / ((m1 - m0) / 2)
        return t[U] * t[V]

    def one(tag, delta_used, split=True, shuffle=False, calibrate=False, swap=False):
        blocks = [(blk_a, blk_b)] + ([(blk_b, blk_a)] if swap else [])
        if not split:
            blocks = [(np.arange(D), np.arange(D))]
        fits = []
        for b_score, b_target in blocks[::-1]:                           # the first orientation is evaluated below
            la, _ = evidence(X, origins, whiten, delta_used, b_score)
            lb, db = evidence(X, origins, whiten, delta_used, b_target)
            q = posterior_het(la[U], la[V], 0.08)
            if shuffle:
                q = q[rng.permutation(len(q))]
            c_hat = 1 - 2 * q
            s_hat = target(lb, db, calibrate)
            fits.append((strength(c_hat, s_hat)[0], strength(c_hat, s_true)[0]))
        eta_aux = float(np.mean([f[0] for f in fits]))
        eta_true = float(np.mean([f[1] for f in fits]))                  # the same fit with the true signs (analysis only)
        signal = lb / np.sqrt(db)
        curve = np.array([deflection(U, V, q, e, signal, y) for e in grid])
        res = dict(eta_aux=eta_aux, eta_true=eta_true, eta_best=grid[curve.argmax()], j0=curve[0],
                   j_aux=deflection(U, V, q, min(eta_aux, 3.0), signal, y), j_best=curve.max(),
                   j_true=deflection(U, V, q, min(eta_true, 3.0), signal, y), j_one=deflection(U, V, q, 1.0, signal, y),
                   j_chart=deflection_chart_weights(U, V, q, lb, db, y), d2=float(db.mean()))
        if tag == 'split':                                                # local strength on the r-hop ball of each node
            inc = sp.csr_matrix((np.ones(2 * len(U)), (np.r_[U, V], np.r_[np.arange(len(U)), np.arange(len(U))])), shape=(n, len(U)))
            edges_in_ball = (ball @ inc).tocsr(); edges_in_ball.data[:] = 1.0
            prior = 50.0                                                  # pseudo-edges that pull a ball towards the global fit
            feats = np.stack([np.ones_like(c_hat), c_hat, c_hat ** 2, s_hat, c_hat * s_hat, s_true, c_hat * s_true], 1)
            sums = edges_in_ball @ feats
            glob = feats.mean(0)
            def local(col_s, col_cs):
                tot = sums[:, 0] + prior
                mc = (sums[:, 1] + prior * glob[1]) / tot; ms = (sums[:, col_s] + prior * glob[col_s]) / tot
                var = (sums[:, 2] + prior * glob[2]) / tot - mc ** 2
                beta = np.maximum(((sums[:, col_cs] + prior * glob[col_cs]) / tot - mc * ms) / np.maximum(var, 1e-9), 0)
                alpha = ms - beta * mc
                return np.clip(np.where(alpha + beta > 1e-9, beta / (alpha + beta), 3.0), 0, 3)
            eta_u, eta_u_true = local(3, 4), local(5, 6)
            res.update(j_local=deflection(U, V, q, None, signal, y, eta_node=eta_u), eta_local_sd=eta_u.std(),
                       local_corr=np.corrcoef(eta_u, eta_u_true)[0, 1],
                       j_local_true=deflection(U, V, q, None, signal, y, eta_node=eta_u_true))
        out[tag] = res

    one('split', delta)
    one('split, calibrated', delta, calibrate=True)
    one('split, calibrated, both ways', delta, calibrate=True, swap=True)
    one('no split', delta, split=False)
    one('no split, calibrated', delta, split=False, calibrate=True)
    one('split, shuffled scores', delta, shuffle=True)
    one('split, cal., shuffled scores', delta, shuffle=True, calibrate=True, swap=True)
    null = rng.normal(size=D); null *= np.linalg.norm(delta) / np.linalg.norm(null)
    one('split, random direction', null)
    one('no split, random direction', null, split=False)
    return out


if __name__ == '__main__':
    for r in (1, 2):
        results = [run(seed, r) for seed in range(5)]
        print('\nCharts on {}-hop balls, 5 seeds (mean, sd over seeds in brackets)'.format(r))
        print('{:28s} {:>14s} {:>16s} {:>12s} | {:>7s} {:>7s} {:>7s} {:>7s} {:>7s} {:>8s}'.format(
            'setting', 'eta, aux loss', 'eta, true signs', 'eta, best J', 'J(0)', 'J(aux)', 'J(true)', 'J(1)', 'J(best)', 'J(chart)'))
        for tag in results[0]:
            m = lambda key: np.mean([x[tag][key] for x in results]); s = lambda key: np.std([x[tag][key] for x in results])
            finite = [x[tag]['eta_aux'] for x in results if np.isfinite(x[tag]['eta_aux'])]
            print('{:28s} {:>7.2f} ({:.2f}) {:>9.2f} ({:.2f}) {:>12.2f} | {:7.3f} {:7.3f} {:7.3f} {:7.3f} {:7.3f} {:8.3f}'.format(
                tag, np.mean(finite) if finite else np.nan, np.std(finite) if finite else np.nan, m('eta_true'), s('eta_true'),
                m('eta_best'), m('j0'), m('j_aux'), m('j_true'), m('j_one'), m('j_best'), m('j_chart')))
        print('mean D^2 of the target block: {:.2f}'.format(np.mean([x['split']['d2'] for x in results])))
        loc = lambda key: np.mean([x['split'][key] for x in results])
        print('local strength on the same balls: sd over nodes {:.2f}, correlation with the local fit on true signs {:.2f}; '
              'J = {:.3f} (local, aux), {:.3f} (local, true signs), against {:.3f} (global, aux)'.format(
                  loc('eta_local_sd'), loc('local_corr'), loc('j_local'), loc('j_local_true'), loc('j_aux')))
