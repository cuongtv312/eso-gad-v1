"""Toy check: can a local-chart latent model replace the one-hop edge classifier? (Phase 1 only, NOT a benchmark)
Data: clustered camouflage graph; each community c has its own chart (origin o_c, k tangent directions with large
variance); anomalies are displaced by a global delta. 100 labels (20 anomalies)."""
import numpy as np, scipy.sparse as sp, sys, warnings
sys.path.insert(0, "/home/claude/sim"); from toy import make_graph, signed_op, phase2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")

def edge_post(lu, lv, C):                       # Theorem A on charts; C = (paa, pan, pnn)
    a = np.stack([np.log(C[0]) + lu + lv, np.log(C[1]) + lu, np.log(C[1]) + lv, np.log(C[2]) + 0*lu])
    a -= a.max(0); g = np.exp(a); return g/g.sum(0)   # rows: aa, an(u anomalous), na, nn

def run(seed, tau=2.0, lam=9.0, k=3, dnorm=2.5, d=16, iters=6, known_prior=0.08, kappa=2.0):
    rng = np.random.default_rng(seed); A, y = make_graph(rng, csize=60); n = A.shape[0]
    comm_of = None
    # recover communities from make_graph's rng stream is messy; build charts on 2-hop balls instead and
    # generate contexts by spectral-free trick: connected components of the normal-normal graph = communities
    from scipy.sparse.csgraph import connected_components
    nn = np.where(y == 0)[0]; _, lab_c = connected_components(A[nn][:, nn]); comm = np.zeros(n, int); comm[nn] = lab_c
    for a in np.where(y == 1)[0]:
        nb = A[a].indices; nb = nb[y[nb] == 0]; comm[a] = np.bincount(comm[nb]).argmax()
    nc = comm.max()+1
    O = rng.normal(size=(nc, d))*tau; Tm = [np.linalg.qr(rng.normal(size=(d, k)))[0] for _ in range(nc)]
    delta = rng.normal(size=d); delta *= dnorm/np.linalg.norm(delta)
    X = O[comm] + y[:, None]*delta + rng.normal(size=(n, d))
    for c in range(nc):
        idx = np.where(comm == c)[0]; X[idx] += (rng.normal(size=(len(idx), k))*np.sqrt(lam)) @ Tm[c].T
    lab = np.r_[rng.choice(np.where(y == 1)[0], 20, replace=False), rng.choice(np.where(y == 0)[0], 80, replace=False)]
    lm = np.zeros(n, bool); lm[lab] = True
    U, V = sp.triu(A, 1).nonzero(); ts = (y[U] != y[V]).astype(float); E0 = ~lm[U] & ~lm[V]
    res = {}
    def met(q): return roc_auc_score(ts[E0], q[E0]), average_precision_score(ts[E0], q[E0]), np.mean((q[E0]-ts[E0])**2)
    # --- baseline: current one-hop descriptor + Eq. (9) targets
    t = np.full(len(U), np.nan); lu_, lv_ = lm[U], lm[V]
    t[lu_ & lv_] = ts[lu_ & lv_]; t[lu_ & ~lv_] = y[U][lu_ & ~lv_]; t[~lu_ & lv_] = y[V][~lu_ & lv_]
    Xs = (X - X.mean(0))/X.std(0)
    cos = (Xs[U]*Xs[V]).sum(1)/np.linalg.norm(Xs[U], axis=1)/np.linalg.norm(Xs[V], axis=1)
    F = np.c_[np.abs(Xs[U]-Xs[V]), Xs[U]*Xs[V], cos]; tr = ~np.isnan(t)
    for name, cw in [("one-hop (weighted)", "balanced"), ("one-hop (unweighted)", None)]:
        m = LogisticRegression(C=0.1, max_iter=3000, class_weight=cw).fit(F[tr], t[tr]); res[name] = met(m.predict_proba(F)[:, 1])
    # --- chart model
    B = (A + sp.eye(n)); B2 = ((B @ B) > 0).astype(float).tocsr()          # 2-hop balls
    pa = known_prior; C0 = np.array([pa*pa, pa*(1-pa), (1-pa)**2])
    def charts(p):
        w = 1 - p; G = np.zeros((n, d, d)); Oh = np.zeros((n, d))
        for u in range(n):
            nb = B2[u].indices; ww = w[nb] + 1e-6; o = (ww[:, None]*X[nb]).sum(0)/ww.sum(); R = X[nb] - o
            S = (R*ww[:, None]).T @ R/ww.sum(); ev, evec = np.linalg.eigh(S)
            s2 = max(ev[:-k].mean(), 1e-3); lamk = np.maximum(ev[-k:], s2); Tk = evec[:, -k:]
            G[u] = (np.eye(d) - (Tk*((lamk - s2)/lamk)) @ Tk.T)/s2; Oh[u] = o     # Woodbury for T diag(lam-s2) T' + s2 I
        return Oh, G
    def gls_delta(p, Oh, G, mask=None):
        w = p if mask is None else p*mask
        M = np.einsum('u,uij->ij', w, G); b = np.einsum('u,uij,uj->i', w, G, X - Oh); return np.linalg.solve(M + 1e-6*np.eye(d), b)
    def llr(dl, Oh, G): return np.einsum('i,uij,uj->u', dl, G, X - Oh - dl/2)
    def em(use_charts=True, iters=iters, flat=False, upd_delta=True, upd_C=True, upd_chart=True, anchor=0.0):
        p = np.full(n, pa); p[lab] = y[lab]; C = C0.copy()
        if flat: Oh = np.tile(X.mean(0), (n, 1)); G = np.tile(np.linalg.inv(np.cov(X.T)), (n, 1, 1))
        else: Oh, G = charts(np.where(lm, y, pa).astype(float))
        dl = gls_delta(lm*(y == 1).astype(float), Oh, G)                 # init from the 20 labeled anomalies
        for it in range(iters):
            l = llr(dl, Oh, G); lc = l.copy(); lc[lab] = np.where(y[lab] == 1, 40.0, -40.0)   # clamp labels
            g = edge_post(lc[U], lc[V], C)
            num = np.bincount(U, g[0]+g[1], n) + np.bincount(V, g[0]+g[2], n); deg = np.bincount(U, minlength=n) + np.bincount(V, minlength=n)
            p = num/np.maximum(deg, 1); p[lab] = y[lab]
            if upd_C: C = np.array([g[0].mean(), (g[1]+g[2]).mean()/2, g[3].mean()]); C = np.maximum(C, 1e-5); C /= (C[0]+2*C[1]+C[2])
            if it < iters-1:
                if not flat and upd_chart: Oh, G = charts(p)
                if upd_delta: dl = gls_delta(p*(1 + anchor*lm), Oh, G)
                else: dl = gls_delta(lm*(y == 1).astype(float), Oh, G)
        l = llr(dl, Oh, G); g = edge_post(l[U], l[V], C)                 # final scoring: nothing clamped
        em.last = (Oh, G, dl)
        return g[1]+g[2], l
    q_chart, l_chart = em(); res["chart EM (all updates)"] = met(q_chart)
    q_c0, _ = em(iters=1); res["chart, 1 pass"] = met(q_c0)
    q_a, _ = em(upd_delta=False); res["chart EM, delta from labels"] = met(q_a)
    q_b, _ = em(upd_delta=False, upd_C=False); res["chart EM, charts only"] = met(q_b)
    q_c, _ = em(anchor=50.0); res["chart EM, anchored delta"] = met(q_c)
    from sklearn.neural_network import MLPClassifier
    mm = MLPClassifier((64,), alpha=1e-2, max_iter=400, random_state=0).fit(F[tr], t[tr]); res["one-hop MLP"] = met(mm.predict_proba(F)[:, 1])
    q_chart = q_a; _, l_chart = em(upd_delta=False)
    unl = ~lm; nm = lambda sc: (roc_auc_score(y[unl], sc[unl]), average_precision_score(y[unl], sc[unl]), 0)
    op = lambda q: signed_op(A, U, V, 1 - 2*q)[0]
    Xl = np.c_[X, l_chart]
    res["N: unsigned (BWGNN-like)"] = nm(phase2(op(np.zeros(len(U))), X, y, lab))
    res["N: signed, one-hop scores"] = nm(phase2(op(mm.predict_proba(F)[:, 1]), X, y, lab))
    res["N: signed, chart scores"] = nm(phase2(op(q_chart), X, y, lab))
    res["N: chart evidence l_u alone"] = nm(l_chart)
    res["N: unsigned + l_u as feature"] = nm(phase2(op(np.zeros(len(U))), Xl, y, lab))
    res["N: signed chart + l_u feature"] = nm(phase2(op(q_chart), Xl, y, lab))
    res["N: signed, oracle signs"] = nm(phase2(op(ts), X, y, lab))
    Oh, G, dl = em.last; Rc = np.einsum('uij,uj->ui', G, X - Oh - dl/2)     # chart coordinates (precision-weighted residual)
    res["N: chart coords, unsigned"] = nm(phase2(op(np.zeros(len(U))), Rc, y, lab))
    res["N: chart coords, signed chart"] = nm(phase2(op(q_chart), Rc, y, lab))
    res["N: chart coords, signed oracle"] = nm(phase2(op(ts), Rc, y, lab))
    ecov = kappa*ts + rng.normal(size=len(U))                       # edge-specific covariate (label-free observable)
    lc = l_chart.copy(); C = C0.copy()
    anom_lab = lm & (y == 1); inc = (anom_lab[U] & ~lm[V]) | (anom_lab[V] & ~lm[U])
    m0, m1 = ecov.mean(), ecov[inc].mean()                           # init: edges at labeled anomalies are mostly heterophilic
    for it in range(8):
        lcl = lc.copy(); lcl[lab] = np.where(y[lab] == 1, 40.0, -40.0)
        a = np.stack([np.log(C[0]) + lcl[U] + lcl[V], np.log(C[1]) + lcl[U], np.log(C[1]) + lcl[V], np.log(C[2]) + 0*lcl[U]])
        lr = (m1 - m0)*ecov - (m1**2 - m0**2)/2; a[1] += lr; a[2] += lr; a -= a.max(0); g = np.exp(a); g /= g.sum(0)
        qh = g[1] + g[2]; m1 = (qh*ecov).sum()/qh.sum(); m0 = ((1-qh)*ecov).sum()/(1-qh).sum()
        C = np.array([g[0].mean(), qh.mean()/2, g[3].mean()]); C = np.maximum(C, 1e-5); C /= (C[0]+2*C[1]+C[2])
    a = np.stack([np.log(C[0]) + lc[U] + lc[V], np.log(C[1]) + lc[U], np.log(C[1]) + lc[V], np.log(C[2]) + 0*lc[U]])
    lr = (m1 - m0)*ecov - (m1**2 - m0**2)/2; a[1] += lr; a[2] += lr; a -= a.max(0); g = np.exp(a); g /= g.sum(0); q_cov = g[1] + g[2]
    res["chart + edge covariate prior"] = met(q_cov)
    res["N: chart coords, signed chart+cov"] = nm(phase2(op(q_cov), Rc, y, lab))
    res["N: raw feats, signed chart+cov"] = nm(phase2(op(q_cov), X, y, lab))
    res["N: chart coords, MLP-free readout"] = nm(LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit(Rc[lab], y[lab]).decision_function(Rc))
    q_flat, _ = em(flat=True); res["flat EM (global metric)"] = met(q_flat)
    # --- oracle charts and parameters: Bayes rule of the model
    lo = np.zeros(n)
    for c in range(nc):
        idx = np.where(comm == c)[0]; S = (Tm[c]*lam) @ Tm[c].T + np.eye(d); lo[idx] = (X[idx] - O[c] - delta/2) @ np.linalg.solve(S, delta)
    Ct = np.array([np.mean((y[U] == 1) & (y[V] == 1)), ts.mean()/2, np.mean((y[U] == 0) & (y[V] == 0))])
    g = edge_post(lo[U], lo[V], Ct); res["oracle chart (Bayes)"] = met(g[1]+g[2])
    # interface quantities for the chart model: within-node resolution and correlation with the truth
    c_hat = 1 - 2*q_chart; s_true = 1 - 2*ts; rho = []
    for u in rng.choice(np.where(y == 1)[0], 150, replace=False):
        e = np.r_[np.where(U == u)[0], np.where(V == u)[0]]
        if c_hat[e].std() > 1e-6 and s_true[e].std() > 0: rho.append(np.corrcoef(c_hat[e], s_true[e])[0, 1])
    rho = np.array(rho); res["_rho_anom"] = (rho.mean(), (rho > 0).mean(), np.mean(rho[rho > 0]**2) if (rho > 0).any() else 0)
    return res

if __name__ == "__main__":
    R = [run(s) for s in range(5)]
    for k in R[0]:
        v = np.array([r[k] for r in R]); 
        if k.startswith("_"): print(f"anomalies with mixed edges: mean within-node corr {v[:,0].mean():.3f}; share with corr>0 {v[:,1].mean():.3f}; mean rho_+^2 among those {v[:,2].mean():.3f}"); continue
        if k.startswith("N:"): print(f"{k:32s} node AUROC {v[:,0].mean():.3f}  AUPRC {v[:,1].mean():.3f}  (sd {v[:,1].std():.3f})"); continue
        print(f"{k:26s} edge AUROC {v[:,0].mean():.3f}  AP {v[:,1].mean():.3f}  Brier {v[:,2].mean():.4f}   (sd AP {v[:,1].std():.3f})")
