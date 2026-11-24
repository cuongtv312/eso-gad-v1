"""Numerical checks for the interface results (one-step setting of Theorem 4)."""
import numpy as np
rng = np.random.default_rng(1)
def J(th, c, sig2, mu2):            # formula of Theorem 4
    vs = sig2 + mu2*(1-c**2); return np.sqrt(mu2)*(th@c)/np.sqrt((th**2)@vs)
def Jmc(th, c, sig2, mu2, N=400000):  # Monte Carlo deflection, mu along e1, yu=+1
    s = np.where(rng.random((N, len(c))) < (1+c)/2, 1.0, -1.0)
    z = (s*np.sqrt(mu2) + rng.normal(size=s.shape)*np.sqrt(sig2)) @ th
    return z.mean()/z.std()
worst = dict(mc=0, cos=0, dom=np.inf, aff=0, feas=0); n_aff = 0
for trial in range(300):
    d = rng.integers(5, 40); sig2 = 1.0; mu2 = rng.choice([0.01, 0.25, 1.0, 4.0])
    p = rng.beta(0.6, 2.0, d); c = 1-2*p; c[0] = 1.0           # true posterior soft signs, self-loop first
    vs = sig2 + mu2*(1-c**2); ths = c/vs
    Js = J(ths, c, sig2, mu2)
    # miscalibrated scores: nonlinear distortion + noise
    qh = np.clip(p**rng.uniform(0.5, 2) + rng.normal(0, 0.15, d), 0, 1); qh[0] = 0; ch = 1-2*qh
    # (1) cosine identity and quadratic loss
    ip = lambda f, g: (vs*f*g).sum()
    for th in (ch, c, np.ones(d)):
        cos = ip(th, ths)/np.sqrt(ip(th, th)*ip(ths, ths))
        worst['cos'] = max(worst['cos'], abs(J(th, c, sig2, mu2) - Js*cos))
        t = ip(th, ths)/ip(th, th); loss = mu2*ip(t*th-ths, t*th-ths)
        worst['cos'] = max(worst['cos'], abs(Js**2 - J(th, c, sig2, mu2)**2 - loss))
    # (2) dominance: J* >= J(c) >= J(1)
    worst['dom'] = min(worst['dom'], Js - J(c, c, sig2, mu2), J(c, c, sig2, mu2) - J(np.ones(d), c, sig2, mu2))
    # (3) affine family: sup_eta J(1-2 eta qh)^2 = J(1)^2 + rho_+^2 (J*^2 - J(1)^2)
    etas = np.linspace(0, 60, 240001); TH = 1 - 2*etas[:, None]*qh[None]
    Jeta = np.sqrt(mu2)*(TH@c)/np.sqrt((TH**2)@vs); sup = Jeta.max()
    one = np.ones(d); m = lambda f: ip(f, one)/ip(one, one)
    chp, tsp = ch - m(ch), ths - m(ths); rho = ip(chp, tsp)/np.sqrt(ip(chp, chp)*ip(tsp, tsp))
    J1 = J(one, c, sig2, mu2); pred = np.sqrt(J1**2 + max(rho, 0)**2*(Js**2 - J1**2))
    beta = ip(chp, ths)/ip(chp, chp); alpha = m(ths) - beta*m(ch)
    if c.sum() > 0 and rho > 0 and alpha + beta > 0:
        worst['aff'] = max(worst['aff'], abs(sup - pred)/pred); n_aff += 1
    assert sup >= J1 - 1e-12
    if trial < 12: worst['mc'] = max(worst['mc'], abs(Jmc(ths, c, sig2, mu2) - Js)/Js)
print("Theorem 4 formula vs Monte Carlo, max rel err:", round(worst['mc'], 4))
print("cosine identity / quadratic loss, max abs err:", worst['cos'])
print("dominance min slack (must be >= 0):", worst['dom'])
print(f"affine-family sup formula, max rel err over {n_aff} feasible trials:", round(worst['aff'], 6))
# small-SNR gain = snr^2 * d * Var(c)
d = 20; p = rng.beta(0.6, 2, d); c = 1-2*p; mu2 = 1e-4
print("small-SNR gain check:", J(c, c, 1, mu2)**2 - J(np.ones(d), c, 1, mu2)**2, "vs", mu2*d*c.var())
# generalized Theorem A with node-wise covariance: calibration
N, dim = 300000, 6; delta = rng.normal(size=dim); P = np.array([0.004, 0.05, 0.05, 0.896])
k = rng.choice(4, N, p=P); yu = (k < 2).astype(float); yv = ((k == 0) | (k == 2)).astype(float)
def draw(y):
    T = np.linalg.qr(rng.normal(size=(dim, 2)))[0]; lam = np.array([9.0, 4.0]); S = (T*lam)@T.T + np.eye(dim)   # one chart per batch
    o = rng.normal(size=dim)*3; x = o + y[:, None]*delta + rng.multivariate_normal(np.zeros(dim), S, len(y))
    return (x - o - delta/2) @ np.linalg.solve(S, delta)
lu = np.concatenate([draw(yu[i::4]) for i in range(4)]); lv = np.concatenate([draw(yv[i::4]) for i in range(4)])
t = np.concatenate([(yu != yv)[i::4] for i in range(4)])
odds = 2*P[1]*np.cosh((lu-lv)/2)/(P[0]*np.exp((lu+lv)/2) + P[3]*np.exp(-(lu+lv)/2)); q = odds/(1+odds)
b = np.digitize(q, np.quantile(q, np.linspace(0, 1, 11))[1:-1])
print("generalized Thm A (node-wise charts) ECE:", round(sum(abs(q[b == i].mean()-t[b == i].mean())*(b == i).mean() for i in range(10)), 5))

# ---- checks added on Nov 25, 2026 (limits of N6 and N7) ----
# N6: J* = J(c) does not need constant c; hard signs (c in {+1, -1, 0}) are enough. J* = J(1) does need it.
c = np.array([1, 1, -1, -1, -1, 0.0]); vs = 1 + (1-c**2)
print("N6, c in {+1,-1,0}: J* - J(c) =", J(c/vs, c, 1, 1) - J(c, c, 1, 1), "| J(c) - J(1) =", round(J(c, c, 1, 1) - J(np.ones(6), c, 1, 1), 3))
# N7: (i) with sum c <= 0 the unsigned operator can be beaten although rho <= 0 (a large eta flips every weight);
#     (ii) with sum c > 0 and rho > 0, how often the best eta is above 1, the top of the implemented range.
cnt = dict(neg=0, neg_viol=0, pos=0, above1=0); lost = []
etas = np.linspace(0, 60, 60001)
for trial in range(4000):
    d = rng.integers(5, 40); mu2 = rng.choice([0.01, 0.25, 1.0, 4.0])
    p = rng.beta(2.0, 0.6, d) if trial % 2 else rng.beta(0.6, 2.0, d)     # odd trials: mostly heterophilic edges
    c = 1-2*p; c[0] = 1.0; vs = 1 + mu2*(1-c**2); ths = c/vs
    qh = rng.random(d) if trial % 3 == 0 else np.clip(p**rng.uniform(0.5, 2) + rng.normal(0, 0.15, d), 0, 1)
    qh[0] = 0; ch = 1-2*qh
    ip = lambda f, g: (vs*f*g).sum(); one = np.ones(d); m = lambda f: ip(f, one)/ip(one, one)
    chp, tsp = ch - m(ch), ths - m(ths); rho = ip(chp, tsp)/np.sqrt(ip(chp, chp)*ip(tsp, tsp))
    TH = 1 - 2*etas[:, None]*qh[None]; Je = np.sqrt(mu2)*(TH@c)/np.sqrt((TH**2)@vs)
    if c.sum() <= 0:
        cnt['neg'] += 1; cnt['neg_viol'] += int(rho <= 0 and Je.max() > Je[0] + 1e-6)
    elif rho > 0:
        cnt['pos'] += 1
        beta = ip(chp, ths)/ip(chp, chp); alpha = m(ths) - beta*m(ch); eta_star = beta/(alpha + beta)
        assert abs(J((1-eta_star)*one + eta_star*ch, c, 1, mu2) - Je.max()) < 1e-3*abs(Je.max()) or eta_star > 60
        if eta_star > 1:
            cnt['above1'] += 1; lost.append((Je.max()**2 - Je[etas <= 1].max()**2)/(Je.max()**2 - Je[0]**2))
print(f"N7, sum c <= 0: {cnt['neg']} nodes, of which rho <= 0 and still sup_eta J > J(1): {cnt['neg_viol']}")
print(f"N7, sum c > 0 and rho > 0: {cnt['pos']} nodes, best eta above 1 in {cnt['above1']}; "
      f"share of the attainable gain lost with eta capped at 1, mean over those: {np.mean(lost):.3f}")
