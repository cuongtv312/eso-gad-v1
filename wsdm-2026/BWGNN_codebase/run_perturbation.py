"""Robustness to calibration error: the stability theorems measured on a trained model.

Paper statements (same theorems in both versions of the paper):
    icml_ESO_GAD   Theorem 5 (degree-free stability of the operator), Theorem 7 (robustness of the representation),
                   Section 6 "Robustness to edge-calibration errors" and its figure
    icml-theory    Theorems "stab" and "repr" of Appendix C.4

Per split: Phase 1 once (the paper's cross-fitted calibrator), then for every fixed strength eta Phase 2 is trained once
on the clean scores q and frozen. The scores are then perturbed,

    q_eps = clip(q + U(-eps, eps), 0, 1)    one draw per unordered pair (the scores stay symmetric), self-loops untouched,

and only the operator is exchanged. Reported per (split, eta, eps):

    q_inf        ||q - q_eps||_inf                       (the horizontal axis of the figure is eta * q_inf)
    eps_loc      max_u mean_v |q_uv - q_eps,uv|          (the local error of the theorem; eps_loc <= q_inf)
    delta        max_u sum_v |W_uv - W'_uv| / D_uu
    dL           ||L_eta(q) - L_eta(q_eps)||_2           (power iteration)
    bound_L      3 delta + delta^2                       dL <= bound_L is the stability theorem
    bound_delta  2 eta eps_loc / gamma                   delta <= bound_delta is its second statement
    dZ           ||Z(q) - Z(q_eps)||_F / ||H0||_F
    bound_Z      2 max_k Lambda_k (3 delta + delta^2)    dZ <= bound_Z is the representation theorem; the factor 2 is the
                                                         code's kernel normalization (BWGNN's coefficients carry no 1/2)
    AUROC, AUPRC, RecK of the frozen model under the perturbed operator

    python run_perturbation.py --datasets synthetic --splits 0-1 --device cpu --out_dir /tmp/perturbation     # check
    python run_perturbation.py --datasets amazon,yelp,tolokers,questions --out_dir ../../output/phase1/perturbation
    python run_perturbation.py --summarize ../../output/phase1/perturbation

A run on a benchmark graph is an experiment: start it only when the author asks. The run exits with an error if a
bound is violated.
"""
import argparse
import json
import math
import os
import time

import dgl.function as fn
import numpy as np
import torch

import gadbench
import main_gadbench as mg
from ec_sbwgnn import build_signed_normalized_weight
from run_esogad_c import load

ETAS = '0.25,0.5,0.75,1.0'
EPSILONS = '0,0.05,0.1,0.2,0.3'


def perturb(graph, q, eps, seed):
    """clip(q + U(-eps, eps), 0, 1), one draw per unordered pair, self-loops kept at their value."""
    if eps == 0:
        return q.clone()
    src, dst = graph.edges()
    pair = mg.undirected_pair_index(graph).to(q.device)
    noise = (torch.rand(int(pair.max()) + 1, generator=torch.Generator().manual_seed(seed)) * 2 - 1) * eps
    out = (q + noise.to(q.device)[pair]).clamp(0.0, 1.0)
    return torch.where((src == dst).to(q.device), q, out)


def node_sum(graph, values):
    return torch.zeros(graph.num_nodes(), device=values.device, dtype=values.dtype).index_add_(0, graph.edges()[1], values)


@torch.no_grad()
def spectral_norm(graph, weight, iters=200, tol=1e-7, seed=0):
    """Largest absolute eigenvalue of the symmetric matrix with entries `weight` on the edges (power iteration)."""
    if float(weight.abs().max()) == 0:
        return 0.0
    v = torch.randn(graph.num_nodes(), 1, generator=torch.Generator().manual_seed(seed)).to(weight.device)
    v, prev = v / v.norm(), 0.0
    with graph.local_scope():
        graph.edata['w'] = weight.reshape(-1, 1)
        for _ in range(iters):
            graph.ndata['x'] = v
            graph.update_all(fn.u_mul_e('x', 'w', 'm'), fn.sum('m', 'y'))
            y = graph.ndata['y']
            graph.ndata['x'] = y                                  # two applications: converges also when +s and -s are both extreme
            graph.update_all(fn.u_mul_e('x', 'w', 'm'), fn.sum('m', 'y'))
            y = graph.ndata['y']
            norm = math.sqrt(float(y.norm()))
            if norm < 1e-30:
                return 0.0
            v = y / y.norm()
            if abs(norm - prev) < tol * max(1.0, prev):
                break
            prev = norm
    return norm


@torch.no_grad()
def representation(model, feat, q, eta):
    """(H0, Z, logits, normalized weights, W, D) of a frozen model under the operator L_eta(q)."""
    w_norm, W, D = build_signed_normalized_weight(model.g, q, eta, model.self_loop_mask)
    h0 = model.encode(feat)
    outs = model.channels(h0, w_norm)
    g = model.gate()
    z = torch.cat([torch.sqrt(g[k].clamp(min=1e-12)) * outs[k] for k in range(model.num_channels)], dim=-1)
    return h0, z, model.linear4(model.act(model.linear3(z))), w_norm.squeeze(-1), W, D


def run(args):
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    etas = [float(x) for x in args.etas.split(',')]
    epsilons = [float(x) for x in args.epsilons.split(',')]
    os.makedirs(args.out_dir, exist_ok=True)
    violations = 0
    for name in [d.strip() for d in args.datasets.split(',')]:
        graph, known = load(name)
        labels = graph.ndata['label']
        graph_dev, labels_dev = graph.to(device), labels.to(device)
        feat = graph_dev.ndata['feature']
        deg = node_sum(graph_dev, torch.ones(graph_dev.num_edges(), device=device))
        path = os.path.join(args.out_dir, name + '.jsonl')
        done = {(r['split'], r['eta']) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        for split in mg.parse_trials(args.splits):
            if all((split, eta) in done for eta in etas):
                continue
            seed = gadbench.trial_seed(split)
            masks = gadbench.split_masks(graph, split)
            test_mask = masks[2].to(device)
            y_test = labels[masks[2]].numpy()
            cfg = mg.default_config(hid_dim=args.hid_dim, order=args.order, lambda_g=args.lambda_g, epochs=args.epochs, patience=args.patience)
            gadbench.set_seed(seed)
            q, _, _ = mg.calibrate(graph, labels.cpu(), masks[0].cpu(), cfg, seed, device, known)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            noisy = {eps: perturb(graph_dev, q, eps, seed * 1000 + i) for i, eps in enumerate(epsilons)}
            lam = 2 * max(args.order / 2.0 * (args.order + 1) / 2.0 * math.comb(args.order, k) for k in range(args.order + 1))
            for eta in etas:
                if (split, eta) in done:
                    continue
                t0 = time.time()
                gadbench.set_seed(seed)
                cfg_eta = mg.default_config(fix_eta=True, eta_init=eta, hid_dim=args.hid_dim, order=args.order, lambda_g=args.lambda_g,
                                            epochs=args.epochs, patience=args.patience)
                _, model = mg.train_node_model(graph_dev, labels_dev, masks, q, cfg_eta, device, return_model=True)
                model.eval()
                eta_t = torch.tensor(eta, device=device)
                h0, z, _, wn, W, D = representation(model, feat, q, eta_t)
                gamma = min(1.0, float((D / deg).min()))
                for eps in epsilons:
                    _, z2, logits2, wn2, W2, _ = representation(model, feat, noisy[eps], eta_t)
                    diff = (q - noisy[eps]).abs()
                    delta = float((node_sum(graph_dev, (W - W2).abs()) / D).max())
                    score = gadbench.evaluate(y_test, logits2.softmax(1)[:, 1][test_mask])
                    row = {'dataset': name, 'split': split, 'eta': eta, 'epsilon': eps, 'q_inf': float(diff.max()),
                           'eps_loc': float((node_sum(graph_dev, diff) / deg).max()), 'gamma': gamma, 'delta': delta,
                           'dL': spectral_norm(graph_dev, wn2 - wn), 'bound_L': 3 * delta + delta ** 2,
                           'dZ': float((z - z2).norm() / h0.norm().clamp(min=1e-12)), 'bound_Z': lam * (3 * delta + delta ** 2),
                           'AUROC': score['AUROC'], 'AUPRC': score['AUPRC'], 'RecK': score['RecK']}
                    row['bound_delta'] = 2 * eta * row['eps_loc'] / gamma
                    bad = [k for k, b in (('dL', 'bound_L'), ('delta', 'bound_delta'), ('dZ', 'bound_Z')) if row[k] > row[b] * (1 + 1e-4) + 1e-6]
                    violations += len(bad)
                    with open(path, 'a') as f:
                        f.write(json.dumps(row) + '\n')
                    print('{} split {} eta {:.2f} eps {:.2f} | eta*q_inf {:.3f}  dL {:.4f} <= {:.4f}  delta {:.4f} <= {:.4f}  dZ {:.4f} <= {:.4f}  AUPRC {:.4f}{}'.format(
                        name, split, eta, eps, eta * row['q_inf'], row['dL'], row['bound_L'], delta, row['bound_delta'], row['dZ'], row['bound_Z'],
                        row['AUPRC'], '   VIOLATED: ' + ', '.join(bad) if bad else ''), flush=True)
                print('  eta {:.2f}: {:.1f} s'.format(eta, time.time() - t0), flush=True)
    if violations:
        raise SystemExit('{} bound violations'.format(violations))


def summarize(out_dir):
    for fn_ in sorted(f for f in os.listdir(out_dir) if f.endswith('.jsonl')):
        rows = [json.loads(l) for l in open(os.path.join(out_dir, fn_))]
        splits = len({r['split'] for r in rows})
        print('\n### {} ({} splits)\n'.format(fn_[:-6], splits))
        print('| eta | eps | eta x q_inf | dL | dL / bound | delta / bound | dZ | dZ / bound | AUPRC | change |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
        for eta in sorted({r['eta'] for r in rows}):
            clean = np.mean([r['AUPRC'] for r in rows if r['eta'] == eta and r['epsilon'] == 0])
            for eps in sorted({r['epsilon'] for r in rows}):
                sel = [r for r in rows if r['eta'] == eta and r['epsilon'] == eps]
                m = lambda k: float(np.mean([r[k] for r in sel]))
                ratio = lambda a, b: max((r[a] / r[b] if r[b] > 0 else 0.0) for r in sel)
                print('| {:.2f} | {:.2f} | {:.3f} | {:.4f} | {:.2f} | {:.2f} | {:.4f} | {:.3f} | {:.2f} | {:+.2f} |'.format(
                    eta, eps, eta * m('q_inf'), m('dL'), ratio('dL', 'bound_L'), ratio('delta', 'bound_delta'), m('dZ'), ratio('dZ', 'bound_Z'),
                    100 * m('AUPRC'), 100 * (m('AUPRC') - clean)))
    print('\nRatios are the largest over the splits; a ratio above 1 would contradict the theorem.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=str, default='synthetic')
    p.add_argument('--splits', type=str, default='0-9')
    p.add_argument('--etas', type=str, default=ETAS)
    p.add_argument('--epsilons', type=str, default=EPSILONS)
    p.add_argument('--hid_dim', type=int, default=64)
    p.add_argument('--order', type=int, default=2)
    p.add_argument('--lambda_g', type=float, default=0.01)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=50)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='../../output/phase1/perturbation')
    p.add_argument('--summarize', type=str, default=None)
    args = p.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        run(args)
        summarize(args.out_dir)


if __name__ == '__main__':
    main()
