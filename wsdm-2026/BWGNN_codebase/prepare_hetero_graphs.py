"""Builds Genius, Minesweeper, Penn94 and Twitch-Gamers in the format of the GADBench files (run with `python -I`).

Raw files (untracked, wsdm-2026/datasets_raw/hetero/<name>/): genius.mat and Penn94.mat from the LINKX repository
(CUAI/Non-Homophily-Large-Scale), minesweeper.npz from yandex-research/heterophilous-graphs, large_twitch_*.csv from
SNAP (twitch_gamers.zip). Only arrays and CSV text are read (no pickles).

Graph: undirected simple graph (both directions stored, no self-loops; the loader adds them). Label 1 is the positive
class: marked account (Genius), mine (Minesweeper), gender code 2 (Penn94), mature content (Twitch-Gamers); nodes
without a label get 0 and are in no split. Splits: Minesweeper's ten shipped 50 / 25 / 25 splits; for the LINKX graphs
ten random 50 / 25 / 25 splits of the labeled nodes with seeds 0-9 (LINKX's proportions; its own split files are
pickled and are not read). All 20 split columns hold these standard splits (columns 10-19 repeat 0-9). For Genius the
edge field `recip` marks pairs that are present in both directions in the raw directed file.

    python -I prepare_hetero_graphs.py --raw_dir ../datasets_raw/hetero --out_dir ../GADBench-master/datasets
"""
import argparse
import csv
import os

import dgl
import numpy as np
import scipy.io
import scipy.sparse as sp
import torch
from dgl.data.utils import save_graphs


def build(name, n, src, dst, feat, label, out_dir, masks=None, seeds=range(10)):
    src, dst = np.asarray(src, np.int64), np.asarray(dst, np.int64)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    A = sp.coo_matrix((np.ones(src.size, np.float32), (src, dst)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    S = A.maximum(A.T).tocoo()                                    # both directions, one entry per ordered pair
    recip = np.asarray(A.multiply(A.T).tocsr()[S.row, S.col]).ravel() > 0
    g = dgl.graph((torch.from_numpy(S.row.astype(np.int64)), torch.from_numpy(S.col.astype(np.int64))), num_nodes=n)
    label = np.asarray(label).astype(np.int64)
    labeled = label >= 0
    g.ndata['feature'] = torch.from_numpy(np.asarray(feat, np.float32))
    g.ndata['label'] = torch.from_numpy(np.where(labeled, label, 0))
    g.edata['recip'] = torch.from_numpy(recip)
    if masks is None:
        tr, va, te = (np.zeros((n, 10), bool) for _ in range(3))
        idx = np.nonzero(labeled)[0]
        for c, seed in enumerate(seeds):
            perm = np.random.RandomState(seed).permutation(idx)
            a, b = int(0.5 * idx.size), int(0.75 * idx.size)
            tr[perm[:a], c], va[perm[a:b], c], te[perm[b:], c] = True, True, True
    else:
        tr, va, te = (np.asarray(m).astype(bool).T for m in masks)
    for key, m in (('train_masks', tr), ('val_masks', va), ('test_masks', te)):
        g.ndata[key] = torch.from_numpy(np.concatenate([m, m], 1))
    save_graphs(os.path.join(out_dir, name), [g])
    y = label[labeled]
    print('{}: {:,} nodes, {:,} undirected pairs, {} features, {:,} labeled, {:.1f}% positive, {:.1f}% of the pairs reciprocal in the raw file'.format(
        name, n, S.nnz // 2, g.ndata['feature'].shape[1], int(labeled.sum()), 100 * y.mean(), 100 * recip.mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw_dir', default='../datasets_raw/hetero')
    p.add_argument('--out_dir', default='../GADBench-master/datasets')
    p.add_argument('--names', default='minesweeper,genius,penn94,twitch_gamers')
    args = p.parse_args()
    R = args.raw_dir
    for name in args.names.split(','):
        if name == 'minesweeper':
            z = np.load(os.path.join(R, name, 'minesweeper.npz'), allow_pickle=False)
            build(name, z['node_features'].shape[0], z['edges'][:, 0], z['edges'][:, 1], z['node_features'], z['node_labels'], args.out_dir,
                  masks=(z['train_masks'], z['val_masks'], z['test_masks']))
        elif name == 'genius':
            m = scipy.io.loadmat(os.path.join(R, name, 'genius.mat'))
            build(name, int(m['num_nodes'].item()), m['edge_index'][0], m['edge_index'][1], m['node_feat'], m['label'].ravel(), args.out_dir)
        elif name == 'penn94':
            m = scipy.io.loadmat(os.path.join(R, name, 'Penn94.mat'))
            A = sp.coo_matrix(m['A'])
            info = m['local_info'].astype(np.int64)
            label = info[:, 1] - 1                                 # gender: 0 missing -> -1
            cols = []
            for c in (0, 2, 3, 4, 5, 6):                          # one-hot of the other attributes, as in LINKX
                _, inv = np.unique(info[:, c], return_inverse=True)
                cols.append(np.eye(inv.max() + 1, dtype=np.float32)[inv])
            build(name, info.shape[0], A.row, A.col, np.concatenate(cols, 1), label, args.out_dir)
        elif name == 'twitch_gamers':
            rows = list(csv.DictReader(open(os.path.join(R, name, 'large_twitch_features.csv'))))
            n = len(rows)
            langs = {l: i for i, l in enumerate(sorted({r['language'] for r in rows}))}
            feat = np.zeros((n, 7), np.float64)
            label = np.zeros(n, np.int64)
            for r in rows:
                i = int(r['numeric_id'])
                feat[i] = [float(r['views']), float(r['life_time']), float(r['created_at'].replace('-', '')), float(r['updated_at'].replace('-', '')),
                           float(r['dead_account']), float(langs[r['language']]), float(r['affiliate'])]
                label[i] = int(r['mature'])
            feat = (feat - feat.mean(0)) / np.maximum(feat.std(0), 1e-9)
            e = np.loadtxt(os.path.join(R, name, 'large_twitch_edges.csv'), delimiter=',', skiprows=1, dtype=np.int64)
            build(name, n, e[:, 0], e[:, 1], feat, label, args.out_dir)


if __name__ == '__main__':
    main()
