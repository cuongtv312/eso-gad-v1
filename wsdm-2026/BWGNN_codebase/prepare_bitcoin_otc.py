"""Build the Bitcoin-OTC fraud graph in the GADBench file format (self-contained; run with python -I).

Source: the REV2 release (Kumar et al., WSDM 2018), files otc_network.csv (rater, rated, rating in -10..10, time) and
otc_gt.csv (user, +1 benign / -1 fraudulent). The edge list is the SNAP graph soc-sign-bitcoinotc.

Ground truth, as REV2 defines it: benign users are the platform's founder and the users he rated at least +5;
fraudulent users are the ones these trusted users uniformly rated at most -5. THE LABELS ARE THEREFORE A FUNCTION OF
SOME OF THE EDGES. Checked on the files (Dec 2): the founder is user 1; the rule applied from him gives 36 trusted users
and 169 users rated only at -5 or less by them, all 169 among the 180 published fraudulent users; every published
fraudulent user is rated by at least one published benign user. Two graphs are written:

    bitcoin_otc         every rating kept. The label-defining ratings are in the graph: a circular benchmark, usable as
                        a positive control only (does the operator use pair evidence that is known to be there?)
    bitcoin_otc_clean   the ratings that can define a label removed: every rating GIVEN BY a labeled benign user TO a
                        labeled user (benign -> fraudulent and benign -> benign). Node features are recomputed without
                        them. Some labeled users are left with no rating at all, which itself marks them: the script
                        prints how many.

Stored like a GADBench file: one directed edge per rating (edata 'rating', 'time'), ndata 'feature' (12 label-free
behaviour statistics of the node's own ratings), 'label' (1 = fraudulent), 'mark' (labeled), and 20 split columns. Only
316 of the 5,881 users are labeled (180 fraudulent, 136 benign), so the GADBench split (100 labels with 20 anomalies)
does not fit; the splits here are stratified over the labeled users: columns 0-9 train 40% / val 20% / test 40%,
columns 10-19 train 20% / val 20% / test 60%.

    python -I prepare_bitcoin_otc.py --raw_dir ../datasets_raw/bitcoin_otc/rev2-data/otc --out_dir ../GADBench-master/datasets
"""
import argparse
import csv
import os

import dgl
import numpy as np
import torch
from dgl.data.utils import save_graphs

FEATURES = ('log out-degree', 'log in-degree', 'mean rating given', 'mean rating received', 'std rating given', 'std rating received',
            'negative share given', 'negative share received', 'first activity', 'last activity', 'log activity span (days)', 'reciprocated share')


def features(n, src, dst, rating, time):
    x = np.zeros((n, len(FEATURES)), dtype=np.float64)
    t0, t1 = time.min(), time.max()
    pairs = set(zip(src.tolist(), dst.tolist()))
    recip = np.array([(b, a) in pairs for a, b in zip(src.tolist(), dst.tolist())], dtype=np.float64)
    first, last = np.full(n, np.inf), np.full(n, -np.inf)
    for idx, col_deg, col_mean, col_std, col_neg in ((src, 0, 2, 4, 6), (dst, 1, 3, 5, 7)):
        deg = np.bincount(idx, minlength=n).astype(np.float64)
        s1 = np.bincount(idx, weights=rating / 10.0, minlength=n)
        s2 = np.bincount(idx, weights=(rating / 10.0) ** 2, minlength=n)
        neg = np.bincount(idx, weights=(rating < 0).astype(np.float64), minlength=n)
        safe = np.maximum(deg, 1.0)
        x[:, col_deg] = np.log1p(deg)
        x[:, col_mean] = s1 / safe
        x[:, col_std] = np.sqrt(np.maximum(s2 / safe - (s1 / safe) ** 2, 0.0))
        x[:, col_neg] = neg / safe
        np.minimum.at(first, idx, time)
        np.maximum.at(last, idx, time)
    active = np.isfinite(first)
    x[active, 8] = (first[active] - t0) / (t1 - t0)
    x[active, 9] = (last[active] - t0) / (t1 - t0)
    x[active, 10] = np.log1p((last[active] - first[active]) / 86400.0)
    out_deg = np.maximum(np.bincount(src, minlength=n), 1)
    x[:, 11] = np.bincount(src, weights=recip, minlength=n) / out_deg
    return x


def splits(labels, mark, fractions, seeds):
    n = labels.shape[0]
    masks = [np.zeros((n, len(seeds)), dtype=bool) for _ in range(3)]
    for c, seed in enumerate(seeds):
        rng = np.random.RandomState(seed)
        for cls in (0, 1):
            idx = rng.permutation(np.where(mark & (labels == cls))[0])
            a = int(round(fractions[0] * idx.size))
            b = a + int(round(fractions[1] * idx.size))
            masks[0][idx[:a], c], masks[1][idx[a:b], c], masks[2][idx[b:], c] = True, True, True
    return masks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raw_dir', type=str, required=True)
    p.add_argument('--out_dir', type=str, required=True)
    p.add_argument('--prefix', type=str, default='otc')
    p.add_argument('--name', type=str, default='bitcoin_otc')
    args = p.parse_args()
    rows = [(int(r[0]), int(r[1]), float(r[2]), float(r[3])) for r in csv.reader(open(os.path.join(args.raw_dir, args.prefix + '_network.csv'))) if r]
    gt = {int(r[0]): int(r[1]) for r in csv.reader(open(os.path.join(args.raw_dir, args.prefix + '_gt.csv'))) if r}
    users = sorted({r[0] for r in rows} | {r[1] for r in rows})
    index = {u: i for i, u in enumerate(users)}
    n = len(users)
    src = np.array([index[r[0]] for r in rows])
    dst = np.array([index[r[1]] for r in rows])
    rating = np.array([r[2] for r in rows])
    time = np.array([r[3] for r in rows])
    assert len(set(zip(src.tolist(), dst.tolist()))) == len(rows), 'a pair is rated twice'
    assert not (src == dst).any()
    missing = [u for u in gt if u not in index]
    labels, mark = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    for u, lab in gt.items():
        if u in index:
            mark[index[u]] = True
            labels[index[u]] = 1 if lab == -1 else 0              # -1 in the file = fraudulent (REV2's 'unfair')
    benign, fraud = mark & (labels == 0), mark & (labels == 1)
    received = lambda m: float(rating[m[dst]].mean())
    print('{}: {} users, {} ratings ({:.1f}% negative), {} labeled: {} fraudulent, {} benign; labeled users missing from the graph: {}'.format(
        args.name, n, len(rows), 100 * (rating < 0).mean(), int(mark.sum()), int(fraud.sum()), int(benign.sum()), len(missing)))
    print('mean rating received: fraudulent {:+.2f}, benign {:+.2f}, unlabeled {:+.2f}'.format(received(fraud), received(benign), received(~mark)))
    assert received(fraud) < 0 < received(benign), 'the label coding is not the one assumed'

    # the founder: the benign user whose ratings of at least +5 reach the most benign users
    reach = np.bincount(src[benign[dst] & (rating >= 5)], minlength=n) * benign
    founder = int(reach.argmax())
    defining = benign[src] & mark[dst]
    print('founder: user {} (rated {} of the {} other benign users at +5 or more); ratings removed in the clean graph: {} benign -> benign, {} benign -> fraudulent ({} of them at -5 or less); '
          '{:.1f}% of all ratings'.format(users[founder], int(reach[founder]), int(benign.sum()) - 1, int((benign[src] & benign[dst]).sum()), int((benign[src] & fraud[dst]).sum()),
                                          int((benign[src] & fraud[dst] & (rating <= -5)).sum()), 100 * defining.mean()))
    both = mark[src] & mark[dst]
    print('ratings between two labeled users: {} in all, {} after the label-defining ones are removed'.format(int(both.sum()), int((both & ~defining).sum())))

    seeds = [3407 + 10 * i for i in range(10)]
    full = splits(labels, mark, (0.4, 0.2), seeds)
    semi = splits(labels, mark, (0.2, 0.2), seeds)
    masks = [np.concatenate([full[k], semi[k]], axis=1) for k in range(3)]
    print('split column 10: train {} ({} fraudulent), val {} ({}), test {} ({})'.format(*[v for k in range(3) for v in (int(masks[k][:, 10].sum()), int(labels[masks[k][:, 10]].sum()))]))

    os.makedirs(args.out_dir, exist_ok=True)
    for suffix, keep in (('', np.ones(len(rows), dtype=bool)), ('_clean', ~defining)):
        g = dgl.graph((torch.tensor(src[keep]), torch.tensor(dst[keep])), num_nodes=n)
        g.edata['rating'] = torch.tensor(rating[keep], dtype=torch.float32)
        g.edata['time'] = torch.tensor(time[keep], dtype=torch.float64)
        g.ndata['feature'] = torch.tensor(features(n, src[keep], dst[keep], rating[keep], time[keep]), dtype=torch.float32)
        g.ndata['label'] = torch.tensor(labels)
        g.ndata['mark'] = torch.tensor(mark)
        g.ndata['user_id'] = torch.tensor(users)
        g.ndata['train_masks'], g.ndata['val_masks'], g.ndata['test_masks'] = (torch.tensor(m) for m in masks)
        path = os.path.join(args.out_dir, args.name + suffix)
        save_graphs(path, [g])
        isolated = int(((np.bincount(src[keep], minlength=n) + np.bincount(dst[keep], minlength=n)) == 0).sum())
        print('wrote {}: {} ratings, {} users without any rating left ({} of them labeled)'.format(
            path, int(keep.sum()), isolated, int((((np.bincount(src[keep], minlength=n) + np.bincount(dst[keep], minlength=n)) == 0) & mark).sum())))


if __name__ == '__main__':
    main()
