"""What a graph file records about a pair beyond the two nodes, aligned with the edges of the symmetrized graph.

    direction   graphs stored directed (Elliptic: payment flows; Bitcoin-OTC: who rated whom). For the edge (src -> dst)
                of the symmetrized graph: 1 = only src -> dst is stored, 2 = only dst -> src, 3 = both
    rating      Bitcoin-OTC: the rating src gave dst and the rating dst gave src (NaN where there is none), and the pair
                rating: the mean of the ratings that exist, divided by 10 (in [-1, 1])

Everything here is label-free. Self-loops get direction 0 and rating NaN.
"""
import os

import dgl
import torch
from dgl.data.utils import load_graphs

from dataset import GADBENCH_DATASETS_DIR

RATED = ('bitcoin_otc', 'bitcoin_otc_clean', 'bitcoin_alpha', 'bitcoin_alpha_clean')


def stored_graph(name):
    graph = load_graphs(os.path.join(GADBENCH_DATASETS_DIR, name))[0][0]
    return dgl.remove_self_loop(graph) if not graph.edata else graph      # graphs with edge data are stored without self-loops


def direction(name, graph):
    """Per edge of `graph` (symmetrized, with self-loops): 0 self-loop, 1 src -> dst stored, 2 dst -> src stored, 3 both."""
    s, d = stored_graph(name).edges()
    n = graph.num_nodes()
    stored = torch.unique(s * n + d)
    src, dst = graph.edges()
    fwd, bwd = torch.isin(src * n + dst, stored), torch.isin(dst * n + src, stored)
    value = fwd.long() + 2 * bwd.long()
    return torch.where(src == dst, torch.zeros_like(value), value)


def ratings(name, graph):
    """(rating given by src to dst, rating given by dst to src, pair rating in [-1, 1]); NaN where there is none."""
    stored = stored_graph(name)
    s, d = stored.edges()
    n = graph.num_nodes()
    key, order = torch.sort(s * n + d)
    value = stored.edata['rating'][order]
    src, dst = graph.edges()

    def lookup(a, b):
        q = a * n + b
        pos = torch.searchsorted(key, q).clamp(max=key.numel() - 1)
        return torch.where(key[pos] == q, value[pos], torch.full((q.numel(),), float('nan')))

    given, received = lookup(src, dst), lookup(dst, src)
    both = torch.stack([given, received])
    count = (~both.isnan()).sum(0)
    pair = torch.nan_to_num(both, nan=0.0).sum(0) / count.clamp(min=1) / 10.0
    pair = torch.where((count == 0) | (src == dst), torch.full_like(pair, float('nan')), pair)
    return given, received, pair
