"""Graph models on frozen SBERT (all-MiniLM-L6-v2) features, transductive, full graph.

Architectures (two layers, ReLU, dropout after layer 1, linear output, softmax):
  sage  GraphSAGE: separate weights for the node and the mean of its neighbours (SAGEConv)
  gcn   GCN: symmetric-normalised sum over the neighbourhood with self-loops (GCNConv)
  gat   GAT: 4 heads x (hidden/4) units, then 1 head x hidden units; attention dropout 0.4
Graphs: none | citation | semantic_k{5,10,20} | combined_k{5,10,20}. Combined = citation list +
semantic list without de-duplication, so pairs linked by both types count twice in aggregation.
GraphSAGE without edges is a two-layer MLP on the same features (the text-only comparator).

Training: cross-entropy without class weights on training nodes; Adam (weight decay 5e-4);
up to 150 epochs; the checkpoint with the lowest validation cross-entropy is kept, stopping
after 15 epochs without improvement. Every architecture and graph: hidden {32, 64} x
dropout {0.2, 0.4} x learning rate {0.001, 0.005} chosen per fold by validation log loss.
(An earlier version gave GCN and GAT only the setting most often selected for GraphSAGE; in
Case Study 2 many of those runs stopped while still predicting the majority class.)
Platt scaling fitted on the validation fold. Seed = 20261112 + fold. CPU.
Usage: python run_gnn.py case1|case2 arch graph [first_fold last_fold]
"""
import collections, itertools, json, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GCNConv, GATConv
from common import best_device, RESULTS, load_case, load_edges, evaluate, platt_fit, platt_apply, save_fold, fold_done, summarise

torch.set_num_threads(4)
DEV = best_device(allow_mps=False)  # CUDA on a GPU server; CPU otherwise (as in the Mac runs)
GRID = list(itertools.product([32, 64], [0.2, 0.4], [0.001, 0.005]))


class Net(torch.nn.Module):
    def __init__(self, arch, d, h, p):
        super().__init__(); self.p = p
        if arch == 'sage':
            self.c1, self.c2 = SAGEConv(d, h, aggr='mean'), SAGEConv(h, h, aggr='mean')
        elif arch == 'gcn':
            self.c1, self.c2 = GCNConv(d, h), GCNConv(h, h)
        elif arch == 'gat':
            self.c1, self.c2 = GATConv(d, h // 4, heads=4, dropout=0.4), GATConv(h, h, heads=1, dropout=0.4)
        self.out = torch.nn.Linear(h, 2)

    def forward(self, x, ei):
        x = F.dropout(F.relu(self.c1(x, ei)), p=self.p, training=self.training)
        return self.out(F.relu(self.c2(x, ei)))


def edge_index(case, graph):
    if graph == 'none':
        pairs = np.empty((0, 2), dtype=np.int64)
    elif graph.startswith('combined'):
        pairs = np.vstack([load_edges(case, 'citation'), load_edges(case, graph.replace('combined', 'semantic'))])
    else:
        pairs = load_edges(case, graph)
    e = np.vstack([pairs, pairs[:, ::-1]]).T  # both directions
    return torch.tensor(np.ascontiguousarray(e), dtype=torch.long)


def train_one(arch, X, ei, y, tr, va, h, p, lr, seed):
    torch.manual_seed(seed)
    X, ei, tr, va = X.to(DEV), ei.to(DEV), tr.to(DEV), va.to(DEV)
    net = Net(arch, X.shape[1], h, p).to(DEV); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=5e-4)
    yt = torch.tensor(y, device=DEV); best, state, wait = None, None, 0
    for ep in range(150):
        net.train(); opt.zero_grad()
        F.cross_entropy(net(X, ei)[tr], yt[tr]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(net(X, ei)[va], yt[va]))
        if best is None or vl < best - 1e-6:
            best, wait, state = vl, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}; best_ep = ep + 1
        else:
            wait += 1
            if wait >= 15:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        prob = torch.softmax(net(X, ei), 1)[:, 1].cpu().numpy()
    return best, best_ep, prob


def fixed_setting(case):
    d = RESULTS / case / 'gnn_sage_combined_k10'
    sel = [tuple(json.loads(f.read_text())['setting']) for f in sorted(d.glob('fold_*.json'))]
    assert len(sel) == 25, 'run GraphSAGE on combined_k10 first'
    return collections.Counter(sel).most_common(1)[0][0]


def run(case, arch, graph, first=0, last=24):
    D = load_case(case); y = D['y']; X = torch.tensor(D['E']); ei = edge_index(case, graph)
    model = f'gnn_{arch}_{graph}'
    grid = GRID
    for s in D['splits'][first:last + 1]:
        f = s['fold']
        if fold_done(case, model, f):
            continue
        t0 = time.time()
        tr, va, te = (torch.tensor(s[k]) for k in ('train', 'val', 'test'))
        runs = [(h, p, lr) + train_one(arch, X, ei, y, tr, va, h, p, lr, 20261112 + f) for h, p, lr in grid]
        h, p, lr, vl, ep, prob = min(runs, key=lambda r: r[3])
        va_, te_ = va.cpu().numpy(), te.cpu().numpy()
        ab = platt_fit(prob[va_], y[va_]); p_cal = platt_apply(prob[te_], ab)
        save_fold(case, model, f, {'fold': f, 'model': model, 'arch': arch, 'graph': graph, 'probabilistic': True,
                                   'setting': [h, p, lr], 'device': DEV, 'val_log_loss': vl, 'best_epoch': ep, 'platt': ab,
                                   'grid_val_log_loss': {f'{a}_{b}_{c}': r[3] for (a, b, c), r in zip(grid, runs)},
                                   'val_index': va_.tolist(), 'y_val': y[va_].tolist(), 'p_val_raw': prob[va_].tolist(),
                                   'test_index': te_.tolist(), 'y': y[te_].tolist(), 'p_raw': prob[te_].tolist(), 'p_cal': p_cal.tolist(),
                                   'metrics_raw': evaluate(y[te_], prob[te_]), 'metrics_calibrated': evaluate(y[te_], p_cal)})
        print(f'{case} {model} fold {f}: setting {(h, p, lr)} epoch {ep}  {time.time() - t0:.0f}s', flush=True)
    if first == 0 and last == 24 or all(fold_done(case, model, k) for k in range(25)):
        out = summarise(case, model)
        for v in ('metrics_raw', 'metrics_calibrated'):
            x = out[v]
            print(f'== {case} {model} {v}: ' + '  '.join(f'{k}={x[k][0]:.3f}' for k in
                  ['roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss', 'calibration_intercept', 'calibration_slope']))


if __name__ == '__main__':
    a = sys.argv[4:]
    run(sys.argv[1], sys.argv[2], sys.argv[3], *(map(int, a) if a else ()))
