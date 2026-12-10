"""Fine-tuned SBERT: all-MiniLM-L6-v2 encoder (mean pooling, L2-normalised, max 256 tokens)
plus a linear output layer, all parameters updated.

Loss: binary cross-entropy without class weights. AdamW, weight decay 0.01, batch size 16;
learning rate 2e-5 for the encoder and 1e-3 for the output layer. Up to 20 epochs; the epoch
with the lowest validation cross-entropy is kept, stopping after 3 epochs without improvement.
Platt scaling is then fitted on the validation fold. Seed = 20261112 + fold.
Usage: python run_finetune_sbert.py case1|case2 [first_fold last_fold]
"""
import copy, sys, time
import numpy as np
import torch
from common import best_device, load_case, evaluate, platt_fit, platt_apply, save_fold, fold_done, summarise, local_snapshot

MODEL = 'finetuned_sbert'
DEV = best_device()


class Classifier(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        from sentence_transformers import SentenceTransformer
        self.enc = SentenceTransformer(path, device=DEV); self.enc.max_seq_length = 256
        self.head = torch.nn.Linear(384, 1)

    def forward(self, texts):
        f = self.enc.tokenize(texts); f = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in f.items()}
        return self.head(self.enc(f)['sentence_embedding']).squeeze(-1)


def predict(model, texts, bs=64):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            out.append(torch.sigmoid(model(texts[i:i + bs])).float().cpu().numpy())
    return np.concatenate(out)


def val_loss(model, texts, y):
    p = np.clip(predict(model, texts), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_predict(D, path, tr, va, te, f):
    """Fine-tune on the training indices tr (early stopping on va); return best epoch, validation-loss history and the
    uncalibrated probabilities on va and te. Also used by run_learning_curve.py with a subsampled tr."""
    y, T = D['y'], D['texts']
    torch.manual_seed(20261112 + f); rng = np.random.default_rng(20261112 + f)
    model = Classifier(path).to(DEV)
    opt = torch.optim.AdamW([{'params': model.enc.parameters(), 'lr': 2e-5},
                             {'params': model.head.parameters(), 'lr': 1e-3}], weight_decay=0.01)
    lossf = torch.nn.BCEWithLogitsLoss()
    vt = [T[i] for i in va]; best, best_state, best_ep, wait, hist = None, None, 0, 0, []
    for ep in range(1, 21):
        model.train(); order = rng.permutation(tr)
        for i in range(0, len(order), 16):
            idx = order[i:i + 16]
            loss = lossf(model([T[j] for j in idx]), torch.tensor(y[idx], dtype=torch.float32, device=DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        vl = val_loss(model, vt, y[va]); hist.append(vl)
        if best is None or vl < best - 1e-6:
            best, best_ep, wait = vl, ep, 0; best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            wait += 1
            if wait >= 3:
                break
    model.load_state_dict(best_state)
    p_va = predict(model, vt); p_te = predict(model, [T[i] for i in te])
    del model, opt
    if DEV == 'mps':
        torch.mps.empty_cache()
    elif DEV == 'cuda':
        torch.cuda.empty_cache()
    return best_ep, hist, p_va, p_te


def run(case, first=0, last=24):
    D = load_case(case); y = D['y']; T = D['texts']; path = local_snapshot('sentence-transformers/all-MiniLM-L6-v2')
    for s in D['splits'][first:last + 1]:
        f = s['fold']
        if fold_done(case, MODEL, f):
            continue
        t0 = time.time()
        tr, va, te = map(np.array, (s['train'], s['val'], s['test']))
        best_ep, hist, p_va, p_te = fit_predict(D, path, tr, va, te, f)
        ab = platt_fit(p_va, y[va]); p_cal = platt_apply(p_te, ab)
        save_fold(case, MODEL, f, {'fold': f, 'model': MODEL, 'probabilistic': True, 'best_epoch': best_ep,
                                   'val_loss_by_epoch': hist, 'platt': ab, 'device': DEV,
                                   'val_index': va.tolist(), 'y_val': y[va].tolist(), 'p_val_raw': p_va.tolist(),
                                   'test_index': te.tolist(), 'y': y[te].tolist(), 'p_raw': p_te.tolist(), 'p_cal': p_cal.tolist(),
                                   'metrics_raw': evaluate(y[te], p_te), 'metrics_calibrated': evaluate(y[te], p_cal)})
        print(f'{case} fold {f}: best epoch {best_ep}/{len(hist)}  AUC {evaluate(y[te], p_te, False)["roc_auc"]:.3f}  '
              f'p range {p_te.min():.3f}-{p_te.max():.3f}  {time.time() - t0:.0f}s', flush=True)
    if first == 0 and last == 24:
        out = summarise(case, MODEL)
        for variant, vals in out.items():
            print(variant, '  '.join(f'{k}={vals[k][0]:.3f}±{vals[k][1]:.3f}' for k in
                                     ['roc_auc', 'average_precision', 'wss_at_0.95', 'brier', 'log_loss', 'calibration_slope']))


if __name__ == '__main__':
    a = sys.argv[2:]
    run(sys.argv[1], *(map(int, a) if a else ()))
