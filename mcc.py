"""Matthews correlation coefficient for the three models, thresholds tuned on validation.

AUC is threshold-free and compresses the differences between these models; MCC is what
the signal peptide literature reports, because it accounts for all four cells of the
confusion matrix on an imbalanced set. Each model's decision threshold is chosen on the
1,990-protein validation split and then applied unchanged to the held-out test set —
tuning on test would make the reported MCC optimistic by construction.

Models are reloaded from the artefacts an earlier run saved (cache/nets.pt, cache/hmm.npz)
rather than refitted, so these are the same models the rest of the repository describes.
The k-mer model is refitted because it was not saved; logistic regression is deterministic.

    python signal_peptide.py     # writes cache/human_split.csv, cache/nets.pt, cache/hmm.npz
    python mcc.py

Writes results/mcc_metrics.csv.
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import os
import sys

# Some environments set PYTHONSAFEPATH, which drops the script's own
# folder from sys.path; put it back so the import below resolves.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from signal_peptide import (AA_IDX, CACHE, N_AA, OUT, hmm_loglik, kmer_features,
                            markov_loglik)


class SeqNet(nn.Module):
    """Architecture of signal_peptide.fit_neural, for reloading saved weights."""

    def __init__(self, emb=32, ch=64, hid=48):
        super().__init__()
        self.emb = nn.Embedding(N_AA, emb)
        self.conv = nn.Sequential(nn.Conv1d(emb, ch, 7, padding=3), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(ch, hid, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(4 * hid, 64), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        h = self.conv(self.emb(x).transpose(1, 2)).transpose(1, 2)
        o, _ = self.gru(h)
        return self.head(torch.cat([o.mean(1), o.max(1).values], 1)).squeeze(1)


def best_threshold(scores, labels, n=400):
    """Threshold maximising MCC, searched over quantiles of the score distribution."""
    cand = np.quantile(scores, np.linspace(0.001, 0.999, n))
    mccs = [matthews_corrcoef(labels, scores > t) for t in cand]
    return float(cand[int(np.argmax(mccs))]), float(np.max(mccs))


def main():
    d = pd.read_csv(os.path.join(CACHE, "human_split.csv"))
    X = np.array([[AA_IDX[c] for c in s] for s in d.nterm], dtype=np.int64)
    y = d.label.to_numpy()
    tr = (d.split == "train").to_numpy()
    va = (d.split == "val").to_numpy()
    te = (d.split == "test").to_numpy()
    print(f"train {tr.sum()} | val {va.sum()} | test {te.sum()}")

    F = kmer_features(d.nterm.tolist())
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    lr.fit(F[tr], y[tr])
    s_kmer = {k: lr.predict_proba(F[m])[:, 1] for k, m in (("val", va), ("test", te))}

    z = np.load(os.path.join(CACHE, "hmm.npz"))
    s_hmm = {k: hmm_loglik(X[m], z["A"], z["B"], z["pi"]) - markov_loglik(X[m], z["lp0"], z["lT"])
             for k, m in (("val", va), ("test", te))}

    nets = []
    for state in torch.load(os.path.join(CACHE, "nets.pt"), map_location="cpu"):
        net = SeqNet()
        net.load_state_dict(state)
        net.eval()
        nets.append(net)

    def cnn(mask):
        with torch.no_grad():
            return np.mean([n(torch.tensor(X[mask])).numpy() for n in nets], axis=0)

    s_cnn = {"val": cnn(va), "test": cnn(te)}

    hard = ((d.label == 1) | d.hard.fillna(False)).to_numpy()[te]
    rows = []
    for name, s in (("k-mer logistic regression", s_kmer),
                    ("profile HMM", s_hmm),
                    ("CNN + BiGRU", s_cnn)):
        thr, mcc_val = best_threshold(s["val"], y[va])
        pred = s["test"] > thr
        tp = int((pred & (y[te] == 1)).sum())
        fp = int((pred & (y[te] == 0)).sum())
        fn = int((~pred & (y[te] == 1)).sum())
        tn = int((~pred & (y[te] == 0)).sum())
        thr95 = np.percentile(s["test"][y[te] == 0], 95)
        rows.append(dict(model=name, mcc_val=mcc_val,
                         mcc_test=matthews_corrcoef(y[te], pred),
                         mcc_hard=matthews_corrcoef(y[te][hard], pred[hard]),
                         mcc_at_95spec=matthews_corrcoef(y[te], s["test"] > thr95),
                         sens=tp / (tp + fn), spec=tn / (tn + fp), prec=tp / (tp + fp),
                         f1=2 * tp / (2 * tp + fp + fn), tp=tp, fp=fp, fn=fn, tn=tn))

    r = pd.DataFrame(rows)
    print(r[["model", "mcc_val", "mcc_test", "mcc_hard", "mcc_at_95spec",
             "sens", "spec", "prec", "f1"]].round(3).to_string(index=False))
    os.makedirs(OUT, exist_ok=True)
    r.to_csv(os.path.join(OUT, "mcc_metrics.csv"), index=False)
    print(f"wrote {os.path.join(OUT, 'mcc_metrics.csv')}")


if __name__ == "__main__":
    main()
