"""
Signal peptide prediction from human protein N-termini.

Three model classes on the same input, under a homology-aware split:
  1. logistic regression on k-mer counts   (order-blind control)
  2. a left-to-right profile HMM fitted by Baum-Welch, scored as a
     log-likelihood ratio against a first-order Markov background
  3. a small CNN + bidirectional GRU

Data: reviewed (Swiss-Prot) human proteins from the UniProt REST API.

Usage:
    python signal_peptide.py                # full pipeline, writes results/
    python signal_peptide.py --skip-neural  # baselines only, no torch needed

Requires: numpy, pandas, scikit-learn, matplotlib (+ torch unless --skip-neural)
"""

from __future__ import annotations

import argparse
import collections
import itertools
import os
import re
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
NTERM = 60                     # residues of the N-terminal window kept as input
N_AA = 20

CACHE = "cache"
OUT = "results"

UNIPROT = "https://rest.uniprot.org/uniprotkb/stream"
FIELDS = ("accession,id,protein_existence,length,ft_signal,ft_transmem,"
          "cc_subcellular_location,sequence")
Q_POS = "(organism_id:9606) AND (reviewed:true) AND (ft_signal:*)"
Q_NEG = "(organism_id:9606) AND (reviewed:true) NOT (ft_signal:*)"


# --------------------------------------------------------------------------- #
# 1. Data                                                                      #
# --------------------------------------------------------------------------- #
def fetch(query: str, name: str) -> str:
    """Download one UniProt TSV stream, cached on disk."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        print(f"  cached {name}")
        return path
    url = UNIPROT + "?" + urllib.parse.urlencode(
        {"query": query, "format": "tsv", "fields": FIELDS})
    t0 = time.time()
    with urllib.request.urlopen(url, timeout=300) as r:
        data = r.read()
    with open(path, "wb") as fh:
        fh.write(data)
    print(f"  {name}: {len(data)/1e6:.1f} MB in {time.time()-t0:.0f} s")
    return path


def _signal_end(s) -> int | None:
    """Last residue of the signal peptide, from a UniProt SIGNAL annotation."""
    if not isinstance(s, str):
        return None
    m = re.search(r"SIGNAL\s+1\.\.(\d+)", s)
    return int(m.group(1)) if m else None


def _first_tm_start(s) -> int | None:
    """Start of the first transmembrane segment, if any."""
    if not isinstance(s, str):
        return None
    starts = [int(a) for a, _ in re.findall(r"TRANSMEM\s+(\d+)\.\.(\d+)", s)]
    return min(starts) if starts else None


def build_dataset() -> pd.DataFrame:
    print("Downloading UniProt annotations")
    ren = {"Entry": "acc", "Entry Name": "name", "Protein existence": "pe",
           "Length": "length", "Signal peptide": "sig", "Transmembrane": "tm",
           "Subcellular location [CC]": "loc", "Sequence": "seq"}
    pos = pd.read_csv(fetch(Q_POS, "human_signal.tsv"), sep="\t").rename(columns=ren)
    neg = pd.read_csv(fetch(Q_NEG, "human_nosignal.tsv"), sep="\t").rename(columns=ren)

    rows = []
    for df, label in ((pos, 1), (neg, 0)):
        for r in df.itertuples(index=False):
            seq = r.seq
            if not isinstance(seq, str) or len(seq) < NTERM:
                continue
            if any(c not in AA for c in seq[:NTERM]):      # drop X/U/B/Z windows
                continue
            rows.append(dict(
                acc=r.acc, name=r.name, label=label, length=r.length,
                nterm=seq[:NTERM],
                cleav=_signal_end(r.sig) if label else None,
                exp=bool(isinstance(r.sig, str) and "ECO:0000269" in r.sig) if label else False,
                tm_start=_first_tm_start(r.tm), pe=r.pe))

    d = pd.DataFrame(rows)
    # Hard negatives: no signal peptide, but an N-terminal transmembrane anchor,
    # which is hydrophobic in much the same way a signal peptide is.
    d["hard_neg"] = (d.label == 0) & d.tm_start.notna() & (d.tm_start <= NTERM)
    n_dup = int(d.nterm.duplicated().sum())
    d = d.drop_duplicates(subset="nterm").reset_index(drop=True)

    print(f"  {len(d)} proteins | {int(d.label.sum())} positive "
          f"({d.label.mean():.1%}) | {int(d.hard_neg.sum())} hard negatives "
          f"| {n_dup} duplicate windows dropped")
    print(f"  positives with experimental evidence: {int(d.exp.sum())}")
    return d


# --------------------------------------------------------------------------- #
# 2. Homology-aware split                                                      #
# --------------------------------------------------------------------------- #
def homology_split(d: pd.DataFrame, k: int = 5, thr: float = 0.30,
                   seed: int = 1) -> pd.DataFrame:
    """Cluster N-terminal windows by k-mer Jaccard similarity, then assign whole
    clusters to splits. Homologues in train and test inflate every metric the
    same way repeated measurements from one subject do."""
    print("Clustering by k-mer similarity")
    kmers = [frozenset(s[i:i+k] for i in range(len(s)-k+1)) for s in d.nterm]
    inv = collections.defaultdict(list)
    for i, ks in enumerate(kmers):
        for key in ks:
            inv[key].append(i)

    parent = list(range(len(d)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    shared = collections.Counter()
    for idxs in inv.values():
        if len(idxs) > 200:          # skip ubiquitous k-mers
            continue
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                shared[(idxs[a], idxs[b])] += 1

    for (i, j), n_shared in shared.items():
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        union = len(kmers[i]) + len(kmers[j]) - n_shared
        if n_shared / union >= thr:
            parent[max(ri, rj)] = min(ri, rj)

    d = d.copy()
    d["cluster"] = [find(i) for i in range(len(d))]

    targets = {"train": 0.70, "val": 0.10, "test": 0.20}
    cl = (d.groupby("cluster").agg(n=("label", "size"), pos=("label", "sum"))
            .reset_index().sample(frac=1, random_state=seed).reset_index(drop=True))
    have = {s: 0 for s in targets}
    have_pos = {s: 0 for s in targets}
    assign, total, rate = {}, len(d), d.label.mean()
    for r in cl.itertuples():
        best, best_score = None, None
        for s in targets:
            n2, p2 = have[s] + r.n, have_pos[s] + r.pos
            score = (n2 / total - targets[s]) / targets[s] + 0.5 * abs(p2 / max(n2, 1) - rate)
            if best_score is None or score < best_score:
                best, best_score = s, score
        assign[r.cluster] = best
        have[best] += r.n
        have_pos[best] += r.pos
    d["split"] = d.cluster.map(assign)

    leak = set(d[d.split == "train"].cluster) & set(d[d.split == "test"].cluster)
    print(f"  {d.cluster.nunique()} clusters, largest "
          f"{int(d.cluster.value_counts().max())}; shared train/test clusters: {len(leak)}")
    print(d.groupby("split").agg(n=("label", "size"), positives=("label", "sum"),
                                 pos_rate=("label", "mean"),
                                 hard_neg=("hard_neg", "sum")).round(3).to_string())
    return d


# --------------------------------------------------------------------------- #
# 3. Model 1: order-blind k-mer logistic regression                            #
# --------------------------------------------------------------------------- #
def kmer_features(seqs) -> np.ndarray:
    di = {"".join(p): i for i, p in enumerate(itertools.product(AA, repeat=2))}
    F = np.zeros((len(seqs), N_AA + 400), dtype=np.float32)
    for r, s in enumerate(seqs):
        for c in s:
            F[r, AA_IDX[c]] += 1
        for i in range(len(s) - 1):
            F[r, N_AA + di[s[i:i+2]]] += 1
    return F


def fit_kmer_lr(d, F, tr, masks):
    print("Model 1: k-mer logistic regression")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    model.fit(F[tr], d.label.to_numpy()[tr])
    return {k: model.predict_proba(F[m])[:, 1] for k, m in masks.items()}


# --------------------------------------------------------------------------- #
# 4. Model 2: profile HMM fitted by Baum-Welch                                 #
# --------------------------------------------------------------------------- #
def _init_left_right(S: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    A = np.zeros((S, S))
    for i in range(S - 1):
        A[i, i], A[i, i+1] = 0.6, 0.4       # self-loop or one step forward
    A[S-1, S-1] = 1.0
    B = rng.dirichlet(np.ones(N_AA) * 8, size=S)
    return A, B


def _forward_backward(obs, A, B, pi):
    """Scaled forward-backward, vectorised over sequences of equal length."""
    N, T = obs.shape
    Bo = B[:, obs]                                   # (S, N, T)
    al = np.empty((T, N, A.shape[0]))
    be = np.empty_like(al)
    c = np.empty((T, N))
    a = pi[None, :] * Bo[:, :, 0].T
    c[0] = a.sum(1)
    al[0] = a / c[0][:, None]
    for t in range(1, T):
        a = (al[t-1] @ A) * Bo[:, :, t].T
        c[t] = a.sum(1)
        al[t] = a / c[t][:, None]
    be[T-1] = 1.0
    for t in range(T - 2, -1, -1):
        be[t] = (be[t+1] * Bo[:, :, t+1].T) @ A.T / c[t+1][:, None]
    return al, be, c, Bo


def baum_welch(obs, S: int = 12, iters: int = 25, seed: int = 0, verbose=True):
    A, B = _init_left_right(S, seed)
    pi = np.zeros(S)
    pi[0] = 1.0
    allowed = A > 0
    for it in range(iters):
        al, be, c, Bo = _forward_backward(obs, A, B, pi)
        g = al * be
        g /= g.sum(2, keepdims=True)
        A_num = np.zeros_like(A)
        for t in range(obs.shape[1] - 1):
            xi = (al[t][:, :, None] * A[None, :, :]
                  * (Bo[:, :, t+1].T * be[t+1])[:, None, :] / c[t+1][:, None, None])
            A_num += xi.sum(0)
        A_num *= allowed
        A = A_num / A_num.sum(1, keepdims=True)
        B_num = np.zeros((S, N_AA))
        for a_ in range(N_AA):
            B_num[:, a_] = (g * (obs == a_).T[:, :, None]).sum((0, 1))
        B = (B_num + 1e-3) / (B_num + 1e-3).sum(1, keepdims=True)
        if verbose and (it % 8 == 0 or it == iters - 1):
            print(f"    iter {it:2d}  mean loglik/seq {np.log(c).sum(0).mean():8.3f}")
    return A, B, pi


def hmm_loglik(obs, A, B, pi):
    _, _, c, _ = _forward_backward(obs, A, B, pi)
    return np.log(c).sum(0)


def fit_markov(obs):
    """First-order Markov background, fitted on negatives."""
    p0 = np.bincount(obs[:, 0], minlength=N_AA) + 1.0
    Tm = np.ones((N_AA, N_AA))
    for t in range(obs.shape[1] - 1):
        np.add.at(Tm, (obs[:, t], obs[:, t+1]), 1.0)
    return np.log(p0 / p0.sum()), np.log(Tm / Tm.sum(1, keepdims=True))


def markov_loglik(obs, lp0, lT):
    ll = lp0[obs[:, 0]].copy()
    for t in range(obs.shape[1] - 1):
        ll += lT[obs[:, t], obs[:, t+1]]
    return ll


def fit_hmm(X, y, tr, masks):
    print("Model 2: profile HMM (Baum-Welch) vs Markov background")
    A, B, pi = baum_welch(X[tr & (y == 1)], S=12, iters=25)
    lp0, lT = fit_markov(X[tr & (y == 0)])
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "hmm.npz"), A=A, B=B, pi=pi, lp0=lp0, lT=lT)
    return {k: hmm_loglik(X[m], A, B, pi) - markov_loglik(X[m], lp0, lT)
            for k, m in masks.items()}, (A, B, pi)


# --------------------------------------------------------------------------- #
# 5. Model 3: CNN + bidirectional GRU                                          #
# --------------------------------------------------------------------------- #
def fit_neural(X, y, tr, va, masks, seeds=(0, 1, 2)):
    import torch
    import torch.nn as nn
    torch.set_num_threads(4)
    print("Model 3: CNN+BiGRU")

    class SeqNet(nn.Module):
        def __init__(self, emb=32, ch=64, hid=48):
            super().__init__()
            self.emb = nn.Embedding(N_AA, emb)
            self.conv = nn.Sequential(nn.Conv1d(emb, ch, 7, padding=3), nn.ReLU(), nn.Dropout(0.2))
            self.gru = nn.GRU(ch, hid, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Linear(4*hid, 64), nn.ReLU(),
                                      nn.Dropout(0.3), nn.Linear(64, 1))

        def forward(self, x):
            h = self.conv(self.emb(x).transpose(1, 2)).transpose(1, 2)
            o, _ = self.gru(h)
            return self.head(torch.cat([o.mean(1), o.max(1).values], 1)).squeeze(1)

    Xt = torch.tensor(X)
    yt = torch.tensor(y, dtype=torch.float32)
    idx = {k: torch.tensor(np.where(m)[0]) for k, m in
           {**masks, "train": tr, "val": va}.items()}
    pos_weight = torch.tensor([(y[tr] == 0).sum() / (y[tr] == 1).sum()], dtype=torch.float32)

    nets, scores = [], []
    for sd in seeds:
        torch.manual_seed(sd)
        g = torch.Generator().manual_seed(sd)
        net = SeqNet()
        opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        best, best_state, patience = -1.0, None, 0
        for epoch in range(40):
            net.train()
            for b in torch.randperm(len(idx["train"]), generator=g).split(128):
                i = idx["train"][b]
                opt.zero_grad()
                lossf(net(Xt[i]), yt[i]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                sv = net(Xt[idx["val"]]).numpy()
            ap = average_precision_score(y[va], sv)
            if ap > best:
                best, patience = ap, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                patience += 1
                if patience >= 6:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            scores.append({k: net(Xt[idx[k]]).numpy() for k in masks})
        nets.append(net)
        print(f"    seed {sd}: {epoch+1} epochs, best val AUPRC {best:.4f}")
    print(f"    {sum(p.numel() for p in nets[0].parameters())} parameters")
    os.makedirs(CACHE, exist_ok=True)
    torch.save([n.state_dict() for n in nets], os.path.join(CACHE, "nets.pt"))
    return {k: np.mean([s[k] for s in scores], axis=0) for k in masks}, nets


def occlusion(nets, X, y, tr, te_idx, draws=2, seed=7):
    """Replace one residue at a time with a residue drawn from the training
    amino-acid distribution, and measure the fall in score on test positives."""
    import torch
    rng = np.random.default_rng(seed)
    bg = np.bincount(X[tr].ravel(), minlength=N_AA).astype(float)
    bg /= bg.sum()
    Xp = torch.tensor(X[te_idx[y[te_idx] == 1]])
    with torch.no_grad():
        base = np.mean([n(Xp).numpy() for n in nets], 0)
    imp = np.zeros(NTERM)
    for p in range(NTERM):
        drops = []
        for _ in range(draws):
            Xm = Xp.clone()
            Xm[:, p] = torch.tensor(rng.choice(N_AA, size=len(Xp), p=bg))
            with torch.no_grad():
                drops.append(base - np.mean([n(Xm).numpy() for n in nets], 0))
        imp[p] = np.mean(drops)
    return pd.DataFrame({"position": np.arange(1, NTERM+1), "mean_score_drop": imp})


# --------------------------------------------------------------------------- #
# 6. Evaluation and figure                                                     #
# --------------------------------------------------------------------------- #
def evaluate(pred: pd.DataFrame, models, n_boot=1000, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = pred.label.to_numpy()
    hard = ((pred.label == 1) | pred.hard_negative).to_numpy()

    def boot(yv, sv):
        vals = [roc_auc_score(yv[i], sv[i])
                for i in (rng.integers(0, len(yv), len(yv)) for _ in range(n_boot))
                if len(np.unique(yv[i])) == 2]
        return np.percentile(vals, [2.5, 97.5])

    rows = []
    for name, col in models:
        s = pred[col].to_numpy()
        lo, hi = boot(y, s)
        lo_h, hi_h = boot(y[hard], s[hard])
        rows.append(dict(model=name, auc=roc_auc_score(y, s), auc_lo=lo, auc_hi=hi,
                         auprc=average_precision_score(y, s),
                         auc_hard=roc_auc_score(y[hard], s[hard]),
                         auc_hard_lo=lo_h, auc_hard_hi=hi_h))
    return pd.DataFrame(rows)


def draw_figure(pred, met, occ, models, path):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 400, "savefig.dpi": 400, "savefig.bbox": "tight",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42})
    names = [n for n, _ in models]
    C = {names[0]: "#9A9A9A", names[1]: "#4A4A4A", names[2]: "#1A5FB4"}
    DASH = {names[0]: (0, (1, 1.4)), names[1]: (0, (5, 1.8)), names[2]: "solid"}
    y = pred.label.to_numpy()

    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.8))
    a, b, c, e = ax.ravel()

    for nm, col in models:
        fpr, tpr, _ = roc_curve(y, pred[col])
        a.plot(fpr, tpr, color=C[nm], ls=DASH[nm], lw=1.6,
               label=f"{nm} ({roc_auc_score(y, pred[col]):.3f})")
    a.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8, zorder=0)
    a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
    a.set_title("All test proteins"); a.margins(0.04)
    a.legend(loc="lower right", title="AUC", title_fontsize=7,
             bbox_to_anchor=(1.01, -0.02), borderpad=0.3, handlelength=1.8, labelspacing=0.3)

    for nm, col in models:
        pr, rc, _ = precision_recall_curve(y, pred[col])
        b.plot(rc, pr, color=C[nm], ls=DASH[nm], lw=1.6,
               label=f"{average_precision_score(y, pred[col]):.3f}")
    b.axhline(y.mean(), color="#BBBBBB", lw=0.8, zorder=0)
    b.set_ylim(-0.03, 1.08)
    b.text(0.06, y.mean()+0.035, f"chance ({y.mean():.1%} positive)",
           fontsize=7, color="#6B6B6B", va="bottom")
    b.set_xlabel("Recall"); b.set_ylabel("Precision")
    b.set_title("Precision recovered at high recall")
    b.legend(loc="lower left", title="AUPRC", title_fontsize=7,
             bbox_to_anchor=(0.46, 0.20), borderpad=0.3, handlelength=1.8, labelspacing=0.3)

    ypos = np.arange(3)[::-1]
    for i, nm in enumerate(names):
        r = met[met.model == nm].iloc[0]
        for off, (v, lo, hi, mk) in enumerate(
                [(r.auc, r.auc_lo, r.auc_hi, "o"),
                 (r.auc_hard, r.auc_hard_lo, r.auc_hard_hi, "s")]):
            yy = ypos[i] + (0.17 if off == 0 else -0.17)
            c.plot([lo, hi], [yy, yy], color=C[nm], lw=1.4, solid_capstyle="butt")
            c.plot(v, yy, mk, color=C[nm], ms=5,
                   mfc=C[nm] if off == 0 else "white", mew=1.4)
    c.axvline(0.5, color="#BBBBBB", lw=0.8, zorder=0)
    c.set_ylim(-1.15, 2.55)
    c.text(0.508, -1.08, "chance", fontsize=7, color="#6B6B6B", va="bottom")
    c.set_yticks(ypos)
    c.set_yticklabels(["k-mer logistic\nregression", "profile HMM", "CNN+BiGRU"])
    c.set_xlabel("Area under ROC curve"); c.set_xlim(0.45, 1.02)
    c.set_title("Hard negatives separate the models")
    c.plot([], [], "o", color="#6B6B6B", ms=5, label="all negatives")
    c.plot([], [], "s", color="#6B6B6B", ms=5, mfc="white", mew=1.4,
           label="N-terminal TM anchors only")
    c.legend(loc="lower right", bbox_to_anchor=(1.01, -0.02), borderpad=0.3, labelspacing=0.3)

    med = float(np.nanmedian(pred.loc[pred.label == 1, "cleavage_site"]))
    mx = float(occ.mean_score_drop.max())
    e.plot(occ.position, occ.mean_score_drop, color=C[names[2]], lw=1.6)
    e.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
    e.set_ylim(-0.08, mx*1.22)
    e.axvline(med, color="#6B6B6B", lw=0.9, ls=(0, (4, 2)))
    e.annotate(f"median cleavage\nsite (residue {med:.0f})", xy=(med, mx*0.62),
               xytext=(31, mx*0.62), fontsize=7, color="#6B6B6B", va="center",
               arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=0.7))
    pk = int(occ.position[occ.mean_score_drop.idxmax()])
    e.annotate("h-region\n(residues 8-15)", xy=(pk+5, mx*0.88), fontsize=7, color=C[names[2]])
    e.set_xlabel("Residue position from the N-terminus")
    e.set_ylabel("Mean score drop when masked")
    e.set_title("The model reads the hydrophobic core"); e.margins(x=0.04)

    for axx, L in zip((a, b, c, e), "abcd"):
        axx.text(-0.18, 1.02, L, transform=axx.transAxes,
                 fontweight="bold", fontsize=10, va="bottom", ha="left")
    fig.tight_layout(w_pad=1.8, h_pad=1.8)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-neural", action="store_true",
                    help="run the baselines only (no torch required)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    d = build_dataset()
    d = homology_split(d)

    # mcc.py reloads the split and the fitted models rather than refitting them,
    # so the artefacts it needs are written here.
    os.makedirs(CACHE, exist_ok=True)
    (d[["acc", "name", "nterm", "label", "cleav", "hard_neg", "cluster", "split"]]
     .rename(columns={"hard_neg": "hard"})
     .to_csv(os.path.join(CACHE, "human_split.csv"), index=False))

    X = np.array([[AA_IDX[c] for c in s] for s in d.nterm], dtype=np.int64)
    y = d.label.to_numpy()
    sp = d.split.to_numpy()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    masks = {"val": va, "test": te}

    s_lr = fit_kmer_lr(d, kmer_features(d.nterm.tolist()), tr, masks)
    s_hmm, _ = fit_hmm(X, y, tr, masks)

    te_idx = np.where(te)[0]
    pred = pd.DataFrame({
        "accession": d.acc.to_numpy()[te_idx], "entry_name": d.name.to_numpy()[te_idx],
        "label": y[te_idx], "hard_negative": d.hard_neg.to_numpy()[te_idx],
        "cleavage_site": d.cleav.to_numpy()[te_idx],
        "score_kmer_lr": s_lr["test"], "score_hmm_llr": s_hmm["test"]})
    models = [("k-mer logistic regression", "score_kmer_lr"),
              ("profile HMM", "score_hmm_llr")]

    occ = None
    if not args.skip_neural:
        s_nn, nets = fit_neural(X, y, tr, va, masks)
        pred["score_cnn_bigru"] = s_nn["test"]
        models.append(("CNN+BiGRU", "score_cnn_bigru"))
        print("Occlusion scan")
        occ = occlusion(nets, X, y, tr, te_idx)
        occ.to_csv(os.path.join(OUT, "occlusion.csv"), index=False)

    print("\nEvaluation")
    met = evaluate(pred, models)
    print(met.round(4).to_string(index=False))

    pred.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
    met.to_csv(os.path.join(OUT, "model_metrics.csv"), index=False)
    if occ is not None:
        draw_figure(pred, met, occ, models, os.path.join(OUT, "figure3_performance.png"))
    print("done")


if __name__ == "__main__":
    main()
