"""Does the model miss Tat substrates because they are less hydrophobic, or because they are Tat?

The cross-species run showed 0.20 recall on curated Tat substrates against 0.872 on Sec ones,
and the obvious explanation was hydrophobicity: Tat h-regions are less hydrophobic, and the
occlusion analysis says the model keys on exactly that. This script tests whether hydrophobicity
is sufficient to explain the gap. It is not.

For every annotated positive in the six evaluation bacteria the peak Kyte-Doolittle hydropathy
over a 9-residue window inside the signal peptide is computed, and recall at 95 per cent
specificity is regressed on hydropathy, Tat status and phylum. Hydropathy is a strong predictor;
Tat status remains strongly negative on top of it under every control tried; the actinobacterial
advantage seen in the raw numbers disappears once hydropathy is accounted for.

    python signal_peptide.py     # writes cache/human_split.csv
    python crossspecies.py       # writes cache/tat_scores_<species>.csv
    python hydropathy.py

Writes results/recall_vs_hydropathy.csv and prints the regression table.
"""
import os

import numpy as np
import pandas as pd
from scipy import optimize, stats

import os
import sys

# Some environments set PYTHONSAFEPATH, which drops the script's own
# folder from sys.path; put it back so the import below resolves.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from signal_peptide import CACHE, OUT

KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
      "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
      "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
PHYLUM = {"e_coli": "Proteobacteria", "salmonella": "Proteobacteria",
          "p_aeruginosa": "Proteobacteria", "b_subtilis": "Firmicutes",
          "m_tuberculosis": "Actinobacteria", "s_coelicolor": "Actinobacteria"}


def peak_hydropathy(seq, end, window=9):
    """Highest mean Kyte-Doolittle score over any window inside the signal peptide."""
    if not isinstance(seq, str) or pd.isna(end) or int(end) < window:
        return np.nan
    region = seq[:int(end)]
    if len(region) < window:
        return np.nan
    return max(np.mean([KD.get(c, 0) for c in region[i:i + window]])
               for i in range(len(region) - window + 1))


def logistic(X, y):
    """Maximum-likelihood fit with standard errors from the inverse Hessian."""
    X, y = np.asarray(X, float), np.asarray(y, float)

    def nll(b):
        z = X @ b
        return -np.sum(y * z - np.logaddexp(0, z))

    fit = optimize.minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    p = 1 / (1 + np.exp(-(X @ fit.x)))
    w = np.clip(p * (1 - p), 1e-10, None)
    se = np.sqrt(np.diag(np.linalg.pinv((X * w[:, None]).T @ X + 1e-9 * np.eye(X.shape[1]))))
    return fit.x, se, -fit.fun


def build():
    frames = []
    for species, phylum in PHYLUM.items():
        t = pd.read_csv(os.path.join(CACHE, f"tat_scores_{species}.csv"))
        t["species"], t["phylum"] = species, phylum
        for w in (7, 9, 11):
            t[f"h{w}"] = [peak_hydropathy(s, e, w) for s, e in zip(t.nterm, t.cleav)]
        neg = t[t.label == 0]
        t["hit"] = (t.cnn > np.percentile(neg.cnn, 95)).astype(int)
        t["z"] = (t.cnn - neg.cnn.mean()) / neg.cnn.std()
        frames.append(t[t.label == 1][["species", "phylum", "tat", "cleav",
                                       "h7", "h9", "h11", "cnn", "z", "hit"]])
    d = pd.concat(frames, ignore_index=True)
    d = d.dropna(subset=["h7", "h9", "h11", "cleav"]).reset_index(drop=True)
    d["tat"] = d.tat.astype(bool)
    return d


def main():
    d = build()
    print(f"n = {len(d)}  (Tat {int(d.tat.sum())}, Sec {int((~d.tat).sum())})")
    print(f"signal length median: Sec {d[~d.tat].cleav.median():.0f}, Tat {d[d.tat].cleav.median():.0f}")
    print(f"correlation of signal length with peak hydropathy: {np.corrcoef(d.cleav, d.h9)[0, 1]:+.3f}\n")

    y = d.hit.to_numpy(float)
    one = np.ones(len(d))
    h = d.h9.to_numpy(float)
    tat = d.tat.astype(float).to_numpy()
    length = d.cleav.to_numpy(float)
    species = pd.get_dummies(d.species, drop_first=True).to_numpy(float)
    actino = (d.phylum == "Actinobacteria").astype(float).to_numpy()
    firmicute = (d.phylum == "Firmicutes").astype(float).to_numpy()

    print("coefficient on Tat status, by specification")
    specs = {
        "hydropathy alone":      np.c_[one, h, tat],
        "window 7 residues":     np.c_[one, d.h7.to_numpy(float), tat],
        "window 11 residues":    np.c_[one, d.h11.to_numpy(float), tat],
        "quadratic hydropathy":  np.c_[one, h, h ** 2, tat],
        "+ signal length":       np.c_[one, h, length, tat],
        "species fixed effects": np.c_[one, h, tat, species],
        "all controls together": np.c_[one, h, h ** 2, length, tat, species],
    }
    idx = {"quadratic hydropathy": 3, "+ signal length": 3, "all controls together": 4}
    for name, X in specs.items():
        b, se, _ = logistic(X, y)
        i = idx.get(name, 2)
        print(f"  {name:22s} {b[i]:+7.3f}  SE {se[i]:.3f}  "
              f"p {2 * stats.norm.sf(abs(b[i] / se[i])):.3g}")

    print("\nphylum terms, controlling for hydropathy and Tat status")
    b, se, ll_full = logistic(np.c_[one, h, tat, actino, firmicute], y)
    for name, i in (("Actinobacteria", 3), ("Firmicutes", 4)):
        print(f"  {name:16s} {b[i]:+7.3f}  SE {se[i]:.3f}  "
              f"p {2 * stats.norm.sf(abs(b[i] / se[i])):.3g}")
    _, _, ll_h = logistic(np.c_[one, h], y)
    _, _, ll_ht = logistic(np.c_[one, h, tat], y)
    print(f"\nlikelihood-ratio, adding Tat to hydropathy: chi2 = {2 * (ll_ht - ll_h):.1f}, "
          f"p = {stats.chi2.sf(2 * (ll_ht - ll_h), 1):.3g}")
    print(f"likelihood-ratio, adding phylum on top:      chi2 = {2 * (ll_full - ll_ht):.1f}, "
          f"p = {stats.chi2.sf(2 * (ll_full - ll_ht), 2):.3g}")

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "recall_vs_hydropathy.csv")
    d.to_csv(path, index=False)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
