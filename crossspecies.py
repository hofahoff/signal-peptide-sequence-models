"""
Cross-species generalisation of the human-trained signal peptide models.

Trains the three models from signal_peptide.py on human proteins only, then
applies them unchanged to seven other species. Every evaluation set first has
removed any protein whose N-terminal window clusters with a human *training*
window, so orthologues cannot inflate the result.

Usage:
    python crossspecies.py              # full experiment, writes results/
    python crossspecies.py --skip-neural

Requires: numpy, pandas, scikit-learn, matplotlib (+ torch unless --skip-neural)
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

import os
import sys

# Some environments set PYTHONSAFEPATH, which drops the script's own
# folder from sys.path; put it back so the import below resolves.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from signal_peptide import (AA, AA_IDX, CACHE, NTERM, N_AA, OUT, UNIPROT, FIELDS,
                            homology_split, kmer_features, baum_welch, hmm_loglik,
                            fit_markov, markov_loglik, _signal_end, _first_tm_start)

SPECIES = {"human": 9606, "mouse": 10090, "zebrafish": 7955, "fly": 7227,
           "yeast": 559292, "arabidopsis": 3702, "e_coli": 83333, "plasmodium": 36329}
K, THR = 5, 0.30


def fetch_species(tax: int, with_signal: bool, name: str) -> str:
    """One UniProt stream per species and label, cached, with backoff on 429."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and os.path.getsize(path) > 500:
        return path
    q = f"(organism_id:{tax}) AND (reviewed:true)" + (
        " AND (ft_signal:*)" if with_signal else " NOT (ft_signal:*)")
    url = UNIPROT + "?" + urllib.parse.urlencode({"query": q, "format": "tsv", "fields": FIELDS})
    delay = 6
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=420) as r:
                data = r.read()
            with open(path, "wb") as fh:
                fh.write(data)
            time.sleep(2.5)
            return path
        except Exception:
            if attempt == 5:
                raise
            time.sleep(delay)
            delay *= 2


def species_dataset(sp: str, tax: int) -> pd.DataFrame:
    ren = {"Entry": "acc", "Entry Name": "name", "Signal peptide": "sig",
           "Transmembrane": "tm", "Sequence": "seq"}
    rows = []
    for with_signal, label in ((True, 1), (False, 0)):
        p = fetch_species(tax, with_signal, f"up_{sp}_{'sig' if with_signal else 'nosig'}.tsv")
        df = pd.read_csv(p, sep="\t").rename(columns=ren)
        for r in df.itertuples(index=False):
            s = r.seq
            if not isinstance(s, str) or len(s) < NTERM:
                continue
            if any(c not in AA for c in s[:NTERM]):
                continue
            note = r.sig if isinstance(r.sig, str) else ""
            rows.append(dict(acc=r.acc, name=r.name, label=label, nterm=s[:NTERM],
                             cleav=_signal_end(note) if label else None,
                             tm_start=_first_tm_start(r.tm),
                             tat=("Tat-type signal" in note)))
    d = pd.DataFrame(rows).drop_duplicates(subset="nterm").reset_index(drop=True)
    d["hard_neg"] = (d.label == 0) & d.tm_start.notna() & (d.tm_start <= NTERM)
    d["species"] = sp
    return d


def homology_index(train_windows):
    kms = [frozenset(s[i:i+K] for i in range(len(s)-K+1)) for s in train_windows]
    inv = collections.defaultdict(list)
    for i, ks in enumerate(kms):
        for k in ks:
            inv[k].append(i)
    return kms, inv


def is_homologous(seq, kms, inv) -> bool:
    ks = frozenset(seq[i:i+K] for i in range(len(seq)-K+1))
    cnt = collections.Counter()
    for k in ks:
        lst = inv.get(k)
        if lst and len(lst) <= 400:
            for i in lst:
                cnt[i] += 1
    return any(n / (len(ks) + len(kms[i]) - n) >= THR for i, n in cnt.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-neural", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    print("Building per-species datasets")
    ds = {}
    for sp, tax in SPECIES.items():
        ds[sp] = species_dataset(sp, tax)
        d = ds[sp]
        print(f"  {sp:12s} n={len(d):6d} positives={int(d.label.sum()):5d} "
              f"hard_neg={int(d.hard_neg.sum()):5d} curated_Tat={int(d.tat.sum()):4d}")

    human = homology_split(ds["human"])
    train = human[human.split == "train"].reset_index(drop=True)
    val = human[human.split == "val"].reset_index(drop=True)
    kms, inv = homology_index(train.nterm)

    print("\nRemoving proteins homologous to the human training split")
    evals = {}
    for sp in SPECIES:
        if sp == "human":
            evals[sp] = human[human.split == "test"].reset_index(drop=True)
            print(f"  {sp:12s} test split, {len(evals[sp])} proteins")
            continue
        d = ds[sp]
        keep = np.array([not is_homologous(s, kms, inv) for s in d.nterm])
        evals[sp] = d[keep].reset_index(drop=True)
        print(f"  {sp:12s} removed {int((~keep).sum()):5d} of {len(d):6d} "
              f"({100*(~keep).mean():4.1f}%), kept {int(keep.sum()):6d}")

    enc = lambda ss: np.array([[AA_IDX[c] for c in s] for s in ss], dtype=np.int64)
    Xtr, ytr = enc(train.nterm), train.label.to_numpy()

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    lr.fit(kmer_features(train.nterm.tolist()), ytr)
    A, B, pi = baum_welch(Xtr[ytr == 1], S=12, iters=25, verbose=False)
    lp0, lT = fit_markov(Xtr[ytr == 0])
    models = [("k-mer logistic regression", lambda t: lr.predict_proba(kmer_features(t.nterm.tolist()))[:, 1]),
              ("profile HMM", lambda t: hmm_loglik(enc(t.nterm), A, B, pi) - markov_loglik(enc(t.nterm), lp0, lT))]

    if not args.skip_neural:
        import torch
        from signal_peptide import fit_neural
        masks = {"val": np.ones(len(val), bool)}
        s_nn, nets = fit_neural(np.r_[Xtr, enc(val.nterm)],
                                np.r_[ytr, val.label.to_numpy()],
                                np.r_[np.ones(len(Xtr), bool), np.zeros(len(val), bool)],
                                np.r_[np.zeros(len(Xtr), bool), np.ones(len(val), bool)],
                                {"val": np.r_[np.zeros(len(Xtr), bool), np.ones(len(val), bool)]})

        def nn_score(t):
            with torch.no_grad():
                return np.mean([n(torch.tensor(enc(t.nterm))).numpy() for n in nets], 0)
        models.append(("CNN+BiGRU", nn_score))

    rng = np.random.default_rng(11)

    def boot(y, s, B_=500):
        v = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B_))
             if len(np.unique(y[i])) == 2]
        return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if v else (np.nan, np.nan)

    print("\nEvaluating")
    rows = []
    for sp in SPECIES:
        t = evals[sp]
        y = t.label.to_numpy()
        hard = (t.label == 1) | t.hard_neg
        for nm, fn in models:
            s = fn(t)
            lo, hi = boot(y, s)
            hlo, hhi = boot(y[hard], s[hard])
            rows.append(dict(species=sp, model=nm, n=len(y), positives=int(y.sum()),
                             auc=roc_auc_score(y, s), auc_lo=lo, auc_hi=hi,
                             auprc=average_precision_score(y, s),
                             auc_hard=roc_auc_score(y[hard], s[hard]),
                             auc_hard_lo=hlo, auc_hard_hi=hhi))
        print(f"  {sp:12s} " + "  ".join(f"{r['model'].split()[0]} {r['auc']:.3f}" for r in rows[-len(models):]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "crossspecies_metrics.csv"), index=False)
    print("\nwrote results/crossspecies_metrics.csv")


if __name__ == "__main__":
    main()
