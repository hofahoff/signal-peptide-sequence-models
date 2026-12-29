"""Why the models miss Tat substrates: a three-condition ablation.

The human-trained CNN of signal_peptide.py recovers only 0.20 of the curated
twin-arginine (Tat) substrates across six bacteria, against 0.87 for Sec ones.
Two explanations are confounded in that result: the training set contained no
Tat substrates, and it contained no bacterial proteins at all.

This script separates them. The human training split is augmented with 370
positives drawn from organisms outside the six evaluation species, under one of:

    --condition none    the original human-only model
    --condition sec     370 bacterial Sec signal peptides, Tat-type excluded
    --condition tat     370 bacterial Tat substrates

Everything else is held fixed: architecture, hyperparameters, seeds, the
validation split and the evaluation sets. Added sequences are dropped when any
5-mer Jaccard similarity to an evaluation positive or to the human test split
reaches 0.30, so no condition is scored on what it was trained on.

    python signal_peptide.py          # builds cache/human_split.csv
    python crossspecies.py            # builds cache/tat_scores_<species>.csv
    python tat_ablation.py --condition none
    python tat_ablation.py --condition sec
    python tat_ablation.py --condition tat

Writes results/tat_ablation.csv (recall at 95% specificity, Tat and non-Tat).
"""
import argparse
import io
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

import os
import sys

# Some environments set PYTHONSAFEPATH, which drops the script's own
# folder from sys.path; put it back so the import below resolves.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import signal_peptide as sp
from signal_peptide import AA, AA_IDX, NTERM, CACHE, OUT
from crossspecies import homology_index, is_homologous

# the six evaluation species, by NCBI taxon, excluded from every training pool
EVAL_TAX = {"83333", "99287", "208964", "224308", "83332", "100226"}
BACT = ["e_coli", "salmonella", "p_aeruginosa", "b_subtilis",
        "m_tuberculosis", "s_coelicolor"]
N_AUG = 370                      # matched across conditions
STREAM = "https://rest.uniprot.org/uniprotkb/stream?"

Q_TAT = '(reviewed:true) AND (ft_signal:"Tat-type signal")'
Q_SEC = ('(reviewed:true) AND (taxonomy_id:2) AND (ft_signal:*) '
         'NOT (ft_signal:"Tat-type signal")')


def encode(seqs):
    return np.array([[AA_IDX[c] for c in s] for s in seqs], dtype=np.int64)


def uniprot(query, fields, tries=4):
    url = STREAM + urllib.parse.urlencode(
        {"query": query, "fields": fields, "format": "tsv"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return pd.read_csv(io.StringIO(r.read().decode()), sep="\t")
        except Exception as exc:                       # 429 and transient 5xx
            print(f"  retry {attempt + 1}: {type(exc).__name__}")
            time.sleep(8 * (attempt + 1))
    raise RuntimeError(f"UniProt did not answer: {query}")


def augmentation_pool(condition, forbidden):
    """Positives from outside the evaluation species, homology-filtered."""
    if condition == "none":
        return pd.DataFrame({"nterm": []})
    query = Q_TAT if condition == "tat" else Q_SEC
    pool = uniprot(query, "accession,organism_id,sequence")
    pool.columns = ["accession", "tax", "sequence"]
    pool["tax"] = pool.tax.astype(str)
    pool = pool[~pool.tax.isin(EVAL_TAX)]
    pool["nterm"] = pool.sequence.str[:NTERM]
    ok = pool.nterm.str.len().eq(NTERM) & pool.nterm.apply(lambda s: set(s) <= set(AA))
    pool = pool[ok]
    print(f"  pool outside evaluation species: {len(pool)}")

    kms, inv = homology_index(forbidden)
    pool = pool[~pool.nterm.apply(lambda s: is_homologous(s, kms, inv))]
    print(f"  after homology filter: {len(pool)}")
    if len(pool) > N_AUG:
        pool = pool.sample(n=N_AUG, random_state=0)
    return pool


def evaluation_frames():
    frames = {}
    for name in BACT:
        t = pd.read_csv(os.path.join(CACHE, f"tat_scores_{name}.csv"))
        keep = t.nterm.str.len().eq(NTERM) & t.nterm.apply(lambda s: set(s) <= set(AA))
        frames[name] = t[keep]
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--condition", choices=("none", "sec", "tat"), required=True)
    args = ap.parse_args()

    split = pd.read_csv(os.path.join(CACHE, "human_split.csv"))
    evals = evaluation_frames()

    # nothing homologous to an evaluation positive or to the human test split
    forbidden = (
        [s for f in evals.values() for s in f[f.label == 1].nterm]
        + list(split[split.split == "test"].nterm))
    print(f"condition: {args.condition}")
    pool = augmentation_pool(args.condition, forbidden)

    aug = pd.DataFrame({"nterm": pool.nterm.to_numpy() if len(pool) else [],
                        "label": 1, "hard": False, "split": "train"})
    d = pd.concat([split[["nterm", "label", "hard", "split"]], aug], ignore_index=True)
    X, y = encode(d.nterm), d.label.to_numpy()
    s = d.split.to_numpy()
    tr, va, te = s == "train", s == "val", s == "test"
    print(f"  train {tr.sum()} (augmented with {len(aug)}) | val {va.sum()} | test {te.sum()}")

    _, nets = sp.fit_neural(X, y, tr, va, {"val": va, "test": te})

    import torch

    def score(seqs):
        xt = torch.tensor(encode(seqs))
        out = []
        for net in nets:
            net.eval()
            with torch.no_grad():
                out.append(torch.sigmoid(net(xt)).numpy())
        return np.mean(out, axis=0)

    label = {"none": "CNN (original)", "sec": "CNN+bacterialSec", "tat": "CNN+Tat"}[args.condition]
    rows = []
    for name, t in evals.items():
        col = score(t.nterm.tolist())
        lab = t.label.to_numpy()
        thr = np.percentile(col[lab == 0], 95)          # 95% specificity, per species
        tat = t.tat.astype(bool).to_numpy()
        rows.append(dict(species=name, model=label, tat_n=int((lab == 1).__and__(tat).sum()),
                         rec_tat=float((col[(lab == 1) & tat] > thr).mean()),
                         rec_non=float((col[(lab == 1) & ~tat] > thr).mean())))
    r = pd.DataFrame(rows)
    print("\n" + r.round(3).to_string(index=False))
    print(f"\npooled Tat recall (n={int(r.tat_n.sum())}): "
          f"{np.average(r.rec_tat, weights=r.tat_n):.3f}")

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "tat_ablation.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        r = pd.concat([old[old.model != label], r], ignore_index=True)
    r.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
