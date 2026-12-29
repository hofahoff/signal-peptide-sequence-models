"""Redraw the figures that signal_peptide.py does not produce.

signal_peptide.py draws figure 3 at the end of its own run. The remaining data
figures are drawn here, each from a table committed under results/, so that
every data figure in this repository has a script behind it.

    python signal_peptide.py        # writes results/figure3_performance.png
    python crossspecies.py          # writes the cross-species tables
    python tat_ablation.py --condition {none,sec,tat}
    python hydropathy.py            # writes results/recall_vs_hydropathy.csv
    python figures.py               # writes figures 2, 4, 5, 6 and 7
    python figures.py --only 7      # just one of them

figure1_biology.png is a schematic of co-translational targeting and signal
peptidase cleavage. It is drawn by hand from the PDB entries and papers cited
in results/FIGURES.md rather than computed from data, so it has no generator
here.

Requires numpy, pandas, matplotlib and scipy. Figure 2 additionally imports
signal_peptide to rebuild the dataset and the split, which uses the UniProt
downloads under cache/ (or fetches them if the cache is empty).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

OUT = "results"

BLUE, GREY, DARK, RED = "#2B6CB0", "#9A9A9A", "#4A4A4A", "#B4472F"
META = "#6B6B6B"


def style(sizes=(9, 8, 7)):
    base, mid, small = sizes
    plt.rcParams.update({
        "figure.dpi": 400, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": mid, "xtick.labelsize": small,
        "ytick.labelsize": small, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out",
        "ytick.direction": "out", "legend.frameon": False,
    })


def letters(axes, labels="abcdefgh"):
    for ax, L in zip(axes, labels):
        ax.text(-0.18, 1.02, L, transform=ax.transAxes,
                fontweight="bold", fontsize=10, va="bottom", ha="left")


def wilson(k, n, z=1.96):
    """Score interval; a normal interval is wrong at the recalls plotted here."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(centre - half, 0.0), min(centre + half, 1.0)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
# Figure 2: the dataset and the homology-aware split
# --------------------------------------------------------------------------- #
def figure2():
    # PYTHONSAFEPATH, set in some environments, drops the script's own folder
    # from sys.path, so put it back before importing the pipeline module.
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import signal_peptide as sp

    d = sp.build_dataset()
    d = sp.homology_split(d)
    counts = d.groupby("split").agg(n=("acc", "size"),
                                    pos=("label", "sum"),
                                    hard=("hard_neg", "sum"))
    counts = counts.reindex(["train", "val", "test"])

    sizes = d.groupby("cluster").size().to_numpy()

    style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.5))

    removed = [("shorter than 60 residues,\nor ambiguous residue codes", 169),
               ("exact duplicate\nN-terminal windows", 360)]
    ys = np.arange(len(removed))[::-1]
    a.barh(ys, [r[1] for r in removed], color=DARK, height=0.42)
    for (label, n), yy in zip(removed, ys):
        a.annotate(f"{n}", (n, yy), textcoords="offset points", xytext=(6, 0),
                   va="center", fontsize=8, color=DARK, fontweight="bold")
        a.text(0, yy + 0.30, label, fontsize=6.5, color=META, va="bottom")
    a.set_yticks([])
    a.set_ylim(-0.75, len(removed) - 0.15)
    a.set_xlim(0, max(r[1] for r in removed) * 1.3)
    a.set_xlabel("Entries removed")
    a.set_title("What the filters remove")
    a.spines["left"].set_visible(False)
    a.annotate(f"20,429 downloaded  →  {len(d):,} kept", (0, -0.62),
               fontsize=7, color=DARK)

    x = np.arange(len(counts))
    other = counts.n - counts.pos - counts.hard
    b.bar(x, counts.pos, color=BLUE, label="signal peptide")
    b.bar(x, counts.hard, bottom=counts.pos, color=GREY, label="TM anchor")
    b.bar(x, other, bottom=counts.pos + counts.hard, color="#D8D8D8",
          label="other negative")
    for i, (n, p) in enumerate(zip(counts.n, counts.pos)):
        b.annotate(f"{100*p/n:.1f}%", (i, n), textcoords="offset points",
                   xytext=(0, 4), ha="center", fontsize=7, color=META)
    b.set_xticks(x)
    b.set_xticklabels(counts.index)
    b.set_ylabel("Proteins")
    b.set_title("Each split, same positive rate")
    b.legend(loc="upper right", fontsize=6.5)
    b.margins(y=0.18)

    big = sizes[sizes > 1]
    c.hist(big, bins=np.arange(2, big.max() + 2) - 0.5, color=DARK)
    c.set_yscale("log")
    c.set_xlabel("Proteins in a cluster")
    c.set_ylabel("Clusters (log)")
    c.set_title("Clusters, singletons omitted")
    c.annotate(f"{(sizes == 1).sum():,} singletons\nlargest cluster {sizes.max()}",
               (0.97, 0.9), xycoords="axes fraction", ha="right", va="top",
               fontsize=7, color=META)

    letters((a, b, c))
    fig.tight_layout(w_pad=2.0)
    save(fig, "figure2_dataset.png")


# --------------------------------------------------------------------------- #
# Figure 4: what the model predicts, protein by protein
# --------------------------------------------------------------------------- #
def figure4():
    p = pd.read_csv(os.path.join(OUT, "test_predictions.csv"))
    if "score_cnn_bigru" not in p.columns:
        raise SystemExit("test_predictions.csv has no CNN column; "
                         "run python signal_peptide.py first")
    s = p.score_cnn_bigru.to_numpy()

    groups = [("signal peptide", p.label == 1, BLUE),
              ("N-terminal TM anchor", (p.label == 0) & (p.hard_negative == 1), DARK),
              ("other negative", (p.label == 0) & (p.hard_negative == 0), GREY)]

    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                               gridspec_kw={"width_ratios": [1, 1.15]})

    for i, (name, m, col) in enumerate(groups):
        v = s[m.to_numpy()]
        y = i + np.random.default_rng(0).uniform(-0.17, 0.17, v.size)
        a.plot(v, y, ".", color=col, ms=2, alpha=0.25, zorder=2)
        a.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=col, lw=2.4, zorder=3)
        a.annotate(f"n = {v.size:,},  median {np.median(v):.2f}",
                   (0.015, i - 0.28), xycoords=("axes fraction", "data"),
                   ha="left", va="bottom", fontsize=6.5, color=META)
    a.set_yticks(range(len(groups)))
    a.set_yticklabels([g[0].replace(" ", "\n", 1) for g in groups], fontsize=7)
    a.set_xlabel("CNN+BiGRU score (logit)")
    a.set_title("Anchors sit between the classes")
    a.invert_yaxis()
    a.margins(y=0.14)

    name = p.entry_name.str.replace("_HUMAN", "", regex=False)
    miss = p[p.label == 1].nsmallest(8, "score_cnn_bigru")
    false = p[p.label == 0].nlargest(8, "score_cnn_bigru")
    rows = [(name[i], p.score_cnn_bigru[i], BLUE, p.cleavage_site[i])
            for i in miss.index]
    rows += [(name[i], p.score_cnn_bigru[i],
              DARK if p.hard_negative[i] else GREY, np.nan) for i in false.index]

    y = np.arange(len(rows))[::-1]
    for (nm, sc, col, cl), yy in zip(rows, y):
        b.plot([0, sc], [yy, yy], color=col, lw=1.0, alpha=0.6, zorder=2)
        b.plot([sc], [yy], "o", color=col, ms=5, mfc="white", mew=1.6, zorder=3)
        lab = nm if np.isnan(cl) else f"{nm} (cleaves at {int(cl)})"
        b.annotate(lab, (sc, yy), textcoords="offset points",
                   xytext=(-8 if sc < 0 else 8, 0), fontsize=6.5,
                   ha="right" if sc < 0 else "left", va="center", color=col)
    b.axvline(0, color=META, lw=0.9, ls=(0, (3, 3)))
    b.set_yticks([])
    b.set_xlabel("CNN+BiGRU score (logit)")
    b.set_title("Lowest-scoring positives, highest-scoring negatives")
    b.set_xlim(min(r[1] for r in rows) - 15, max(r[1] for r in rows) + 13)
    for sp_ in ("left",):
        b.spines[sp_].set_visible(False)

    letters((a, b))
    fig.tight_layout(w_pad=1.6)
    save(fig, "figure4_predictions.png")


# --------------------------------------------------------------------------- #
# Figure 5: transfer across species, and the pathway it never saw
# --------------------------------------------------------------------------- #
ORDER = ["human", "mouse", "zebrafish", "fly", "yeast", "arabidopsis",
         "plasmodium", "e_coli"]
PRETTY = {"human": "human", "mouse": "mouse", "zebrafish": "zebrafish",
          "fly": "fly", "yeast": "yeast", "arabidopsis": "Arabidopsis",
          "plasmodium": "Plasmodium", "e_coli": "E. coli"}
MODELS = [("k-mer logistic regression", GREY, ":"),
          ("profile HMM", DARK, "--"),
          ("CNN+BiGRU", BLUE, "-")]


def figure5():
    m = pd.read_csv(os.path.join(OUT, "crossspecies_metrics.csv"))
    cs = pd.read_csv(os.path.join(OUT, "cleavage_stratified.csv"))
    tat = pd.read_csv(os.path.join(OUT, "tat_curated.csv"))

    order = [s for s in ORDER if s in set(m.species)]
    x = np.arange(len(order))

    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    (a, b), (c, e) = axes

    for ax, col, lo, hi, title in (
            (a, "auc", "auc_lo", "auc_hi", "Against all negatives"),
            (b, "auc_hard", "auc_hard_lo", "auc_hard_hi",
             "Against N-terminal TM anchors only")):
        for name, colour, dash in MODELS:
            g = m[m.model == name].set_index("species").reindex(order)
            ax.plot(x, g[col], dash, color=colour, lw=1.7, zorder=3)
            ax.plot(x, g[col], "o", color=colour, ms=4, mfc="white", mew=1.4,
                    zorder=4)
            ax.vlines(x, g[lo], g[hi], color=colour, lw=1.0, alpha=0.6, zorder=2)
        ax.axhline(0.5, color=META, lw=0.9, ls=(0, (3, 3)), zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([PRETTY[s] for s in order], rotation=35,
                           ha="right", fontsize=6.5)
        ax.set_ylabel("Area under ROC curve")
        ax.set_title(title)
        ax.set_ylim(0.38, 1.03)
    a.annotate("chance", (0.01, 0.5), xycoords=("axes fraction", "data"),
               va="bottom", fontsize=6.5, color=META)
    for name, colour, _ in MODELS:
        g = m[m.model == name].set_index("species").reindex(order)
        a.annotate(name.replace(" logistic regression", "\nlogistic regression"),
                   (x[-1], g[ "auc"].iloc[-1]), textcoords="offset points",
                   xytext=(7, -2), fontsize=6.5, color=colour, va="center")

    cnn = cs[cs.model == "CNN+BiGRU"] if "model" in cs.columns else cs
    for species, colour, dy in (("human", BLUE, 9), ("e_coli", RED, -13)):
        g = cnn[cnn.species == species]
        if g.empty:
            continue
        xs = np.arange(len(g))
        c.plot(xs, g.recall, "-o", color=colour, lw=1.7, ms=5, mfc="white",
               mew=1.6, zorder=3)
        c.annotate(PRETTY[species], (xs[-1], g.recall.iloc[-1]),
                   textcoords="offset points", xytext=(7, 0), fontsize=7,
                   color=colour, va="center", fontweight="bold")
        for xx, (_, r) in zip(xs, g.iterrows()):
            c.annotate(f"n={int(r.n)}", (xx, r.recall), textcoords="offset points",
                       xytext=(0, dy), ha="center", fontsize=6, color=colour,
                       alpha=0.8)
        c.set_xticks(xs)
        c.set_xticklabels(g.bin, fontsize=6.5)
    c.set_xlabel("Annotated cleavage position")
    c.set_ylabel("Recall at 95% specificity")
    c.set_title("Late cleavage is where transfer fails")
    c.set_ylim(-0.05, 1.12)

    cnn_tat = tat[tat.model == "CNN+BiGRU"] if "model" in tat.columns else tat
    labels = {False: "Sec (other signal peptides)", True: "twin-arginine (Tat)"}
    for i, key in enumerate([False, True]):
        g = cnn_tat[cnn_tat.tat.astype(bool) == key]
        if g.empty:
            continue
        n = int(g.n.sum())
        k = int(round((g.recall * g.n).sum()))
        p, lo, hi = wilson(k, n)
        colour = DARK if key is False else RED
        e.barh([i], [p], color=colour, height=0.34, zorder=2)
        e.plot([lo, hi], [i, i], color="white", lw=1.4, zorder=3)
        e.annotate(f"{p:.2f}", (p, i), textcoords="offset points",
                   xytext=(7, 0), va="center", fontsize=8, color=colour,
                   fontweight="bold")
        e.text(0.0, i - 0.30, f"{labels[key]}   (n = {n:,})", fontsize=7,
               color=colour, va="bottom")
    e.set_yticks([])
    e.set_ylim(1.45, -0.75)
    e.set_xlim(0, 1.05)
    e.set_xlabel("Recall at 95% specificity")
    e.set_title("The pathway the model never saw")
    e.spines["left"].set_visible(False)

    letters((a, b, c, e))
    fig.tight_layout(w_pad=2.4, h_pad=2.4)
    save(fig, "figure5_crossspecies.png")


# --------------------------------------------------------------------------- #
# Figure 6: the ablation that splits the blind spot in two
# --------------------------------------------------------------------------- #
COND = [("CNN (original)", "human only"),
        ("CNN+bacterialSec", "+ bacterial Sec"),
        ("CNN+Tat", "+ Tat")]


def figure6():
    d = pd.read_csv(os.path.join(OUT, "tat_ablation.csv"))
    names = [c[0] for c in COND]
    x = np.arange(len(COND))

    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))

    for ax, col, title in ((a, "rec_tat", "Curated Tat substrates"),
                           (b, "rec_non", "Sec positives, same scale")):
        pooled = []
        for cond in names:
            g = d[d.model == cond]
            pooled.append(np.average(g[col], weights=g.tat_n))
        named = {"m_tuberculosis": ("M. tuberculosis", 7),
                 "s_coelicolor": ("S. coelicolor", -8)}
        for species, g in d.groupby("species"):
            g = g.set_index("model").reindex(names)
            ax.plot(x, g[col], "-", color=GREY, lw=0.9, alpha=0.7, zorder=2)
            if species in named:
                label, dy = named[species]
                ax.annotate(label, (x[-1], g[col].iloc[-1]),
                            textcoords="offset points", xytext=(7, dy),
                            fontsize=6.5, color=META, va="center")
        ax.plot(x, pooled, "-o", color=RED if col == "rec_tat" else DARK,
                lw=2.2, ms=6, mfc="white", mew=1.8, zorder=4)
        for xx, v in zip(x, pooled):
            ax.annotate(f"{v:.3f}", (xx, v), textcoords="offset points",
                        xytext=(-16 if xx == x[-1] else 0, 9),
                        ha="right" if xx == x[-1] else "center", fontsize=7,
                        color=RED if col == "rec_tat" else DARK)
        ax.set_xticks(x)
        ax.set_xticklabels([c[1] for c in COND], fontsize=7)
        ax.set_ylabel("Recall at 95% specificity")
        ax.set_title(title)
        ax.set_ylim(-0.05, 1.14)
        ax.set_xlim(-0.35, len(COND) - 0.08)

    a.annotate("pooled, weighted by\nsubstrate count", (0.03, 0.80),
               xycoords="axes fraction", fontsize=6.5, color=RED)
    letters((a, b))
    fig.tight_layout(w_pad=2.2)
    save(fig, "figure6_ablation.png")


# --------------------------------------------------------------------------- #
# Figure 7: hydropathy does not explain the Tat gap
# --------------------------------------------------------------------------- #
def _logistic(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    nll = lambda b: -np.sum(y * (X @ b) - np.logaddexp(0, X @ b))
    fit = optimize.minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    p = 1 / (1 + np.exp(-(X @ fit.x)))
    w = np.clip(p * (1 - p), 1e-10, None)
    se = np.sqrt(np.diag(np.linalg.pinv((X * w[:, None]).T @ X
                                        + 1e-9 * np.eye(X.shape[1]))))
    return fit.x, se


def figure7():
    d = pd.read_csv(os.path.join(OUT, "recall_vs_hydropathy.csv"))
    d["tat"] = d.tat.astype(bool)

    d["bin"] = pd.qcut(d.h9, 6, duplicates="drop")
    pts = {}
    for lab, g in (("Sec", d[~d.tat]), ("Tat", d[d.tat])):
        pts[lab] = np.array([(b.mid, *wilson(gg.hit.sum(), len(gg)), len(gg))
                             for b, gg in g.groupby("bin", observed=True)
                             if len(gg) >= 3])

    one = np.ones(len(d))
    h = d.h9.to_numpy(float)
    tat = d.tat.astype(float).to_numpy()
    length = d.cleav.to_numpy(float)
    species = pd.get_dummies(d.species, drop_first=True).to_numpy(float)
    y = d.hit.to_numpy(float)

    specs = [("hydropathy alone", np.c_[one, h, tat], 2),
             ("window 7 residues", np.c_[one, d.h7.to_numpy(float), tat], 2),
             ("window 11 residues", np.c_[one, d.h11.to_numpy(float), tat], 2),
             ("quadratic hydropathy", np.c_[one, h, h ** 2, tat], 3),
             ("+ signal length", np.c_[one, h, length, tat], 3),
             ("species fixed effects", np.c_[one, h, tat, species], 2),
             ("all controls together",
              np.c_[one, h, h ** 2, length, tat, species], 4)]
    fitted = []
    for name, X, i in specs:
        b, se = _logistic(X, y)
        fitted.append((name, b[i], se[i]))

    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 3.3),
                               gridspec_kw={"width_ratios": [1.15, 1]})
    for lab, colour in (("Sec", DARK), ("Tat", RED)):
        arr = pts[lab]
        a.plot(arr[:, 0], arr[:, 1], "-o", color=colour, lw=1.8, ms=5,
               mfc="white", mec=colour, mew=1.6, zorder=3)
        a.vlines(arr[:, 0], arr[:, 2], arr[:, 3], color=colour, lw=1.1,
                 alpha=0.7, zorder=2)
        a.annotate(lab, (arr[-1, 0], arr[-1, 1]), textcoords="offset points",
                   xytext=(7, -3), color=colour, fontsize=8, fontweight="bold")
    a.set_xlabel("peak h-region hydropathy")
    a.set_ylabel("recall at 95% specificity")
    a.set_title("Tat substrates are missed at any hydropathy")
    a.set_ylim(-0.05, 1.08)

    ys = np.arange(len(fitted))[::-1]
    for (_, coef, se), yy in zip(fitted, ys):
        b.plot([coef - 1.96 * se, coef + 1.96 * se], [yy, yy], color=RED,
               lw=1.3, alpha=0.75, zorder=2)
        b.plot([coef], [yy], "o", color=RED, ms=5, mfc="white", mew=1.6, zorder=3)
    b.axvline(0, color=META, lw=0.9, ls=(0, (3, 3)), zorder=1)
    b.set_yticks(ys)
    b.set_yticklabels([f[0] for f in fitted])
    b.set_xlabel("logistic coefficient on Tat status")
    b.set_title("The penalty survives every control")
    b.set_xlim(-4.3, 0.6)
    b.set_ylim(-0.6, len(fitted) - 0.4)

    letters((a, b))
    fig.subplots_adjust(left=0.093, right=0.985, top=0.87, bottom=0.165,
                        wspace=0.52)
    save(fig, "figure7_hydropathy.png")


FIGURES = {2: figure2, 4: figure4, 5: figure5, 6: figure6, 7: figure7}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", type=int, choices=sorted(FIGURES),
                    help="draw a single figure")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for n in ([args.only] if args.only else sorted(FIGURES)):
        print(f"Figure {n}")
        FIGURES[n]()


if __name__ == "__main__":
    main()
