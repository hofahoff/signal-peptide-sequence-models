# Signal peptides from sequence: what a small model learns, and where it stops

Three model classes — order-blind k-mer counts, a profile HMM fitted by Baum–Welch, and a
60,289-parameter CNN+BiGRU — trained on human protein N-termini under a homology-aware split,
then pushed until they fail. They transfer across eight taxa without retraining, including a
bacterium sharing no detectable homology with the training data, and then miss four fifths of
bacterial twin-arginine substrates. An ablation separates that failure into two measurable
causes, and the one species that escapes it turns out to have a biophysical explanation.

![Ribosome-translocon and signal peptidase, drawn from deposited structures](results/figure1_biology.png)

### Key results

| | |
|---|---|
| Held-out human test (3,980 proteins) | CNN **MCC 0.925**, AUC 0.993 — against MCC 0.555 for composition alone |
| Transfer to 8 taxa, no retraining | AUC 0.958–0.993, including *E. coli* at 0.966 after removing every homologue |
| Twin-arginine (Tat) substrates | recall **0.20** against 0.872 for Sec — a pathway absent from the training data |
| Cause, by ablation | **34%** generic bacterial exposure, **66%** pathway-specific examples |
| Why Tat is missed | hydropathy explains part of it; Tat status stays strongly negative on top (p = 7 × 10⁻⁶ with every control) |
| The actinobacteria "exception" | explained by hydropathy — no residual phylum effect (p = 0.52) |

Every number above is produced by the scripts in this repository; none is quoted from published
values.

## Why this task

Signal peptide prediction is a compact test of what a sequence model can learn from a short
window. The signal lies in the first thirty-odd residues of a variable-length protein, the
classes are imbalanced at roughly one in six, and the hardest negatives — N-terminal
transmembrane helices — share the hydrophobic core that defines a positive. The task also
carries a leakage trap that stays invisible unless the split is built against it.

Three model classes are compared as a ladder of capacity over the same window: a feature-summary
baseline, an explicit state model, and a recurrent network. The question is how much of the
known biology each one recovers without being told any of it, and where each one stops.

## Results

Held-out test set: 3,980 proteins (710 positive, 518 hard negative), sharing no sequence cluster
with the training data.

| Model | AUC | 95% CI | AUPRC | AUC vs hard negatives | 95% CI |
|---|---|---|---|---|---|
| k-mer logistic regression | 0.898 | 0.886–0.909 | 0.616 | 0.715 | 0.686–0.747 |
| Profile HMM | 0.965 | 0.959–0.971 | 0.829 | 0.891 | 0.872–0.911 |
| CNN+BiGRU (60,289 params) | **0.993** | 0.989–0.996 | **0.979** | **0.980** | 0.972–0.986 |

Paired bootstrap (1,000 resamples), CNN+BiGRU minus profile HMM: **+0.028 AUC** overall
(95% CI +0.023 to +0.033), **+0.089 AUC** on positives versus hard negatives
(95% CI +0.070 to +0.107).

AUC is threshold-free and compresses these differences. Matthews correlation coefficient — the
metric this literature reports — is computed at a threshold chosen on the validation split and
applied unchanged to test:

| Model | MCC (val) | MCC (test) | MCC vs hard negatives | Sens | Spec | Prec | TP / FP / FN |
|---|---|---|---|---|---|---|---|
| k-mer logistic regression | 0.580 | 0.555 | 0.330 | 0.744 | 0.873 | 0.560 | 528 / 415 / 182 |
| Profile HMM | 0.769 | 0.769 | 0.681 | 0.889 | 0.934 | 0.744 | 631 / 217 / 79 |
| CNN+BiGRU | **0.926** | **0.925** | **0.877** | 0.937 | 0.987 | 0.941 | 665 / 42 / 45 |

Same ordering, different spacing: in AUC the baseline looks merely weaker, in MCC it is unusable —
415 false positives against 528 true ones. Validation and test MCC agree within 0.025 for every
model, so the tuned thresholds transfer.

Recall figures elsewhere in this repository are quoted at 95% specificity, a fixed false-positive
rate chosen so methods can be compared on equal terms. That is a comparability setting, not a
deployment one: the CNN scores MCC 0.925 at its tuned threshold and 0.863 at 95% specificity,
which admits roughly 164 false positives where the tuned threshold admits 42.

Reproduce with `python mcc.py`.

**Three findings:**

1. **Order carries most of the task.** Composition alone reaches 0.616 AUPRC; a state model over
   the same residues reaches 0.829 with no new features. Nothing was added but sequence order.
2. **The hard subset is where models separate.** Against N-terminal transmembrane anchors —
   hydrophobic in much the same way signal peptides are — the baseline collapses to 0.715 and the
   HMM loses 7 points, while the neural model holds at 0.980. A single pooled AUC hides this.
3. **The biology was recovered unsupervised.** Occlusion importance peaks at residues 8–15, the
   hydrophobic h-region, not at the cleavage site (median residue 22), which the model was never
   shown. That is the classical n/h/c signal-peptide architecture, learned from yes/no labels.

## Data

Reviewed (Swiss-Prot) human proteins from the UniProt REST API, downloaded by the script.

- 3,616 entries with an annotated signal peptide, 16,813 without.
- The first 60 residues of each protein are the model input. Windows shorter than 60 residues or
  containing ambiguous residue codes were dropped (169), as were exact duplicate windows (360).
- **19,900 proteins, 3,549 positive (17.8%), 16,351 negative**, of which **2,536 hard negatives**
  (no signal peptide, first transmembrane segment beginning inside the window).
- 735 positives carry experimental evidence (ECO:0000269); the rest are annotated by similarity
  or rule. This is the main label-quality caveat.

## Split: homology control

Two paralogues split across train and test are close to the same observation counted twice, so
a random split silently inflates every number. N-terminal windows are clustered by 5-mer
Jaccard similarity (linked at ≥ 0.30, single-linkage via an inverted index) and **whole
clusters** are assigned to splits.

| Split | Proteins | Positives | Positive rate | Hard negatives |
|---|---|---|---|---|
| Train | 13,930 | 2,484 | 0.178 | 1,746 |
| Validation | 1,990 | 355 | 0.178 | 272 |
| Test | 3,980 | 710 | 0.178 | 518 |

18,647 clusters, largest 28 members; **no cluster is shared between train and test.**

## Models

1. **k-mer logistic regression** — counts of 20 amino acids and 400 dipeptides, standardised,
   L2-regularised (C = 0.1). Deliberately order-blind: the control for how much of the task is
   composition alone.
2. **Profile HMM** — 12 states, left-to-right (self-loop and single step, no skips), categorical
   emissions, fitted by Baum–Welch with scaled forward–backward on positive training windows
   (25 iterations; mean log-likelihood per sequence −179.4 → −160.9). Scored as a log-likelihood
   ratio against a first-order Markov background fitted on training negatives. Written from
   scratch in NumPy.
3. **CNN+BiGRU** — embedding (20→32), one convolution (64 filters, width 7), bidirectional GRU
   (48 units per direction), mean-and-max pooling, two dense layers. 60,289 parameters. Adam,
   class-weighted BCE, early stopping on validation AUPRC, three seeds averaged. ~10 min on CPU.

## Running it

```bash
pip install -r requirements.txt
python signal_peptide.py                # full pipeline, writes results/
python signal_peptide.py --skip-neural  # baselines only, ~1 min, no torch needed
```

Data is downloaded on first run and cached in `cache/`. Seeds are fixed; the baseline numbers
above reproduce exactly, and the neural result is the mean of seeds 0, 1 and 2.

## Repository

```
signal_peptide.py              full pipeline: download, split, three models, evaluation, figure
crossspecies.py                train on human, evaluate on eight taxa; curated Tat analysis
tat_ablation.py                three-condition ablation of the Tat blind spot
mcc.py                         MCC and confusion matrices, thresholds tuned on validation
hydropathy.py                  is the Tat gap explained by hydrophobicity? (no)
figures.py                     redraws figures 2, 4, 5, 6 and 7 from the tables above
signal_peptide_project.ipynb   the exploratory notebook, with outputs
results/figure1_biology.png    mechanism, from deposited structures (PDB 6W6L, 9RJB)
results/figure3_performance.png  model comparison with bootstrap intervals
results/figure5_crossspecies.png cross-species generalisation and the Tat gap
results/model_metrics.csv      metrics with bootstrap intervals
results/test_predictions.csv   per-protein test scores from all three models (3,980 rows)
results/crossspecies_metrics.csv  per-species metrics for all eight taxa
results/tat_curated.csv        curated UniProt Tat substrates and their scores
results/figure6_ablation.png   the ablation above, both panels
results/tat_ablation.csv       recall under each of the three training conditions
results/mcc_metrics.csv        MCC, sensitivity, specificity, precision, confusion counts
results/occlusion.csv          mean score drop when each N-terminal position is masked
results/figure7_hydropathy.png recall against hydropathy, and the Tat penalty's robustness
results/recall_vs_hydropathy.csv  per-substrate hydropathy, score and hit, 1,303 rows
```

## Cross-species generalisation

The models were trained on human proteins only and applied unchanged to seven
other species. Each evaluation set first had removed every protein whose
N-terminal window clusters with a human *training* window, so orthologues cannot
inflate the result: that removes 35.9% of mouse, 12.1% of zebrafish, 2.8% of fly,
0.3% of yeast and *Arabidopsis*, 0.9% of *Plasmodium* and none of *E. coli* — a
gradient that tracks phylogenetic distance.

![Cross-species](results/figure5_crossspecies.png)

| Species | k-mer LR | Profile HMM | CNN+BiGRU |
|---|---|---|---|
| human (held out) | 0.898 | 0.965 | 0.993 |
| mouse | 0.904 | 0.963 | 0.993 |
| zebrafish | 0.860 | 0.961 | 0.989 |
| fly | 0.858 | 0.961 | 0.987 |
| yeast | 0.811 | 0.965 | 0.985 |
| *Arabidopsis* | 0.830 | 0.963 | 0.989 |
| *Plasmodium* | 0.679 | 0.903 | 0.958 |
| *E. coli* | 0.706 | 0.916 | 0.966 |

Three things came out of this.

**The hypothesis was wrong.** I expected the neural model's advantage to shrink
out of distribution, on the reasoning that a 60k-parameter network can memorise
human-specific regularities where a 12-state HMM can only encode n/h/c grammar.
The ranking is preserved in every species and the neural model degrades least,
losing under three AUC points between human and *E. coli*.

**Composition is species-specific; architecture is not.** The k-mer baseline falls
from 0.898 to 0.706, and against *E. coli* transmembrane anchors it reaches 0.461
(95% CI 0.431–0.494) — below chance, meaning amino-acid composition alone ranks
bacterial TM anchors above bacterial signal peptides.

**The failure mode is the Tat pathway.** Recall is flat across cleavage positions
in human but falls to 0.25 in *E. coli* for cleavage beyond residue 30. Using
UniProt's curated `Tat-type signal` annotation across six bacteria, recall on the
60 Tat substrates is 0.20 against 0.87 on the other 1,246 signal peptides. Tat
h-regions peak later and lower in hydropathy, which is the feature the occlusion
analysis shows the model depends on. The effect is not uniform: *S. coelicolor*
Tat substrates are found at 1.00 (n = 5), and both actinobacteria do better than
the rest.

This recapitulates rather than discovers: SignalP 6.0 models five signal peptide
classes including Tat, and DTU maintains TatP as a dedicated Tat predictor. The
contribution here is the controlled demonstration — homology removed, mechanism
attributed — not the fact that Sec and Tat differ. No comparison against SignalP
or TatP is reported in this repository.

Reproduce with `python crossspecies.py`.

## Why the Tat substrates are missed

The 0.20 recall above has two candidate explanations, and the cross-species run
confounds them: the training set contained no Tat substrates, and it contained
no bacterial proteins at all. `tat_ablation.py` separates them by augmenting the
human training split with 370 positives from organisms outside the six
evaluation species, under three conditions. Architecture, hyperparameters,
seeds, the validation split and the evaluation sets are held fixed; added
sequences are dropped when any 5-mer Jaccard similarity to an evaluation
positive or to the human test split reaches 0.30.

| Training set | Tat recall (n = 60) |
| --- | --- |
| human only | 0.200 |
| + 370 bacterial Sec, Tat-type excluded | 0.467 |
| + 370 Tat | 0.983 |

![Tat ablation](results/figure6_ablation.png)

Both factors are real and they are separable. Showing the model bacterial Sec
signal peptides alone closes 34% of the gap, so a third of the deficit was never
about the Tat pathway — it was that a human-trained model had never seen a
bacterial signal peptide. The remaining two thirds require Tat examples.

The non-Tat column confirms the split. Bacterial-Sec and Tat augmentation give
near-identical Sec recall (*E. coli* 0.945 against 0.939, *P. aeruginosa* 0.961
against 0.954, *M. tuberculosis* 0.754 against 0.754), so that improvement is
generic bacterial adaptation with no Tat-specific component, while on Tat
substrates the two conditions diverge from 0.467 to 0.983. *M. tuberculosis* is
the clearest case: bacterial Sec training leaves its Tat recall unchanged at
0.364, and Tat training takes it to 1.000. *S. coelicolor* is at 1.00 under
every condition and never had the blind spot.

Adding Tat costs nothing on the original task: human held-out AUC moves 0.9928
to 0.9921 and AUPRC 0.9793 to 0.9755. 60,289 parameters are sufficient for both
export pathways; the model had simply never been shown one of them.

Reproduce with `python tat_ablation.py --condition {none,sec,tat}`.

## Hydropathy is not the whole story

The natural reading of the Tat gap is hydrophobicity: Tat h-regions are less hydrophobic — long
established, [Cristóbal 1999](https://doi.org/10.1093/emboj/18.11.2982) — and occlusion says the
model keys on exactly that. `hydropathy.py` tests whether that is sufficient. It is not.

![Recall against hydropathy](results/figure7_hydropathy.png)

Across all 1,303 annotated positives in the six evaluation bacteria, peak h-region hydropathy is a
strong predictor of recall (+2.61 per unit, p = 1 × 10⁻³⁸). But **Tat status remains strongly
negative on top of it**: −2.41, p = 2 × 10⁻¹¹, and adding it to a hydropathy-only model improves
fit by χ² = 55.3 (p = 1 × 10⁻¹³). At matched hydropathy the gap is stark — below 2.14 peak
hydropathy, Sec substrates are recovered at 0.503 (n = 173) against 0.114 for Tat (n = 44), Fisher
p = 1 × 10⁻⁶. Within *E. coli* alone, below its median hydropathy, 0.840 (n = 225) against 0.111
(n = 27), p = 3 × 10⁻¹⁴.

The penalty survives every control tried: hydropathy windows of 7, 9 and 11 residues, a quadratic
hydropathy term, species fixed effects, and all of them together (−2.16, p = 7 × 10⁻⁶). Signal
length absorbs roughly 40% of it (−2.41 to −1.48) — Tat signals are longer, median 35 residues
against 23, which matters for a model trained on human signals with a median of 22 — but it does
not remove it. Something about Tat signals beyond their hydrophobicity and their length puts them
outside the distribution this model learned.

**This also retracts an earlier claim in this repository.** The actinobacterial Tat substrates
looked like an exception worth chasing: *S. coelicolor* at 1.00 recall, *M. tuberculosis* second
highest. Once hydropathy is controlled, the actinobacterial term is −0.17 (p = 0.52), null across
every window width tried. Their Tat signals simply sit in the hydrophobic tail of the
distribution, so a hydrophobicity-keyed model finds them. There is no phylum effect to explain.
The phylum term that does survive is *Firmicutes* (−1.09, p = 1 × 10⁻⁶) — *B. subtilis* positives
are harder than their hydropathy predicts, and why is not known.

Limits: 60 curated Tat substrates, and the matched-hydropathy comparison rests on the two lowest
bins, where Tat has n = 44 and n = 11. The upper bins contain one or two Tat substrates each and
support no comparison.

Reproduce with `python hydropathy.py`.

## Related work

This repository is not an attempt to beat the state of the art, and it does not. The predictors
below are trained across all domains of life and model several signal peptide classes; what is
offered here instead is a controlled account of *where a deliberately small, single-proteome model
stops working, and why*.

| Method | What it does | |
|---|---|---|
| SignalP 6.0 | protein language model with a conditional random field; all five SP classes, all domains of life | [10.1038/s41587-021-01156-3](https://doi.org/10.1038/s41587-021-01156-3) |
| SignalP 5.0 | deep network distinguishing three prokaryotic SP types | [10.1038/s41587-019-0036-z](https://doi.org/10.1038/s41587-019-0036-z) |
| DeepSig | deep network plus structured decoding; names the SP-versus-TM-helix confusion as the central difficulty | [10.1093/bioinformatics/btx818](https://doi.org/10.1093/bioinformatics/btx818) |
| TSignal | transformer; state-of-the-art cleavage-site accuracy for most SP types | [10.1093/bioinformatics/btad228](https://doi.org/10.1093/bioinformatics/btad228) |
| USPNet | organism-agnostic classifier built on a protein language model | [10.1038/s43588-023-00576-2](https://doi.org/10.1038/s43588-023-00576-2) |
| PRED-TMSdeep | joint transmembrane topology and three SP classes (Sec/SPI, Sec/SPII, Tat/SPI) under constrained decoding | [10.3390/biology15131016](https://doi.org/10.3390/biology15131016) |
| PrediSi | earlier position-weight-matrix method, for historical context | [10.1093/nar/gkh378](https://doi.org/10.1093/nar/gkh378) |

The cleavage-site constraint these methods encode was described by von Heijne in 1983
([10.1111/j.1432-1033.1983.tb07424.x](https://doi.org/10.1111/j.1432-1033.1983.tb07424.x)); the
Results section above shows it recovered from annotation alone. PRED-TMSdeep sits closest to the
open questions here — it already models Sec/SPII and Tat/SPI jointly with topology, so the
lipoprotein direction in Next is adjacent to published work rather than untouched ground.

All DOIs above were resolved and checked against Crossref for title, authors, year and retraction
status. These papers were consulted for positioning only and are marked (not read in full); no
number in this repository depends on them.

## Limitations

- Labels are database annotations, not assays: only 735 of 3,549 positives carry experimental
  evidence. Performance against experimentally confirmed positives alone was not measured.
- Homology control is a 5-mer Jaccard heuristic, not alignment-based clustering (MMseqs2, CD-HIT)
  at a stated identity threshold. Near-duplicates and obvious paralogues are removed; remote
  homology may survive.
- Training is on human proteins only. Generalisation is now measured across eight taxa, but
  every model here is still fitted to one proteome.
- The 60 curated Tat substrates are few, and three species contribute fewer than six each.
  The pooled figure carries the weight; per-species values at n = 3 or 4 do not.
- The augmentation pools are capped at 370 sequences and sampled once, with a fixed seed. The
  conditions are matched to each other, not swept over size.
- No comparison against SignalP 6.0 or Phobius is included here. The claim is about what
  separates model classes on a controlled split, not about state of the art.
- Occlusion with a single background substitution indicates where the model looks, not why.

## Next

What makes a Tat signal hard beyond its hydrophobicity and its length. The penalty survives
every control here, so the remaining candidates are compositional — the twin-arginine motif
itself, the extended n-region, or the enrichment in glycine and threonine that
[Cristóbal 1999](https://doi.org/10.1093/emboj/18.11.2982) reported. Each is testable by
substitution on the existing scoring code.

Lipoproteins (Sec/SPII) are the second uncharacterised class: the same ablation and regression
would show whether pathway blindness generalises or whether Tat is a special case. Note that
[PRED-TMSdeep](https://doi.org/10.3390/biology15131016) already models Sec/SPII and Tat/SPI
jointly with topology, so this is adjacent to published work.

*B. subtilis* positives are harder than their hydropathy predicts (−1.09, p = 1 × 10⁻⁶), with no
explanation yet.
