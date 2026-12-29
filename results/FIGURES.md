# Figure set

Four figures, 180 mm wide, 400 dpi. One colour means one thing throughout:
coral = signal peptide, dark grey = N-terminal transmembrane anchor,
light grey = other negative, blue = the neural model.

All panels are drawn from data computed in this project, from deposited structure
coordinates, or from papers read for them. Nothing is traced or redrawn from a
published figure.

---

## How these figures are produced

`signal_peptide.py` draws figure 3 at the end of its own run. `figures.py`
redraws figures 2, 4, 5, 6 and 7, each from a table committed under `results/`.

Figure 1 is a schematic of co-translational targeting and signal peptidase
cleavage. It was drawn by hand from the PDB entries and papers listed under
Sources at the end of this file, not computed from data, so it has no generator
script. The geometry quoted in its caption was measured from the deposited
coordinates.

---

## Figure 1 — `figure1_biology.png`

**A model trained only on yes/no labels recovers the signal peptide architecture
that signal peptidase itself reads.**

**(a)** Co-translational targeting and cleavage, drawn from deposited coordinates, not
redrawn from any published figure. Left: the human ribosome-translocon complex
(PDB 6W6L), with the ribosome as a projected density silhouette of its backbone
atoms above the membrane, faded where it is cropped at the top, and Sec61 as
C-alpha traces. Right: human signal peptidase with an artificial signal peptide
bound in its active site (PDB 9RJB, 2.6 A), catalytic subunit SEC11A in teal,
the other three subunits in grey, the bound peptide in coral. The membrane plane
in both was computed from the transmembrane helices themselves (153 helical
windows in Sec61, mean alignment to the derived normal 0.86), not assumed. The
catalytic serine is marked: in the deposited coordinates Ser54 lies 2.80 A and
His96 3.11 A from the nearest atom of the bound peptide, measured here. The two
structures are placed side by side by hand and are not docked to each other; the
nascent chain between them is schematic, since it is resolved in neither. The
60-residue window is what the model is given. Sec61 is shown as deposited within
the multi-pass (TMCO1) translocon of 6W6L. After cleavage the signal peptide left
in the bilayer is cleared by signal peptide peptidase, a presenilin-type
intramembrane aspartic protease, which is not drawn here (Weihofen 2002, not read
in full). The targeting route follows Voorhees and Hegde 2016 (not read in full);
that signal peptidase selects substrates by the length of their hydrophobic
segment, with about 26 per cent local thinning of the bilayer in molecular
dynamics, is from Liaci and colleagues 2021, read as the bioRxiv preprint.

**(b)** Mean Kyte-Doolittle hydropathy over a sliding 7-residue window, with
interquartile bands. n = 3,533 signal peptides, 2,536 N-terminal transmembrane
anchors, 13,815 other negatives. The shaded band marks residues 7 to 15.

**(c)** Residue frequency at offsets -5 to +3 around the annotated cleavage site,
n = 3,533 signal peptides (3,530 to 3,532 at offsets +1 to +3, where a few windows
end before the offset). Alanine reaches 43.6 per cent at -1 and 26.7 per cent at
-3; glycine 25.2 per cent at -1; valine 19.9 per cent at -3. This is the (-3,-1)
rule of von Heijne 1983 (not read in full), recovered here from UniProt
annotation rather than assumed.

**(d)** Fall in the CNN+BiGRU score when each residue is replaced by a residue drawn
from the training amino-acid distribution, two draws per position, averaged over
the 710 test positives. The dependence peaks at residues 8 to 15, inside the
h-region, not at the cleavage site.

**(e)** Annotated cleavage positions, n = 3,533, median residue 22, interquartile
range 20 to 27, range 8 to 60. Windows with a cleavage site beyond residue 60 are
excluded, since the model never sees them.

---

## Figure 2 — `figure2_dataset.png`

**The dataset and a split built so that homologues cannot leak across it.**

**(a)** 20,429 reviewed (Swiss-Prot) human entries were downloaded from UniProt;
169 were dropped for being shorter than 60 residues or carrying ambiguous residue
codes in the window; 360 exact duplicate windows were removed, leaving 19,900.

**(b)** Train, validation and test hold 13,930, 1,990 and 3,980 proteins, each 17.8
per cent signal peptides. Hard negatives, proteins with no signal peptide whose
first transmembrane segment begins inside the window, number 1,746, 272 and 518.

**(c)** N-terminal windows were clustered by 5-mer Jaccard similarity, linked at 0.30
or above by single linkage, giving 18,647 clusters of which 17,966 are singletons
and the largest holds 28 proteins. Whole clusters were assigned to splits, so no
cluster is shared between train and test.

---

## Figure 3 — `figure3_performance.png`

**Sequence order, then a learned representation, each buy a step in accuracy, and
the gap widens where the problem is hard.**

Held-out test set, 3,980 proteins, 710 positive, 518 hard negative. All models
were fitted on the training split only.

**(a, b)** ROC and precision-recall curves. AUC 0.898 (k-mer logistic regression),
0.965 (profile HMM), 0.993 (CNN+BiGRU); AUPRC 0.616, 0.829, 0.979.

**(c)** AUC with 95 per cent bootstrap intervals (2.5th to 97.5th percentile of 1,000
resamples), scored against all negatives and against N-terminal transmembrane
anchors alone: 0.715, 0.891 and 0.980 on the hard comparison. Paired bootstrap,
CNN+BiGRU minus profile HMM: +0.028 AUC overall (95 per cent CI +0.023 to +0.033)
and +0.089 on positives versus hard negatives (+0.070 to +0.107).

**(d)** Occlusion profile, as Figure 1d.

Models: logistic regression on 1-mer and 2-mer counts, C = 0.1; a 12-state
left-to-right HMM fitted by Baum-Welch on positives and scored as a
log-likelihood ratio against a first-order Markov background fitted on negatives;
a CNN plus bidirectional GRU, 60,289 parameters, three seeds averaged, early
stopping on validation AUPRC. No comparison against SignalP 6.0 (Teufel 2022, not
read in full) was run, so no claim is made about the state of the art.

---

## Figure 4 — `figure4_predictions.png`

**What the model predicts protein by protein, and which proteins it gets wrong.**

**(a)** Score distributions on the test set: signal peptides (n = 710, median logit
7.05), N-terminal transmembrane anchors (n = 518, median -6.88) and other
negatives (n = 2,752, median -10.00). The anchors are the widest distribution and
the only class with substantial mass near zero.

**(b)** The 8 lowest-scoring true signal peptides and the 8 highest-scoring
negatives, named by UniProt entry with the _HUMAN suffix removed. No decision
threshold is involved. Six of the eight false alarms are transmembrane anchors.
The missed positives include proteins with unusually early annotated cleavage
sites, BMR1B at residue 13 and PSCA at residue 11, and one unusually late, PTPRQ
at residue 35.

---

## Sources

Papers

- von Heijne 1983, Patterns of amino acids near signal-sequence cleavage sites,
  Eur J Biochem 133:17-21. https://doi.org/10.1111/j.1432-1033.1983.tb07424.x
  (not read in full)
- Voorhees and Hegde 2016, Toward a structural understanding of co-translational
  protein translocation, Curr Opin Cell Biol 41:91-99.
  https://doi.org/10.1016/j.ceb.2016.04.009 (not read in full; a review)
- Weihofen and colleagues 2002, Identification of signal peptide peptidase, a
  presenilin-type aspartic protease, Science 296:2215-2218.
  https://doi.org/10.1126/science.1070925 (not read in full)
- Liaci and colleagues 2021, Structure of the human signal peptidase complex
  reveals the determinants for signal peptide cleavage, Mol Cell 81:3934-3948.
  https://doi.org/10.1016/j.molcel.2021.07.031 (read as the bioRxiv preprint,
  https://doi.org/10.1101/2020.11.11.378711)
- McGilvray and colleagues 2020, An ER translocon for multi-pass membrane protein
  biogenesis, eLife 9:e56889. https://doi.org/10.7554/eLife.56889 (not read in
  full; the source publication for PDB 6W6L)
- Teufel and colleagues 2022, SignalP 6.0 predicts all five types of signal
  peptides using protein language models, Nat Biotechnol 40:1023-1025.
  https://doi.org/10.1038/s41587-021-01156-3 (not read in full)

Every paper DOI above was resolved against Crossref and matched on title, first
author and year; none carries a retraction or correction notice.

Structures, from RCSB PDB (data released under CC0)

- PDB 6W6L, human ribosome-translocon complex, cryo-EM 3.84 A.
- PDB 9RJB, human signal peptidase in complex with artificial signal peptide L11,
  cryo-EM 2.6 A. The publication DOI listed on the entry,
  10.1038/s41467-026-73423-3, did not resolve at Crossref when checked, so the
  entry itself is cited rather than its paper.

Geometry quoted from these structures (membrane normal, Ser54 and His96 distances
to the bound peptide) was measured here from the deposited coordinates.

Protein annotation: UniProt reviewed human proteome, downloaded 2026-12-22.

---

## Figure 5 — `figure5_crossspecies.png`

**A model trained only on human signal peptides transfers across the tree of life,
and fails on one pathway it was never shown.**

All three models were fitted on the human training split alone and applied
unchanged to seven other species. Each species' evaluation set first had every
protein removed whose 60-residue window clusters with a human training window at
5-mer Jaccard 0.30 or above: 35.9 per cent of mouse (6,138 proteins), 12.1 per
cent of zebrafish, 2.8 per cent of fly, 0.3 per cent of yeast and Arabidopsis,
0.9 per cent of Plasmodium and none of E. coli. That gradient tracks phylogenetic
distance, which is the check that the filter does what it claims.

**(a)** AUC against all negatives, species ordered by divergence from human. The
CNN+BiGRU holds from 0.993 in human to 0.989 in Arabidopsis, 0.966 in E. coli and
0.958 in Plasmodium. The profile HMM runs 0.96 through the eukaryotes and falls to
0.916 and 0.903. The k-mer logistic regression falls from 0.898 to 0.706.

**(b)** The same against N-terminal transmembrane anchors only. The CNN+BiGRU holds
at 0.918 in E. coli; the k-mer baseline reaches **0.461, 95 per cent CI 0.431 to
0.494, below chance**, meaning amino-acid composition alone ranks bacterial
transmembrane anchors above bacterial signal peptides.

**(c)** Recall at 95 per cent specificity by annotated cleavage position. In human
recall is flat across bins (0.95 to 0.99). In E. coli it collapses for the latest
cleavage sites: 0.956, 0.935, 0.819 and **0.250** for cleavage beyond residue 30
(n = 40).

**(d)** The reason. UniProt annotates Tat-type signals explicitly, and pooled over
six bacteria (E. coli, B. subtilis, Salmonella, P. aeruginosa, M. tuberculosis,
S. coelicolor) there are 60 of them against 1,246 other signal peptides.
**Recall on curated Tat substrates is 0.20, against 0.87 on the rest.** Their
mean hydropathy peaks later and much lower (1.04 in E. coli) than E. coli Sec
(1.95) or human (1.75) signal peptides, which is precisely the feature Figure 1d
shows the model depends on.

The effect varies sharply by organism: Salmonella 0.00 (n = 10), P. aeruginosa
0.00 (n = 4), B. subtilis 0.00 (n = 3), E. coli 0.11 (n = 27), M. tuberculosis
0.36 (n = 11), and **S. coelicolor 1.00 (n = 5)**. The two actinobacteria look
like exceptions here, and the single pooled number hides that. Figure 7 resolves
it: their Tat signals sit in the hydrophobic tail of the distribution, and once
peak hydropathy is controlled the actinobacterial term is null (p = 0.52).

**A correction worth recording.** An earlier version of this analysis identified
Tat substrates with a twin-arginine regular expression written for the purpose,
and reported that all 10 it found in E. coli were missed. UniProt curates 27
Tat-type signals in E. coli, of which the model finds 3. The homemade motif had
selected a more extreme subset than the curated annotation, and the first number
overstated the effect. The curated figures above supersede it.

**What this does and does not show.** The hypothesis going in was that the neural
model's advantage would shrink out of distribution, because a 60k-parameter
network can memorise human-specific regularities where a 12-state HMM can only
encode n/h/c grammar. That was wrong: the ranking is preserved in every species
and the neural model degrades least. What separates the models is the feature
class instead — composition is species-specific and collapses, sequence
architecture is universal and transfers. The Tat result is a genuine blind spot
with a mechanism behind it, but it is not news to the field: SignalP 6.0 models
five signal peptide classes including Tat, and DTU has maintained TatP, a
dedicated Tat predictor, for years. What is demonstrated here is the controlled
version of that claim, with the homology confound removed and the failure tied to
an attribution analysis.

**Limits.** Sixty curated Tat substrates is a small set, and three of the six
species contribute fewer than five each, so the per-species numbers are fragile.
Labels throughout are UniProt annotations, not assays. No comparison against
SignalP 6.0 or TatP is reported here, so nothing in this repository is a claim
about the state of the art.

Files: `crossspecies_metrics.csv` (AUC, AUPRC and bootstrap intervals for every
species and model), `crossspecies_sets.csv` (how many proteins the homology filter
removed per species), `cleavage_stratified.csv` (recall by cleavage-position bin).


## Figure 6 — `figure6_ablation.png`

**Claim.** The Tat blind spot has two separable causes: generic bacterial
exposure recovers a third of it, and pathway-specific examples the rest.

**Panel a.** Curated Tat recall at 95% specificity, one thin grey line per
bacterium, bold line pooled and weighted by each species' substrate count
(60 in total). Training on human proteins alone gives 0.200. Adding 370
bacterial Sec signal peptides, with Tat-type annotations explicitly excluded,
gives 0.467 — 34% of the gap, closed without the model seeing a single Tat
substrate. Adding 370 Tat substrates instead gives 0.983.

**Panel b.** The same lines for non-Tat (Sec) positives, on the same scale.
Bacterial-Sec and Tat augmentation land on top of each other (0.92 pooled for
both; *E. coli* 0.945 against 0.939, *M. tuberculosis* 0.754 against 0.754),
which is what makes the two components separable: the Sec improvement is
generic bacterial adaptation with no Tat-specific contribution, while on Tat
substrates the same two conditions differ by 0.52.

**Labelled species.** *M. tuberculosis* is the clearest case of a
pathway-specific effect — bacterial Sec training leaves its Tat recall at
0.364, unchanged to three decimals, and Tat training takes it to 1.000.
*S. coelicolor* sits at 1.00 under every condition and never had the blind
spot. That looked like a phylum effect worth chasing; Figure 7 shows it is a
hydropathy effect, with no residual actinobacterial term.

**Controls.** Augmentation pools are drawn from organisms outside the six
evaluation species and filtered at 5-mer Jaccard 0.30 against every evaluation
positive and the human test split; 155 of 526 candidate Tat sequences were
removed this way, most of them strain-level near-duplicates of the test
substrates. Architecture, hyperparameters, seeds, validation split and
evaluation sets are identical across conditions, and the two augmentations are
matched at 370 sequences. Human held-out performance is unaffected: AUC 0.9928
to 0.9921, AUPRC 0.9793 to 0.9755.

**Limits.** Sixty substrates, three species contributing fewer than six each,
one sample of each augmentation pool at a fixed seed with no size sweep.

Files: `tat_ablation.csv`. Reproduce with
`python tat_ablation.py --condition {none,sec,tat}`.


## Figure 7 — `figure7_hydropathy.png`

**Claim.** Hydrophobicity explains part of the Tat blind spot and not the rest; the
actinobacterial exception is hydrophobicity alone.

**Left panel.** Recall at 95% specificity against peak h-region hydropathy, for all
1,303 annotated positives in the six evaluation bacteria, binned by sextile with
Wilson 95% intervals. Recall rises steeply with hydropathy for both classes, which
is what the occlusion analysis predicts. But the two lines do not meet: at matched
hydropathy Tat substrates are recovered far less often. Below 2.14, Sec reaches
0.503 (n = 173) against 0.114 for Tat (n = 44), Fisher p = 1 × 10⁻⁶; in the next
bin, 0.875 (n = 216) against 0.273 (n = 11), p = 2 × 10⁻⁵. Tat points are plotted
only for the two bins holding at least three substrates; the upper bins contain one
or two each and support no comparison.

**Right panel.** The logistic coefficient on Tat status, with hydropathy always in
the model and each row adding a further control. It stays negative throughout:
hydropathy windows of 7, 9 and 11 residues, a quadratic hydropathy term, species
fixed effects, and everything together (−2.16, p = 7 × 10⁻⁶). Signal length absorbs
about 40% of the penalty (−2.41 to −1.48) — Tat signals have a median length of 35
residues against 23 for Sec, and the model was trained on human signals with a
median of 22 — but does not remove it.

**A second correction.** The actinobacterial advantage reported under Figures 5 and
6 does not survive this analysis. Controlling for hydropathy, the actinobacterial
term is −0.17 (p = 0.52), and null at every window width tried. The phylum term that
does survive is Firmicutes (−1.09, p = 1 × 10⁻⁶): *B. subtilis* positives are harder
than their hydropathy predicts, for reasons not established here.

**Checks.** The obvious confound is that Tat signals are longer, so a maximum taken
over a longer region could be inflated. It is not: the correlation between signal
length and peak hydropathy is −0.16, and length enters the model separately above.

**Limits.** Sixty curated Tat substrates. The matched-hydropathy comparison rests on
two bins. Hydropathy is Kyte-Doolittle over a fixed window, not a fitted h-region.

Files: `recall_vs_hydropathy.csv`. Reproduce with `python hydropathy.py`.
