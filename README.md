# 🎯 DBL Project (DBL045_CL): Automated Target Characterization Module

# Overview
The goal of this module is to automate target characterization for *de novo* binder design. Starting from a set of target conformations, the pipeline scores surface residues by their likelihood of participating in a protein–protein interface, groups high-scoring residues into candidate interaction patches (and their hotspots), clusters patches by their physicochemical properties, and recommends target-specific *in silico* metrics and filtering thresholds for binder design campaigns.

It is designed to run downstream of Modules 1–2 of the Closed Loop target-preparation pipeline (structure cleaning + GaMD conformational sampling) and to feed the resulting hotspots, metrics, and thresholds into the binder design step, all without expert intervention.


# Usage

### 1. Clone the Github repository
```bash
git clone https://github.com/<your-org>/DBL045_CL_aprdm.git

cd DBL045_CL_aprdm
```

### 2. Create the conda environment
```bash
conda env create -f environment.yml

conda activate target-char
```

### 3. Prepare the input
Place the target PDB files in the input directory. The pipeline expects a directory of PDB structures (e.g. the conformations produced by the previous module), and, for training/analysis, a directory of target–partner complexes plus a `.csv` with experimental binding outcomes.

### 4. Edit the config.yaml file
Modify pipeline parameters if needed. The main configurable parameters and their defaults are:

| Parameter | Description | Default |
|---|---|---|
| `sasa_threshold` | Relative SASA cutoff defining surface residues | 0.20 |
| `neighborhood_radius` | Radius for neighbourhood feature calculation | 8 Å |
| `patch_radius` | Radius used for patch extraction | 10 Å |
| `patch_n_residues` | Number of neighbours in count-based patches | 20 |
| `min_patch_size` | Minimum number of residues per patch | 10 |
| `n_hotspots` | Number of highest-scoring residues reported | 5 |

### 5. Run the pipeline
Each of the modules can be run in its own directory using `main.py`:

```bash
python main.py
```
The specific inputs and outputs of each module can be found in a `usage.txt` file.


# Module structure

## Module 1 — Target analysis (dataset generation)
Converts each protein structure into a per-residue feature table. Only surface residues (those above the `sasa_threshold`) are kept for downstream analysis.

### 01. SASA
The solvent-accessible surface area (SASA) of each residue is calculated with the **FreeSASA** library, using the Lee–Richards rolling-probe algorithm with a 1.4 Å probe. Relative SASA (`rel_sasa`) is obtained by normalising against the maximum SASA per amino acid. Residues with `rel_sasa` above the threshold (default 0.20, i.e. >20% exposure) are defined as surface residues. `rel_sasa` is also reused later to weight features such as hydrophobicity, polarity, and charge.

### 02. Secondary structure
Using Biopython and **DSSP**, the secondary structure of each residue is assigned and simplified into three classes (`ss_simple`), since these are the most relevant for binder design:

- **H** = Helix
- **B** = Beta strand
- **C** = Coil / Loop

### 03. Hydrophobicity
Per-residue hydrophobicity is computed with the **Kyte–Doolittle** scale. An rel_SASA-weighted version is also stored, since only the solvent-exposed part of a residue can directly affect an interaction.

### 04. Polarity & charge
Hydrophilicity is scored with the **Hopp–Woods** scale (`hw_score`), and formal charge is assigned at physiological pH (7.4) from standard amino acid properties. Because Hopp–Woods is an inverse-hydrophobicity scale, a negative value means the residue favours hydrophobic interface participation. Weighted versions of each feature (raw value × `rel_sasa`) are also computed.

### 05. Flexibility
Per-residue flexibility depends on the input structure type:
- **X-ray / CryoEM:** experimental **B-factors** (mean over atoms), normalised.
- **AlphaFold / predicted:** **pLDDT** (0–100). Since high pLDDT means high confidence (i.e. low flexibility), regions with low pLDDT are treated as more flexible.

> Note: B-factors and pLDDT describe different physical quantities and are not directly comparable. Standardising within each structure removes scale differences but not this conceptual gap. If experimental and predicted structures are ever mixed, a consistent flexibility descriptor (e.g. RMSF from the MD module) should be used.

### 06. Hydrogen bonding
Potential hydrogen-bond donors and acceptors are identified with the **HBPLUS** algorithm (via OpenBabel). Backbone and side-chain H-bond partners are counted per residue, and **unsatisfied surface donors/acceptors** are flagged, as these represent costly desolvation penalties that affect binding difficulty.

### 07. Neighbourhood features
For each surface residue, features of its local environment are aggregated over all *surface* residues within `neighborhood_radius` (default 8 Å, Cα–Cα). The **mean** (general environment) and **standard deviation** (variability) of each per-residue feature are stored, since interface formation depends not only on a residue but also on its surroundings.

**Output:** a `.csv` of per-residue features, with an interface label per residue.

---

## Module 2 — Residue scoring
A **ridge regression** model (L2-regularised linear regression) is trained to predict whether a surface residue belongs to a protein–protein interface, and outputs a continuous score per residue (higher = more interface-like).

- **Interface labels:** target residues with any atom within 5 Å of a binder atom are labelled positive (`interface = 1`); all other surface residues are negative (`interface = 0`). For predicted binder datasets, residues in the interfaces of *unsuccessful* binders are also labelled negative.
- **Preprocessing:** features are standardised (zero mean, unit variance) since ridge regression is sensitive to magnitude.
- **Training:** the regularisation strength λ is chosen by 5-fold cross-validation, then the model is refit. Ridge was chosen for interpretability of feature weights and to limit overfitting given the dataset size. For the PPI datasets, residues from the same protein are kept in the same fold to improve generalisation to unseen targets.

**Output:** a trained model (`.pkl`: weights + scaler) and per-residue scores.

---

## Module 3 — Interaction patch identification, characterisation & clustering
Groups high-scoring residues into interaction patches, describes them, and attempts to cluster them.

- **Patch definition:** for each surface residue, a patch is built from all surface residues within `patch_radius` (default 10 Å from the centre Cα).
- **Patch scoring:** each patch is scored as the **mean** residue score of its members (favouring broadly high-scoring patches over single-residue spikes). Patches are ranked; the top-scoring ones are kept and their highest-ranked residues are saved as **hotspots**.
- **Patch features:** distributional statistics (mean, std, median, 25th/75th percentile) of each residue feature, plus total patch area, secondary-structure composition (fraction helix/strand/coil), and unsatisfied H-bond donors/acceptors.
- **Clustering:** dimensionality is reduced with **PCA** (retaining 90% variance), then patches are clustered with **HDBSCAN**, a density-based algorithm chosen because it only forms clusters where real density differences exist (useful for exploratory analysis; it does not force groupings).

**Output:** ranked patches with characteristics, cluster labels, a most-variable-feature plot, and model files.

---

## Module 4 — Metric & threshold recommendation
For each patch cluster (or, when clusters aren't recovered, each target), the predictive power of the available *in silico* metrics (ipAE, ipTM, pLDDT, interface area, shape complementarity, Rosetta interface energy terms, etc.) is assessed against experimental binding success using **ROC-AUC**. For the best metric(s), an optimal filtering threshold is chosen with the **Youden index** (maximising sensitivity + specificity).

**Output:** a `.csv` of the most informative metrics and thresholds per cluster/target.

---

## Module 5 — Prediction pipeline
Runs a new set of PDB targets end-to-end through Modules 1–3: surface features are extracted, residues are scored and ranked, patches and hotspots are identified and characterised, targets are grouped.

**Output:** final hotspots and potential target classes


# References
1. FreeSASA — Mitternacht (2016)
2. Lee & Richards (1971)
3. Kyte & Doolittle (1982)
4. Hopp & Woods (1981)
5. DSSP — Kabsch & Sander (1983)
6. HBPLUS — McDonald & Thornton (1994)
7. HDBSCAN — Malzer & Baum (2020)
8. Youden index — Youden (1950)
