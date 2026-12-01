# AresLens — Mars HiRISE Unsupervised Anomaly Detection

End-to-end unsupervised anomaly detection for Mars HiRISE imagery, built from scratch in PyTorch without pretrained weights or ground-truth labels.

## Pipeline

**Phase 1 — Deep Latent Compression**
Five autoencoder iterations (v1–v5), culminating in a **256-D Multi-Scale Edge-Aware VAE** with U-Net skip connections, LeakyReLU, MS-SSIM, Sobel loss, and exact 227×227 reconstruction.

**Phase 2 — Novelty Detection**
VAE `μ` vectors are combined with normalized sun-angle and cyclic season metadata and scored using **Isolation Forest**. Anomaly thresholds are derived using **GPD, KDE-knee, and MAD**, with ≥2/3 consensus.

**Phase 3 — Interpretability**
Top anomalies are analyzed using per-pixel reconstruction-error heatmaps. Spatial concentration, directionality, and periodicity are used to generate candidate physical hypotheses.

**Phase 4 — Design Journal**
Documents the engineering evolution from baseline CAE (v1) to the final v5 architecture.

## Directory Structure

```text
AresLens/
├── data/
│   ├── crop_metadata_index.csv
│   └── source_image_metadata.csv
├── images/
├── notebooks/
│   ├── 01_Phase1_Deep_Latent_Compression.ipynb
│   ├── 02_Phase2_Isolation_Forest_Novelty.ipynb
│   ├── 03_Phase3_Reconstruction_Interpretability.ipynb
│   └── 04_Phase4_Architecture_Journal.ipynb
├── report/
│   ├── Engineering_Changelog.md
│   ├── Geological_Analysis.md
│   ├── AresLens_Final_Report.md
│   └── AresLens_Technical_Report.md
├── src/
│   ├── dataset.py
│   ├── heatmaps.py
│   ├── isolation_engine.py
│   ├── isolation_forest.py
│   ├── latent_extract.py
│   ├── latent_utils.py
│   ├── losses.py
│   ├── metadata_fusion.py
│   ├── models.py
│   ├── train.py
│   └── utils.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Reports

Detailed methodology, geological analysis, final results, and architecture evolution are available in the `report/` directory.

## Setup & Running

```bash
pip install -r requirements.txt
```

Run the notebooks in `notebooks/` sequentially from Phase 1 through Phase 4 (`01_Phase1_Deep_Latent_Compression.ipynb` → `04_Phase4_Architecture_Journal.ipynb`). All notebooks resolve paths relative to the repository root automatically.

### Data & Outputs
- **Included sample data:** `images/` includes 611 sample 227×227 HiRISE crops, and `data/` contains `crop_metadata_index.csv` (10,422 rows) and `source_image_metadata.csv` (172 source observations). `MarsHiRISEDataset` automatically indexes whichever crops are present on disk.
- **Full dataset (optional):** If you have the full 10,422-crop image set, place it in `data/images/` (ignored by git) — the notebooks automatically prefer `data/images/` when present and otherwise fall back to `images/`.
- **Checkpoints & artifacts:** Model checkpoints, latent vectors, novelty scores, and plots are written to `outputs/` during Phase 1 and consumed by Phases 2–4. Metrics documented in `report/` reflect the full 10,422-crop evaluation run.
