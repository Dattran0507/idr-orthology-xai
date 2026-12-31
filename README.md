# idr-orthology-xai

**Biophysical Descriptors and Lightweight ESM-2 Embeddings for Classifying Intrinsically Disordered Region Pairs Missed by BLAST: A Small-Scale Ablation in Six Disease-Associated Gene Families**

A reproducible, CPU- and Google Colab-accessible bioinformatics proof-of-concept investigating whether explicit biophysical features add predictive or interpretive value beyond lightweight protein language model embeddings (`facebook/esm2_t6_8M_UR50D`) on intrinsically disordered region (IDR) pairs missed by BLAST.

---

## Repository Structure

```text
idr-orthology-xai/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   ├── raw/
│   │   ├── raw_full_proteins.faa          # 30 curated full-length protein sequences
│   │   ├── idrs.faa                       # 42 metapredict-predicted IDR sequences (38–806 aa)
│   │   ├── idr_metadata.csv               # Gene, species, accession, IDR coordinates & lengths
│   │   └── idr_allvsall.tsv               # 390 non-self pairwise BLAST+ hits (headerless TSV)
│   └── processed/
│       ├── idr_biophysical_features.csv   # 8 biophysical descriptors for all 42 IDRs
│       ├── idr_pairs_features.csv         # 805 cross-protein pairs (primary matched-domain)
│       ├── ablation_metrics.csv           # Summary metrics (mean ± SD across 3×5 CV splits)
│       └── case_studies_blast_blind.csv   # Top 5 BLAST-blind positive pairs by ESM-2 cosine
├── src/
│   └── run_idr_xai_pipeline.py            # End-to-end feature, embedding, ablation & SHAP script
├── notebooks/
│   └── idr_orthology_xai_colab.ipynb      # Ready-to-run Google Colab notebook
└── figures/
    ├── fig1_ablation_comparison.png
    ├── fig2_shap_summary_model_B.jpg
    └── fig2_shap_summary_model_D.jpg
```

---

## Quick Start

### Option 1: Google Colab (Recommended)
1. Upload this repository (or push it to your GitHub account).
2. Open `notebooks/idr_orthology_xai_colab.ipynb` in [Google Colab](https://colab.research.google.com/).
3. Run cells top-to-bottom. Embedding extraction for 42 IDRs takes ~1–3 minutes on free CPU (faster on T4 GPU) and is cached to `results/esm2_8m_embeddings.npz`.

### Option 2: Local Environment (CPU / Conda / venv)
```bash
git clone https://github.com/Dattran0507/idr-orthology-xai.git
cd idr-orthology-xai
pip install -r requirements.txt

# Primary benchmark: matched-domain positives (77 pos, 728 neg)
python src/run_idr_xai_pipeline.py --out-dir results_primary

# Sensitivity check: all same-family cross-protein positives (121 pos, 728 neg)
python src/run_idr_xai_pipeline.py --all-pair --out-dir results_all_pair
```

> **Note:** Running `src/run_idr_xai_pipeline.py` also exports numeric `mean |SHAP|` tables (`shap_importance_model_B.csv`, `shap_importance_model_D.csv`) and per-fold scores (`ablation_metrics_per_fold.csv`) for downstream statistical tests or bootstrap confidence intervals.

---

## Dataset Provenance & Coverage

Curated from **Ensembl (Release 2026-07)** and **UniProtKB/Swiss-Prot** (December 2026), covering **30 unique proteins** and **42 IDRs** (`length`: 38–806 residues, median 152 aa):

| Gene Family | Human Seed (UniProt) | Species Covered | Proteins | IDRs |
|---|---|---|---:|---:|
| `FUS` | `P35637` | `homo`, `mus_`, `dani`, `xeno` | 4 | 8 |
| `MAPT` | `P10636` | `homo`, `mus_`, `dani`, `xeno`, `gall` | 5 | 6 |
| `MYC` | `P01106` | `homo`, `mus_`, `dani`, `xeno`, `gall` | 5 | 6 |
| `SNCA` | `P37840` | `homo`, `mus_`, `dani`, `xeno`, `gall` | 5 | 6 |
| `TARDBP` | `Q13148` | `homo`, `mus_`, `dani`, `xeno`, `gall`, `dros` (`TBPH`) | 6 | 6 |
| `TP53` | `P04637` | `homo`, `mus_`, `dani`, `xeno`, `gall` | 5 | 10 |
| **Total** | | **6 gene families** | **30** | **42** |

All sequence files (`data/raw/raw_full_proteins.faa`, `data/raw/idrs.faa`), metadata (`data/raw/idr_metadata.csv`), and BLAST+ pairwise alignments (`data/raw/idr_allvsall.tsv`, 390 non-self hits; columns: `qseqid`, `sseqid`, `pident`, `length`, `evalue`, `bitscore`) are included directly in this repository.

---

## Tools, Models & Versions

| Component | Tool / Model | Version / Notes |
|---|---|---|
| Runtime | Python | `3.13.18` (Google Colab CPU runtime; `CUDA available: False`) |
| IDR prediction | `metapredict` | Used to extract the 42 IDRs in `data/raw/idrs.faa` |
| Alignment baseline | NCBI BLAST+ (`blastp`) | All-vs-all pairwise output saved in `data/raw/idr_allvsall.tsv` |
| Protein language model | `facebook/esm2_t6_8M_UR50D` | 8M params, 320-dim mean-pooled embeddings (excluding `<cls>`/`<eos>`) |
| Deep learning / PLM | `torch` / `transformers` | `2.14.1+cpu` / `5.24.1` |
| ML & Interpretability | `scikit-learn` / `xgboost` / `shap` | `1.6.1` / `3.4.1` / `0.54.1` |
| Other core packages | See `requirements.txt` | `biopython>=1.81`, `pandas>=2.0`, `numpy>=1.24`, `matplotlib>=3.7`, `seaborn>=0.13` |

*Exact runtime versions above were verified on Google Colab (standard CPU runtime, December 30, 2026) via Cell 1 of `notebooks/idr_orthology_xai_colab.ipynb`.*

---

## Primary Benchmark Results (Matched-Domain, XGBoost)

Cross-protein evaluation (`77` same-family, matched-domain positives; `728` cross-family negatives: `424` same-index, `304` different-index; `BLAST-blind` = `no hit` or `E > 0.001`: `18` positives and all `728` negatives). Repeated protein-disjoint Stratified K-Fold CV (`3 folds × 5 repeats`, mean ± SD across splits; no formal hypothesis tests applied):

| Model | All Pairs ROC-AUC | All Pairs AUPRC | BLAST-blind ROC-AUC | BLAST-blind AUPRC |
|---|---:|---:|---:|---:|
| Model A (BLAST) | 0.946 ± 0.054 | 0.874 ± 0.131 | 0.657 ± 0.223 | 0.216 ± 0.211 |
| Model B (Biophysical) | 0.870 ± 0.123 | 0.728 ± 0.212 | 0.622 ± 0.389 | 0.340 ± 0.356 |
| Model C (ESM-2 8M) | 0.970 ± 0.037 | 0.793 ± 0.127 | 0.924 ± 0.069 | 0.385 ± 0.322 |
| Model D (Combined) | 0.980 ± 0.054 | 0.922 ± 0.111 | 0.952 ± 0.087 | 0.681 ± 0.357 |

Full metrics including `LogisticRegression` are stored in `data/processed/ablation_metrics.csv`.

---

## Known Limitations

- **Small cohort & high variance:** 30 proteins and only 18 BLAST-blind positives yield wide SDs on BLAST-blind AUPRC; ROC-AUC differences among Models C, D, and BLAST overlap within 1 SD.
- **Same-family negative structure:** All 728 negatives in the primary benchmark are cross-family pairs, so the task approximates same-family detection rather than orthology/paralogy discrimination.
- **Split granularity:** Protein-disjoint CV prevents protein leakage across folds but does not prevent family-level sharing. Leave-one-family-out (LOFO) evaluation and protein-level bootstrap CIs are recommended extensions.
- **Charge patterning (`kappa`) edge cases:** `compute_kappa()` is a pure-Python approximation of Das & Pappu (2013). In this dataset, `6/42` IDRs returned `kappa = 0.0` (including four low-FCR `FUS` IDR1 sequences with `FCR = 0.074–0.086`, plus `TP53|xeno|IDR1` and `TP53|xeno|IDR2`); interpret `d_kappa` cautiously.

---

## AI Assistance & Data Integrity

All 30 protein sequences, 42 IDR records, metadata, and BLAST+ inputs were independently curated and verified by the author from public Ensembl (Release 2026-07) and UniProtKB/Swiss-Prot records. Generative AI ('Gemini Helium Plus') tools were used solely to assist with Python code drafting, debugging, and documentation formatting for the computational pipeline (`src/run_idr_xai_pipeline.py` and the Colab notebook). All scripts were executed by the author on Google Colab, and all reported metrics, figures, and scientific interpretations were verified directly from the generated outputs.

---

## Citation & Reference

This proof-of-concept builds on the yeast IDR orthogroup classification study:

> Le, C. G., & Jonas, F. R. H. (2026, November 6–8). *Protein language model embeddings enable orthogroup classification of intrinsically disordered regions* [Oral presentation abstract]. *Program Book: Oral Presentation Abstracts, 1st International Conference on Sustainable Life Science and Biotechnology (SLSB 2026)* (Abstract D2-4.2-04, ID SLSB-O-20260827-8332, p. 77). VNUHCM – University of Science, Ho Chi Minh City, Vietnam.

## License

MIT License (see `LICENSE`).
