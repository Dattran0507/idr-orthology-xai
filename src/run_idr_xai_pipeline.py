#!/usr/bin/env python3
"""
Biophysical Descriptors & Lightweight ESM-2 Ablation Pipeline for IDR Pairs
===========================================================================
Reproduces the complete analysis for:
  "Biophysical Descriptors and Lightweight ESM-2 Embeddings for Classifying
   Intrinsically Disordered Region Pairs Missed by BLAST: A Small-Scale
   Ablation in Six Disease-Associated Gene Families"

Steps performed:
  1. Load curated IDRs (idrs.faa), metadata (idr_metadata.csv), and BLAST+
     all-vs-all pairwise hits (idr_allvsall.tsv).
  2. Compute 8 explicit biophysical descriptors in pure Python (CPU-friendly):
     FCR, NCPR, kappa (Das & Pappu 2013 approximation), normalized Kyte-Doolittle
     hydropathy, aromatic fraction, disorder-promoting fraction, Shannon entropy,
     and sequence length.
  3. Extract and cache mean-pooled embeddings from facebook/esm2_t6_8M_UR50D
     (320-dim; computed once and cached to results/esm2_8m_embeddings.npz).
  4. Construct cross-protein IDR pairs:
       - Primary benchmark (default): same-family, matched-domain positives
         (IDR1-IDR1, IDR2-IDR2; 77 pos, 728 neg).
       - Sensitivity check (--all-pair): all same-family cross-protein
         positives (121 pos, 728 neg).
  5. Run 4-model ablation (Model A: BLAST, Model B: Biophysical,
     Model C: ESM-2 8M, Model D: Biophysical + ESM-2 8M) with Logistic Regression
     and XGBoost under repeated protein-disjoint StratifiedKFold CV (3 folds x 5 repeats).
  6. Generate summary ablation CSV, ablation bar plot, SHAP summary plots,
     numeric mean |SHAP| CSVs, and top 5 BLAST-blind case studies.

Example usage:
  python src/run_idr_xai_pipeline.py
  python src/run_idr_xai_pipeline.py --all-pair --out-dir results_all_pair
"""

import argparse
import itertools
import math
import os
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
from Bio import SeqIO
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer
from xgboost import XGBClassifier

# Kyte-Doolittle hydropathy scale shifted to [0, 9] (localCIDER-style range)
KD_RAW = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
KD_NORM = {aa: v + 4.5 for aa, v in KD_RAW.items()}
POS_AA = set("KR")
NEG_AA = set("DE")
AROMATIC_AA = set("FYW")
DISORDER_AA = set("PGSQEK")

FEAT_BLAST = ["blast_hit", "blast_bitscore", "blast_pident", "blast_neg_log10_ev"]
FEAT_BIOPHYS = [
    "d_FCR", "d_NCPR", "d_kappa", "d_hydropathy",
    "d_aromatic", "d_disorder_prom", "d_entropy", "d_length_ratio",
]
FEAT_ESM2 = ["esm2_cosine", "esm2_l2"]
FEAT_COMBINED = FEAT_BIOPHYS + FEAT_ESM2

FEATURE_SETS = {
    "Model A (BLAST)": FEAT_BLAST,
    "Model B (Biophysical)": FEAT_BIOPHYS,
    "Model C (ESM-2 8M)": FEAT_ESM2,
    "Model D (Combined)": FEAT_COMBINED,
}


def shannon_entropy(seq: str) -> float:
    counts = Counter(seq)
    n = len(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values()) if n > 0 else 0.0


def charge_asymmetry(f_pos: float, f_neg: float) -> float:
    fcr = f_pos + f_neg
    if fcr == 0:
        return 0.0
    return ((f_pos - f_neg) ** 2) / fcr


def compute_kappa(seq: str, window: int = 5) -> float:
    """Pure-Python approximation of charge patterning kappa (Das & Pappu, 2013).

    Note: Returns 0.0 for sequences with only one charge type (f_pos == 0 or
    f_neg == 0) or zero global charge asymmetry (sigma == 0). In this cohort,
    6/42 IDRs yielded kappa == 0.0 (including 4 low-FCR FUS IDR1 sequences).
    """
    n = len(seq)
    if n < window:
        return float("nan")
    f_pos = sum(1 for a in seq if a in POS_AA) / n
    f_neg = sum(1 for a in seq if a in NEG_AA) / n
    sigma = charge_asymmetry(f_pos, f_neg)
    if f_pos == 0 or f_neg == 0 or sigma == 0:
        return 0.0

    sigmas = []
    for i in range(n - window + 1):
        w = seq[i:i + window]
        wp = sum(1 for a in w if a in POS_AA) / window
        wn = sum(1 for a in w if a in NEG_AA) / window
        sigmas.append(charge_asymmetry(wp, wn))
    delta = sum((s - sigma) ** 2 for s in sigmas) / len(sigmas)

    n_pos = int(round(f_pos * n))
    n_neg = int(round(f_neg * n))
    n_neu = max(0, n - n_pos - n_neg)
    max_seq = "K" * n_pos + "A" * n_neu + "E" * n_neg
    max_sigmas = []
    for i in range(len(max_seq) - window + 1):
        w = max_seq[i:i + window]
        wp = sum(1 for a in w if a in POS_AA) / window
        wn = sum(1 for a in w if a in NEG_AA) / window
        max_sigmas.append(charge_asymmetry(wp, wn))
    delta_max = sum((s - sigma) ** 2 for s in max_sigmas) / len(max_sigmas)
    return float(min(1.0, max(0.0, delta / delta_max))) if delta_max > 0 else 0.0


def extract_biophys(seq: str) -> dict:
    n = len(seq)
    f_pos = sum(1 for a in seq if a in POS_AA) / n
    f_neg = sum(1 for a in seq if a in NEG_AA) / n
    return {
        "FCR": f_pos + f_neg,
        "NCPR": f_pos - f_neg,
        "kappa": compute_kappa(seq),
        "hydropathy": float(np.mean([KD_NORM.get(a, 4.5) for a in seq])),
        "aromatic": sum(1 for a in seq if a in AROMATIC_AA) / n,
        "disorder_promoting": sum(1 for a in seq if a in DISORDER_AA) / n,
        "entropy": shannon_entropy(seq),
        "length": float(n),
    }


def cosine_sim(u: np.ndarray, v: np.ndarray) -> float:
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.dot(u, v) / denom) if denom > 0 else 0.0


def make_classifiers(seed: int) -> dict:
    return {
        "LogReg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
        ]),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        ),
    }


def plot_and_save_shap(models, oof_dfs, fig_path: Path, csv_path: Path, title: str):
    all_sv, all_x = [], []
    for m, X_part in zip(models, oof_dfs):
        explainer = shap.TreeExplainer(m)
        sv = explainer.shap_values(X_part)
        if isinstance(sv, list):
            sv = sv[1]
        all_sv.append(sv)
        all_x.append(X_part)
    sv_cat = np.vstack(all_sv)
    x_cat = pd.concat(all_x, axis=0, ignore_index=True)

    mean_abs = np.abs(sv_cat).mean(axis=0)
    imp_df = (
        pd.DataFrame({"feature": x_cat.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["rank"] = imp_df.index + 1
    imp_df[["rank", "feature", "mean_abs_shap"]].to_csv(csv_path, index=False)

    plt.figure(figsize=(8.2, 5.0))
    shap.summary_plot(sv_cat, x_cat, show=False, plot_size=(8.2, 5.0))
    plt.title(title, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Run IDR orthology XAI ablation pipeline.")
    parser.add_argument("--fasta", default="data/raw/idrs.faa")
    parser.add_argument("--metadata", default="data/raw/idr_metadata.csv")
    parser.add_argument("--blast", default="data/raw/idr_allvsall.tsv")
    parser.add_argument("--emb-cache", default="results/esm2_8m_embeddings.npz")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--esm-model", default="facebook/esm2_t6_8M_UR50D")
    parser.add_argument("--all-pair", action="store_true",
                        help="Disable matched-domain filter (sensitivity check: 121 pos / 728 neg).")
    parser.add_argument("--blast-blind-evalue", type=float, default=1e-3)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    match_idr_index = not args.all_pair
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.emb_cache).parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Load & validate inputs
    meta = pd.read_csv(args.metadata)
    seqs = {
        rec.id: str(rec.seq).replace("*", "").strip().upper()
        for rec in SeqIO.parse(args.fasta, "fasta")
    }
    assert set(seqs.keys()) == set(meta["idr_id"]), "ID mismatch between idrs.faa and idr_metadata.csv!"
    print(f"[1/6] Loaded {len(meta)} IDRs from {meta['accession'].nunique()} unique proteins.")
    print(f"      Regime: {'matched-domain (primary)' if match_idr_index else 'all-pair (sensitivity)'}")

    # 2. Biophysical features
    biophys_df = pd.DataFrame([{"idr_id": k, **extract_biophys(v)} for k, v in seqs.items()])
    biophys_df.to_csv(out_dir / "idr_biophysical_features.csv", index=False)
    biophys_map = biophys_df.set_index("idr_id").to_dict(orient="index")
    print(f"[2/6] Computed 8 biophysical features -> {out_dir / 'idr_biophysical_features.csv'}")

    # 3. ESM-2 8M embeddings (cached)
    if os.path.exists(args.emb_cache):
        print(f"[3/6] Loading cached embeddings from {args.emb_cache}...")
        data_npz = np.load(args.emb_cache)
        emb_map = {k: data_npz[k] for k in data_npz.files}
    else:
        print(f"[3/6] Downloading {args.esm_model} and encoding {len(seqs)} IDRs...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(args.esm_model)
        esm_model = AutoModel.from_pretrained(args.esm_model).to(device)
        esm_model.eval()
        emb_map = {}
        with torch.no_grad():
            for idr_id, seq in seqs.items():
                inputs = tokenizer(seq[:1022], return_tensors="pt", truncation=True, max_length=1024).to(device)
                out = esm_model(**inputs).last_hidden_state[0]
                emb_map[idr_id] = out[1:-1].mean(dim=0).cpu().numpy().astype(np.float32)
        np.savez_compressed(args.emb_cache, **emb_map)
        print(f"      Cached embeddings -> {args.emb_cache} (device={device})")

    # 4. Pair table & BLAST integration
    blast_cols = ["qseqid", "sseqid", "pident", "length", "evalue", "bitscore"]
    blast_raw = pd.read_csv(args.blast, sep="\t", header=None, names=blast_cols)
    blast_raw = blast_raw[blast_raw["qseqid"] != blast_raw["sseqid"]]

    best_hit = {}
    for r in blast_raw.itertuples(index=False):
        key = tuple(sorted([r.qseqid, r.sseqid]))
        if key not in best_hit or r.evalue < best_hit[key][0] or (
            r.evalue == best_hit[key][0] and r.bitscore > best_hit[key][1]
        ):
            best_hit[key] = (float(r.evalue), float(r.bitscore), float(r.pident), float(r.length))

    pair_rows = []
    records = list(meta.itertuples(index=False))
    for a, b in itertools.combinations(records, 2):
        if a.accession == b.accession:
            continue
        label = 1 if a.gene == b.gene else 0
        idx_a, idx_b = a.idr_id.split("|")[-1], b.idr_id.split("|")[-1]
        if match_idr_index and label == 1 and idx_a != idx_b:
            continue

        fa, fb = biophys_map[a.idr_id], biophys_map[b.idr_id]
        ea, eb = emb_map[a.idr_id], emb_map[b.idr_id]
        key = tuple(sorted([a.idr_id, b.idr_id]))
        if key in best_hit:
            ev, bs, pid, _ = best_hit[key]
            blast_status, blast_hit = "hit", 1
            neg_log10_ev = -math.log10(max(ev, 1e-300))
        else:
            ev, bs, pid = np.nan, 0.0, 0.0
            blast_status, blast_hit = "no hit", 0
            neg_log10_ev = 0.0

        is_blast_blind = (blast_status == "no hit") or (ev > args.blast_blind_evalue)
        pair_rows.append({
            "idr_A": a.idr_id, "idr_B": b.idr_id,
            "acc_A": a.accession, "acc_B": b.accession,
            "gene_A": a.gene, "gene_B": b.gene,
            "species_A": a.species, "species_B": b.species,
            "label": label,
            "d_FCR": abs(fa["FCR"] - fb["FCR"]),
            "d_NCPR": abs(fa["NCPR"] - fb["NCPR"]),
            "d_kappa": abs(fa["kappa"] - fb["kappa"]),
            "d_hydropathy": abs(fa["hydropathy"] - fb["hydropathy"]),
            "d_aromatic": abs(fa["aromatic"] - fb["aromatic"]),
            "d_disorder_prom": abs(fa["disorder_promoting"] - fb["disorder_promoting"]),
            "d_entropy": abs(fa["entropy"] - fb["entropy"]),
            "d_length_ratio": min(fa["length"], fb["length"]) / max(fa["length"], fb["length"]),
            "esm2_cosine": cosine_sim(ea, eb),
            "esm2_l2": float(np.linalg.norm(ea - eb)),
            "blast_status": blast_status,
            "blast_hit": blast_hit,
            "blast_evalue": ev,
            "blast_bitscore": bs,
            "blast_pident": pid,
            "blast_neg_log10_ev": neg_log10_ev,
            "is_blast_blind": is_blast_blind,
        })

    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(out_dir / "idr_pairs_features.csv", index=False)
    n_pos = int((pairs_df["label"] == 1).sum())
    n_neg = int((pairs_df["label"] == 0).sum())
    n_pos_blind = int(((pairs_df["label"] == 1) & pairs_df["is_blast_blind"]).sum())
    n_neg_blind = int(((pairs_df["label"] == 0) & pairs_df["is_blast_blind"]).sum())
    print(f"[4/6] Built {len(pairs_df)} cross-protein pairs ({n_pos} pos, {n_neg} neg; "
          f"BLAST-blind: {n_pos_blind} pos, {n_neg_blind} neg).")

    # 5. Repeated protein-disjoint CV ablation
    prot_table = meta[["accession", "gene"]].drop_duplicates().sort_values("accession").reset_index(drop=True)
    metrics_records = []
    oof_B, models_B, oof_D, models_D = [], [], [], []

    for rep in range(args.n_repeats):
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed + rep)
        for fold, (tr_idx, te_idx) in enumerate(skf.split(prot_table, prot_table["gene"])):
            tr_prots = set(prot_table.iloc[tr_idx]["accession"])
            te_prots = set(prot_table.iloc[te_idx]["accession"])
            assert tr_prots.isdisjoint(te_prots)

            train_df = pairs_df[pairs_df["acc_A"].isin(tr_prots) & pairs_df["acc_B"].isin(tr_prots)]
            test_df = pairs_df[pairs_df["acc_A"].isin(te_prots) & pairs_df["acc_B"].isin(te_prots)]
            if test_df["label"].nunique() < 2 or train_df["label"].nunique() < 2:
                continue

            blind_test = test_df[test_df["is_blast_blind"]]
            has_blind = blind_test["label"].nunique() == 2

            for model_name, cols in FEATURE_SETS.items():
                X_tr, y_tr = train_df[cols].fillna(0.0), train_df["label"].values
                X_te, y_te = test_df[cols].fillna(0.0), test_df["label"].values
                for clf_name, clf in make_classifiers(args.seed + rep * 10 + fold).items():
                    clf.fit(X_tr, y_tr)
                    p_all = clf.predict_proba(X_te)[:, 1]
                    roc_all = roc_auc_score(y_te, p_all)
                    ap_all = average_precision_score(y_te, p_all)
                    roc_bl, ap_bl = np.nan, np.nan
                    if has_blind:
                        p_bl = clf.predict_proba(blind_test[cols].fillna(0.0))[:, 1]
                        roc_bl = roc_auc_score(blind_test["label"].values, p_bl)
                        ap_bl = average_precision_score(blind_test["label"].values, p_bl)

                    metrics_records.append({
                        "repeat": rep, "fold": fold, "model": model_name, "clf": clf_name,
                        "ROC_AUC_all": roc_all, "AUPRC_all": ap_all,
                        "ROC_AUC_blind": roc_bl, "AUPRC_blind": ap_bl,
                    })
                    if rep == 0 and clf_name == "XGBoost":
                        if model_name == "Model B (Biophysical)":
                            oof_B.append(X_te)
                            models_B.append(clf)
                        elif model_name == "Model D (Combined)":
                            oof_D.append(X_te)
                            models_D.append(clf)

    metrics_df = pd.DataFrame(metrics_records)
    metrics_df.to_csv(out_dir / "ablation_metrics_per_fold.csv", index=False)
    summary_df = (
        metrics_df
        .groupby(["model", "clf"], as_index=False)
        .agg(
            ROC_AUC_all_mean=("ROC_AUC_all", "mean"),
            ROC_AUC_all_sd=("ROC_AUC_all", "std"),
            AUPRC_all_mean=("AUPRC_all", "mean"),
            AUPRC_all_sd=("AUPRC_all", "std"),
            ROC_AUC_blind_mean=("ROC_AUC_blind", "mean"),
            ROC_AUC_blind_sd=("ROC_AUC_blind", "std"),
            AUPRC_blind_mean=("AUPRC_blind", "mean"),
            AUPRC_blind_sd=("AUPRC_blind", "std"),
        )
    )
    summary_df.to_csv(out_dir / "ablation_metrics.csv", index=False)

    print("\n[5/6] Ablation Summary (Repeated Protein-Disjoint CV, mean ± SD):")
    for r in summary_df.itertuples(index=False):
        print(f"  {r.model:22s} | {r.clf:7s} | "
              f"All AUC={r.ROC_AUC_all_mean:.3f}±{r.ROC_AUC_all_sd:.3f}, "
              f"AP={r.AUPRC_all_mean:.3f}±{r.AUPRC_all_sd:.3f} | "
              f"Blind AUC={r.ROC_AUC_blind_mean:.3f}±{r.ROC_AUC_blind_sd:.3f}, "
              f"AP={r.AUPRC_blind_mean:.3f}±{r.AUPRC_blind_sd:.3f}")

    # Plot Figure 1: XGBoost Ablation Comparison
    xgb_sum = summary_df[summary_df["clf"] == "XGBoost"].copy()
    order = list(FEATURE_SETS.keys())
    xgb_sum["model"] = pd.Categorical(xgb_sum["model"], categories=order, ordered=True)
    xgb_sum = xgb_sum.sort_values("model")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    x = np.arange(len(xgb_sum))
    w = 0.36
    for ax, suffix, ttl in [
        (axes[0], "all", "All Pairs (Protein-Disjoint CV)"),
        (axes[1], "blind", "BLAST-blind Subset (no hit or E > 0.001)"),
    ]:
        ax.bar(x - w / 2, xgb_sum[f"ROC_AUC_{suffix}_mean"], w,
               yerr=xgb_sum[f"ROC_AUC_{suffix}_sd"], capsize=4, label="ROC-AUC")
        ax.bar(x + w / 2, xgb_sum[f"AUPRC_{suffix}_mean"], w,
               yerr=xgb_sum[f"AUPRC_{suffix}_sd"], capsize=4, label="AUPRC")
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" (", "\n(") for m in xgb_sum["model"]], fontsize=9)
        ax.set_ylim(0, 1.09)
        ax.set_title(ttl, fontweight="bold")
        ax.legend()
    axes[0].set_ylabel("Score (mean ± SD)")
    fig.suptitle("Ablation Study: XGBoost across Feature Groups", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_ablation_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 6. SHAP & Case studies
    if models_B:
        plot_and_save_shap(models_B, oof_B,
                           out_dir / "fig2_shap_summary_model_B.png",
                           out_dir / "shap_importance_model_B.csv",
                           "SHAP Summary — Model B (Biophysical Features Only)")
    if models_D:
        plot_and_save_shap(models_D, oof_D,
                           out_dir / "fig2_shap_summary_model_D.png",
                           out_dir / "shap_importance_model_D.csv",
                           "SHAP Summary — Model D (Biophysical + ESM-2 8M)")

    case_df = (
        pairs_df[(pairs_df["label"] == 1) & pairs_df["is_blast_blind"]]
        .sort_values(["esm2_cosine", "d_FCR"], ascending=[False, True])
        .head(5)
        [["idr_A", "idr_B", "blast_status", "blast_pident", "blast_evalue",
          "d_FCR", "d_NCPR", "d_kappa", "d_hydropathy", "esm2_cosine", "esm2_l2"]]
    )
    case_df.to_csv(out_dir / "case_studies_blast_blind.csv", index=False)
    print(f"\n[6/6] Done! All tables, plots, and numeric SHAP summaries saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
