#!/usr/bin/env python3
"""Panel A: PCA of 8 standardized QC metrics for the paired cancer cohort.

Real-input contract (verified against the PON strict-replacement QC queue):
  * Input is a QC long table (e.g. ``final_all_plots/qc_cohort_strict_queue.tsv``)
    with per-sample rows keyed by (pair_key, extraction_method).
  * Inclusion/exclusion is read from manifest columns
    (``included_in_strict_replacement_queue`` preferred, else
    ``included_after_exclusions``); nothing is hardcoded per patient.
  * Eight metrics enter the PCA, standardized first (StandardScaler):
        log10_reads, mapping_rate_pct, PCT_CHIMERAS, AT_DROPOUT,
        GC_DROPOUT, MEAN_INSERT_SIZE, duplication_pct, log10_depth
    Derived columns are used when present; otherwise they are computed from
    the raw columns with the documented definitions:
        log10_reads = log10(ALIGNED_READS)
        duplication_pct = fastp_duplication_rate * 100
        log10_depth = log10(approx_depth)
  * One row per (pair_key, extraction_method) after batch-priority dedup
    (co_raw > b2_single > first_FQ from the source_batch column).
  * Axis labels show the *fitted* explained variance; nothing is calibrated.
  * Missing / non-finite / non-positive metric values, duplicate rows without
    a resolvable batch priority, or incomplete pairs are reported and abort
    with a non-zero exit — no imputation, no simulated points.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pathconfig as _pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure4_data as f4d

DEFAULT_INPUT = _pc.get("qc_strict_queue", "data/qc_cohort_strict_queue.tsv")

QC_METRICS = [
    "log10_reads",
    "mapping_rate_pct",
    "PCT_CHIMERAS",
    "AT_DROPOUT",
    "GC_DROPOUT",
    "MEAN_INSERT_SIZE",
    "duplication_pct",
    "log10_depth",
]

DERIVED = {
    "log10_reads": ("ALIGNED_READS", "log10(ALIGNED_READS)"),
    "duplication_pct": ("fastp_duplication_rate", "fastp_duplication_rate * 100"),
    "log10_depth": ("approx_depth", "log10(approx_depth)"),
}

BATCH_PRIORITY = {"co_raw": 0, "b2_single": 1, "first_FQ": 2}

COLORS = {"cfDNA": "#524682", "CoDNA": "#BD507D"}
DISPLAY_ARM = {"Single": "cfDNA", "Co-extraction": "CoDNA"}


def _resolve_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Fill the 8 QC metric columns, deriving them with documented rules."""
    notes: list[str] = []
    out = df.copy()
    for metric, (raw_col, definition) in DERIVED.items():
        if metric in out.columns:
            out[metric] = pd.to_numeric(out[metric], errors="coerce")
            notes.append(f"{metric}: taken from manifest column")
            continue
        if raw_col not in out.columns:
            raise f4d.InputError(
                f"QC table needs either '{metric}' or '{raw_col}' (derivation: {definition})"
            )
        values = pd.to_numeric(out[raw_col], errors="coerce")
        if metric == "duplication_pct":
            out[metric] = values * 100.0
        else:
            out[metric] = np.log10(values.where(values > 0))
        notes.append(f"{metric}: derived as {definition}")
    for metric in ("mapping_rate_pct", "PCT_CHIMERAS", "AT_DROPOUT", "GC_DROPOUT", "MEAN_INSERT_SIZE"):
        if metric not in out.columns:
            raise f4d.InputError(f"QC table is missing required metric column '{metric}'")
        out[metric] = pd.to_numeric(out[metric], errors="coerce")
    return out, notes


def _normalize_arms(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize extraction_method to cfDNA/CoDNA via the shared alias table.

    Accepts every alias of ``f4d.normalize_arm`` (Single, single, cfDNA,
    cfDNA only, Co-extraction, co-extraction, CoDNA, cfDNA+evDNA, ...);
    unknown values abort with the full list.
    """
    values = df["extraction_method"].astype(str).str.strip()
    mapping: dict[str, str] = {}
    unknown: list[str] = []
    for value in values.unique():
        try:
            mapping[value] = f4d.normalize_arm(value)
        except f4d.InputError:
            unknown.append(value)
    if unknown:
        raise f4d.InputError(
            f"QC table has extraction_method values outside the cfDNA/CoDNA "
            f"alias table: {sorted(unknown)}"
        )
    return df.assign(extraction_method=values.map(mapping))


def load_qc_rows(
    input_tsv: str | Path,
    disease: str,
    *,
    apply_inclusion: bool = True,
    queue_tsv: str | Path | None = None,
    exclude_pairs: str = "",
    alias_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load + filter + dedup the QC long table; returns rows and a report.

    ``alias_map`` (alias_id -> pair_id) remaps ``pair_key`` first; then a
    sample-queue manifest (``queue_tsv``) restricts pairs to the manifest and
    ``exclude_pairs`` drops whole pairs — all before pairing and PCA.
    """
    notes: list[str] = []
    required = ["pair_key", "extraction_method", "disease_group"]
    df = f4d.read_tsv(input_tsv, required, "Panel A QC table")
    df["pair_key"] = df["pair_key"].astype(str).str.strip()

    if apply_inclusion:
        incl_col = None
        for cand in ("included_in_strict_replacement_queue", "included_after_exclusions"):
            if cand in df.columns:
                incl_col = cand
                break
        if incl_col is None:
            raise f4d.InputError(
                "QC table has neither 'included_in_strict_replacement_queue' nor "
                "'included_after_exclusions'; inclusion cannot be read from the "
                "manifest. Pass --no-inclusion-filter to analyse all rows explicitly."
            )
        keep = f4d.as_bool(df[incl_col])
        notes.append(f"inclusion filter: {incl_col} == True ({int(keep.sum())}/{len(df)} rows kept)")
        df = df[keep].copy()

    before = len(df)
    df = df[df["disease_group"].astype(str).str.strip() == disease].copy()
    notes.append(f"disease filter: disease_group == '{disease}' ({len(df)}/{before} rows kept)")
    if df.empty:
        raise f4d.InputError(
            f"Panel A QC table has zero rows for disease_group '{disease}' after filtering"
        )

    if alias_map:
        df["pair_key"] = df["pair_key"].replace(alias_map)
        notes.append(f"pair alias remap applied to {len(alias_map)} alias id(s)")

    queue_pairs, excluded = f4d.resolve_cohort_pair_filter(queue_tsv, exclude_pairs)
    if queue_pairs is not None:
        before = len(df)
        df = df[df["pair_key"].isin(queue_pairs)].copy()
        notes.append(f"queue filter: kept {len(df)}/{before} rows of {len(queue_pairs)} manifest pair(s)")
        if df.empty:
            raise f4d.InputError(
                "Panel A QC table has no rows left after the sample-queue pair filter"
            )
    if excluded:
        before = len(df)
        df = df[~df["pair_key"].isin(excluded)].copy()
        notes.append(f"exclude-pairs {sorted(excluded)}: kept {len(df)}/{before} rows")

    # One row per (pair_key, extraction_method) via explicit batch priority.
    dup = df.duplicated(subset=["pair_key", "extraction_method"], keep=False)
    if dup.any():
        if "source_batch" not in df.columns:
            bad = (
                df.loc[dup, ["pair_key", "extraction_method"]]
                .drop_duplicates().values.tolist()[:10]
            )
            raise f4d.InputError(
                f"duplicate (pair_key, extraction_method) rows {bad} and no "
                "'source_batch' column to resolve them"
            )
        unknown = set(df.loc[dup, "source_batch"].astype(str)) - set(BATCH_PRIORITY)
        if unknown:
            raise f4d.InputError(
                f"duplicate rows carry unknown source_batch values {sorted(unknown)}; "
                f"known priorities: {sorted(BATCH_PRIORITY)}"
            )
        df = df.assign(_prio=df["source_batch"].astype(str).map(BATCH_PRIORITY))
        df = df.sort_values(["pair_key", "extraction_method", "_prio"])
        n_before = len(df)
        df = df.drop_duplicates(subset=["pair_key", "extraction_method"], keep="first").drop(
            columns=["_prio"]
        )
        notes.append(f"batch dedup co_raw > b2_single > first_FQ ({n_before} -> {len(df)} rows)")

    df = _normalize_arms(df)
    df, metric_notes = _resolve_metrics(df)
    notes.extend(metric_notes)
    return df.reset_index(drop=True), notes


def compute_panel_a(
    input_tsv: str | Path,
    disease: str = "Cancer",
    *,
    min_pairs: int = 5,
    apply_inclusion: bool = True,
    queue_tsv: str | Path | None = None,
    exclude_pairs: str = "",
    alias_map: dict[str, str] | None = None,
) -> dict:
    """Compute the 8-metric standardized PCA from the real QC table."""
    df, notes = load_qc_rows(
        input_tsv, disease,
        apply_inclusion=apply_inclusion,
        queue_tsv=queue_tsv, exclude_pairs=exclude_pairs, alias_map=alias_map,
    )

    bad = df[df[QC_METRICS].isna().any(axis=1) | ~np.isfinite(df[QC_METRICS].astype(float)).all(axis=1)]
    if len(bad):
        rows = bad["pair_key"].astype(str).tolist()[:10]
        raise f4d.InputError(
            f"non-finite QC metric values for samples of pair(s) {rows}; "
            "fix the upstream QC table (no imputation is performed)"
        )

    # Whole-pair alignment: a pair missing either arm is excluded and named.
    counts = df.groupby("pair_key")["extraction_method"].nunique()
    incomplete = sorted(counts[counts < 2].index.tolist())
    complete = df[~df["pair_key"].isin(incomplete)]
    n_pairs = int(complete["pair_key"].nunique())
    if incomplete:
        notes.append(
            f"excluded {len(incomplete)} incomplete pair(s) missing one arm: "
            f"{incomplete[:10]}"
        )
    if n_pairs < min_pairs:
        raise f4d.InputError(
            f"only {n_pairs} complete '{disease}' pair(s) for PCA (minimum {min_pairs})"
        )

    X = complete[QC_METRICS].astype(float).to_numpy()
    Xz = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(4, n_pairs * 2, X.shape[0], X.shape[1]))
    scores = pca.fit_transform(Xz)
    explained = pca.explained_variance_ratio_

    # extraction_method is already the normalized cfDNA / CoDNA arm label
    arm = complete["extraction_method"].to_numpy()
    scores_df = pd.DataFrame(
        {
            "pair_key": complete["pair_key"].astype(str).to_numpy(),
            "extraction_method": complete["extraction_method"].to_numpy(),
            "group": arm,
            "PC1": scores[:, 0],
            "PC2": scores[:, 1] if scores.shape[1] > 1 else np.nan,
        }
    )
    loadings = pd.DataFrame(
        pca.components_.T, index=QC_METRICS,
        columns=[f"PC{i+1}" for i in range(pca.n_components_)],
    )
    stats = pd.DataFrame(
        {
            "n_pairs": [n_pairs],
            "n_samples": [len(complete)],
            "disease_group": [disease],
            "PC1_var": [explained[0]],
            "PC2_var": [explained[1] if len(explained) > 1 else np.nan],
            "metrics": [";".join(QC_METRICS)],
            "scaling": ["StandardScaler (zero mean, unit variance)"],
        }
    )
    return {
        "scores": scores_df,
        "loadings": loadings,
        "stats": stats,
        "explained": explained,
        "n_pairs": n_pairs,
        "notes": notes,
    }


def draw_confidence_ellipse(ax, x, y, color, n_std=1.96, **kwargs):
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 1e-6))
    ellipse = Ellipse(
        xy=(np.mean(x), np.mean(y)), width=width, height=height, angle=theta,
        edgecolor=color, facecolor="none", linestyle="--", linewidth=1.2, **kwargs,
    )
    ax.add_patch(ellipse)


def draw_panel_a(ax, data: dict) -> None:
    scores = data["scores"]
    exp = data["explained"]
    for group, marker in (("cfDNA", "o"), ("CoDNA", "^")):
        sub = scores[scores["group"] == group]
        if sub.empty:
            continue
        ax.scatter(sub["PC1"], sub["PC2"], color=COLORS[group], marker=marker,
                   s=36, alpha=0.75, edgecolors="none", label=group, zorder=3)
        draw_confidence_ellipse(ax, sub["PC1"].to_numpy(), sub["PC2"].to_numpy(),
                                color=COLORS[group], n_std=1.96, zorder=2)
    # Explained variance comes from the fitted PCA, never from a stored string.
    ax.set_xlabel(f"PC1 ({exp[0] * 100:.1f}%)", fontsize=11)
    ax.set_ylabel(f"PC2 ({exp[1] * 100:.1f}%)", fontsize=11)
    ax.grid(False)
    ax.legend(loc="lower left", frameon=False, fontsize=10)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Panel A: 8-metric standardized QC PCA of the paired cohort"
    )
    ap.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT),
                    help="QC long table (qc_cohort_strict_queue.tsv layout)")
    ap.add_argument("--disease", default="Cancer", help="disease_group value to keep")
    ap.add_argument("--min-pairs", type=int, default=5,
                    help="minimum number of complete pairs required")
    ap.add_argument("--no-inclusion-filter", action="store_true",
                    help="do not filter by included_* manifest columns (explicit opt-out)")
    ap.add_argument("--queue", type=Path, default=None,
                    help="sample queue TSV (queue.template.tsv layout); restrict the "
                         "PCA to the pairs it lists")
    ap.add_argument("--exclude-pairs", default="",
                    help="comma-separated pair ids to drop whole pairs")
    ap.add_argument("--pair-alias-tsv", type=Path, default=None,
                    help="TSV mapping alias pair ids to canonical pair ids, "
                         "applied before the queue filter and pairing")
    ap.add_argument("--out", type=Path, default=Path("outputs/panel_a"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    try:
        data = compute_panel_a(
            args.input, args.disease,
            min_pairs=args.min_pairs, apply_inclusion=not args.no_inclusion_filter,
            queue_tsv=args.queue, exclude_pairs=args.exclude_pairs,
            alias_map=f4d.load_pair_alias_map(args.pair_alias_tsv),
        )
        f4d.guard_output_dir(args.out, args.overwrite)
    except f4d.InputError as exc:
        print(f"[ERROR] Panel A: {exc}", file=sys.stderr)
        return 2

    f4d.save_table(data["scores"], args.out / "panel_a_pca_scores.tsv")
    f4d.save_table(data["loadings"], args.out / "panel_a_pca_loadings.tsv", index=True)
    f4d.save_table(data["stats"], args.out / "panel_a_pca_stats.tsv")

    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    draw_panel_a(ax, data)
    fig.tight_layout()
    fig.savefig(args.out / "panel_a_pca.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(args.out / "panel_a_pca.pdf", bbox_inches="tight")
    plt.close(fig)
    for note in data["notes"]:
        print(f"[panel A] {note}")
    print(f"[OK] Panel A: {data['n_pairs']} pairs -> {args.out / 'panel_a_pca.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
