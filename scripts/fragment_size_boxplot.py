#!/usr/bin/env python3
"""
Fragment size boxplot — paired by extraction method, three bins (90-150,
151-220, 221-500 bp), per-bin fraction and absolute count.

Real-input contract:
  * Cohort rows come from the strict-queue audit TSV (manifest columns
    ``included_in_strict_replacement_queue`` / ``included_after_exclusions``)
    or, explicitly, from a sample-queue TSV (queue.template.tsv layout).
    Without either input the script exits non-zero — no fabricated cohort.
  * Per-sample Picard ``insert_size.txt`` histograms are read from
    ``<picard_base>/<batch_dir>/pb_qc/<sample>.recal/insert_size.txt``.
    A missing histogram aborts with the full list of missing samples.
  * Bin counts are summed directly from the histogram; the fraction
    denominator is the sample's total parsed histogram.  Fractions are
    validated to lie in [0, 1] with the three bins summing to <= 1 (they are
    never rescaled to reproduce any earlier figure).

Outputs (under --out):
  fig8_fragment_size_fractions.tsv
  fig8_fragment_size_boxplot.png/.pdf
  fig8_fragment_size_dotsize.png/.pdf      (fraction + count dot-size encoding)
  fig8_fragment_size_dualpanel.png/.pdf    (absolute count + fraction rows)
  fig8_fragment_size_absolute.png/.pdf     (absolute count, log scale, p-values)
  fig8_length_bin_stats.tsv                (paired Wilcoxon per bin/disease)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import pathconfig as _pc

sys.path.insert(0, str(_P(__file__).resolve().parent))
import figure4_data as f4d

DEFAULT_AUDIT_TSV = _pc.get("audit_tsv", "outputs/qc_raincloud_sample_cohort_queue_full_audit.tsv")
DEFAULT_PICARD_BASE = _pc.get("picard_base", "data/picard")

BATCH_DIR_MAP = {"co_raw": "bam_qc_endmer",
                 "b2_single": "bam_qc_endmer_b2",
                 "first_FQ": "bam_qc_endmer_first_FQ"}

# Three contiguous bins as half-open [lo, hi) integer ranges == closed
# intervals 90-150, 151-220, 221-500 bp.
LENGTH_BINS = [
    ("90-150", 90, 151),
    ("151-220", 151, 221),
    ("221-500", 221, 501),
]

EXTRACT_ORDER = ["cfDNA only", "cfDNA+evDNA"]
EXTRACT_COLORS = {"cfDNA only": "#524682", "cfDNA+evDNA": "#BD507D"}
EXTRACT_LABEL = {"cfDNA only": "cfDNA", "cfDNA+evDNA": "CoDNA"}
QUEUE_METHOD_MAP = {"Single": "cfDNA only", "Co-extraction": "cfDNA+evDNA",
                    "cfDNA": "cfDNA only", "CoDNA": "cfDNA+evDNA"}

BATCH_PRIORITY = {"co_raw": 0, "b2_single": 1, "first_FQ": 2}


# ── cohort loading ──────────────────────────────────────────────────────────


def load_cohort_rows(audit_tsv: Path | None, queue_tsv: Path | None) -> tuple[pd.DataFrame, list[str]]:
    """Cohort rows from the audit TSV or an explicit sample queue (no fallback)."""
    notes: list[str] = []
    if queue_tsv is None and audit_tsv is not None and Path(audit_tsv).is_file():
        raw = pd.read_csv(audit_tsv, sep="\t")
        col = "included_in_strict_replacement_queue"
        if col not in raw.columns:
            col = "included_after_exclusions"
        if col not in raw.columns:
            raise f4d.InputError(
                f"audit TSV {audit_tsv} has neither '{'included_in_strict_replacement_queue'}' "
                "nor 'included_after_exclusions' column"
            )
        keep = f4d.as_bool(raw[col])
        notes.append(f"cohort source: audit {audit_tsv} ({col} == True, {int(keep.sum())}/{len(raw)} rows)")
        df = raw[keep].copy()
        need = ["display_sample", "source_sample", "pair_key", "disease_group",
                "extraction_method", "source_batch"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise f4d.InputError(f"audit TSV missing columns {missing}")
        return df.reset_index(drop=True), notes

    if queue_tsv is not None:
        q = f4d.load_queue_manifest(queue_tsv)
        if "disease_group" not in q.columns:
            raise f4d.InputError(f"sample queue {queue_tsv} has no 'disease_group' column")
        method = q["extraction_method"].astype(str).str.strip()
        unknown = sorted(set(method) - set(QUEUE_METHOD_MAP))
        if unknown:
            raise f4d.InputError(
                f"sample queue has extraction_method values with no known mapping "
                f"to cohort labels: {unknown} (known: {sorted(QUEUE_METHOD_MAP)})"
            )
        df = pd.DataFrame({
            "display_sample": q["sample_id"].astype(str),
            "source_sample": q["sample_id"].astype(str),
            "pair_key": q["pair_id"].astype(str),
            "disease_group": q["disease_group"].astype(str),
            "extraction_method": method.map(QUEUE_METHOD_MAP),
            "source_batch": "first_FQ",
        })
        # Honour an explicit per-row histogram path from the queue manifest
        # (queue.template.tsv's insert_size_txt column); relative entries
        # resolve against the queue file's directory.
        if "insert_size_txt" in q.columns:
            explicit = q["insert_size_txt"].astype(str).str.strip()
            explicit = explicit.where(explicit != "", None)
            resolved = [
                None if v is None
                else str(Path(v) if Path(v).is_absolute() else Path(queue_tsv).resolve().parent / v)
                for v in explicit
            ]
            df["_histogram_path"] = resolved
            n_explicit = sum(v is not None for v in resolved)
            if n_explicit:
                notes.append(f"{n_explicit} queue row(s) carry explicit insert_size_txt paths")
        notes.append(f"cohort source: sample queue {queue_tsv} ({len(df)} rows)")
        return df, notes

    raise f4d.InputError(
        "no cohort input: pass --audit-tsv (strict-queue audit) or --queue "
        "(queue.template.tsv layout); refusing to invent a cohort"
    )


def apply_pair_filters(
    df: pd.DataFrame,
    alias_map: dict[str, str] | None = None,
    exclude_pairs: str = "",
) -> tuple[pd.DataFrame, list[str]]:
    """Alias-remap ``pair_key`` then drop excluded pairs.

    Runs before batch dedup and pair alignment, so remapped ids collapse to
    one pair and excluded pairs disappear whole.
    """
    notes: list[str] = []
    if alias_map:
        df = df.copy()
        df["pair_key"] = df["pair_key"].astype(str).str.strip().replace(alias_map)
        notes.append(f"pair alias remap applied to {len(alias_map)} alias id(s)")
    excluded = {s.strip() for s in str(exclude_pairs or "").split(",") if s.strip()}
    if excluded:
        before = len(df)
        df = df[~df["pair_key"].astype(str).isin(excluded)].copy()
        notes.append(f"exclude-pairs {sorted(excluded)}: kept {len(df)}/{before} rows")
        if df.empty:
            raise f4d.InputError(
                f"Panel C: no cohort rows left after exclude-pairs {sorted(excluded)}"
            )
    return df.reset_index(drop=True), notes


def dedup_cohort(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    dup = df.duplicated(subset=["pair_key", "extraction_method"], keep=False)
    if dup.any():
        unknown = set(df.loc[dup, "source_batch"].astype(str)) - set(BATCH_PRIORITY)
        if unknown:
            raise f4d.InputError(
                f"duplicate (pair_key, extraction_method) rows with unknown "
                f"source_batch values {sorted(unknown)}"
            )
        df = df.assign(_prio=df["source_batch"].astype(str).map(BATCH_PRIORITY))
        df = df.sort_values(["pair_key", "extraction_method", "_prio"])
        n_before = len(df)
        df = df.drop_duplicates(subset=["pair_key", "extraction_method"], keep="first")
        df = df.drop(columns=["_prio"])
        notes.append(f"batch dedup co_raw > b2_single > first_FQ ({n_before} -> {len(df)} rows)")
    return df.reset_index(drop=True), notes


# ── per-sample histogram pipeline ───────────────────────────────────────────


def histogram_path_for(picard_base: Path, source_batch: str, source_sample: str) -> Path:
    batch_dir = BATCH_DIR_MAP.get(str(source_batch))
    if batch_dir is None:
        raise f4d.InputError(
            f"unknown source_batch {source_batch!r}; known batches: {sorted(BATCH_DIR_MAP)}"
        )
    return Path(picard_base) / batch_dir / "pb_qc" / f"{source_sample}.recal" / "insert_size.txt"


def compute_fragment_bins(
    cohort: pd.DataFrame,
    picard_base: Path,
    include_diseases: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Build the per-sample per-bin count/fraction table from real histograms."""
    notes: list[str] = []
    df = cohort[cohort["disease_group"].isin(include_diseases)].copy()
    notes.append(
        f"disease filter keep={include_diseases} ({len(df)}/{len(cohort)} cohort rows kept)"
    )
    if df.empty:
        raise f4d.InputError(f"no cohort rows left for disease_group in {include_diseases}")

    unknown_batches = sorted(set(df["source_batch"].astype(str)) - set(BATCH_DIR_MAP))
    if unknown_batches:
        raise f4d.InputError(f"cohort rows carry unknown source_batch values {unknown_batches}")

    missing: list[str] = []
    rows: list[dict] = []
    for _, row in df.iterrows():
        explicit = row.get("_histogram_path")
        hist_path = (
            Path(str(explicit)) if explicit is not None and str(explicit) not in ("", "None")
            else histogram_path_for(picard_base, row["source_batch"], row["source_sample"])
        )
        if not hist_path.is_file():
            missing.append(str(hist_path))
            continue
        hist = f4d.parse_picard_histogram(hist_path)
        total = sum(hist.values())
        for entry in f4d.bin_length_counts(hist, LENGTH_BINS):
            rows.append({
                "display_sample": row["display_sample"],
                "source_sample": row["source_sample"],
                "pair_key": row["pair_key"],
                "disease_group": row["disease_group"],
                "extraction_method": row["extraction_method"],
                "source_batch": row["source_batch"],
                "length_bin": entry["length_bin"],
                "bin_count": int(entry["count"]),
                "fraction": entry["fraction"],
                "total_fragments": total,
            })
    if missing:
        raise f4d.InputError(
            f"missing insert_size.txt for {len(missing)} cohort sample(s) — refusing to "
            f"skip them silently; first few: {missing[:5]}"
        )

    out = pd.DataFrame(rows)
    if out.empty:
        raise f4d.InputError("no histogram rows were produced")

    # Fraction sanity: within [0,1], three bins sum to <= 1 (they exclude
    # fragments <90 bp and >500 bp, so the sum is legitimately below 1).
    bad_range = out[(out["fraction"] < 0) | (out["fraction"] > 1)]
    if len(bad_range):
        raise f4d.InputError(
            f"per-bin fraction outside [0,1] for {bad_range['display_sample'].unique()[:5].tolist()}"
        )
    bin_sums = out.groupby("display_sample")["fraction"].sum()
    over = bin_sums[bin_sums > 1 + 1e-9]
    if len(over):
        raise f4d.InputError(
            f"per-sample bin fractions sum to >1 for {over.index[:5].tolist()}"
        )
    return out, notes


def length_bin_stats(fractions_df: pd.DataFrame) -> pd.DataFrame:
    """Paired Wilcoxon per (disease_group, length_bin) over aligned pairs."""
    rows = []
    for (disease, label), sub in fractions_df.groupby(["disease_group", "length_bin"]):
        wide = sub.pivot_table(index="pair_key", columns="extraction_method",
                               values="fraction", aggfunc="first")
        if not set(EXTRACT_ORDER).issubset(wide.columns):
            raise f4d.InputError(
                f"bin {label}/{disease}: missing an extraction arm entirely; "
                f"columns present: {list(wide.columns)}"
            )
        n_before = len(wide)
        wide = wide.dropna(subset=EXTRACT_ORDER)
        dropped = n_before - len(wide)
        if dropped:
            print(f"[panel C] {disease}/{label}: dropped {dropped} incomplete pair(s) "
                  "(whole-pair removal)", file=sys.stderr)
        test = f4d.paired_wilcoxon(
            wide[EXTRACT_ORDER[1]].to_numpy(dtype=float),
            wide[EXTRACT_ORDER[0]].to_numpy(dtype=float),
            what=f"Panel C bin {label} ({disease})",
            min_n=3,
        )
        rows.append({
            "disease_group": disease, "length_bin": label,
            "n_pairs": test["n"], "wilcoxon_stat": test["statistic"],
            "p_raw": test["p"], "test": test["test"],
            "n_incomplete_pairs_dropped": dropped,
        })
    stats = pd.DataFrame(rows)
    stats["bh_q_within_table"] = f4d.bh_adjust(stats["p_raw"].tolist())
    return stats


# ── plotting (all driven by the real fractions table) ──────────────────────


def build_figure(fractions_df):
    """Render 3-bin × 2-method boxplot figure."""
    df = fractions_df.copy()
    disease_order = [d for d in ["Healthy", "Cancer"] if d in set(df["disease_group"])]
    n_bins = len(LENGTH_BINS)
    fig, axes = plt.subplots(1, n_bins, figsize=(5.2 * n_bins, 6.0), sharey=False)
    if n_bins == 1:
        axes = [axes]

    n_methods = len(EXTRACT_ORDER)
    box_width_spacing = 0.7 / n_methods
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2) * box_width_spacing

    for ax, (label, lo, hi) in zip(axes, LENGTH_BINS):
        sub = df[df["length_bin"] == label]
        rng = sub["fraction"].dropna()
        if rng.empty:
            ax.set_title(f"{label} bp (no data)")
            ax.set_xticks(range(len(disease_order)))
            ax.set_xticklabels(disease_order)
            continue
        y_max = max(rng.max() * 1.18, 0.05)
        ax.set_ylim(0, y_max)

        all_vals, all_colors, positions = [], [], []
        for didx, dg in enumerate(disease_order):
            for midx, em in enumerate(EXTRACT_ORDER):
                vals = sub[(sub["disease_group"] == dg) & (sub["extraction_method"] == em)]["fraction"].dropna().values
                if len(vals) == 0:
                    continue
                pos = didx + offsets[midx]
                positions.append(pos)
                all_vals.append(vals)
                all_colors.append(EXTRACT_COLORS[em])

        bp = ax.boxplot(all_vals, positions=positions, widths=box_width_spacing * 0.9,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", linewidth=1.3),
                        whiskerprops=dict(color="black", linewidth=0.9),
                        capprops=dict(color="black", linewidth=0.9))
        for patch, color in zip(bp["boxes"], all_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        pair_jitter = {}
        for pk in sub["pair_key"].dropna().unique():
            pair_jitter[str(pk)] = np.random.normal(0, box_width_spacing * 0.06)

        pair_coords = {}
        for didx, dg in enumerate(disease_order):
            for midx, em in enumerate(EXTRACT_ORDER):
                em_sub = sub[(sub["disease_group"] == dg) & (sub["extraction_method"] == em)]
                base_pos = didx + offsets[midx]
                for _, row in em_sub.iterrows():
                    if pd.isna(row["fraction"]):
                        continue
                    pk = str(row.get("pair_key", row["display_sample"]))
                    x = base_pos + pair_jitter.get(pk, 0)
                    pair_coords.setdefault(pk, {})[em] = (x, row["fraction"])
                    ax.scatter([x], [row["fraction"]], s=36, alpha=0.6,
                               color=EXTRACT_COLORS[em], zorder=2)

        for pk, methods in pair_coords.items():
            if len(EXTRACT_ORDER) == 2 and all(em in methods for em in EXTRACT_ORDER):
                x1, y1 = methods[EXTRACT_ORDER[0]]
                x2, y2 = methods[EXTRACT_ORDER[1]]
                ax.plot([x1, x2], [y1, y2], color="black", alpha=0.4,
                        linewidth=0.6, zorder=1)

        tick_labels = []
        for dg in disease_order:
            counts = [((sub["disease_group"] == dg) & (sub["extraction_method"] == em)).sum() for em in EXTRACT_ORDER]
            parts = [f"{EXTRACT_LABEL[em].split('(')[0].strip()}\n(n={counts[i]})" for i, em in enumerate(EXTRACT_ORDER)]
            tick_labels.append(f"{dg}\n" + "\n".join(parts))
        ax.set_xticks(range(len(disease_order)))
        ax.set_xticklabels(tick_labels, fontsize=8)
        ax.set_title(f"{label} bp", fontsize=12, fontweight="bold")
        ax.set_ylabel("fraction of fragments" if ax is axes[0] else "")
        ax.grid(axis="y", alpha=0.2)

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=EXTRACT_COLORS[em],
                      markersize=11, label=EXTRACT_LABEL[em]) for em in EXTRACT_ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, 1.02), frameon=True, edgecolor="#CCC")
    n_samples = df["display_sample"].nunique()
    fig.suptitle("Figure 8 — Fragment size boxplots by extraction method\n"
                 f"{n_samples} samples | 3 length bins | fraction of total histogram",
                 fontsize=13, fontweight="bold", y=1.06)
    fig.tight_layout()
    return fig


def build_figure_absolute(fractions_df, stats=None):
    """Absolute fragment count only — paired boxplot, log y-axis, Wilcoxon p."""
    df = fractions_df.copy()
    disease_order = [d for d in ["Healthy", "Cancer"] if d in set(df["disease_group"])]
    df["log10_bin_count"] = np.log10(df["bin_count"].clip(lower=1))
    n_bins = len(LENGTH_BINS)
    fig, axes = plt.subplots(1, n_bins, figsize=(3.8 * n_bins, 4.5), sharey=True)
    if n_bins == 1:
        axes = [axes]
    n_methods = len(EXTRACT_ORDER)
    box_width_spacing = 0.7 / n_methods
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2) * box_width_spacing
    np.random.seed(42)
    for ax, (label, _, _) in zip(axes, LENGTH_BINS):
        sub = df[df["length_bin"] == label]
        if sub.empty:
            ax.set_title(f"{label} bp (no data)")
            continue
        _draw_paired_panel(ax, sub, "log10_bin_count", offsets, box_width_spacing,
                           r"log$_{10}$ fragment count", disease_order,
                           log_y=False, show_pval=True, p_lookup=stats)
        ax.set_title(f"{label} bp", fontsize=11, fontweight="bold")
        tick_labels = []
        for dg in disease_order:
            counts = [((sub["disease_group"] == dg) & (sub["extraction_method"] == em)).sum() for em in EXTRACT_ORDER]
            parts = [f"{EXTRACT_LABEL[em]} (n={counts[i]})" for i, em in enumerate(EXTRACT_ORDER)]
            tick_labels.append(f"{dg}\n" + " · ".join(parts))
        ax.set_xticks(range(len(disease_order)))
        ax.set_xticklabels(tick_labels, fontsize=7)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=EXTRACT_COLORS[em],
                      markersize=9, label=EXTRACT_LABEL[em]) for em in EXTRACT_ORDER]
    n_samples = df["display_sample"].nunique()
    fig.suptitle(f"Fragment size — absolute count ({n_samples} samples, paired, log scale)",
                 fontsize=11, fontweight="bold", y=1.05)
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=8,
               bbox_to_anchor=(0.5, 1.0), frameon=True, edgecolor="#CCC")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    return fig


def _draw_paired_panel(ax, sub, y_col, offsets, box_width_spacing, y_label,
                       disease_order, log_y=False, show_pval=False, p_lookup=None):
    """Draw one panel: paired boxplots + scatter + connecting lines for one y column."""
    all_vals, all_colors, positions = [], [], []
    for didx, dg in enumerate(disease_order):
        for midx, em in enumerate(EXTRACT_ORDER):
            vals = sub[(sub["disease_group"] == dg) & (sub["extraction_method"] == em)][y_col].dropna().values
            if len(vals) == 0:
                continue
            positions.append(didx + offsets[midx])
            all_vals.append(vals)
            all_colors.append(EXTRACT_COLORS[em])
    if not positions:
        return
    bp = ax.boxplot(all_vals, positions=positions, widths=box_width_spacing * 0.9,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", linewidth=1.3),
                    whiskerprops=dict(color="black", linewidth=0.9),
                    capprops=dict(color="black", linewidth=0.9))
    for patch, color in zip(bp["boxes"], all_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    if log_y:
        ax.set_yscale("log")
    pair_jitter = {}
    for pk in sub["pair_key"].dropna().unique():
        pair_jitter[str(pk)] = np.random.normal(0, box_width_spacing * 0.06)
    pair_coords = {}
    for didx, dg in enumerate(disease_order):
        for midx, em in enumerate(EXTRACT_ORDER):
            em_sub = sub[(sub["disease_group"] == dg) & (sub["extraction_method"] == em)]
            base_pos = didx + offsets[midx]
            for _, row in em_sub.iterrows():
                if pd.isna(row[y_col]):
                    continue
                pk = str(row.get("pair_key", row["display_sample"]))
                x = base_pos + pair_jitter.get(pk, 0)
                pair_coords.setdefault(pk, {})[em] = (x, row[y_col])
                ax.scatter([x], [row[y_col]], s=36, alpha=0.7,
                           color=EXTRACT_COLORS[em], edgecolors="none", zorder=2)
    for pk, methods in pair_coords.items():
        if len(EXTRACT_ORDER) == 2 and all(em in methods for em in EXTRACT_ORDER):
            x1, y1 = methods[EXTRACT_ORDER[0]]
            x2, y2 = methods[EXTRACT_ORDER[1]]
            ax.plot([x1, x2], [y1, y2], color="black", alpha=1.0,
                    linewidth=0.8, zorder=1)
    ax.set_ylabel(y_label)
    ax.grid(axis="y", alpha=0.2)
    if show_pval and p_lookup is not None and len(EXTRACT_ORDER) == 2:
        label = str(sub["length_bin"].iloc[0]) if "length_bin" in sub.columns else None
        for didx, dg in enumerate(disease_order):
            hit = p_lookup[
                (p_lookup["disease_group"] == dg) & (p_lookup["length_bin"] == label)
            ] if label is not None else p_lookup.iloc[0:0]
            if hit.empty:
                continue
            p = float(hit["p_raw"].iloc[0])
            paired = (
                sub[sub["disease_group"] == dg]
                .pivot_table(index="pair_key", columns="extraction_method", values=y_col, aggfunc="first")
            )
            if not all(em in paired.columns for em in EXTRACT_ORDER):
                continue
            paired = paired.dropna(subset=EXTRACT_ORDER)
            if len(paired) < 3:
                continue
            values = paired[EXTRACT_ORDER].to_numpy(dtype=float)
            data_min = float(np.nanmin(values))
            data_max = float(np.nanmax(values))
            span = max(data_max - data_min, 0.1)
            bracket_y = data_max + span * 0.08
            cap = span * 0.035
            text_y = bracket_y + span * 0.025
            x1 = didx + offsets[0]
            x2 = didx + offsets[1]
            center = (x1 + x2) / 2
            ax.plot(
                [x1, x1, x2, x2],
                [bracket_y - cap, bracket_y, bracket_y, bracket_y - cap],
                color="black", linewidth=0.9, zorder=5, clip_on=False,
            )
            ax.text(center, text_y, f4d.format_p(p), ha="center", va="bottom",
                    fontsize=10, color="black", clip_on=False)
        ax.margins(y=0.10)


# ── CLI ─────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Panel C: fragment-length bin counts/fractions from Picard histograms"
    )
    ap.add_argument("--audit-tsv", type=Path, default=Path(DEFAULT_AUDIT_TSV),
                    help="strict-queue audit TSV (cohort manifest with included_* columns)")
    ap.add_argument("--queue", type=Path, default=None,
                    help="sample queue TSV (queue.template.tsv layout) as the cohort source")
    ap.add_argument("--picard-base", type=Path, default=Path(DEFAULT_PICARD_BASE))
    ap.add_argument("--include-diseases", default="Healthy,Cancer",
                    help="comma-separated disease_group values to keep (default Healthy,Cancer)")
    ap.add_argument("--exclude-pairs", default="",
                    help="comma-separated pair ids to drop whole pairs")
    ap.add_argument("--pair-alias-tsv", type=Path, default=None,
                    help="TSV mapping alias pair ids to canonical pair ids, "
                         "applied before batch dedup and pair alignment")
    ap.add_argument("--out", type=Path, default=Path("outputs/fragment_size_boxplot"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    include = [s.strip() for s in args.include_diseases.split(",") if s.strip()]

    try:
        f4d.guard_output_dir(args.out, args.overwrite)
        cohort, notes = load_cohort_rows(args.audit_tsv, args.queue)
        cohort, filter_notes = apply_pair_filters(
            cohort,
            alias_map=f4d.load_pair_alias_map(args.pair_alias_tsv),
            exclude_pairs=args.exclude_pairs,
        )
        notes.extend(filter_notes)
        cohort, dedup_notes = dedup_cohort(cohort)
        notes.extend(dedup_notes)
        fractions_df, notes2 = compute_fragment_bins(cohort, args.picard_base, include)
        notes.extend(notes2)
        stats = length_bin_stats(fractions_df)
    except f4d.InputError as exc:
        print(f"[ERROR] Panel C: {exc}", file=sys.stderr)
        return 2

    for note in notes:
        print(f"[panel C] {note}")
    fractions_df.to_csv(args.out / "fig8_fragment_size_fractions.tsv", sep="\t", index=False)
    stats.to_csv(args.out / "fig8_length_bin_stats.tsv", sep="\t", index=False)
    print(f"Saved: {args.out / 'fig8_fragment_size_fractions.tsv'}")

    fig = build_figure(fractions_df)
    fig.savefig(args.out / "fig8_fragment_size_boxplot.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(args.out / "fig8_fragment_size_boxplot.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.out.name}/fig8_fragment_size_boxplot.png/.pdf")

    fig_c = build_figure_absolute(fractions_df, stats=stats)
    fig_c.savefig(args.out / "fig8_fragment_size_absolute.png", dpi=args.dpi, bbox_inches="tight")
    fig_c.savefig(args.out / "fig8_fragment_size_absolute.pdf", bbox_inches="tight")
    plt.close(fig_c)
    print(f"Saved: {args.out.name}/fig8_fragment_size_absolute.png/.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
