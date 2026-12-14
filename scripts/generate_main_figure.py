#!/usr/bin/env python3
"""Generate the composite 6-panel main figure (Panels A-F) from real inputs.

Every panel reuses the SAME loading and computation functions as the
standalone panel scripts — there is no separate data path, no simulation,
and no per-figure recalibration:

  * Panel A  panel_a_pca.compute_panel_a           8-metric standardized QC PCA
  * Panel B  analyze_task3_insert_size_mean_curves  Picard insert-size curves
  * Panel C  fragment_size_boxplot                  binned fragment fractions
  * Panel D  end_mer_corrected_cluster_heatmap      batch-corrected 4-mer heatmap
  * Panel E  panel_e_mer_leading_bases              leading-base normalized 4-mers
  * Panel F  panel_f_epigenomic_enrichment          ln(OR) enrichment per feature

If any panel's real input is missing/malformed/insufficient the whole run
aborts with a non-zero exit BEFORE anything is written (no partial figure).
Each panel's numeric results are written next to the figure as
``panel_<x>_stats.tsv`` (plus per-panel value tables), all produced from the
same computed objects that were plotted.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
import pathconfig as _pc
import figure4_data as f4d

import panel_a_pca
import analyze_task3_insert_size_mean_curves as panel_b
import fragment_size_boxplot as panel_c
import end_mer_corrected_cluster_heatmap as panel_d
import panel_e_mer_leading_bases as panel_e
import panel_f_epigenomic_enrichment as panel_f

PANEL_LETTERS = ["A", "B", "C", "D", "E", "F"]


# ── per-panel compute wrappers (shared with the standalone scripts) ─────────

def _compute_a(args):
    return panel_a_pca.compute_panel_a(
        args.qc_tsv, disease=args.disease, min_pairs=5,
        apply_inclusion=not args.no_inclusion_filter,
    )


def _compute_b(args):
    cohort_mode = args.panel_b_queue is not None or args.panel_b_audit_tsv is not None
    samples, notes = panel_b.load_cohort_samples(
        args.pb_qc_dir,
        queue_tsv=args.panel_b_queue,
        audit_tsv=args.panel_b_audit_tsv,
        picard_base=args.picard_base if args.panel_b_audit_tsv is not None else None,
        disease=args.disease if cohort_mode else None,
        max_insert_size=args.max_insert_size,
    )
    for note in notes:
        print(f"[main figure] panel B: {note}")
    table = panel_b.build_task3_curve_table(
        samples, args.max_insert_size, args.min_insert_size
    )
    if table.empty:
        raise f4d.InputError("Panel B: no insert-size curve rows were generated")
    summary_cols = ["sample", "sample_id"]
    if "pair_id" in table.columns:
        summary_cols.append("pair_id")
    summary = table[summary_cols + ["group", "mean_insert_size"]].drop_duplicates()
    summary = summary[summary["group"].isin(["Single", "Co-extraction"])].copy()
    paired, _ = panel_b._prepare_paired_mean_wide(summary)
    test = f4d.paired_wilcoxon(
        paired["Co-extraction"].to_numpy(dtype=float),
        paired["Single"].to_numpy(dtype=float),
        what="Panel B mean insert size",
        min_n=3,
    )
    stats = pd.DataFrame([{
        "comparison": "mean_insert_size Co-extraction vs Single",
        "n_pairs": test["n"], "wilcoxon_stat": test["statistic"],
        "p_raw": test["p"], "test": test["test"],
        "mean_cfDNA": float(paired["Single"].mean()),
        "mean_CoDNA": float(paired["Co-extraction"].mean()),
    }])
    return {"table": table, "samples": samples, "paired": paired,
            "stats": stats, "test": test}


def _compute_c(args):
    include = [s.strip() for s in args.include_diseases.split(",") if s.strip()]
    cohort, notes = panel_c.load_cohort_rows(args.audit_tsv, args.queue)
    cohort, dedup_notes = panel_c.dedup_cohort(cohort)
    fractions_df, notes2 = panel_c.compute_fragment_bins(cohort, args.picard_base, include)
    stats = panel_c.length_bin_stats(fractions_df)
    for note in notes + dedup_notes + notes2:
        print(f"[main figure] panel C: {note}")
    return {"fractions": fractions_df, "stats": stats}


def _compute_d(args):
    exclude = {s.strip() for s in args.exclude_samples.split(",") if s.strip()}
    diff_table = args.diff_table
    if diff_table is None:
        default_diff = Path(panel_d.DEFAULT_DIFF)
        diff_table = default_diff if default_diff.is_file() else None
    return panel_d.compute_cluster(
        args.value_matrix, args.pairs, diff_table,
        top_n=args.top_n, exclude_samples=exclude,
        disease=args.panel_d_disease, arm_order=args.panel_d_arm_order,
    )


def _compute_e(args):
    return panel_e.compute_panel_e(args.endmer_dir, args.endmer_queue, min_pairs=3)


def _compute_f(args):
    return panel_f.compute_panel_f(
        args.frag_input, source=args.frag_source, features=None,
        length_bin=args.length_bin, gc_definition=args.gc_definition,
        local_gc_control=args.local_gc_control, disease=args.disease,
        min_pairs=3,
    )


# ── composite drawing ────────────────────────────────────────────────────────

BIN_LABELS = [b[0] for b in f4d.LENGTH_BINS]


def _draw_panel_b(ax, data) -> None:
    table = data["table"]
    plot_max = min(450, int(table["insert_size"].max()))
    plot_min = max(20, int(table["insert_size"].min()))
    sub = table[(table["insert_size"] >= plot_min) & (table["insert_size"] <= plot_max)]
    colors = {"Single": "#524682", "Co-extraction": "#BD507D", "Exosome": "#E9C46A"}
    for group, color in colors.items():
        g = sub[sub["group"] == group]
        if g.empty:
            continue
        curve = g.groupby("insert_size")["fraction"].mean()
        ax.plot(curve.index, curve.values * 100.0, color=color, linewidth=1.6,
                label={"Single": "cfDNA", "Co-extraction": "CoDNA"}.get(group, group))
    ax.set_xlabel("Insert size (bp)")
    ax.set_ylabel("Fraction of fragments (%)")
    ax.set_xlim(plot_min, plot_max)
    ax.legend(fontsize=9, frameon=False)
    ax.grid(alpha=0.2)
    test = data["test"]
    ax.set_title(
        f"Mean insert size paired {f4d.format_p(test['p'])} (n={test['n']})",
        fontsize=10,
    )


def _draw_panel_c(ax, data, disease_order) -> None:
    fractions = data["fractions"]
    stats = data["stats"]
    n_dis = len(disease_order)
    disease_shades = {"Healthy": 0.45, "Post-op": 0.6, "Cancer": 0.8}
    for bidx, label in enumerate(BIN_LABELS):
        sub = fractions[fractions["length_bin"] == label]
        offsets = np.linspace(-0.32, 0.32, n_dis * 2)
        pos_i = 0
        for disease in disease_order:
            for midx, em in enumerate(panel_c.EXTRACT_ORDER):
                vals = sub[(sub["disease_group"] == disease)
                           & (sub["extraction_method"] == em)]["fraction"].dropna().values
                if len(vals) == 0:
                    continue
                pos = bidx + offsets[pos_i]
                pos_i += 1
                color = panel_c.EXTRACT_COLORS[em]
                bp = ax.boxplot(
                    [vals], positions=[pos], widths=0.12, patch_artist=True,
                    showfliers=False,
                    medianprops=dict(color="black", linewidth=1.2),
                    whiskerprops=dict(color="black", linewidth=0.8),
                    capprops=dict(color="black", linewidth=0.8),
                )
                bp["boxes"][0].set_facecolor(color)
                bp["boxes"][0].set_alpha(disease_shades.get(disease, 0.6))
                rng = np.random.default_rng(bidx * 10 + pos_i)
                ax.scatter(np.full(len(vals), pos) + rng.uniform(-0.03, 0.03, len(vals)),
                           vals, s=10, color=color, alpha=0.55, edgecolors="none",
                           zorder=3)
        # p brackets per disease group under this bin
        for disease in disease_order:
            hit = stats[(stats["disease_group"] == disease) & (stats["length_bin"] == label)]
            if hit.empty:
                continue
            p = float(hit["p_raw"].iloc[0])
            dsub = sub[sub["disease_group"] == disease]
            vals = dsub["fraction"].dropna().values
            if len(vals) == 0:
                continue
            span = float(vals.max() - vals.min()) or 0.05
            y_top = float(vals.max())
            ax.text(bidx, y_top + 0.06 * span + 0.01, f"{disease[:1]}: {f4d.format_p(p)}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(BIN_LABELS)))
    ax.set_xticklabels([f"{lo}-{hi - 1} bp" for (label, lo, hi) in f4d.LENGTH_BINS])
    ax.set_ylabel("Fragment fraction")
    ax.grid(axis="y", alpha=0.2)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=panel_c.EXTRACT_COLORS[em], alpha=0.7)
               for em in panel_c.EXTRACT_ORDER]
    ax.legend(handles, ["cfDNA", "CoDNA"], fontsize=9, frameon=False, loc="upper right")


def _draw_panel_d(ax, ann_ax, data, arm_order: str = "co-first") -> None:
    """Motif x sample heatmap with a two-row annotation strip above.

    Rows are differential motifs (dendrogram order from compute_cluster),
    columns are samples in strict metadata order with one blank separator
    column per layout block (``cfdna-first``: between the two arms of a
    disease).  The annotation strip carries extraction (row 0) and, for a
    single-disease view, the cohort queue (row 1); a multi-disease view shows
    disease in row 1 instead.  Strip columns align 1:1 with heatmap columns.
    """
    metadata = data["metadata"]
    if "z" in data:  # standardized + leaf-ordered by compute_cluster
        z = data["z"]
        if not z.columns.equals(pd.Index(metadata.index.astype(str))):
            raise f4d.InputError("Panel D: z-score columns and metadata order disagree")
    else:  # legacy dict without precomputed z: same math as compute_cluster
        row_data = data["selected"].astype(float).T
        z = row_data.sub(row_data.mean(axis=1), axis=0).div(
            row_data.std(axis=1).replace(0, 1), axis=0
        )
        if "row_linkage" in data and data["row_linkage"] is not None:
            z = z.iloc[panel_d.leaves_list(data["row_linkage"])]
    if not np.isfinite(z.to_numpy(dtype=float)).all():
        raise f4d.InputError("Panel D: non-finite z-scores after standardization")

    boundaries = panel_d.column_boundaries(metadata, arm_order)
    z_plot = panel_d.insert_separators(z, boundaries, axis=1, fill=np.nan)
    masked = np.ma.masked_invalid(z_plot.to_numpy(dtype=float))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#FFFFFF")
    ax.imshow(masked, aspect="auto", interpolation="nearest",
              cmap=cmap, vmin=-2.5, vmax=2.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f"{z.shape[1]} samples")
    ax.set_ylabel(f"{z.shape[0]} differential 4-mers")

    single_disease = metadata["disease"].nunique() == 1
    track_row0 = metadata["extraction"].map(panel_d.EXTRACTION_MAP) \
        .map(panel_d.EXTRACTION_COLORS)
    if single_disease:
        track_row1 = metadata["pair_set"].map(panel_d.PAIR_SET_MAP) \
            .map(panel_d.PAIR_SET_COLORS).fillna("#999999")
        row1_label = "Cohort"
    else:
        track_row1 = metadata["disease"].map(panel_d.DISEASE_COLORS)
        row1_label = "Disease"
    rgb0 = np.array([mcolors.to_rgb(c) for c in track_row0])
    rgb1 = np.array([mcolors.to_rgb(c) for c in track_row1])
    ann = np.stack([rgb0, rgb1], axis=0)  # (2, n_samples, 3)
    ann_plot = panel_d.insert_separators(
        pd.DataFrame(ann.transpose(1, 0, 2).reshape(len(metadata), -1),
                     index=metadata.index),
        boundaries, axis=0,
        fill=1.0,  # RGB white; a string fill would break the float cast below
    ).to_numpy(dtype=float).reshape(-1, 2, 3).transpose(1, 0, 2)
    ann_ax.imshow(ann_plot, aspect="auto", interpolation="nearest")
    ann_ax.set_yticks([0, 1])
    ann_ax.set_yticklabels(["Type", row1_label], fontsize=6)
    ann_ax.set_xticks([])
    for spine in ann_ax.spines.values():
        spine.set_visible(False)
    if ann_plot.shape[1] != masked.shape[1]:
        raise f4d.InputError("Panel D: annotation strip and heatmap columns disagree")


def build_figure(results: dict, args) -> plt.Figure:
    fig = plt.figure(figsize=(16, 19))
    outer = gridspec.GridSpec(3, 2, figure=fig, hspace=0.28, wspace=0.22)

    # A — QC PCA
    ax_a = fig.add_subplot(outer[0, 0])
    panel_a_pca.draw_panel_a(ax_a, results["A"])
    ax_a.set_title("Cohort QC PCA (8 standardized metrics)", fontsize=11, fontweight="bold")

    # B — insert-size curves
    ax_b = fig.add_subplot(outer[0, 1])
    _draw_panel_b(ax_b, results["B"])
    ax_b.set_title("Insert size distribution", fontsize=11, fontweight="bold")

    # C — binned fragment fractions
    ax_c = fig.add_subplot(outer[1, 0])
    diseases = [d for d in ["Healthy", "Post-op", "Cancer"]
                if d in set(results["C"]["fractions"]["disease_group"])]
    _draw_panel_c(ax_c, results["C"], diseases)
    ax_c.set_title("Fragment size fractions per bin", fontsize=11, fontweight="bold")

    # D — end-mer heatmap (top annotation strip + heatmap)
    inner_d = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1, 1], height_ratios=[0.07, 1.0], hspace=0.02)
    ann_ax = fig.add_subplot(inner_d[0, 0])
    ax_d = fig.add_subplot(inner_d[1, 0])
    _draw_panel_d(ax_d, ann_ax, results["D"], arm_order=args.panel_d_arm_order)
    ax_d.set_title(
        f"Batch-corrected 5' 4-mer clustering "
        f"({results['D']['n_samples']} samples)", fontsize=11, fontweight="bold")

    # E — leading bases (2x2)
    inner_e = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[2, 0],
                                               hspace=0.35, wspace=0.25)
    axes_e = np.array([[fig.add_subplot(inner_e[r, c]) for c in range(2)]
                       for r in range(2)])
    panel_e.draw_panel_e(axes_e, results["E"])

    # F — ln(OR) enrichment (1x4)
    inner_f = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[2, 1], wspace=0.35)
    axes_f = [fig.add_subplot(inner_f[0, i]) for i in range(4)]
    panel_f.draw_panel_f(axes_f, results["F"])

    letters = {"A": ax_a, "B": ax_b, "C": ax_c, "D": ax_d,
               "E": axes_e[0, 0], "F": axes_f[0]}
    for letter, ax in letters.items():
        fig.text(ax.get_position().x0 - 0.012, ax.get_position().y1 + 0.012,
                 letter, fontsize=16, fontweight="bold", ha="right", va="bottom")
    return fig


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Composite 6-panel main figure from real inputs (no simulation)"
    )
    # Panel A
    ap.add_argument("--qc-tsv", type=Path,
                    default=Path(_pc.get("qc_strict_queue", "data/qc_cohort_strict_queue.tsv")))
    ap.add_argument("--no-inclusion-filter", action="store_true",
                    help="skip included_* column filtering (requires the columns to be absent)")
    # Panel B
    ap.add_argument("--pb-qc-dir", type=Path,
                    default=Path(_pc.get("pb_qc_dir", "data/pb_qc")))
    ap.add_argument("--panel-b-queue", type=Path, default=None,
                    help="Panel B cohort: sample queue TSV (sample_id/pair_id/"
                         "extraction_method, optional insert_size_txt); histograms "
                         "default to <pb-qc-dir>/<sample_id>/insert_size.txt")
    ap.add_argument("--panel-b-audit-tsv", type=Path, default=None,
                    help="Panel B cohort: audit TSV (included flag + source_sample/"
                         "pair_key/extraction_method/source_batch); histograms resolve "
                         "under --picard-base; needs --picard-base")
    ap.add_argument("--max-insert-size", type=int, default=1000)
    ap.add_argument("--min-insert-size", type=int, default=0)
    # Panel C
    ap.add_argument("--audit-tsv", type=Path,
                    default=Path(_pc.get("audit_tsv", "outputs/qc_raincloud_sample_cohort_queue_full_audit.tsv")))
    ap.add_argument("--queue", type=Path, default=None,
                    help="sample queue TSV as the Panel C cohort source")
    ap.add_argument("--picard-base", type=Path,
                    default=Path(_pc.get("picard_base", "data/picard")))
    ap.add_argument("--include-diseases", default="Healthy,Cancer")
    # Panel D
    ap.add_argument("--value-matrix", type=Path, default=Path(panel_d.DEFAULT_VALUE_MATRIX))
    ap.add_argument("--pairs", type=Path, default=Path(panel_d.DEFAULT_PAIRS))
    ap.add_argument("--diff-table", type=Path, default=None,
                    help="Panel D differential motif table; when omitted the configured "
                         "default is used if it exists, otherwise motifs are ranked by "
                         "variance (an explicitly passed path must exist)")
    ap.add_argument("--top-n", type=int, default=128)
    ap.add_argument("--exclude-samples", default="",
                    help="comma-separated pair ids to exclude from Panel D (explicit only)")
    ap.add_argument("--panel-d-disease", default="",
                    help="comma-separated disease labels for the Panel D heatmap columns "
                         "(empty = all diseases; standardization and the row dendrogram "
                         "still come from the complete matrix)")
    ap.add_argument("--panel-d-arm-order", choices=list(panel_d.ARM_ORDERS),
                    default="co-first",
                    help="Panel D extraction layout: co-first keeps Co-extraction | Single; "
                         "cfdna-first puts Single/cfDNA on the left and Co-extraction on "
                         "the right, separated by a blank column")
    # Panel E
    ap.add_argument("--endmer-dir", type=Path, default=Path(panel_e.DEFAULT_DIR))
    ap.add_argument("--endmer-queue", type=Path, default=None)
    # Panel F
    ap.add_argument("--frag-input", type=Path, default=Path(panel_f.DEFAULT_INPUT))
    ap.add_argument("--frag-source", choices=["summary", "paired-delta"], default="summary")
    ap.add_argument("--length-bin", default="mono_151_220")
    ap.add_argument("--gc-definition", default="q90")
    ap.add_argument("--local-gc-control", default="flank_500bp")
    # shared / output
    ap.add_argument("--disease", default="Cancer",
                    help="disease layer for Panels A and F (default Cancer)")
    ap.add_argument("--out", type=Path, default=Path("outputs/main_figure"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dpi", type=int, default=300)
    return ap.parse_args(argv)


COMPUTE = {"A": _compute_a, "B": _compute_b, "C": _compute_c,
           "D": _compute_d, "E": _compute_e, "F": _compute_f}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results: dict[str, dict] = {}
    try:
        f4d.guard_output_dir(args.out, args.overwrite)
        for letter in PANEL_LETTERS:
            try:
                results[letter] = COMPUTE[letter](args)
            except f4d.InputError as exc:
                raise f4d.InputError(f"panel {letter}: {exc}") from exc
    except f4d.InputError as exc:
        print(f"[ERROR] main figure: {exc}", file=sys.stderr)
        print("[ERROR] main figure: aborting before writing any output "
              "(no partial figure is produced)", file=sys.stderr)
        return 2

    # Build the figure first: a drawing failure must not leave partial files.
    try:
        fig = build_figure(results, args)
    except f4d.InputError as exc:
        print(f"[ERROR] main figure: {exc}", file=sys.stderr)
        return 2

    # Persist every panel's numeric results from the SAME computed objects.
    f4d.save_table(results["A"]["scores"], args.out / "panel_a_scores.tsv")
    f4d.save_table(results["A"]["loadings"], args.out / "panel_a_loadings.tsv", index=True)
    f4d.save_table(results["A"]["stats"], args.out / "panel_a_stats.tsv")
    f4d.save_table(results["B"]["stats"], args.out / "panel_b_stats.tsv")
    results["B"]["table"].to_csv(args.out / "panel_b_curve_table.tsv", sep="\t", index=False)
    f4d.save_table(results["C"]["stats"], args.out / "panel_c_stats.tsv")
    results["C"]["fractions"].to_csv(args.out / "panel_c_fractions.tsv", sep="\t", index=False)
    d_stats = pd.DataFrame([{
        "n_samples": results["D"]["n_samples"],
        "n_mers": len(results["D"]["mers"]),
        "disease_counts": ";".join(
            f"{k}={v}" for k, v in results["D"]["metadata"]["disease"].value_counts().items()),
        "extraction_counts": ";".join(
            f"{k}={v}" for k, v in results["D"]["metadata"]["extraction"].value_counts().items()),
    }])
    f4d.save_table(d_stats, args.out / "panel_d_stats.tsv")
    f4d.save_table(results["E"]["stats"], args.out / "panel_e_stats.tsv")
    f4d.save_table(results["F"]["stats"], args.out / "panel_f_stats.tsv")
    for note in results["A"]["notes"] + results["E"]["notes"] + results["F"]["notes"]:
        print(f"[main figure] {note}")

    fig.savefig(args.out / "figure_1_composite.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(args.out / "figure_1_composite.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] main figure -> {args.out / 'figure_1_composite.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
