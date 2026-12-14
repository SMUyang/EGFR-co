#!/usr/bin/env python3
"""Cluster corrected end-mer values using differential 4-mers.

Primary input is the paired non-differential value matrix produced by
`scripts/end_mer_latest_paired_analysis.py`. Batch effect is removed by
mean-centering each pair-set per motif while preserving within-method and
within-disease differences.

Real-input contract: sample disease/pair-set annotations come exclusively
from the correct-pairs table; pair ids missing from that table are an error
(never guessed from id prefixes), and sample exclusions must be passed
explicitly via ``--exclude-samples`` (no hardcoded exclusion list).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import re
from scipy.cluster.hierarchy import leaves_list, linkage

DISEASE_ORDER = ["Healthy", "Post-op", "Cancer"]
EXTRACTION_ORDER = ["Co-extraction", "Single"]
DISEASE_COLORS = {"Healthy": "#2A9D8F", "Post-op": "#E9C46A", "Cancer": "#E76F51"}
EXTRACTION_COLORS = {"cfDNA": "#524682", "CoDNA": "#BD507D"}
PAIR_SET_COLORS = {"Retrospective cohort": "#8ECAE6", "Prospective cohort": "#264653"}
PAIR_SET_MAP = {
    "first_FQ_within_dir": "Retrospective cohort",
    "raw03_vs_stage1_b2": "Prospective cohort",
    "first_FQ": "Retrospective cohort",
    "raw03": "Prospective cohort",
}
EXTRACTION_MAP = {
    "Single": "cfDNA",
    "single": "cfDNA",
    "cf": "cfDNA",
    "cfDNA": "cfDNA",
    "Co-extraction": "CoDNA",
    "co": "CoDNA",
    "CoDNA": "CoDNA",
}

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pathconfig as _pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure4_data as f4d

DEFAULT_VALUE_MATRIX = _pc.get("value_matrix", "outputs/end_mer_latest_paired_analysis/latest_paired_ordered_value_matrix_normalized_5prime.tsv")
DEFAULT_PAIRS = _pc.get("endmer_pairs", "outputs/end_mer_latest_paired_analysis/latest_end_mer_correct_pairs.tsv")
DEFAULT_DIFF = _pc.get("endmer_diff", "outputs/end_mer_group_analysis/end_mer_paired_differential_normalized_5prime.tsv")
DEFAULT_OUT_DIR = _pc.get("cluster_out_dir", "outputs/end_mer_latest_paired_analysis")


def batch_correct_by_pair_set(matrix: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    corrected = matrix.copy().astype(float)
    global_mean = matrix.mean(axis=0)
    for pair_set in metadata["pair_set"].dropna().unique():
        rows = metadata.index[metadata["pair_set"] == pair_set]
        batch_mean = matrix.loc[rows].mean(axis=0)
        corrected.loc[rows] = matrix.loc[rows] + (global_mean - batch_mean)
    return corrected


def select_differential_mers(matrix: pd.DataFrame, diff_table: pd.DataFrame | None, top_n: int) -> list[str]:
    if diff_table is not None and "mer" in diff_table.columns:
        score_col = None
        for candidate in ["pvalue_ttest", "pvalue", "pvalue_wilcoxon"]:
            if candidate in diff_table.columns:
                score_col = candidate
                break
        available = diff_table[diff_table["mer"].isin(matrix.columns)].copy()
        if not available.empty:
            if score_col is not None:
                available = available.sort_values(score_col, ascending=True)
            elif "neglog10p" in available.columns:
                available = available.sort_values("neglog10p", ascending=False)
            return available["mer"].drop_duplicates().head(top_n).tolist()
    cv = matrix.std(axis=0) / (matrix.mean(axis=0).abs() + 1e-12)
    # Variance fallback is only reachable when NO differential table was passed.
    return cv.sort_values(ascending=False).head(top_n).index.tolist()


def disease_from_pair_id(pair_id: str) -> str | None:
    """Deprecated guessing helper — kept only to fail loudly if called."""
    raise f4d.InputError(
        f"disease for pair {pair_id!r} must come from the correct-pairs table, "
        "not from the pair-id prefix"
    )


def sample_metadata(value_matrix: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Annotate matrix rows from the pairs table only — no prefix guessing."""
    for col in ("pair_set", "pair_id", "disease"):
        if col not in pairs.columns:
            raise f4d.InputError(f"correct-pairs table is missing column '{col}'")
    dup = pairs["pair_id"].duplicated(keep=False)
    conflicting = (
        pairs.loc[dup].groupby("pair_id")[["pair_set", "disease"]].nunique()
    )
    if (conflicting > 1).any().any():
        bad = conflicting[(conflicting > 1).any(axis=1)].index.tolist()[:10]
        raise f4d.InputError(
            f"correct-pairs table has inconsistent pair_set/disease for pair ids {bad}"
        )
    pair_meta = pairs[["pair_set", "pair_id", "disease"]].drop_duplicates("pair_id").set_index("pair_id")
    rows = []
    missing_meta: list[str] = []
    for sample in value_matrix.index:
        pair_id, extraction = str(sample).split("|", 1)
        if pair_id not in pair_meta.index:
            missing_meta.append(pair_id)
            continue
        rows.append({"sample": sample, "pair_id": pair_id, "extraction": extraction,
                     "disease": pair_meta.loc[pair_id, "disease"],
                     "pair_set": pair_meta.loc[pair_id, "pair_set"]})
    if missing_meta:
        raise f4d.InputError(
            f"value-matrix pair ids absent from the correct-pairs table "
            f"(disease/pair_set cannot be guessed): {sorted(set(missing_meta))[:10]}"
        )
    meta = pd.DataFrame(rows).set_index("sample")
    unknown_sets = sorted(set(meta["pair_set"].astype(str)) - set(PAIR_SET_MAP))
    if unknown_sets:
        raise f4d.InputError(
            f"correct-pairs table carries unknown pair_set values {unknown_sets}; "
            f"known pair sets: {sorted(PAIR_SET_MAP)}"
        )
    unknown_disease = sorted(set(meta["disease"].astype(str)) - set(DISEASE_ORDER))
    if unknown_disease:
        raise f4d.InputError(
            f"correct-pairs table carries unknown disease values {unknown_disease}; "
            f"known: {DISEASE_ORDER}"
        )
    return meta


DIFF_SCORE_COLUMNS = ["pvalue_ttest", "pvalue", "pvalue_wilcoxon", "neglog10p"]


def load_inputs(value_matrix_path: Path, pairs_path: Path, diff_path: Path | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    f4d.require_file(value_matrix_path, "Panel D value matrix")
    f4d.require_file(pairs_path, "Panel D correct-pairs table")
    matrix = pd.read_csv(value_matrix_path, sep="\t", index_col=0)
    pairs = pd.read_csv(pairs_path, sep="\t", dtype=str)
    diff: pd.DataFrame | None = None
    if diff_path is not None:
        # An explicitly passed diff table must exist and carry the expected
        # columns — never silently fall back to variance ranking.
        f4d.require_file(diff_path, "Panel D differential motif table")
        diff = pd.read_csv(diff_path, sep="\t")
        if "mer" not in diff.columns:
            raise f4d.InputError(
                f"Panel D differential table {diff_path} has no 'mer' column; "
                f"available columns: {sorted(diff.columns)[:12]}"
            )
        if not any(c in diff.columns for c in DIFF_SCORE_COLUMNS):
            raise f4d.InputError(
                f"Panel D differential table {diff_path} has none of the recognized "
                f"score columns {DIFF_SCORE_COLUMNS}"
            )
    return matrix, pairs, diff



def _pair_sort_key(pair_id: str) -> tuple[str, int, str]:
    text = str(pair_id)
    match = re.fullmatch(r"([A-Za-z]+)?(\d+)(?:\.0)?", text)
    if match:
        return (match.group(1) or "", int(match.group(2)), text)
    return (text, 10**9, text)


def order_samples_by_method_disease(
    matrix: pd.DataFrame,
    metadata: pd.DataFrame,
    exclude_samples: set[str] | None = None,
    arm_order: str = "co-first",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Order samples by (disease, extraction); exclusions are caller-supplied only.

    ``arm_order`` fixes the extraction order inside every disease block:
    ``co-first`` (default, historical layout) puts Co-extraction on the left,
    ``cfdna-first`` puts Single/cfDNA on the left and Co-extraction on the right.
    """
    if arm_order not in ("co-first", "cfdna-first"):
        raise f4d.InputError(f"unknown arm_order {arm_order!r}; expected co-first or cfdna-first")
    extraction_order = (
        EXTRACTION_ORDER if arm_order == "co-first" else list(reversed(EXTRACTION_ORDER))
    )
    excluded = set(exclude_samples or set())
    ordered_samples: list[str] = []
    for disease in DISEASE_ORDER:
        for extraction in extraction_order:
            sub = metadata[
                (metadata["extraction"] == extraction)
                & (metadata["disease"] == disease)
            ].copy()
            if excluded:
                sub = sub[~sub.index.astype(str).str.split("|").str[0].isin(excluded)]
            ordered_samples.extend(sorted(sub.index.astype(str), key=lambda sample: _pair_sort_key(str(metadata.loc[sample, "pair_id"]))))
    if not ordered_samples:
        raise f4d.InputError(
            "no samples left to order (empty disease/extraction cross-classes)"
        )
    return matrix.loc[ordered_samples], metadata.loc[ordered_samples]


def motif_zscores(selected: pd.DataFrame) -> pd.DataFrame:
    """Z-score every motif (row) across samples (columns).

    ``selected`` is samples x motifs; the returned frame is motifs x samples with
    each motif centred/scaled over the samples it is displayed with.
    """
    row_data = selected.T.astype(float)
    return row_data.sub(row_data.mean(axis=1), axis=0).div(row_data.std(axis=1).replace(0, 1), axis=0)


ARM_ORDERS = ("co-first", "cfdna-first")
NORM_SCOPES = ("all", "filtered")
SEPARATOR_FILL = "#FFFFFF"


def column_boundaries(metadata: pd.DataFrame, arm_order: str = "co-first") -> list[int]:
    """Sample positions *after which* a blank separator column is inserted.

    ``co-first`` (historical layout) separates disease blocks only.
    ``cfdna-first`` separates every (disease, extraction) block, so in a
    single-disease view Single/cfDNA sits on the left and Co-extraction/CoDNA
    on the right with one blank column between the two arms.
    """
    if arm_order not in ARM_ORDERS:
        raise f4d.InputError(f"unknown arm_order {arm_order!r}; expected one of {ARM_ORDERS}")
    if arm_order == "cfdna-first":
        keys = (
            metadata["disease"].astype(str) + "|" + metadata["extraction"].astype(str)
        ).tolist()
    else:
        keys = metadata["disease"].astype(str).tolist()
    return [d for d in range(1, len(keys)) if keys[d] != keys[d - 1]]


def insert_separators(
    frame: pd.DataFrame,
    boundaries: list[int],
    *,
    axis: int,
    fill,
) -> pd.DataFrame:
    """Insert one blank row (``axis=0``) or column (``axis=1``) per boundary.

    The sample axis must already be in display order; boundaries are positions
    along that axis as returned by :func:`column_boundaries`.
    """
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    length = frame.shape[axis]
    parts: list[pd.DataFrame] = []
    start = 0
    edges = list(boundaries) + [length]
    for idx, end in enumerate(edges):
        block = frame.iloc[:, start:end] if axis == 1 else frame.iloc[start:end, :]
        parts.append(block)
        if idx < len(boundaries):
            name = f"__separator_{idx + 1}__"
            if axis == 1:
                parts.append(
                    pd.DataFrame(
                        np.full((frame.shape[0], 1), fill), index=frame.index, columns=[name]
                    )
                )
            else:
                parts.append(
                    pd.DataFrame(
                        np.full((1, frame.shape[1]), fill), index=[name], columns=frame.columns
                    )
                )
        start = end
    return pd.concat(parts, axis=axis, join="inner")


def sample_annotation_colors(metadata: pd.DataFrame) -> pd.DataFrame:
    """Per-sample colours (rows = samples) for the three annotation tracks."""
    mapped_extraction = metadata["extraction"].map(EXTRACTION_MAP).fillna(metadata["extraction"])
    mapped_pair_set = metadata["pair_set"].map(PAIR_SET_MAP).fillna(metadata["pair_set"])
    return pd.DataFrame(
        {
            "Disease": metadata["disease"].map(DISEASE_COLORS),
            "Type": mapped_extraction.map(EXTRACTION_COLORS),
            "Pair set": mapped_pair_set.map(PAIR_SET_COLORS).fillna("#999999"),
        },
        index=metadata.index,
    )


def plot_clustered_heatmap(
    matrix: pd.DataFrame,
    metadata: pd.DataFrame,
    out_path: Path,
    *,
    z: pd.DataFrame | None = None,
    row_linkage=None,
    arm_order: str = "co-first",
) -> None:
    """Draw the clustered heatmap.

    ``z`` (motifs x samples) and ``row_linkage`` are supplied by
    :func:`compute_cluster`; when ``z`` is omitted the motif Z-scores are
    computed from the displayed samples only.  Sample columns stay in metadata
    order; only motif rows follow the dendrogram.
    """
    import seaborn as sns

    if matrix.index.has_duplicates:
        duplicates = matrix.index[matrix.index.duplicated()].unique().tolist()
        raise ValueError(f"Duplicate sample rows before plotting: {duplicates[:10]}")
    if metadata.index.has_duplicates:
        duplicates = metadata.index[metadata.index.duplicated()].unique().tolist()
        raise ValueError(f"Duplicate metadata rows before plotting: {duplicates[:10]}")
    if not matrix.index.equals(metadata.index):
        raise ValueError("Matrix and metadata sample order are not aligned before plotting")

    if z is None:
        z = motif_zscores(matrix)
    if not matrix.index.equals(z.columns):
        raise ValueError("Matrix and z-score sample order are not aligned before plotting")
    if set(z.index) != set(matrix.columns):
        raise ValueError("z-score rows do not match the selected motifs")
    if row_linkage is not None:
        # Linkage leaf indices refer to the motif order the tree was built on
        # (matrix.columns); the dendrogram then re-applies the leaf order.
        z = z.loc[matrix.columns.tolist()]

    # One blank column after each block.  The inserted columns are constant
    # zeros (no row-distance contribution when clustering) and masked so they
    # render as white gaps; the colour tracks get a matching white entry, so
    # annotation and heatmap columns stay aligned one-to-one.
    boundaries = column_boundaries(metadata, arm_order)
    z_with_gaps = insert_separators(z, boundaries, axis=1, fill=0.0)
    mask_with_gaps = pd.DataFrame(False, index=z.index, columns=z.columns)
    mask_with_gaps = insert_separators(mask_with_gaps, boundaries, axis=1, fill=True)
    col_colors = insert_separators(
        sample_annotation_colors(metadata), boundaries, axis=0, fill=SEPARATOR_FILL
    )
    if not (col_colors.index.equals(z_with_gaps.columns)
            and mask_with_gaps.columns.equals(z_with_gaps.columns)):
        raise ValueError("heatmap / annotation columns are not aligned")

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#FFFFFF")
    grid = sns.clustermap(
        z_with_gaps,
        mask=mask_with_gaps,
        method="average",
        metric="euclidean",
        cmap=cmap,
        center=0,
        vmin=-2.5,
        vmax=2.5,
        figsize=(max(18, z_with_gaps.shape[1] * 0.16), max(10, z_with_gaps.shape[0] * 0.07)),
        row_cluster=z.shape[0] > 1,
        row_linkage=row_linkage,
        col_cluster=False,
        col_colors=col_colors,
        xticklabels=False,
        yticklabels=True,
        cbar_kws={"label": "Z-score after pair-set correction"},
        dendrogram_ratio=0.08,
        colors_ratio=0.035,
    )
    grid.ax_heatmap.set_xlabel("Sample")
    grid.ax_heatmap.set_ylabel("Differential 5' end 4-mer")
    grid.ax_heatmap.set_yticklabels(grid.ax_heatmap.get_yticklabels(), rotation=0, fontsize=5)
    handles = []
    for title, colors in [("Disease", DISEASE_COLORS), ("Type", EXTRACTION_COLORS), ("Pair set", PAIR_SET_COLORS)]:
        handles.append(mpatches.Patch(color="white", label=title))
        handles.extend(mpatches.Patch(color=color, label=f"  {label}") for label, color in colors.items())
    grid.ax_heatmap.legend(handles=handles, bbox_to_anchor=(1.02, 1.05), loc="upper left", frameon=False, fontsize=8)
    grid.fig.suptitle(f"Batch-corrected end-mer clustered heatmap — {matrix.shape[0]} samples, {matrix.shape[1]} differential motifs", y=1.02)
    grid.savefig(out_path, dpi=220, bbox_inches="tight")
    grid.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close("all")


def cohort_sample_mask(
    metadata: pd.DataFrame,
    disease: str = "",
    queue_tsv: Path | str | None = None,
) -> pd.Series:
    """Boolean mask of samples allowed by the optional cohort filters.

    ``disease`` is a comma-separated list of disease labels (empty = all) and
    ``queue_tsv`` a sample-queue manifest whose ``pair_id`` values define the
    cohort (queue.template.tsv layout).  Unknown disease labels are an error.
    """
    keep = pd.Series(True, index=metadata.index)
    wanted = [d.strip() for d in str(disease or "").split(",") if d.strip()]
    if wanted:
        unknown = sorted(set(wanted) - set(DISEASE_ORDER))
        if unknown:
            raise f4d.InputError(
                f"--disease carries unknown label(s) {unknown}; known: {DISEASE_ORDER}"
            )
        keep &= metadata["disease"].astype(str).isin(wanted)
    if queue_tsv is not None:
        queue_pairs, _ = f4d.resolve_cohort_pair_filter(queue_tsv)
        keep &= metadata["pair_id"].astype(str).str.strip().isin(queue_pairs)
    return keep


def compute_cluster(
    value_matrix_path: Path,
    pairs_path: Path,
    diff_path: Path | None,
    top_n: int = 128,
    exclude_samples: set[str] | None = None,
    disease: str = "",
    queue_tsv: Path | str | None = None,
    arm_order: str = "co-first",
    norm_scope: str = "all",
) -> dict:
    """Shared computation for the standalone panel and the composite figure.

    Pipeline: paired-differential motif selection -> pair-set mean centering
    (batch correction) -> per-motif Z-score across samples -> average/euclidean
    hierarchical clustering of motif rows -> sample columns in metadata order.

    ``norm_scope`` decides which sample columns the centering, Z-score and row
    clustering use before the cohort subset is cut out:

    * ``all`` (default) — the complete input matrix.  Motif standardisation and
      the dendrogram are therefore identical for every disease/queue view of
      the same matrix; only the displayed sample columns are subset.
    * ``filtered`` — only the samples that survive the disease/queue/exclusion
      filters (standardisation and clustering inside the subset).

    Returns ``selected`` (batch-corrected values, samples x motifs, columns in
    differential order), ``metadata`` (aligned rows), ``mers``, ``n_samples``,
    ``z`` (motifs x samples, rows in dendrogram leaf order), ``row_order``
    (leaf order as positions in ``mers``) and ``row_linkage``.
    """
    if arm_order not in ARM_ORDERS:
        raise f4d.InputError(f"unknown arm_order {arm_order!r}; expected one of {ARM_ORDERS}")
    if norm_scope not in NORM_SCOPES:
        raise f4d.InputError(f"unknown norm_scope {norm_scope!r}; expected one of {NORM_SCOPES}")
    matrix, pairs, diff = load_inputs(value_matrix_path, pairs_path, diff_path)
    if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise f4d.InputError(
            f"value matrix {value_matrix_path} contains non-finite entries"
        )
    metadata = sample_metadata(matrix, pairs)

    keep = cohort_sample_mask(metadata, disease, queue_tsv)
    excluded = {str(s).strip() for s in (exclude_samples or set()) if str(s).strip()}
    if excluded:
        keep &= ~metadata.index.astype(str).str.split("|").str[0].isin(excluded)
    if not keep.any():
        raise f4d.InputError(
            "no samples remain after the disease/queue/exclusion filters"
        )

    if norm_scope == "all":
        base_matrix, base_meta = matrix, metadata
    else:
        base_matrix, base_meta = matrix.loc[keep], metadata.loc[keep]
    corrected = batch_correct_by_pair_set(base_matrix, base_meta)
    mers = select_differential_mers(corrected, diff, top_n)
    if not mers:
        raise f4d.InputError("no differential motifs could be selected for the heatmap")
    z = motif_zscores(corrected[mers])
    if not np.isfinite(z.to_numpy(dtype=float)).all():
        raise f4d.InputError("Panel D: non-finite z-scores after standardization")
    if z.shape[0] > 1:
        row_linkage = linkage(z.to_numpy(dtype=float), method="average", metric="euclidean")
        row_order = leaves_list(row_linkage)
    else:
        row_linkage = None
        row_order = np.arange(z.shape[0])

    selected, metadata_ordered = order_samples_by_method_disease(
        corrected[mers].loc[keep], base_meta.loc[keep], arm_order=arm_order,
    )
    return {
        "selected": selected,
        "metadata": metadata_ordered,
        "mers": mers,
        "n_samples": int(selected.shape[0]),
        "z": z.iloc[row_order].loc[:, selected.index],
        "row_order": row_order,
        "row_linkage": row_linkage,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot batch-corrected differential end-mer clustered heatmap")
    parser.add_argument("--value-matrix", type=Path, default=Path(DEFAULT_VALUE_MATRIX))
    parser.add_argument("--pairs", type=Path, default=Path(DEFAULT_PAIRS))
    parser.add_argument("--diff-table", type=Path, default=None,
                        help="differential motif table; when omitted the configured "
                             "default is used if it exists, otherwise motifs are ranked "
                             "by variance (an explicitly passed path must exist)")
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--top-n", type=int, default=128)
    parser.add_argument("--exclude-samples", default="",
                        help="comma-separated sample ids to exclude (explicit, no default list)")
    parser.add_argument("--disease", default="",
                        help="comma-separated disease labels to display (default: all); "
                             "batch correction, motif Z-scores and the row dendrogram are "
                             "still derived from the complete input matrix unless "
                             "--norm-scope filtered is given")
    parser.add_argument("--queue", type=Path, default=None,
                        help="sample-queue manifest (queue.template.tsv layout); only "
                             "pairs listed in it are displayed")
    parser.add_argument("--arm-order", choices=list(ARM_ORDERS), default="co-first",
                        help="extraction order inside each disease block: co-first keeps "
                             "the historical Co-extraction | Single layout; cfdna-first "
                             "puts Single/cfDNA on the left and Co-extraction/CoDNA on the "
                             "right, separated by a blank column")
    parser.add_argument("--norm-scope", choices=list(NORM_SCOPES), default="all",
                        help="all: centre/Z-score/cluster on the complete input matrix and "
                             "then cut out the displayed samples; filtered: use only the "
                             "samples that survive the filters")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    diff_table = args.diff_table
    if diff_table is None:
        default_diff = Path(DEFAULT_DIFF)
        diff_table = default_diff if default_diff.is_file() else None

    exclude = {s.strip() for s in args.exclude_samples.split(",") if s.strip()}
    try:
        f4d.guard_output_dir(args.out_dir, args.overwrite)
        result = compute_cluster(
            args.value_matrix, args.pairs, diff_table,
            top_n=args.top_n, exclude_samples=exclude, disease=args.disease,
            queue_tsv=args.queue, arm_order=args.arm_order, norm_scope=args.norm_scope,
        )
    except f4d.InputError as exc:
        print(f"[ERROR] Panel D: {exc}", file=sys.stderr)
        return 2

    mers = result["mers"]
    selected_ordered = result["selected"]
    metadata_ordered = result["metadata"]
    selected_ordered.to_csv(args.out_dir / f"latest_paired_batch_corrected_differential_mers_top{len(mers)}.tsv", sep="\t")
    metadata_ordered.to_csv(args.out_dir / "latest_paired_cluster_sample_metadata.tsv", sep="\t")
    plot_clustered_heatmap(
        selected_ordered, metadata_ordered,
        args.out_dir / f"latest_paired_batch_corrected_clustered_heatmap_top{len(mers)}.png",
        z=result["z"], row_linkage=result["row_linkage"], arm_order=args.arm_order,
    )
    print(f"Samples: {selected_ordered.shape[0]}")
    print(f"Mers: {selected_ordered.shape[1]}")
    print(f"By disease: {metadata_ordered['disease'].value_counts().to_dict()}")
    print(f"By type: {metadata_ordered['extraction'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
