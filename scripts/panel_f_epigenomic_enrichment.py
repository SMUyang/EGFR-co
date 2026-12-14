#!/usr/bin/env python3
"""Panel F: High-GC fragment enrichment ln(OR) across regulatory features.

Real-input contract (matches ``fragmentomics_aggregate.py`` outputs):
  * ``--source summary`` reads ``matched_or_summary.tsv`` (long table with
    columns pair_id / extraction (Single|Co-extraction) / disease / length_bin
    / gc_definition / local_gc_control / feature / or ...).  Exactly one
    layer of each stratification variable is selected with the explicit
    ``--length-bin`` / ``--gc-definition`` / ``--local-gc-control`` /
    ``--disease`` flags; after filtering, a duplicate (feature, pair_id,
    extraction) row means several layers were collapsed together and aborts.
  * ``--source paired-delta`` reads ``matched_or_paired_delta.tsv`` with the
    already-paired ``single_or`` / ``co_or`` columns (same layer flags apply).
  * OR values must be finite; non-positive ORs (or the pairs carrying them)
    are dropped WHOLE with a printed reason, never silently — ln(OR) requires
    positivity.  NaN/inf ORs mean a corrupted table and abort.
  * The paired Wilcoxon test (two-sided, zero_method='wilcox') on ln(OR)
    returns raw p, statistic and n; degenerate tests abort.  BH q-values are
    computed over the full table of tests written by this panel.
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

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import pathconfig as _pc

sys.path.insert(0, str(_P(__file__).resolve().parent))
import figure4_data as f4d

DEFAULT_INPUT = _pc.get("frag_v2_fSinal_dir", "data/fragmentomics_genome_wide_v2/final")

FEATURE_KEYS = [
    ("ccre_all", "cCREs"),
    ("dnase_footprint", "DNase footprints"),
    ("promoter_500bp_cpg", "CpG-island promoters"),
    ("promoter_500bp_non_cpg", "Non-CpG-island promoters"),
]

COLORS = {"cfDNA": "#524682", "CoDNA": "#BD507D"}
LINE_COLOR = "#A0A0A0"

# The 18-test BH family is the preset grid of the 6 pipeline features x the 3
# manuscript length layers (the fragmentomics LENGTH_BINS naming); a cell whose
# feature or layer is absent from the input table is recorded as NaN, never
# imputed and never fatal.
FAMILY_FEATURES = (
    "ccre_all", "cpg_all", "cpg_high_gc70",
    "promoter_500bp_cpg", "promoter_500bp_non_cpg", "dnase_footprint",
)
FAMILY_LENGTH_BINS = ("short_90_150", "mono_151_220", "long_221_500")
P_COLUMNS = ("p_raw", "bh_q_within_table", "bh_q_18_family")

SUMMARY_REQUIRED = ["pair_id", "extraction", "disease", "length_bin",
                    "gc_definition", "local_gc_control", "feature", "or"]
DELTA_REQUIRED = ["pair_id", "disease", "length_bin", "gc_definition",
                  "local_gc_control", "feature", "single_or", "co_or"]


def _filter_layers(
    df: pd.DataFrame,
    length_bin: str,
    gc_definition: str,
    local_gc_control: str,
    disease: str,
    what: str,
) -> pd.DataFrame:
    """Apply the explicit layer selection; ambiguity (multiple remaining
    values of a stratification column) is an error, never a silent collapse."""
    out = df
    for col, value in (
        ("length_bin", length_bin),
        ("gc_definition", gc_definition),
        ("local_gc_control", local_gc_control),
        ("disease", disease),
    ):
        if col not in out.columns:
            raise f4d.InputError(f"{what}: input table has no '{col}' column")
        kept = out[col].astype(str).str.strip() == value
        if not kept.any():
            available = sorted(out[col].astype(str).unique())[:12]
            raise f4d.InputError(
                f"{what}: no rows with {col} == '{value}' (available values: {available})"
            )
        out = out[kept]
    for col in ("length_bin", "gc_definition", "local_gc_control", "disease"):
        remaining = sorted(out[col].astype(str).unique())
        if len(remaining) > 1:
            raise f4d.InputError(
                f"{what}: layer filtering left multiple {col} values {remaining}; "
                "refusing to treat several layers as more patients"
            )
    return out


def _check_finite_or(df: pd.DataFrame, cols: list[str], what: str) -> pd.DataFrame:
    """Convert OR columns to float (fail-fast on non-numeric) and verify finite."""
    out = df.copy()
    for col in cols:
        values = pd.to_numeric(out[col], errors="coerce")
        if values.isna().any():
            bad = out.loc[values.isna(), "pair_id"].astype(str).unique()[:8]
            raise f4d.InputError(
                f"{what}: non-numeric/NaN OR values in '{col}' for pair(s) {bad} — "
                "table is corrupted"
            )
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise f4d.InputError(f"{what}: non-finite OR values in '{col}'")
        out[col] = values.astype(float)
    return out


def _align_summary_layer(layer: pd.DataFrame, feature: str, what: str) -> pd.DataFrame:
    sub = layer[layer["feature"] == feature]
    if sub.empty:
        raise f4d.InputError(
            f"{what}: feature '{feature}' has no rows in the selected layer"
        )
    dup = sub.duplicated(subset=["pair_id", "extraction"], keep=False)
    if dup.any():
        bad = sub.loc[dup, ["pair_id", "extraction"]].drop_duplicates().values.tolist()[:8]
        raise f4d.InputError(
            f"{what}: duplicate (pair_id, extraction) rows for feature '{feature}': {bad}; "
            "the layer selection did not isolate a single stratum"
        )
    wide = f4d.align_paired(
        sub, "pair_id", "extraction", ["or"], f"{what} feature '{feature}'"
    )[0]
    # pivot produces ('or', arm) MultiIndex columns -> flatten to arm names
    wide.columns = [c[-1] for c in wide.columns]
    return wide


def _apply_pair_filters(
    df: pd.DataFrame,
    queue_tsv: str | Path | None,
    exclude_pairs: str,
    notes: list[str],
) -> pd.DataFrame:
    """Restrict the OR table to manifest pairs / drop excluded pairs (whole)."""
    pair = df["pair_id"].astype(str).str.strip()
    queue_pairs, excluded = f4d.resolve_cohort_pair_filter(queue_tsv, exclude_pairs)
    if queue_pairs is not None:
        before = len(df)
        df = df[pair.isin(queue_pairs)].copy()
        notes.append(
            f"queue filter: kept {len(df)}/{before} rows of {len(queue_pairs)} manifest pair(s)"
        )
    if excluded:
        pair = df["pair_id"].astype(str).str.strip()
        before = len(df)
        df = df[~pair.isin(excluded)].copy()
        notes.append(f"exclude-pairs {sorted(excluded)}: kept {len(df)}/{before} rows")
    return df


def _drop_nonpositive_and_log(wide: pd.DataFrame, feat: str, what: str,
                              verbose: bool) -> pd.DataFrame:
    """Drop non-positive-OR pairs whole and return the ln(OR) frame."""
    bad = ~(wide["cfDNA"] > 0) | ~(wide["CoDNA"] > 0)
    if bad.any():
        names = wide.index[bad].astype(str).tolist()
        if verbose:
            print(
                f"[panel F] feature {feat}: excluding {int(bad.sum())} pair(s) with "
                f"non-positive OR (ln undefined): {names[:5]}", file=sys.stderr,
            )
        wide = wide[~bad]
    return np.log(wide[["cfDNA", "CoDNA"]].astype(float))


def compute_panel_f(
    input_path: Path,
    source: str = "summary",
    features: list[str] | None = None,
    length_bin: str = "mono_151_220",
    gc_definition: str = "q90",
    local_gc_control: str = "flank_500bp",
    disease: str = "Cancer",
    min_pairs: int = 3,
    queue_tsv: str | Path | None = None,
    exclude_pairs: str = "",
) -> dict:
    feats = features or [k for k, _ in FEATURE_KEYS]
    what = "Panel F"
    notes: list[str] = []

    if source == "summary":
        df = f4d.read_tsv(input_path / "matched_or_summary.tsv", SUMMARY_REQUIRED, what)
        df = _apply_pair_filters(df, queue_tsv, exclude_pairs, notes)
        layer = _filter_layers(df, length_bin, gc_definition, local_gc_control,
                               disease, what)
        layer = layer.copy()
        # canonical arm names (cfDNA / CoDNA) so the pivot columns are stable
        layer["extraction"] = layer["extraction"].map(f4d.normalize_arm)
        layer = _check_finite_or(layer, ["or"], what)
        per_feature = {}
        excluded: list[str] = []
        for feat in feats:
            wide = _align_summary_layer(layer, feat, what)
            bad = ~(wide["cfDNA"] > 0) | ~(wide["CoDNA"] > 0)
            if bad.any():
                names = wide.index[bad].astype(str).tolist()
                excluded.extend(f"{feat}:{n}" for n in names[:5])
                print(
                    f"[panel F] feature {feat}: excluding {int(bad.sum())} pair(s) with "
                    f"non-positive OR (ln undefined): {names[:5]}", file=sys.stderr,
                )
                wide = wide[~bad]
            per_feature[feat] = np.log(wide[["cfDNA", "CoDNA"]].astype(float))
        notes.insert(0, f"source: matched_or_summary.tsv layer length_bin={length_bin}, "
                    f"gc_definition={gc_definition}, local_gc_control={local_gc_control}, "
                    f"disease={disease}")
        if excluded:
            notes.append(f"excluded non-positive-OR pairs: {excluded[:10]}")
        family_bins = tuple(dict.fromkeys(FAMILY_LENGTH_BINS + (length_bin,)))

        def family_layer(bin_label: str) -> pd.DataFrame:
            sub = _filter_layers(df, bin_label, gc_definition, local_gc_control,
                                 disease, what).copy()
            sub["extraction"] = sub["extraction"].map(f4d.normalize_arm)
            return _check_finite_or(sub, ["or"], what)

        def family_p(bin_label: str, feat: str) -> float:
            wide = _align_summary_layer(family_layer(bin_label), feat, what)
            frame = _drop_nonpositive_and_log(wide, feat, what, verbose=False)
            return float(f4d.paired_wilcoxon(
                frame["CoDNA"].to_numpy(dtype=float),
                frame["cfDNA"].to_numpy(dtype=float),
                what=f"Panel F family feature '{feat}' @ {bin_label}",
                min_n=min_pairs,
            )["p"])
    elif source == "paired-delta":
        f4d.require_file(input_path / "matched_or_paired_delta.tsv", what)
        df = pd.read_csv(input_path / "matched_or_paired_delta.tsv", sep="\t")
        missing = [c for c in DELTA_REQUIRED if c not in df.columns]
        if missing:
            raise f4d.InputError(f"{what}: paired-delta table missing columns {missing}")
        df = _apply_pair_filters(df, queue_tsv, exclude_pairs, notes)
        layer = _filter_layers(df, length_bin, gc_definition, local_gc_control,
                               disease, what)
        layer = _check_finite_or(layer, ["single_or", "co_or"], what)
        per_feature = {}
        excluded: list[str] = []
        for feat in feats:
            sub = layer[layer["feature"] == feat]
            if sub.empty:
                raise f4d.InputError(f"{what}: feature '{feat}' has no rows in the selected layer")
            dup = sub["pair_id"].duplicated(keep=False)
            if dup.any():
                bad = sub.loc[dup, "pair_id"].astype(str).unique()[:8]
                raise f4d.InputError(
                    f"{what}: duplicate pair_id rows for feature '{feat}': {bad}"
                )
            bad = ~(sub["single_or"] > 0) | ~(sub["co_or"] > 0)
            if bad.any():
                names = sub.loc[bad, "pair_id"].astype(str).tolist()
                excluded.extend(f"{feat}:{n}" for n in names[:5])
                print(
                    f"[panel F] feature {feat}: excluding {int(bad.sum())} pair(s) with "
                    f"non-positive OR (ln undefined): {names[:5]}", file=sys.stderr,
                )
                sub = sub[~bad]
            per_feature[feat] = pd.DataFrame(
                {"cfDNA": np.log(sub["single_or"].astype(float)).to_numpy(),
                 "CoDNA": np.log(sub["co_or"].astype(float)).to_numpy()},
                index=sub["pair_id"].astype(str),
            )
        notes.insert(0, f"source: matched_or_paired_delta.tsv layer length_bin={length_bin}, "
                    f"gc_definition={gc_definition}, local_gc_control={local_gc_control}, "
                    f"disease={disease}")
        if excluded:
            notes.append(f"excluded non-positive-OR pairs: {excluded[:10]}")
        family_bins = tuple(dict.fromkeys(FAMILY_LENGTH_BINS + (length_bin,)))

        def family_layer(bin_label: str) -> pd.DataFrame:
            sub = _filter_layers(df, bin_label, gc_definition, local_gc_control,
                                 disease, what)
            return _check_finite_or(sub, ["single_or", "co_or"], what)

        def family_p(bin_label: str, feat: str) -> float:
            sub = family_layer(bin_label)
            sub = sub[sub["feature"] == feat]
            if sub.empty or sub["pair_id"].duplicated().any():
                raise f4d.InputError(
                    f"{what}: family feature '{feat}' @ {bin_label} has no unique rows"
                )
            frame = pd.DataFrame(
                {"cfDNA": np.log(sub["single_or"].astype(float)).to_numpy(),
                 "CoDNA": np.log(sub["co_or"].astype(float)).to_numpy()},
                index=sub["pair_id"].astype(str),
            )
            pos = frame[(frame["cfDNA"] > 0) & (frame["CoDNA"] > 0)]
            if len(pos) < len(frame):
                frame = pos
            return float(f4d.paired_wilcoxon(
                frame["CoDNA"].to_numpy(dtype=float),
                frame["cfDNA"].to_numpy(dtype=float),
                what=f"Panel F family feature '{feat}' @ {bin_label}",
                min_n=min_pairs,
            )["p"])
    else:
        raise f4d.InputError(f"{what}: unknown --source '{source}'")

    stats_rows = []
    for feat in feats:
        frame = per_feature[feat]
        test = f4d.paired_wilcoxon(
            frame["CoDNA"].to_numpy(dtype=float),
            frame["cfDNA"].to_numpy(dtype=float),
            what=f"Panel F feature '{feat}'",
            min_n=min_pairs,
        )
        stats_rows.append({
            "feature": feat, "n_pairs": test["n"],
            "wilcoxon_stat": test["statistic"], "p_raw": test["p"],
            "test": test["test"],
            "median_ln_or_cfDNA": float(np.median(frame["cfDNA"])),
            "median_ln_or_CoDNA": float(np.median(frame["CoDNA"])),
        })
    stats = pd.DataFrame(stats_rows)
    stats["bh_q_within_table"] = f4d.bh_adjust(stats["p_raw"].tolist())
    notes.append("BH family = all feature tests in panel_f_stats.tsv")
    p_by_feature = dict(zip(stats["feature"], stats["p_raw"]))

    # Cross-layer family: the preset 6 features x the 3 manuscript length
    # layers, one unified BH.  The selected layer reuses the p_raw computed
    # above for the displayed features; every other cell is recomputed under
    # the same stratification, and cells whose feature or layer is absent (or
    # degenerate) are recorded as NaN — never imputed, never fatal for the
    # panel.  Non-displayed preset features (cpg_all, cpg_high_gc70 on real
    # data) still contribute their p to the family even though they have no
    # stats row.
    family_feats = tuple(dict.fromkeys(FAMILY_FEATURES + tuple(feats)))
    family_pvals: dict[tuple[str, str], float] = {
        (feat, length_bin): float(p_by_feature[feat]) for feat in feats
    }
    for bin_label in family_bins:
        for feat in family_feats:
            if (feat, bin_label) in family_pvals:
                continue
            try:
                family_pvals[(feat, bin_label)] = family_p(bin_label, feat)
            except f4d.InputError:
                family_pvals[(feat, bin_label)] = float("nan")
    n_missing = sum(1 for v in family_pvals.values() if not np.isfinite(v))
    if n_missing:
        notes.append(
            f"family: {n_missing} (feature, layer) test(s) recorded as NaN "
            "(feature/layer absent or degenerate under the selected stratification)"
        )
    finite_keys = [k for k, v in family_pvals.items() if np.isfinite(v)]
    q_map: dict[tuple[str, str], float] = {}
    if finite_keys:
        qs = f4d.bh_adjust([family_pvals[k] for k in finite_keys])
        q_map = dict(zip(finite_keys, [float(q) for q in qs]))
    stats["bh_q_18_family"] = [
        q_map.get((f, length_bin), float("nan")) for f in stats["feature"]
    ]
    notes.append(
        f"BH family (bh_q_18_family) = {len(family_feats)} feature(s) x "
        f"{len(family_bins)} length layer(s) = "
        f"{len(family_feats) * len(family_bins)} tests"
    )
    return {"per_feature": per_feature, "stats": stats, "notes": notes}


def draw_panel_f(axes, data: dict) -> None:
    stats = data["stats"].set_index("feature")
    rng = np.random.default_rng(42)
    available = [(k, lbl) for k, lbl in FEATURE_KEYS if k in data["per_feature"]]
    for ax, (feat_key, feat_label) in zip(axes, available):
        frame = data["per_feature"][feat_key]
        cf_vals = frame["cfDNA"].to_numpy(dtype=float)
        co_vals = frame["CoDNA"].to_numpy(dtype=float)

        bp = ax.boxplot(
            [cf_vals, co_vals], positions=[0, 1], widths=0.35,
            patch_artist=True, showfliers=False,
            medianprops={"color": "#222222", "linewidth": 1.5},
            whiskerprops={"color": "#555555", "linewidth": 0.8},
            capprops={"color": "#555555", "linewidth": 0.8}, zorder=2,
        )
        bp["boxes"][0].set_facecolor(COLORS["cfDNA"])
        bp["boxes"][0].set_alpha(0.40)
        bp["boxes"][1].set_facecolor(COLORS["CoDNA"])
        bp["boxes"][1].set_alpha(0.40)

        for _, r in frame.iterrows():
            ax.plot([0, 1], [r["cfDNA"], r["CoDNA"]], color=LINE_COLOR,
                    alpha=0.35, linewidth=0.6, zorder=1)
        j_cf = rng.uniform(-0.06, 0.06, len(cf_vals))
        j_co = 1 + rng.uniform(-0.06, 0.06, len(co_vals))
        ax.scatter(j_cf, cf_vals, s=24, color=COLORS["cfDNA"], alpha=0.8,
                   edgecolors="white", linewidth=0.4, zorder=3)
        ax.scatter(j_co, co_vals, s=24, color=COLORS["CoDNA"], alpha=0.8,
                   edgecolors="white", linewidth=0.4, zorder=3)

        ax.set_title(feat_label, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["cfDNA", "CoDNA"], fontsize=11)
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)

        p_col = data.get("p_col", "p_raw")
        p_text = f4d.format_p(float(stats.loc[feat_key, p_col]))
        y_max = max(float(np.max(cf_vals)), float(np.max(co_vals)))
        y_min = min(float(np.min(cf_vals)), float(np.min(co_vals)))
        span = max(y_max - y_min, 1e-9)
        ax.set_ylim(y_min - 0.08 * span, y_max + 0.22 * span)
        bar_y = y_max + 0.08 * span
        ax.plot([0, 0, 1, 1], [bar_y, bar_y + 0.02 * span, bar_y + 0.02 * span, bar_y],
                color="#333333", linewidth=0.8)
        ax.text(0.5, bar_y + 0.03 * span, p_text, ha="center", va="bottom",
                fontsize=10, fontstyle="italic")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Panel F: epigenomic feature enrichment ln(OR) from real OR tables"
    )
    ap.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT),
                    help="Directory containing matched_or_summary.tsv / matched_or_paired_delta.tsv")
    ap.add_argument("--source", choices=["summary", "paired-delta"], default="summary")
    ap.add_argument("--length-bin", default="mono_151_220")
    ap.add_argument("--gc-definition", default="q90")
    ap.add_argument("--local-gc-control", default="flank_500bp")
    ap.add_argument("--disease", default="Cancer")
    ap.add_argument("--features", default=",".join(k for k, _ in FEATURE_KEYS),
                    help="comma-separated feature keys to plot")
    ap.add_argument("--min-pairs", type=int, default=3)
    ap.add_argument("--queue", type=Path, default=None,
                    help="sample queue TSV (queue.template.tsv layout); restrict "
                         "the tests to the pairs it lists")
    ap.add_argument("--exclude-pairs", default="",
                    help="comma-separated pair ids to drop whole pairs")
    ap.add_argument("--p-col", choices=list(P_COLUMNS), default="p_raw",
                    help="p/q column drawn above each feature box (default p_raw)")
    ap.add_argument("--out", type=Path, default=Path("outputs/panel_f"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    features = [s.strip() for s in args.features.split(",") if s.strip()]
    try:
        data = compute_panel_f(
            args.input, source=args.source, features=features,
            length_bin=args.length_bin, gc_definition=args.gc_definition,
            local_gc_control=args.local_gc_control, disease=args.disease,
            min_pairs=args.min_pairs,
            queue_tsv=args.queue, exclude_pairs=args.exclude_pairs,
        )
        data["p_col"] = args.p_col
        f4d.guard_output_dir(args.out, args.overwrite)
    except f4d.InputError as exc:
        print(f"[ERROR] Panel F: {exc}", file=sys.stderr)
        return 2

    f4d.save_table(data["stats"], args.out / "panel_f_stats.tsv")
    for feat, frame in data["per_feature"].items():
        f4d.save_table(frame, args.out / f"panel_f_paired_lnor_{feat}.tsv", index=True)

    n_axes = sum(1 for k, _ in FEATURE_KEYS if k in data["per_feature"])
    fig, axes = plt.subplots(1, n_axes, figsize=(3.5 * n_axes, 5.2), sharey=False)
    if n_axes == 1:
        axes = [axes]
    axes[0].set_ylabel("High-GC fragment enrichment\nln(OR)", fontsize=11)
    draw_panel_f(axes, data)
    fig.tight_layout()
    fig.savefig(args.out / "panel_f_epigenomic_enrichment.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(args.out / "panel_f_epigenomic_enrichment.pdf", bbox_inches="tight")
    plt.close(fig)
    for note in data["notes"]:
        print(f"[panel F] {note}")
    print(f"[OK] Panel F -> {args.out / 'panel_f_epigenomic_enrichment.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
