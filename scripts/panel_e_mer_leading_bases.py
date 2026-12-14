#!/usr/bin/env python3
"""Panel E: Normalized 5' 4-mer frequency aggregated by leading nucleotide.

Real-input contract (matches ``end_mer_analysis.py`` per-sample CSV output):
  * Each sample contributes a CSV with columns ``mer`` and
    ``normalized_5prime`` (O/E-normalized frequencies scaled to sum to 100
    per sample).  Counts and raw frequencies are NOT accepted as a fallback:
    mixing units would corrupt the aggregation.
  * Values must be finite and >= 0 and sum to ~100 (tolerance 5); rows must
    cover all 4 leading nucleotides (A/T/C/G).
  * Pairing comes from ``--queue`` (queue.template.tsv layout with an
    ``endmer_csv`` column) when given; otherwise from the historical
    cf*/ec* file-name prefix.  Files that cannot be classified abort.
  * Pairs missing one arm are dropped WHOLE and reported.  The paired
    Wilcoxon test (two-sided, zero_method='wilcox') returns raw p, statistic
    and n; degenerate tests abort instead of being labelled significant.
  * BH q-values are computed over the full table of tests written by this
    panel (4 leading-base tests) — the family is exactly what is reported.

Usage:
    python scripts/panel_e_mer_leading_bases.py \
      --endmer-dir data/endmer/Discovery --out outputs/panel_e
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

DEFAULT_DIR = _pc.get("Discovery", "data/endmer/Discovery")

LEADING_BASES = ["A", "T", "C", "G"]
SUM_TOLERANCE = 5.0

COLORS = {"cfDNA": "#524682", "CoDNA": "#BD507D"}
LINE_COLOR = "#A0A0A0"


def _strip_sample_name(path: Path) -> str:
    name = path.name
    for suffix in (".recal.end_mer.csv", ".end_mer.csv", ".csv"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _classify_by_prefix(sample: str) -> tuple[str, str]:
    low = sample.lower()
    if low.startswith("cf"):
        return sample, "cfDNA"
    if low.startswith(("ec", "co")):
        return sample, "CoDNA"
    raise f4d.InputError(
        f"end-mer file for sample {sample!r} does not follow the cf*/ec* naming "
        "convention and no --queue manifest was given to classify it"
    )


def _sample_table(endmer_dir: Path, queue_tsv: Path | None) -> pd.DataFrame:
    """Rows of (sample, pair_id, arm, csv_path) from a manifest or the dir."""
    if queue_tsv is not None:
        q = f4d.load_queue_manifest(queue_tsv)
        if "endmer_csv" not in q.columns:
            raise f4d.InputError(
                f"queue {queue_tsv} has no 'endmer_csv' column to locate end-mer CSVs"
            )
        rows = []
        for _, r in q.iterrows():
            csv = str(r["endmer_csv"]).strip()
            if not csv or csv.lower() == "nan":
                raise f4d.InputError(
                    f"queue row for sample {r['sample_id']} has an empty endmer_csv cell"
                )
            rows.append({
                "sample": str(r["sample_id"]),
                "pair_id": str(r["pair_id"]),
                "arm": f4d.normalize_arm(r["extraction_method"]),
                "csv_path": str(queue_tsv.parent / csv),
            })
        return pd.DataFrame(rows)

    f4d.require_dir(endmer_dir, "Panel E end-mer directory")
    files = sorted(endmer_dir.glob("*.csv")) or sorted(endmer_dir.glob("*/*.csv"))
    if not files:
        raise f4d.InputError(f"no *.csv end-mer files under {endmer_dir}")
    rows = []
    for f in files:
        sample = _strip_sample_name(f)
        # pair id = sample name with the cf/ec prefix removed (historical
        # convention cf01/ec01 -> pair 01); anything else must come from --queue.
        low = sample.lower()
        for prefix in ("cf", "ec", "co"):
            if low.startswith(prefix):
                rows.append({"sample": sample, "pair_id": sample[len(prefix):],
                             "arm": "CoDNA" if prefix != "cf" else "cfDNA",
                             "csv_path": str(f)})
                break
        else:
            raise f4d.InputError(
                f"cannot derive a pair id from file {f.name}; pass --queue with "
                "sample_id/pair_id/extraction_method"
            )
    return pd.DataFrame(rows)


def load_leading_base_values(
    endmer_dir: Path, queue_tsv: Path | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate normalized_5prime by leading base for every sample."""
    table = _sample_table(endmer_dir, queue_tsv)
    rows = []
    problems: list[str] = []
    for _, r in table.iterrows():
        path = Path(r["csv_path"])
        f4d.require_file(path, f"Panel E end-mer CSV for sample {r['sample']}")
        df = pd.read_csv(path, sep=",")
        if "mer" not in df.columns or "normalized_5prime" not in df.columns:
            raise f4d.InputError(
                f"{path}: required columns 'mer' and 'normalized_5prime' not found "
                f"(has {list(df.columns)}); count/frequency fallbacks are not allowed"
            )
        values = pd.to_numeric(df["normalized_5prime"], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            problems.append(f"{r['sample']}: non-finite normalized_5prime")
            continue
        if (values < 0).any():
            problems.append(f"{r['sample']}: negative normalized_5prime")
            continue
        total = float(values.sum())
        if abs(total - 100.0) > SUM_TOLERANCE:
            problems.append(
                f"{r['sample']}: normalized_5prime sums to {total:.2f}, expected ~100"
            )
            continue
        lead = df["mer"].astype(str).str[0].str.upper()
        for base in LEADING_BASES:
            val = float(values[lead == base].sum())
            rows.append({
                "sample": r["sample"], "pair_id": r["pair_id"], "arm": r["arm"],
                "feature": f"{base}---", "value": val,
            })
    if problems:
        raise f4d.InputError("Panel E sample validation failed: " + "; ".join(problems[:8]))
    if not rows:
        raise f4d.InputError("Panel E: no end-mer samples passed validation")
    return pd.DataFrame(rows), []


def compute_panel_e(
    endmer_dir: Path, queue_tsv: Path | None = None, min_pairs: int = 3
) -> dict:
    """Aggregate, align pairs, and run the leading-base paired tests."""
    long_df, notes = load_leading_base_values(endmer_dir, queue_tsv)

    # Each (pair_id, arm) may hold several feature rows (one per leading base);
    # a real duplicate is *two different sample files* mapped to the same arm.
    per_arm_samples = long_df.groupby(["pair_id", "arm"])["sample"].nunique()
    bad_arms = per_arm_samples[per_arm_samples > 1]
    if len(bad_arms):
        bad = [
            (pid, arm,
             sorted(long_df.loc[(long_df["pair_id"] == pid) & (long_df["arm"] == arm), "sample"].unique()))
            for pid, arm in bad_arms.index[:10]
        ]
        raise f4d.InputError(f"Panel E: multiple samples for the same (pair_id, arm): {bad}")
    # Two files normalizing to the same sample name (e.g. <s>.recal.end_mer.csv
    # and <s>.end_mer.csv) duplicate rows at the feature level instead.
    dup_rows = long_df.duplicated(subset=["sample", "feature"], keep=False)
    if dup_rows.any():
        bad = sorted(long_df.loc[dup_rows, "sample"].unique())[:10]
        raise f4d.InputError(
            f"Panel E: the same sample id appears more than once (duplicate input "
            f"files for {bad})"
        )

    counts = long_df.groupby("pair_id")["arm"].nunique()
    incomplete = sorted(counts[counts < 2].index.tolist())
    if incomplete:
        notes.append(
            f"excluded {len(incomplete)} incomplete pair(s): {incomplete[:10]}"
        )
    piv = long_df[~long_df["pair_id"].isin(incomplete)].pivot(
        index=["pair_id", "feature"], columns="arm", values="value"
    ).reset_index()

    stats_rows = []
    for feat in [f"{b}---" for b in LEADING_BASES]:
        sub = piv[piv["feature"] == feat]
        test = f4d.paired_wilcoxon(
            sub["CoDNA"].to_numpy(dtype=float),
            sub["cfDNA"].to_numpy(dtype=float),
            what=f"Panel E {feat}",
            min_n=min_pairs,
        )
        stats_rows.append({
            "feature": feat, "n_pairs": test["n"],
            "wilcoxon_stat": test["statistic"], "p_raw": test["p"],
            "test": test["test"],
        })
    stats = pd.DataFrame(stats_rows)
    stats["bh_q_within_table"] = f4d.bh_adjust(stats["p_raw"].tolist())
    notes.append("BH family = all 4 leading-base tests in panel_e_leading_base_stats.tsv")
    return {
        "values": long_df,
        "paired": piv,
        "stats": stats,
        "n_pairs": int(stats["n_pairs"].iloc[0]),
        "notes": notes,
    }


def draw_panel_e(ax_grid, data: dict) -> None:
    """Render the 2x2 faceted leading-base figure onto given axes."""
    piv = data["paired"]
    stats = data["stats"].set_index("feature")
    rng = np.random.default_rng(42)
    layout = [["A---", "T---"], ["C---", "G---"]]
    for row_idx in range(2):
        for col_idx in range(2):
            feat = layout[row_idx][col_idx]
            ax = ax_grid[row_idx, col_idx]
            sub = piv[piv["feature"] == feat]
            cf_vals = sub["cfDNA"].to_numpy(dtype=float)
            co_vals = sub["CoDNA"].to_numpy(dtype=float)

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

            for _, r in sub.iterrows():
                ax.plot([0, 1], [r["cfDNA"], r["CoDNA"]], color=LINE_COLOR,
                        alpha=0.35, linewidth=0.6, zorder=1)

            j_cf = rng.uniform(-0.06, 0.06, len(cf_vals))
            j_co = 1 + rng.uniform(-0.06, 0.06, len(co_vals))
            ax.scatter(j_cf, cf_vals, s=24, color=COLORS["cfDNA"], alpha=0.8,
                       edgecolors="white", linewidth=0.4, zorder=3)
            ax.scatter(j_co, co_vals, s=24, color=COLORS["CoDNA"], alpha=0.8,
                       edgecolors="white", linewidth=0.4, zorder=3)

            ax.set_title(feat, fontsize=11, fontweight="bold", pad=8)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["cfDNA", "CoDNA"], fontsize=11)
            if col_idx == 0:
                ax.set_ylabel("Normalized 4-mer (%)", fontsize=11)
            ax.grid(axis="y", alpha=0.2, linewidth=0.6)

            row = stats.loc[feat]
            p_text = f4d.format_p(float(row["p_raw"]))
            y_max = max(float(np.max(cf_vals)), float(np.max(co_vals)))
            y_min = min(float(np.min(cf_vals)), float(np.min(co_vals)))
            span = max(y_max - y_min, 1e-9)
            ax.set_ylim(y_min - 0.1 * span, y_max + 0.22 * span)
            bar_y = y_max + 0.08 * span
            ax.plot([0, 0, 1, 1], [bar_y, bar_y + 0.02 * span, bar_y + 0.02 * span, bar_y],
                    color="#333333", linewidth=0.8)
            ax.text(0.5, bar_y + 0.03 * span, p_text, ha="center", va="bottom",
                    fontsize=10, fontstyle="italic")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Panel E: leading-base normalized 5' 4-mer frequencies (real inputs only)"
    )
    ap.add_argument("--endmer-dir", type=Path, default=Path(DEFAULT_DIR),
                    help="Directory containing end-mer CSVs (used when --queue is absent)")
    ap.add_argument("--queue", type=Path, default=None,
                    help="Sample queue TSV with sample_id/pair_id/extraction_method/endmer_csv")
    ap.add_argument("--min-pairs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("outputs/panel_e"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    try:
        data = compute_panel_e(args.endmer_dir, args.queue, min_pairs=args.min_pairs)
        f4d.guard_output_dir(args.out, args.overwrite)
    except f4d.InputError as exc:
        print(f"[ERROR] Panel E: {exc}", file=sys.stderr)
        return 2

    f4d.save_table(data["values"], args.out / "panel_e_leading_base_values.tsv")
    f4d.save_table(data["paired"], args.out / "panel_e_leading_base_paired.tsv")
    f4d.save_table(data["stats"], args.out / "panel_e_leading_base_stats.tsv")

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 9.5), sharex=True)
    draw_panel_e(axes, data)
    fig.tight_layout()
    fig.savefig(args.out / "panel_e_4mer_leading_bases.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(args.out / "panel_e_4mer_leading_bases.pdf", bbox_inches="tight")
    plt.close(fig)
    for note in data["notes"]:
        print(f"[panel E] {note}")
    print(f"[OK] Panel E: {data['n_pairs']} pairs -> {args.out / 'panel_e_4mer_leading_bases.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
