#!/usr/bin/env python3
"""Paired differential 5' end 4-mer table: cfDNA (single extraction) vs CoDNA.

Stage 1 of the Panel D pipeline.  Stage 2 is
end_mer_corrected_cluster_heatmap.py: it ranks motifs by pvalue_ttest
(top-N), batch-corrects the paired value matrix by pair set, Z-scores every
motif across samples and clusters the motif rows (average linkage, euclidean).

Input modes (exactly one of --pairs / --queue / --endmer-dir):

  --pairs <tsv>      table from end_mer_latest_paired_analysis.py with the
                     pair_set / pair_id / disease / single_path / co_path
                     columns (paths may be absolute or relative to the
                     table's directory).
  --queue <tsv>      sample queue (queue.template.tsv layout) with the
                     pair_id / extraction_method / endmer_csv columns; paths
                     are resolved relative to the queue.
  --endmer-dir <dir> a directory of *.end_mer.csv files named either
                     cf<id> / ec<id> or, historically, <id> (a digit-leading
                     stem = single extraction) and C<id> / E<id>
                     (co-extraction; the letter prefix is dropped to obtain
                     the pair id).

Every pair is aligned whole: a pair with only one arm is dropped and reported,
never completed with a stand-in.  For each of the 256 4-mers the table reports
mean_cfDNA / mean_CoDNA / mean_diff (CoDNA - cfDNA) / log2fc / two-sided
paired t-test pvalue_ttest / two-sided Wilcoxon signed-rank pvalue_wilcoxon /
Benjamini-Hochberg q-values over the 256 motifs / neglog10p and sig.  Rows are
sorted by pvalue_ttest ascending.
"""

from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure4_data as f4d

DEFAULT_OUT = (
    Path("outputs") / "end_mer_group_analysis"
    / "end_mer_paired_differential_normalized_5prime.tsv"
)
METRIC = "normalized_5prime"
MER_LENGTH = 4
ALL_MERS = ["".join(bases) for bases in product("ACGT", repeat=MER_LENGTH)]
VALID_MERS = set(ALL_MERS)
SUM_TOLERANCE = 5.0
SIG_UP_CODNA = "up_CoDNA"
SIG_UP_CFDNA = "up_cfDNA"
SIG_NS = "ns"
DEFAULT_ALPHA = 0.05
DEFAULT_MIN_FC = 1.05


def classify_sample(stem: str) -> str:
    """Return the extraction arm of a historical file stem.

    A digit-leading stem is the single extraction; a stem carrying a letter
    prefix (C/E) is the co-extraction arm.
    """
    name = stem.replace(".recal", "")
    return "Single" if name and name[0].isdigit() else "Co-extraction"


def get_pair_id(stem: str) -> str:
    """Return the pair id encoded in a historical file stem."""
    name = stem.replace(".recal", "")
    if name and name[0].isdigit():
        return name.split(".")[0]
    return name[1:]


def _load_values(path: Path, sample: str) -> pd.Series:
    """Read one end-mer CSV -> Series over the 256 4-mers (missing motifs = 0)."""
    f4d.require_file(path, f"end-mer CSV for sample {sample}")
    df = pd.read_csv(path)
    if "mer" not in df.columns or METRIC not in df.columns:
        raise f4d.InputError(
            f"{path}: required columns 'mer' and '{METRIC}' not found "
            f"(has {list(df.columns)}); count/frequency fallbacks are not allowed"
        )
    mers = df["mer"].astype(str).str.strip().str.upper()
    bad = sorted(set(mers) - VALID_MERS)[0:10]
    if bad:
        raise f4d.InputError(f"{path}: invalid 4-mer label(s) {bad}")
    if mers.duplicated().any():
        dup = sorted(mers[mers.duplicated()].unique())[:10]
        raise f4d.InputError(f"{path}: duplicated 4-mer row(s) {dup}")
    values = pd.to_numeric(df[METRIC], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise f4d.InputError(f"{path}: non-finite {METRIC} values")
    if (values < 0).any():
        raise f4d.InputError(f"{path}: negative {METRIC} values")
    total = float(values.sum())
    if abs(total - 100.0) > SUM_TOLERANCE:
        raise f4d.InputError(
            f"{path}: {METRIC} sums to {total:.2f}, expected ~100"
        )
    series = pd.Series(0.0, index=ALL_MERS, dtype=float)
    series.loc[mers.tolist()] = values.to_numpy(dtype=float)
    series.name = sample
    return series


def _pairs_from_pairs_table(path: Path, pair_set: str | None, disease: str | None) -> pd.DataFrame:
    """pairs table: one row per pair with single_path / co_path columns."""
    required = ["pair_id", "single_path", "co_path"]
    table = f4d.read_tsv(path, required, "Panel D pairs table")
    table["pair_id"] = table["pair_id"].astype(str).str.strip()
    if pair_set:
        if "pair_set" not in table.columns:
            raise f4d.InputError(f"pairs table {path} has no 'pair_set' column")
        table = table[table["pair_set"].astype(str).str.strip() == pair_set]
    if disease:
        if "disease" not in table.columns:
            raise f4d.InputError(f"pairs table {path} has no 'disease' column")
        table = table[table["disease"].astype(str).str.strip() == disease]
    if table["pair_id"].duplicated().any():
        bad = sorted(table.loc[table["pair_id"].duplicated(), "pair_id"].unique())[:10]
        raise f4d.InputError(f"pairs table {path} has duplicate pair_id values {bad}")
    if table.empty:
        raise f4d.InputError(f"pairs table {path} has no rows left after filtering")
    base = path.parent
    rows = []
    for row in table.itertuples(index=False):
        rows.append({
            "pair_id": row.pair_id,
            "Single": Path(str(row.single_path)) if Path(str(row.single_path)).is_absolute()
            else base / str(row.single_path),
            "Co-extraction": Path(str(row.co_path)) if Path(str(row.co_path)).is_absolute()
            else base / str(row.co_path),
        })
    rows_df = pd.DataFrame(rows)
    _check_duplicate_paths(rows_df, "pairs table")
    return rows_df


def _check_duplicate_paths(rows: pd.DataFrame, what: str) -> None:
    seen: dict[str, str] = {}
    for record in rows.to_dict("records"):
        for col in ("Single", "Co-extraction"):
            name = str(record[col])
            key = f"{col}:{record['pair_id']}"
            if name in seen and seen[name] != key:
                raise f4d.InputError(
                    f"{what}: the same end-mer CSV is used twice ({name})"
                )
            seen[name] = key


def _stem_of(path: Path) -> str:
    name = path.name
    for suffix in (".recal.end_mer.csv", ".end_mer.csv", ".csv"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _pair_sort_key(pair_id: str) -> tuple[int, str]:
    text = str(pair_id)
    digits = "".join(ch for ch in text.split(".")[0] if ch.isdigit())
    return (int(digits) if digits else 10**9, text)


def align_pair_arms(arms: dict[str, dict[str, Path]], what: str) -> pd.DataFrame:
    """Keep whole pairs only; name every pair that is missing one arm."""
    complete, incomplete = [], []
    for pair_id in sorted(arms, key=_pair_sort_key):
        slot = arms[pair_id]
        if "Single" in slot and "Co-extraction" in slot:
            complete.append({
                "pair_id": pair_id,
                "Single": slot["Single"],
                "Co-extraction": slot["Co-extraction"],
            })
        else:
            incomplete.append(pair_id)
    if incomplete:
        print(
            f"[paired differential] {what}: dropped {len(incomplete)} incomplete "
            f"pair(s) missing one arm: {incomplete[:20]}",
            file=sys.stderr,
        )
    if not complete:
        raise f4d.InputError(f"{what}: no complete cfDNA/CoDNA pair")
    return pd.DataFrame(complete)


def build_pairs_from_dir(endmer_dir: Path) -> pd.DataFrame:
    """Pair the end-mer CSVs under a directory by their file stems.

    Accepted naming: ``cf<id>`` / ``ec<id>`` (or ``co<id>``), and the
    historical ``<id>`` (digit-leading = single extraction) next to
    ``C<id>`` / ``E<id>`` (co-extraction; the letter prefix is dropped).
    """
    f4d.require_dir(endmer_dir, "end-mer directory")
    files = sorted(endmer_dir.glob("*.csv")) or sorted(endmer_dir.glob("*/*.csv"))
    if not files:
        raise f4d.InputError(f"no *.csv end-mer files under {endmer_dir}")
    arms: dict[str, dict[str, Path]] = {}
    for path in files:
        stem = _stem_of(path)
        low = stem.lower()
        if low.startswith(("cf", "ec", "co")):
            arm = "Single" if low.startswith("cf") else "Co-extraction"
            pair_id = stem[2:]
        elif stem and (stem[0].isdigit() or stem[0].isalpha()):
            arm = classify_sample(stem)
            pair_id = get_pair_id(stem)
        else:
            raise f4d.InputError(
                f"cannot derive a pair id from file {path.name}; pass --queue or "
                "--pairs with explicit pair_id/extraction_method"
            )
        if not pair_id:
            raise f4d.InputError(f"cannot derive a pair id from file {path.name}")
        slot = arms.setdefault(pair_id, {})
        if arm in slot:
            raise f4d.InputError(
                f"end-mer directory {endmer_dir}: pair {pair_id} has two "
                f"{arm} files ({slot[arm].name}, {path.name})"
            )
        slot[arm] = path
    return align_pair_arms(arms, f"end-mer directory {endmer_dir}")


def build_pairs_from_queue(path: Path, disease: str | None = None) -> pd.DataFrame:
    """Pair the samples of a queue manifest by pair_id / extraction_method."""
    q = f4d.load_queue_manifest(path)
    if "endmer_csv" not in q.columns:
        raise f4d.InputError(f"queue {path} has no 'endmer_csv' column")
    if disease is not None:
        if "disease_group" not in q.columns:
            raise f4d.InputError(f"queue {path} has no 'disease_group' column")
        q = q[q["disease_group"].astype(str).str.strip() == disease]
        if q.empty:
            raise f4d.InputError(
                f"queue {path} has no rows with disease_group {disease!r}"
            )
    arms: dict[str, dict[str, Path]] = {}
    for row in q.to_dict("records"):
        csv = str(row["endmer_csv"]).strip()
        if not csv:
            raise f4d.InputError(
                f"queue row for sample {row['sample_id']} has an empty endmer_csv cell"
            )
        csv_path = Path(csv)
        if not csv_path.is_absolute():
            csv_path = path.parent / csv_path
        label = {"cfDNA": "Single", "CoDNA": "Co-extraction"}[
            f4d.normalize_arm(row["extraction_method"])
        ]
        arms.setdefault(str(row["pair_id"]).strip(), {})[label] = csv_path
    return align_pair_arms(arms, f"queue {path}")


def compute_paired_table(
    pairs: pd.DataFrame,
    metric: str = METRIC,
    alpha: float = DEFAULT_ALPHA,
    min_fc: float = DEFAULT_MIN_FC,
) -> tuple[pd.DataFrame, int]:
    """Paired statistics for every 4-mer over the complete pairs.

    ``pairs`` holds one row per complete pair with ``pair_id`` / ``Single`` /
    ``Co-extraction`` (path) columns.  Returns the 256-row differential table
    sorted by ``pvalue_ttest`` ascending and the number of pairs used.
    """
    if metric != METRIC:
        raise f4d.InputError(f"unsupported metric {metric!r}; expected {METRIC!r}")
    n_pairs = len(pairs)
    if n_pairs < 2:
        raise f4d.InputError(
            f"paired differential needs at least 2 complete pairs (got {n_pairs})"
        )
    single_rows, co_rows = [], []
    for record in pairs.to_dict("records"):
        pair_id = str(record["pair_id"])
        single_rows.append(_load_values(Path(record["Single"]), f"{pair_id}|Single"))
        co_rows.append(_load_values(Path(record["Co-extraction"]), f"{pair_id}|Co-extraction"))
    single = pd.DataFrame(single_rows, index=pairs["pair_id"].tolist())[ALL_MERS].to_numpy(dtype=float)
    co = pd.DataFrame(co_rows, index=pairs["pair_id"].tolist())[ALL_MERS].to_numpy(dtype=float)

    diffs = co - single                      # pairs x 256, CoDNA - cfDNA
    mean_s = single.mean(axis=0)
    mean_c = co.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pval_t = stats.ttest_rel(co, single, axis=0).pvalue
    # Zero-variance motifs give NaN; the reference implementation treats
    # them as p = 1.0 so BH keeps its all-finite contract.
    pval_t = np.where(np.isfinite(pval_t), pval_t, 1.0)
    pval_w = np.ones(len(ALL_MERS), dtype=float)
    for pos in range(len(ALL_MERS)):
        column = diffs[:, pos]
        if np.all(column == 0):
            continue
        try:
            pval_w[pos] = float(stats.wilcoxon(column, alternative="two-sided").pvalue)
        except ValueError:
            pval_w[pos] = 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        log2fc = np.where(mean_s > 0, np.log2(mean_c / np.where(mean_s > 0, mean_s, 1.0)), 0.0)
    neglog10p = np.where(pval_t > 0, -np.log10(np.where(pval_t > 0, pval_t, 1.0)), 50.0)
    table = pd.DataFrame({
        "mer": ALL_MERS,
        "mean_cfDNA": mean_s,
        "mean_CoDNA": mean_c,
        "mean_diff": diffs.mean(axis=0),
        "log2fc": log2fc,
        "pvalue_ttest": pval_t,
        "pvalue_wilcoxon": pval_w,
    })
    # The BH family is the full set of 256 motifs for each test separately.
    table["bh_q_ttest"] = f4d.bh_adjust([float(v) for v in table["pvalue_ttest"]])
    table["bh_q_wilcoxon"] = f4d.bh_adjust([float(v) for v in table["pvalue_wilcoxon"]])
    table["neglog10p"] = neglog10p
    fc_thresh = float(np.log2(min_fc))
    p_thresh = -np.log10(alpha)
    table["sig"] = SIG_NS
    up = (table["neglog10p"] >= p_thresh) & (table["log2fc"] > fc_thresh)
    down = (table["neglog10p"] >= p_thresh) & (table["log2fc"] < -fc_thresh)
    table.loc[up, "sig"] = SIG_UP_CODNA
    table.loc[down, "sig"] = SIG_UP_CFDNA
    table = table.sort_values("pvalue_ttest", kind="mergesort").reset_index(drop=True)
    return table, n_pairs


def resolve_pairs(
    pairs_tsv: Path | None,
    queue_tsv: Path | None,
    endmer_dir: Path | None,
    pair_set: str | None = None,
    disease: str | None = None,
) -> pd.DataFrame:
    """Build the complete-pair table from exactly one input mode."""
    given = [name for name, value in (
        ("--pairs", pairs_tsv), ("--queue", queue_tsv), ("--endmer-dir", endmer_dir),
    ) if value is not None]
    if len(given) != 1:
        raise f4d.InputError(
            "pass exactly one of --pairs, --queue or --endmer-dir "
            f"(got {given or 'none'})"
        )
    if pair_set is not None and pairs_tsv is None:
        raise f4d.InputError("--pair-set only applies to --pairs")
    if pairs_tsv is not None:
        return _pairs_from_pairs_table(pairs_tsv, pair_set, disease)
    if queue_tsv is not None:
        return build_pairs_from_queue(queue_tsv, disease=disease)
    return build_pairs_from_dir(endmer_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired differential 5' end 4-mer table (cfDNA vs CoDNA)"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pairs", type=Path, default=None,
                        help="pairs table with pair_id / single_path / co_path columns")
    source.add_argument("--queue", type=Path, default=None,
                        help="sample queue with pair_id / extraction_method / endmer_csv")
    source.add_argument("--endmer-dir", type=Path, default=None,
                        help="directory of *.end_mer.csv files (cf<id>/ec<id> or <id>/C<id>)")
    parser.add_argument("--pair-set", default=None,
                        help="keep one pair_set value of the pairs table")
    parser.add_argument("--disease", default=None,
                        help="keep one disease value (pairs table or queue disease_group)")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help="p-value threshold of the sig label")
    parser.add_argument("--min-fc", type=float, default=DEFAULT_MIN_FC,
                        help="fold-change threshold of the sig label")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if not (0.0 < args.alpha < 1.0):
            raise f4d.InputError("--alpha must lie strictly between 0 and 1")
        if args.min_fc <= 1.0:
            raise f4d.InputError("--min-fc must be greater than 1")
        pairs = resolve_pairs(
            args.pairs, args.queue, args.endmer_dir,
            pair_set=args.pair_set, disease=args.disease,
        )
        table, n_pairs = compute_paired_table(pairs, alpha=args.alpha, min_fc=args.min_fc)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and not args.overwrite:
            raise f4d.InputError(
                f"output file {out} already exists; pass --overwrite to replace it"
            )
        f4d.save_table(table, out)
    except f4d.InputError as exc:
        print(f"[ERROR] paired differential: {exc}", file=sys.stderr)
        return 2
    print(f"pairs: {n_pairs}")
    print(f"motifs: {len(table)}")
    print(f"sig_{SIG_UP_CODNA}: {int((table['sig'] == SIG_UP_CODNA).sum())}")
    print(f"sig_{SIG_UP_CFDNA}: {int((table['sig'] == SIG_UP_CFDNA).sum())}")
    print(f"out: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
