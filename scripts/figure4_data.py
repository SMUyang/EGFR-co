#!/usr/bin/env python3
"""Shared real-input loading, pairing, and statistics helpers for figure panels.

Every helper fails fast with :class:`InputError` (explaining exactly what is
missing or malformed) instead of falling back to simulated, calibrated, or
demo data.  Panels must render only what these helpers return.

Design rules enforced here:
  * Missing input files / required columns / arms -> InputError (non-zero exit).
  * Duplicate (pair, arm) rows -> InputError (never silently keep="first").
  * Missing arm of a pair -> the WHOLE pair is dropped and reported.
  * Non-finite values where a finite number is required -> InputError.
  * Paired tests return raw p, statistic, n, and the test definition; a
    degenerate test (all-zero differences, n below minimum) raises InputError
    instead of being labelled significant.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Extraction-arm aliases accepted in manifests / QC tables.  Anything outside
# these sets is an error, never a guess.
ARM_ALIASES = {
    "cfDNA": {"single", "cf", "cfdna", "cfdna only", "s"},
    "CoDNA": {"co-extraction", "co", "codna", "cfdna+evdna", "cfdna+ev", "c"},
}


class InputError(RuntimeError):
    """Raised when a required real input is missing, malformed, or insufficient."""


def require_file(path: str | Path, what: str) -> Path:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"{what}: file not found: {p}")
    return p


def require_dir(path: str | Path, what: str) -> Path:
    p = Path(path)
    if not p.is_dir():
        raise InputError(f"{what}: directory not found: {p}")
    return p


def read_tsv(path: str | Path, required: list[str], what: str) -> pd.DataFrame:
    """Read a TSV and assert required columns exist."""
    p = require_file(path, what)
    try:
        df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, na_values=["", "NA", "NaN"])
    except Exception as exc:  # unreadable / not a TSV
        raise InputError(f"{what}: cannot parse TSV {p}: {exc}") from exc
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise InputError(
            f"{what}: {p} is missing required column(s) {missing}; "
            f"found columns: {list(df.columns)}"
        )
    if df.empty:
        raise InputError(f"{what}: {p} contains zero data rows")
    return df


def as_bool(series: pd.Series) -> pd.Series:
    """Robustly coerce a manifest column to boolean.

    Pandas' ``astype(bool)`` maps any non-empty string (including 'False' and
    'No') to True; this helper rejects ambiguous tokens instead of guessing.
    """
    def _one(v):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        text = str(v).strip().lower()
        if text in {"true", "yes", "y", "1"}:
            return True
        if text in {"false", "no", "n", "0"}:
            return False
        raise InputError(f"cannot interpret boolean flag value: {v!r}")

    return series.map(_one)


def normalize_arm(value: object) -> str:
    text = str(value).strip()
    low = text.lower()
    for arm, aliases in ARM_ALIASES.items():
        if low in aliases:
            return arm
    raise InputError(
        f"unknown extraction_method {value!r}; expected one of "
        f"{sorted(ARM_ALIASES['cfDNA'] | ARM_ALIASES['CoDNA'])}"
    )


# ── Picard insert-size histograms ──────────────────────────────────────────


def parse_picard_histogram(path: str | Path) -> dict[int, float]:
    """Parse the ``## HISTOGRAM`` section of a Picard ``insert_size.txt``.

    Returns the full {insert_size: count} mapping of the histogram exactly as
    written (no truncation).  The histogram total is the denominator used for
    all downstream fractions.
    """
    p = require_file(path, "Picard insert-size histogram")
    hist: dict[int, float] = {}
    in_hist = False
    try:
        with p.open() as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith("## HISTOGRAM"):
                    in_hist = True
                    continue
                if not in_hist or stripped.startswith("#") or not stripped:
                    continue
                parts = stripped.split("\t")
                if len(parts) < 2:
                    continue
                try:
                    size = int(parts[0])
                    count = float(parts[1])
                except ValueError:
                    continue  # header row ("insert_size\tcount") or footer noise
                if size < 0:
                    raise InputError(f"{p}: negative insert size {size}")
                if not math.isfinite(count) or count < 0:
                    raise InputError(f"{p}: invalid count {parts[1]!r} at size {size}")
                hist[size] = count
    except OSError as exc:
        raise InputError(f"{p}: cannot read file: {exc}") from exc
    if not in_hist:
        raise InputError(f"{p}: no '## HISTOGRAM' section found")
    if not hist:
        raise InputError(f"{p}: histogram section is empty")
    total = sum(hist.values())
    if total <= 0:
        raise InputError(f"{p}: histogram total count is {total}")
    return hist


# Fragment-length bins as half-open [lo, hi) integer ranges.  For integer
# insert sizes this is exactly the closed-interval semantics 90-150, 151-220,
# 221-500 used across the manuscript.
LENGTH_BINS = [("90-150", 90, 151), ("151-220", 151, 221), ("221-500", 221, 501)]


def bin_length_counts(hist: dict[int, float], bins=LENGTH_BINS) -> list[dict]:
    """Per-bin absolute counts and fractions.

    The fraction denominator is the total of the *entire* parsed histogram
    (all insert sizes, including those outside every bin), so the three bin
    fractions of one sample never sum to more than 1 and are not rescaled.
    """
    total = sum(hist.values())
    if total <= 0:
        raise InputError("histogram total must be positive")
    rows = []
    for label, lo, hi in bins:
        count = sum(v for s, v in hist.items() if lo <= s < hi)
        frac = count / total
        rows.append({"length_bin": label, "count": count, "fraction": frac})
    return rows


# ── Pairing ─────────────────────────────────────────────────────────────────


def align_paired(
    df: pd.DataFrame,
    pair_col: str,
    arm_col: str,
    value_cols: list[str],
    what: str,
) -> tuple[pd.DataFrame, list[str]]:
    """One-to-one align paired arms by pair id.

    * Duplicate (pair, arm) rows -> InputError (they usually mean several
      layers or batches were collapsed together).
    * Pairs missing either arm are dropped WHOLE and reported by name; values
      are never dropped independently per arm (no separate dropna).
    Returns (wide DataFrame indexed by pair id with (arm, value) columns,
    list of dropped pair ids).
    """
    dup = df.duplicated(subset=[pair_col, arm_col], keep=False)
    if dup.any():
        bad = df.loc[dup, [pair_col, arm_col]].drop_duplicates().values.tolist()[:10]
        raise InputError(
            f"{what}: duplicate (pair, arm) rows for {bad}; "
            "each pair must have at most one row per extraction arm"
        )
    counts = df.groupby(pair_col)[arm_col].nunique()
    incomplete = sorted(counts[counts < 2].index.tolist())
    wide = df.pivot(index=pair_col, columns=arm_col, values=value_cols)
    if incomplete:
        wide = wide.drop(index=incomplete)
    if wide.empty:
        raise InputError(
            f"{what}: no complete pairs remain after whole-pair alignment "
            f"(dropped: {incomplete[:10]})"
        )
    return wide, incomplete


# ── Statistics ──────────────────────────────────────────────────────────────

WILCOXON_DEF = "paired two-sided Wilcoxon signed-rank (zero_method='wilcox')"


def paired_wilcoxon(co: np.ndarray, single: np.ndarray, what: str, min_n: int = 3) -> dict:
    """Paired Wilcoxon on co - single differences with explicit failure causes."""
    co = np.asarray(co, dtype=float)
    single = np.asarray(single, dtype=float)
    if co.shape != single.shape:
        raise InputError(f"{what}: arm vectors differ in length ({co.shape} vs {single.shape})")
    if not (np.isfinite(co).all() and np.isfinite(single).all()):
        raise InputError(f"{what}: non-finite values in paired input")
    n = len(co)
    if n < min_n:
        raise InputError(f"{what}: only {n} complete pair(s), need >= {min_n}")
    delta = co - single
    if np.all(delta == 0):
        raise InputError(
            f"{what}: all paired differences are exactly zero — test is degenerate; "
            "refusing to assign a p-value"
        )
    try:
        stat, p = stats.wilcoxon(delta, zero_method="wilcox", alternative="two-sided")
    except ValueError as exc:
        raise InputError(f"{what}: Wilcoxon test failed: {exc}") from exc
    if not (math.isfinite(float(p)) and math.isfinite(float(stat))):
        raise InputError(f"{what}: Wilcoxon returned non-finite result (p={p})")
    return {"n": int(n), "statistic": float(stat), "p": float(p), "test": WILCOXON_DEF}


def bh_adjust(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg q-values over the FULL family passed in.

    The caller defines the family (all tests in one output table).  Never
    adjust a hand-picked subset and present it as the family-wise FDR.
    """
    p = np.asarray(pvals, dtype=float)
    if not np.isfinite(p).all():
        raise InputError("BH adjustment requires finite raw p-values")
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(m)
    out[order] = q
    return out.tolist()


def format_p(p: float) -> str:
    if p is None or not math.isfinite(float(p)):
        return "p=NA"
    p = float(p)
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


# ── Output protection ───────────────────────────────────────────────────────


def guard_output_dir(out_dir: str | Path, overwrite: bool) -> Path:
    """Refuse to write into a non-empty existing output directory.

    Formal runs therefore never clobber earlier results unless ``--overwrite``
    is passed explicitly.
    """
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise InputError(
            f"output directory {out} already exists and is not empty; "
            "pass --overwrite to replace it, or choose a new --out path"
        )
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_table(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    p = Path(path)
    df.to_csv(p, sep="\t", index=index)
    return p


# ── Sample-queue manifest (queue.template.tsv contract) ─────────────────────

QUEUE_REQUIRED_COLUMNS = ["sample_id", "pair_id", "extraction_method"]


def load_queue_manifest(path: str | Path) -> pd.DataFrame:
    """Load a sample queue TSV (queue.template.tsv contract) with hard checks."""
    df = read_tsv(path, QUEUE_REQUIRED_COLUMNS, "sample queue")
    dup_sample = df["sample_id"].duplicated(keep=False)
    if dup_sample.any():
        bad = sorted(df.loc[dup_sample, "sample_id"].unique().tolist())[:10]
        raise InputError(f"sample queue: duplicate sample_id values {bad}")
    dup_arm = df.duplicated(subset=["pair_id", "extraction_method"], keep=False)
    if dup_arm.any():
        bad = (
            df.loc[dup_arm, ["pair_id", "extraction_method"]]
            .drop_duplicates().values.tolist()[:10]
        )
        raise InputError(
            f"sample queue: duplicate (pair_id, extraction_method) rows {bad}"
        )
    for value in df["extraction_method"].unique():
        normalize_arm(value)  # raises on unknown method names
    return df


def queue_to_paths(df: pd.DataFrame, col: str) -> dict[str, str]:
    """Map sample_id -> path from an optional queue column; missing cells skipped."""
    if col not in df.columns:
        raise InputError(f"sample queue has no '{col}' column")
    sub = df[df[col].notna() & (df[col].astype(str).str.strip() != "")]
    return dict(zip(sub["sample_id"].astype(str), sub[col].astype(str)))


# ── Pair alias tables and cohort pair filters ──────────────────────────────


def load_pair_alias_map(path: str | Path | None) -> dict[str, str]:
    """Load an alias_id -> pair_id mapping for legacy sample names.

    Accepted layouts (header-driven, fail-fast):
      * columns ``alias_id`` + ``pair_id`` (two-column alias table)
      * columns ``source`` + ``sample`` + ``pair_id`` + ``arm`` (audit-style
        export; the ``sample`` column carries the alias)

    A duplicate alias mapping to two different pair ids is an error — never
    last-write-wins.  ``path=None`` returns an empty map (feature unused).
    """
    if path is None:
        return {}
    df = read_tsv(path, ["pair_id"], "pair alias table")
    if "alias_id" in df.columns:
        aliases = df["alias_id"].astype(str).str.strip()
    elif {"source", "sample", "arm"}.issubset(df.columns):
        aliases = df["sample"].astype(str).str.strip()
    elif len(df.columns) == 2:
        aliases = df.iloc[:, 0].astype(str).str.strip()
    else:
        raise InputError(
            "pair alias table: expected columns [alias_id, pair_id] or "
            "[source, sample, pair_id, arm]; "
            f"found columns: {list(df.columns)}"
        )
    pairs = df["pair_id"].astype(str).str.strip()
    mapping: dict[str, str] = {}
    conflicts: list[str] = []
    for alias, pair in zip(aliases.tolist(), pairs.tolist()):
        if alias in mapping and mapping[alias] != pair:
            conflicts.append(alias)
            continue
        mapping[alias] = pair
    if conflicts:
        raise InputError(
            f"pair alias table: alias id(s) {sorted(set(conflicts))[:10]} map to "
            "more than one pair_id"
        )
    return mapping


def resolve_cohort_pair_filter(
    queue_tsv: str | Path | None = None,
    exclude_pairs: str = "",
) -> tuple[set[str] | None, set[str]]:
    """Resolve the cohort pair filter shared by the queue-aware panels.

    Returns ``(queue_pairs, excluded)``:
      * queue_pairs — set of pair ids allowed by a sample-queue manifest
        (queue.template.tsv layout), or ``None`` when no queue was passed
        (no queue-based restriction).
      * excluded    — explicit pair ids parsed from a comma-separated string.
    """
    excluded = {s.strip() for s in str(exclude_pairs or "").split(",") if s.strip()}
    if queue_tsv is None:
        return None, excluded
    q = load_queue_manifest(queue_tsv)
    queue_pairs = set(q["pair_id"].astype(str).str.strip())
    return queue_pairs, excluded
