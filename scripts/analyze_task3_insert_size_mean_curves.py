#!/usr/bin/env python3
"""Plot Task3 insert-size curves in the PON style.

Task3 samples use the fixed mapping cf=Single, ec=Co-extraction, ev=Exosome.
The plot keeps each sample as a faint curve and overlays a group mean curve,
matching the PON insert_size_mean_curves.py visual contract.

Real-input contract: every curve comes from Picard ``insert_size.txt``
histograms.  With no cohort option the histograms come from
``--pb-qc-dir`` (one ``<sample>/insert_size.txt`` per sample, cf/ec/ev
naming).  ``--queue`` (queue.template.tsv layout) or ``--audit-tsv`` +
``--picard-base`` swap in an explicit cohort: the sample list, pair ids and
extraction groups then come from the manifest, so sample names that do not
follow the cf/ec naming are accepted.  ``--pair-alias-tsv`` remaps legacy
sample aliases to canonical pair ids and ``--exclude-pairs`` drops whole
pairs, both before pair alignment.  The fraction denominator is the total of
the parsed histogram (insert sizes 0..max_insert_size) of that sample.  The
three manuscript length bins are the closed intervals 90-150, 151-220 and
221-500 bp (implemented as half-open [lo, hi) integer ranges).  Missing
directories/files, unparsable histograms, or samples that do not follow the
cf/ec naming (in the default mode) abort with a non-zero exit — no
calibrated fallback curves.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon  # noqa: F401  (kept for API compatibility)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


import sys as _sys
import sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import pathconfig as _pc

sys.path.insert(0, str(_P(__file__).resolve().parent))
import figure4_data as f4d

DEFAULT_PB_QC_DIR = _pc.get("pb_qc_dir", "data/pb_qc")
DEFAULT_OUT_DIR = Path("./outputs/task3_insert_size_mean_curves")
GROUP_ORDER = ["Single", "Co-extraction"]
GROUP_COLORS = {
    "Single": "#524682",
    "cfDNA": "#524682",
    "Co-extraction": "#BD507D",
    "CoDNA": "#BD507D",
    "Exosome": "#2A9D8F",
}
GROUP_DISPLAY = {
    "Single": "cfDNA",
    "cfDNA": "cfDNA",
    "Co-extraction": "CoDNA",
    "CoDNA": "CoDNA",
    "Exosome": "Exosome",
}


@dataclass(frozen=True)
class InsertSizeSample:
    sample: str
    insert_sizes: list[int]
    counts: list[int]
    fractions: list[float]
    mean_insert_size: float | None
    group: str | None = None
    pair_id: str | None = None


def classify_task3_sample(sample: str) -> tuple[str, str]:
    name = sample.removesuffix(".recal")
    if len(name) < 3 or name[:2] not in {"cf", "ec", "ev"}:
        raise ValueError(f"Task3 sample must start with cf, ec, or ev: {sample}")
    prefix = name[:2]
    group = {"cf": "Single", "ec": "Co-extraction", "ev": "Exosome"}[prefix]
    return group, name


def parse_insert_size_file(
    path: Path, max_insert_size: int, *, sample_name: str | None = None
) -> InsertSizeSample:
    mean_insert_size: float | None = None
    insert_sizes: list[int] = []
    counts: list[int] = []
    in_histogram = False
    metric_header: list[str] | None = None

    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("## HISTOGRAM"):
            in_histogram = True
            continue
        if line.startswith("#"):
            continue

        parts = line.split("\t")
        if in_histogram:
            if parts[0] == "insert_size" or len(parts) < 2:
                continue
            try:
                insert_size = int(parts[0])
                count = int(float(parts[1]))
            except ValueError:
                continue
            if 0 <= insert_size <= max_insert_size:
                insert_sizes.append(insert_size)
                counts.append(count)
            continue

        if "MEAN_INSERT_SIZE" in parts:
            metric_header = parts
            continue
        if metric_header is not None and mean_insert_size is None:
            try:
                mean_index = metric_header.index("MEAN_INSERT_SIZE")
                mean_insert_size = float(parts[mean_index])
            except (ValueError, IndexError):
                pass

    total = sum(counts)
    fractions = [count / total for count in counts] if total else [0.0 for _ in counts]
    return InsertSizeSample(
        sample=sample_name if sample_name is not None else path.parent.name,
        insert_sizes=insert_sizes,
        counts=counts,
        fractions=fractions,
        mean_insert_size=mean_insert_size,
    )


def discover_insert_size_files(pb_qc_dir: Path) -> list[Path]:
    if not pb_qc_dir.exists():
        raise FileNotFoundError(f"pb_qc directory not found: {pb_qc_dir}")
    paths = sorted(pb_qc_dir.glob("*/insert_size.txt"))
    if not paths:
        raise RuntimeError(f"No insert_size.txt files found under {pb_qc_dir}")
    return paths


def load_samples(pb_qc_dir: Path, max_insert_size: int) -> list[InsertSizeSample]:
    """Load every real Picard histogram; any problem aborts with a message."""
    f4d.require_dir(pb_qc_dir, "Panel B pb_qc")
    samples: list[InsertSizeSample] = []
    unparseable: list[str] = []
    for path in discover_insert_size_files(pb_qc_dir):
        sample = parse_insert_size_file(path, max_insert_size=max_insert_size)
        if not sample.insert_sizes or sum(sample.counts) <= 0:
            unparseable.append(str(path))
            continue
        try:
            classify_task3_sample(sample.sample)
        except ValueError as exc:
            raise f4d.InputError(f"Panel B: {exc}") from exc
        samples.append(sample)
    if unparseable:
        raise f4d.InputError(
            f"Panel B: histogram files with no usable rows under {pb_qc_dir}: "
            f"{unparseable[:10]}"
        )
    if not samples:
        raise f4d.InputError(
            f"Panel B: no usable insert_size.txt files under {pb_qc_dir}"
        )
    return samples


# ── manifest-driven cohorts (queue / audit) ─────────────────────────────────

QUEUE_ARM_GROUP = {"cfDNA": "Single", "CoDNA": "Co-extraction"}
AUDIT_METHOD_GROUP = {
    "cfDNA only": "Single", "cfDNA+evDNA": "Co-extraction",
    "Single": "Single", "Co-extraction": "Co-extraction",
    "cfDNA": "Single", "CoDNA": "Co-extraction",
}
AUDIT_BATCH_DIR_MAP = {
    "co_raw": "bam_qc_endmer",
    "b2_single": "bam_qc_endmer_b2",
    "first_FQ": "bam_qc_endmer_first_FQ",
}
# Batch priority for resolving the same (pair_key, extraction_method) reported
# under two source batches in the cohort audit table — identical ordering to
# panel_c_fragment_bins.BATCH_PRIORITY so one audit manifest drives both panels.
AUDIT_BATCH_PRIORITY = {"co_raw": 0, "b2_single": 1, "first_FQ": 2}


def resolve_sample_labels(sample: InsertSizeSample) -> tuple[str, str, str]:
    """(group, sample_id, pair_id) for the curve / length-bin tables.

    Manifest fields (cohort modes) win; the plain --pb-qc-dir mode keeps the
    historical labels and an empty pair_id, so pair alignment below still
    derives the key by digit extraction — byte-for-byte the old behaviour.
    """
    if sample.group is not None:
        pair = (sample.pair_id or "").strip()
        return sample.group, sample.sample.removesuffix(".recal"), pair
    group, name = classify_task3_sample(sample.sample)
    return group, name, ""


def _pair_key_series(frame: pd.DataFrame) -> pd.Series:
    """Pair key per row: explicit manifest pair_id, else digits of sample_id."""
    if "pair_id" in frame.columns:
        explicit = frame["pair_id"].astype(str).str.strip()
    else:
        explicit = pd.Series("", index=frame.index)
    digits = frame["sample_id"].astype(str).str.extract(r"(\d+)")[0]
    return explicit.where(explicit != "", digits)


def _histogram_candidates(pb_qc_dir: Path, sample_id: str) -> list[Path]:
    """Documented pb_qc layouts for a manifest sample id."""
    base = Path(pb_qc_dir)
    return [
        base / sample_id / "insert_size.txt",
        base / f"{sample_id}.insert_size.txt",
        base / f"{sample_id}.recal" / "insert_size.txt",
    ]


def load_cohort_samples(
    pb_qc_dir: Path,
    queue_tsv: Path | None = None,
    audit_tsv: Path | None = None,
    picard_base: Path | None = None,
    disease: str | None = None,
    max_insert_size: int = 1000,
    alias_map: dict[str, str] | None = None,
    exclude_pairs: set[str] | None = None,
) -> tuple[list[InsertSizeSample], list[str]]:
    """Cohort-driven histogram loading (queue or audit manifest).

    Exactly one of ``queue_tsv`` / ``audit_tsv`` selects the manifest; with
    neither, this falls back to the plain ``--pb-qc-dir`` discovery of
    :func:`load_samples` (identical behaviour) and then applies the alias
    remap / pair exclusions.  ``alias_map`` (alias_id -> pair_id) replaces a
    sample's pair key before pairing; ``exclude_pairs`` drops whole pairs.
    """
    alias_map = alias_map or {}
    exclude_pairs = set(exclude_pairs or set())
    notes: list[str] = []
    if queue_tsv is not None and audit_tsv is not None:
        raise f4d.InputError("Panel B: pass --queue or --audit-tsv, not both")
    if disease is not None and queue_tsv is None and audit_tsv is None:
        raise f4d.InputError("Panel B: --disease needs --queue or --audit-tsv")
    if picard_base is not None and audit_tsv is None:
        raise f4d.InputError("Panel B: --picard-base only applies to --audit-tsv")

    if queue_tsv is None and audit_tsv is None:
        samples = load_samples(pb_qc_dir, max_insert_size=max_insert_size)
        if alias_map or exclude_pairs:
            samples = _apply_pair_filters(samples, alias_map, exclude_pairs, notes)
            if not samples:
                raise f4d.InputError("Panel B: no samples left after pair filtering")
        return samples, notes

    pending: list[tuple[str, str, str, Path]] = []  # sample_id, group, pair_id, path
    if queue_tsv is not None:
        q = f4d.load_queue_manifest(queue_tsv)
        if disease is not None:
            if "disease_group" not in q.columns:
                raise f4d.InputError(
                    f"Panel B: queue {queue_tsv} has no 'disease_group' column"
                )
            before = len(q)
            q = q[q["disease_group"].astype(str).str.strip() == disease]
            if q.empty:
                raise f4d.InputError(
                    f"Panel B: queue {queue_tsv} has no rows with disease_group {disease!r}"
                )
            notes.append(f"queue disease filter {disease!r}: {len(q)}/{before} rows")
        queue_dir = Path(queue_tsv).resolve().parent
        for row in q.to_dict("records"):
            arm = f4d.normalize_arm(row["extraction_method"])
            group = QUEUE_ARM_GROUP.get(arm)
            if group is None:
                raise f4d.InputError(
                    f"Panel B: queue extraction_method {row['extraction_method']!r} "
                    "has no cfDNA/CoDNA mapping"
                )
            sample_id = str(row["sample_id"]).strip()
            pair_id = str(row["pair_id"]).strip()
            explicit = ""
            if "insert_size_txt" in q.columns:
                explicit = str(row.get("insert_size_txt") or "").strip()
            if explicit:
                p = Path(explicit)
                path = p if p.is_absolute() else queue_dir / p
            else:
                candidates = _histogram_candidates(pb_qc_dir, sample_id)
                path = next((c for c in candidates if c.is_file()), candidates[0])
            pending.append((sample_id, group, pair_id, path))
        notes.append(f"cohort source: sample queue {queue_tsv} ({len(pending)} rows)")
    else:
        assert audit_tsv is not None
        audit_path = Path(audit_tsv)
        if not audit_path.is_file():
            raise f4d.InputError(f"Panel B: audit TSV {audit_path} not found")
        raw = pd.read_csv(audit_path, sep="\t")
        col = "included_in_strict_replacement_queue"
        if col not in raw.columns:
            col = "included_after_exclusions"
        if col not in raw.columns:
            raise f4d.InputError(
                "Panel B: audit TSV has neither 'included_in_strict_replacement_queue' "
                "nor 'included_after_exclusions' column"
            )
        keep = f4d.as_bool(raw[col])
        notes.append(
            f"cohort source: audit {audit_path} ({col} == True, {int(keep.sum())}/{len(raw)} rows)"
        )
        df = raw[keep].copy()
        need = ["source_sample", "pair_key", "disease_group",
                "extraction_method", "source_batch"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise f4d.InputError(f"Panel B: audit TSV missing columns {missing}")
        disease = disease if disease is not None else "Cancer"
        before = len(df)
        df = df[df["disease_group"].astype(str).str.strip() == disease]
        if df.empty:
            raise f4d.InputError(
                f"Panel B: audit TSV has no included rows with disease_group {disease!r}"
            )
        notes.append(f"audit disease filter {disease!r}: {len(df)}/{before} rows")
        # The full cohort audit table can carry the same (pair_key, arm) under
        # two source batches (co_raw vs its b2_single re-sequencing); resolve
        # those with the shared co_raw > b2_single > first_FQ priority instead
        # of failing pair alignment downstream on duplicate (pair, arm) rows.
        dup = df.duplicated(subset=["pair_key", "extraction_method"], keep=False)
        if dup.any():
            unknown = set(df.loc[dup, "source_batch"].astype(str)) - set(AUDIT_BATCH_PRIORITY)
            if unknown:
                raise f4d.InputError(
                    f"Panel B: duplicate (pair_key, extraction_method) rows with "
                    f"unknown source_batch values {sorted(unknown)}; known "
                    f"batches: {sorted(AUDIT_BATCH_PRIORITY)}"
                )
            df = df.assign(_prio=df["source_batch"].astype(str).map(AUDIT_BATCH_PRIORITY))
            df = df.sort_values(["pair_key", "extraction_method", "_prio"], kind="stable")
            n_before_audit = len(df)
            df = df.drop_duplicates(
                subset=["pair_key", "extraction_method"], keep="first"
            ).drop(columns="_prio")
            notes.append(
                "audit batch dedup co_raw > b2_single > first_FQ "
                f"({n_before_audit} -> {len(df)} rows)"
            )
        if picard_base is None:
            raise f4d.InputError("Panel B: --audit-tsv requires --picard-base")
        base = Path(picard_base)
        for row in df.to_dict("records"):
            method = str(row["extraction_method"]).strip()
            group = AUDIT_METHOD_GROUP.get(method)
            if group is None:
                raise f4d.InputError(
                    f"Panel B: audit extraction_method {method!r} has no known "
                    "Single/Co-extraction mapping"
                )
            batch_dir = AUDIT_BATCH_DIR_MAP.get(str(row["source_batch"]))
            if batch_dir is None:
                raise f4d.InputError(
                    f"Panel B: audit source_batch {row['source_batch']!r} unknown; "
                    f"known: {sorted(AUDIT_BATCH_DIR_MAP)}"
                )
            source = str(row["source_sample"]).strip()
            path = base / batch_dir / "pb_qc" / f"{source}.recal" / "insert_size.txt"
            pending.append((source, group, str(row["pair_key"]).strip(), path))
        notes.append(f"picard base: {picard_base}")

    samples: list[InsertSizeSample] = []
    missing: list[str] = []
    for sample_id, group, pair_id, path in pending:
        if not path.is_file():
            missing.append(str(path))
            continue
        parsed = parse_insert_size_file(path, max_insert_size=max_insert_size,
                                        sample_name=sample_id)
        if not parsed.insert_sizes or sum(parsed.counts) <= 0:
            raise f4d.InputError(f"Panel B: histogram has no usable rows: {path}")
        if parsed.mean_insert_size is None:
            raise f4d.InputError(
                f"Panel B: MEAN_INSERT_SIZE missing from the Picard METRICS section "
                f"of {path} — refusing to pair on partial metrics"
            )
        samples.append(InsertSizeSample(
            sample=sample_id, insert_sizes=parsed.insert_sizes,
            counts=parsed.counts, fractions=parsed.fractions,
            mean_insert_size=parsed.mean_insert_size,
            group=group, pair_id=pair_id,
        ))
    if missing:
        raise f4d.InputError(
            f"Panel B: missing insert_size.txt for {len(missing)} cohort sample(s) — "
            f"refusing to skip them silently; first few: {missing[:5]}"
        )
    if not samples:
        raise f4d.InputError("Panel B: manifest cohort produced no samples")
    samples = _apply_pair_filters(samples, alias_map, exclude_pairs, notes)
    if not samples:
        raise f4d.InputError("Panel B: no samples left after pair filtering")
    return samples, notes


def sample_pair_key(sample: InsertSizeSample) -> str:
    """Pair alignment key: manifest pair_id if present, else digits of the name."""
    if sample.pair_id:
        return sample.pair_id.strip()
    name = sample.sample.removesuffix(".recal")
    match = re.search(r"(\d+)", name)
    return match.group(1) if match else ""


def _apply_pair_filters(
    samples: list[InsertSizeSample],
    alias_map: dict[str, str],
    exclude_pairs: set[str],
    notes: list[str],
) -> list[InsertSizeSample]:
    """Alias-remap then drop excluded pairs (whole pairs, before alignment)."""
    kept: list[InsertSizeSample] = []
    n_alias = 0
    for sample in samples:
        key = sample_pair_key(sample)
        if key and key in alias_map and alias_map[key] != key:
            key = alias_map[key]
            n_alias += 1
            # carry the remapped key in the manifest slot so pair alignment
            # (resolve_sample_labels / _pair_key_series) uses it from now on
            group = sample.group
            if group is None:
                group = classify_task3_sample(sample.sample)[0]
            sample = InsertSizeSample(
                sample=sample.sample, insert_sizes=sample.insert_sizes,
                counts=sample.counts, fractions=sample.fractions,
                mean_insert_size=sample.mean_insert_size,
                group=group, pair_id=key,
            )
        if key and key in exclude_pairs:
            continue
        kept.append(sample)
    if n_alias:
        notes.append(f"pair alias remap applied to {n_alias} sample(s)")
    if exclude_pairs:
        notes.append(f"exclude-pairs dropped pairs: {sorted(exclude_pairs)}")
    return kept


def _curve_grid(samples: list[InsertSizeSample], max_insert_size: int, min_insert_size: int) -> list[int]:
    observed = [size for sample in samples for size in sample.insert_sizes if size <= max_insert_size]
    if not observed:
        return []
    return list(range(min_insert_size, min(max_insert_size, max(observed)) + 1))


def build_task3_curve_table(
    samples: list[InsertSizeSample], max_insert_size: int, min_insert_size: int = 0
) -> pd.DataFrame:
    grid = _curve_grid(samples, max_insert_size=max_insert_size, min_insert_size=min_insert_size)
    rows: list[dict[str, object]] = []
    for sample in samples:
        group, sample_id, pair_id = resolve_sample_labels(sample)
        counts = dict(zip(sample.insert_sizes, sample.counts, strict=True))
        fractions = dict(zip(sample.insert_sizes, sample.fractions, strict=True))
        for insert_size in grid:
            rows.append(
                {
                    "sample": sample.sample,
                    "sample_id": sample_id,
                    "pair_id": pair_id,
                    "group": group,
                    "insert_size": insert_size,
                    "count": counts.get(insert_size, 0),
                    "fraction": fractions.get(insert_size, 0.0),
                    "mean_insert_size": sample.mean_insert_size,
                }
            )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["group"] = pd.Categorical(table["group"], categories=GROUP_ORDER, ordered=True)
        table = table.sort_values(["group", "sample", "insert_size"]).reset_index(drop=True)
        table["group"] = table["group"].astype(str)
    return table


def _plot_panel(ax, table: pd.DataFrame, value_col: str, title: str, ylabel: str) -> None:
    use_log = value_col == "count"
    for group in GROUP_ORDER:
        sub = table[table["group"] == group].copy()
        if sub.empty:
            continue
        color = GROUP_COLORS[group]
        values = sub[value_col].astype(float)
        if use_log:
            sub["plot_value"] = np.log10(values.where(values > 0))
        else:
            sub["plot_value"] = values * 100.0
        for _, sample_df in sub.groupby("sample", sort=False):
            ax.plot(
                sample_df["insert_size"],
                sample_df["plot_value"],
                color=color,
                alpha=0.13,
                linewidth=0.75,
                zorder=1,
            )
        mean_curve = sub.groupby("insert_size", as_index=False)["plot_value"].mean()
        ax.plot(
            mean_curve["insert_size"],
            mean_curve["plot_value"],
            color=color,
            linewidth=2.6,
            label=GROUP_DISPLAY.get(group, group),
            zorder=3,
        )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Insert size (bp)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(50, 450)
    ax.grid(alpha=0.22, linewidth=0.6)
    ax.legend(frameon=False)


def _save_figure(fig, out_dir: Path, stem: str, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_task3_overall(table: pd.DataFrame, out_dir: Path, dpi: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    _plot_panel(ax, table, "count", "Insert-size absolute count by extraction group", "log₁₀ fragment count")
    _save_figure(fig, out_dir, "01_insert_size_mean_by_extraction", dpi)
    return fig


def plot_task3_percentage(table: pd.DataFrame, out_dir: Path, dpi: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    _plot_panel(ax, table, "fraction", "Insert-size percentage by extraction group", "Mean fraction (%)")
    # Y range follows the real mean-fraction curves; nothing is calibrated.
    peak = float((table["fraction"].astype(float) * 100.0).max()) if not table.empty else 1.0
    top = max(peak * 1.15, 0.5)
    ax.set_ylim(0.0, top)
    _save_figure(fig, out_dir, "02_insert_size_percentage_by_extraction", dpi)
    return fig









def _paired_test_stats(wide: pd.DataFrame, label: str = "") -> dict[str, object]:
    groups = [g for g in ["Single", "Co-extraction"] if g in wide.columns]
    result: dict[str, object] = {"n": len(wide), "wilcoxon_stat": float("nan"), "wilcoxon_p": float("nan")}
    if len(groups) == 2:
        left, right = groups[0], groups[1]
        test = f4d.paired_wilcoxon(
            wide[right].to_numpy(dtype=float),
            wide[left].to_numpy(dtype=float),
            what=f"Panel B paired Wilcoxon {label}".strip(),
            min_n=3,
        )
        result.update({
            "n": test["n"],
            "wilcoxon_stat": test["statistic"],
            "wilcoxon_p": test["p"],
            "test": test["test"],
            f"{left}_vs_{right}_p": test["p"],
        })
    return result


def _prepare_paired_mean_wide(summary: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate pairing and build the aligned wide mean table (pure, no I/O)."""
    frame = summary.copy()
    if "sample_id" not in frame.columns:
        frame["sample_id"] = frame["sample"].astype(str).str.replace(".recal", "", regex=False)
    frame["bio_idx"] = _pair_key_series(frame)
    no_key = frame.loc[frame["bio_idx"].isna(), "sample_id"].dropna().tolist()
    if no_key:
        raise f4d.InputError(
            f"[panel B] sample id(s) without a numeric pairing key: {no_key[:10]}"
        )
    no_mean = frame.loc[frame["mean_insert_size"].isna(), "sample_id"].dropna().tolist()
    if no_mean:
        raise f4d.InputError(
            f"[panel B] MEAN_INSERT_SIZE missing from the Picard METRICS section "
            f"for sample(s) {no_mean[:10]} — refusing to pair on partial metrics"
        )
    dup_arm = frame.duplicated(subset=["bio_idx", "group"], keep=False)
    if dup_arm.any():
        bad = frame.loc[dup_arm, ["sample_id", "bio_idx", "group"]].values.tolist()[:10]
        raise f4d.InputError(f"[panel B] duplicate samples for the same (pair, arm): {bad}")
    wide = frame.pivot(index="bio_idx", columns="group", values="mean_insert_size")
    groups_present = GROUP_ORDER
    if not set(groups_present).issubset(wide.columns):
        raise f4d.InputError("Panel B needs both Single and Co-extraction samples")
    n_before = len(wide)
    wide = wide.dropna(subset=groups_present).sort_index()
    if n_before > len(wide):
        print(f"[panel B] mean-insert box: dropped {n_before - len(wide)} incomplete "
              f"pair(s) (whole-pair removal)", file=sys.stderr)
    if len(wide) < 3:
        raise f4d.InputError(
            f"Panel B mean-insert box: only {len(wide)} complete pair(s) after "
            "whole-pair alignment, need >= 3"
        )
    return wide, groups_present


def plot_task3_mean_insert_box(summary: pd.DataFrame, out_dir: Path, dpi: int = 220):
    """Plot paired per-sample mean insert sizes across Single/ec/ev."""
    wide, groups = _prepare_paired_mean_wide(summary)
    return _draw_mean_box(wide, groups, _paired_test_stats(wide, label="mean insert size"), out_dir, dpi)


def _draw_mean_box(wide, groups_present, stats, out_dir, dpi):
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    positions = np.arange(1, len(groups_present) + 1, dtype=float)
    data = [wide[group].to_numpy(dtype=float) for group in groups_present]
    bp = ax.boxplot(data, positions=positions, widths=0.52, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "linewidth": 1.2},
                    whiskerprops={"color": "#555555", "linewidth": 0.8},
                    capprops={"color": "#555555", "linewidth": 0.8})
    for patch, group in zip(bp["boxes"], groups_present):
        patch.set_facecolor(GROUP_COLORS[group])
        patch.set_alpha(0.35)
        patch.set_edgecolor("#555555")
        patch.set_linewidth(0.8)

    rng = np.random.default_rng(42)
    for pair_id, row in wide.iterrows():
        jitter = float(rng.uniform(-0.055, 0.055))
        xs = positions + jitter
        ys = [float(row[group]) for group in groups_present]
        ax.plot(xs, ys, color="#777777", alpha=0.45, linewidth=0.8, zorder=1)
        for x, y, group in zip(xs, ys, groups_present):
            ax.scatter([x], [y], s=28, alpha=0.85, color=GROUP_COLORS[group],
                       edgecolors="white", linewidths=0.35, zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels([GROUP_DISPLAY.get(g, g) for g in groups_present], fontsize=11, fontweight="bold")

    values = wide.to_numpy(dtype=float)
    span = max(float(np.nanmax(values) - np.nanmin(values)), 1.0)
    base_y = float(np.nanmax(values)) + span * 0.10
    p = float(stats.get("wilcoxon_p", np.nan))
    if np.isfinite(p):
        y = base_y
        cap = span * 0.025
        ax.plot([positions[0], positions[0], positions[1], positions[1]],
                [y - cap, y, y, y - cap], color="#333333", linewidth=0.9, zorder=4)
        label = "p<0.001" if p < 0.001 else f"p={p:.3f}"
        ax.text((positions[0] + positions[1]) / 2, y + cap, label,
                ha="center", va="bottom", fontsize=9.0, fontstyle="italic")
    ax.set_title("Task3 mean insert size: paired comparison", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean insert size (bp)")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{group}\n(n={len(wide[group].dropna())})" for group in GROUP_ORDER])
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.margins(y=0.14)
    fig.tight_layout()
    fig.savefig(out_dir / "03_insert_size_paired_box.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_dir / "03_insert_size_paired_box.pdf", bbox_inches="tight")
    pd.DataFrame([stats]).to_csv(out_dir / "task3_insert_size_comparison.tsv", sep="\t", index=False)
    return fig
# Manuscript bins as half-open [lo, hi) integer ranges, i.e. closed intervals
# 90-150, 151-220, 221-500 bp.  Fraction denominator is the sample's full
# parsed histogram total (see load_samples).
LENGTH_BINS = [("90-150", 90, 151), ("151-220", 151, 221), ("221-500", 221, 501)]


def build_task3_length_bin_table(samples: list[InsertSizeSample]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for sample in samples:
        group, sample_id, pair_id = resolve_sample_labels(sample)
        total = float(sum(sample.counts))
        for label, lower, upper in LENGTH_BINS:
            count = sum(
                n for size, n in zip(sample.insert_sizes, sample.counts, strict=True)
                if size >= lower and (upper is None or size < upper)
            )
            rows.append({"sample": sample.sample, "sample_id": sample_id,
                         "pair_id": pair_id, "group": group,
                         "length_bin": label, "count": count,
                         "fraction": count / total if total else 0.0})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["length_bin"] = pd.Categorical(table["length_bin"],
            categories=[x[0] for x in LENGTH_BINS], ordered=True)
        table["group"] = pd.Categorical(table["group"], categories=GROUP_ORDER, ordered=True)
        table = table.sort_values(["group", "sample", "length_bin"]).reset_index(drop=True)
        table["length_bin"] = table["length_bin"].astype(str)
        table["group"] = table["group"].astype(str)
    return table


def _prepare_length_bins(samples):
    table = build_task3_length_bin_table(samples)
    if table.empty:
        raise f4d.InputError("Panel B: no length-bin rows were generated")
    keys = _pair_key_series(table)
    wide_by_bin = {}
    stats_by_bin = {}
    for label, _, _ in LENGTH_BINS:
        rows = table.assign(bio_idx=keys).loc[table["length_bin"] == label]
        if rows.duplicated(["bio_idx", "group"]).any():
            raise f4d.InputError(f"Panel B: duplicate pair arm in length bin {label}")
        wide = rows.pivot(index="bio_idx", columns="group", values="fraction")
        wide = wide.reindex(columns=GROUP_ORDER).dropna()
        wide_by_bin[label] = wide
        stats_by_bin[label] = _paired_test_stats(wide, label=f"bin {label}")
    return table, wide_by_bin, stats_by_bin


def plot_task3_length_bin_box(samples: list[InsertSizeSample], out_dir: Path, dpi: int = 220):
    return _draw_length_bins(*_prepare_length_bins(samples), out_dir, dpi)


def _draw_length_bins(table, wide_by_bin, stats_by_bin, out_dir, dpi):
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "task3_insert_size_length_bins.tsv", sep="\t", index=False)
    stats_rows = [{"length_bin": label, **row} for label, row in stats_by_bin.items()]
    all_values = np.concatenate([wide.to_numpy(dtype=float).ravel() for wide in wide_by_bin.values()])
    ymin = max(0.0, float(np.min(all_values)) - 0.02)
    data_ymax = float(np.max(all_values))
    span = max(data_ymax - ymin, 0.02)
    bracket_top = data_ymax + span * 0.12
    plot_ymax = bracket_top + span * 0.22

    fig, axes = plt.subplots(1, len(LENGTH_BINS), figsize=(13.5, 6.6), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(42)
    positions = np.arange(len(GROUP_ORDER), dtype=float)
    for ax, (label, _, _) in zip(axes, LENGTH_BINS, strict=True):
        wide = wide_by_bin[label]
        stats = stats_by_bin[label]
        if wide.empty:
            ax.text(0.5, 0.5, "No complete pairs", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10, color="#666666")
        else:
            data = [wide[group].to_numpy(dtype=float) for group in GROUP_ORDER]
            bp = ax.boxplot(
                data, positions=positions, widths=0.50, patch_artist=True, showfliers=False,
                medianprops={"color": "#202020", "linewidth": 1.2},
                whiskerprops={"color": "#555555", "linewidth": 0.9},
                capprops={"color": "#555555", "linewidth": 0.9},
                boxprops={"edgecolor": "#555555", "linewidth": 0.9},
            )
            for patch, group in zip(bp["boxes"], GROUP_ORDER, strict=True):
                patch.set_facecolor(GROUP_COLORS[group])
                patch.set_alpha(0.45)
            for _, row in wide.iterrows():
                jitter = float(rng.uniform(-0.045, 0.045))
                xs = positions + jitter
                ys = [float(row[group]) for group in GROUP_ORDER]
                ax.plot(xs, ys, color="#777777", alpha=0.50, linewidth=0.85, zorder=1)
                for x, y, group in zip(xs, ys, GROUP_ORDER, strict=True):
                    ax.scatter([x], [y], s=30, color=GROUP_COLORS[group], alpha=0.90,
                               edgecolors="white", linewidths=0.45, zorder=3)
            pair_specs = [(0, 1)] if len(GROUP_ORDER) == 2 else [(0, 1), (0, 2), (1, 2)]
            for idx, (left, right) in enumerate(pair_specs):
                pair_p = float(stats.get(f"{GROUP_ORDER[left]}_vs_{GROUP_ORDER[right]}_p", stats.get("wilcoxon_p", np.nan)))
                if not np.isfinite(pair_p):
                    continue
                y = bracket_top + span * idx * 0.065
                cap = span * 0.018
                ax.plot([positions[left], positions[left], positions[right], positions[right]],
                        [y - cap, y, y, y - cap], color="#333333", linewidth=0.8, zorder=4)
                label_text = "p<0.001" if pair_p < 0.001 else f"p={pair_p:.3f}"
                ax.text((positions[left] + positions[right]) / 2, y + cap * 0.35,
                        label_text, ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold", clip_on=False)
        ax.set_title(f"{label.replace('-', '–')} bp", fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(positions)
        ax.set_xticklabels([GROUP_DISPLAY.get(g, g) for g in GROUP_ORDER], rotation=0, ha="center", fontsize=9)
        ax.set_xlim(-0.65, len(GROUP_ORDER) - 0.35)
        ax.set_ylim(ymin, plot_ymax)
        ax.grid(axis="y", alpha=0.22, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Fraction of all insert-size reads", fontsize=10)
    fig.suptitle("Task3 insert-size composition by extraction group", fontsize=13, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.84, wspace=0.16)
    fig.savefig(out_dir / "04_insert_size_length_bins_paired_box.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_dir / "04_insert_size_length_bins_paired_box.pdf", bbox_inches="tight")
    pd.DataFrame(stats_rows).to_csv(out_dir / "task3_insert_size_length_bins_stats.tsv", sep="\t", index=False)
    return fig



def write_summaries(table: pd.DataFrame, out_dir: Path) -> None:
    table.to_csv(out_dir / "task3_insert_size_curve_summary.tsv", sep="\t", index=False)
    key_cols = ["sample", "sample_id"]
    if "pair_id" in table.columns:
        key_cols.append("pair_id")
    key_cols.append("group")
    summary = (
        table[key_cols + ["mean_insert_size"]]
        .drop_duplicates()
        .sort_values(["group", "sample"])
    )
    counts = table.groupby(key_cols, as_index=False)["count"].sum()
    summary.merge(counts, on=key_cols, how="left").to_csv(
        out_dir / "task3_insert_size_sample_summary.tsv", sep="\t", index=False
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Task3 insert-size curves in PON style")
    parser.add_argument("--pb-qc-dir", type=Path, default=DEFAULT_PB_QC_DIR,
                        help="directory of per-sample insert_size.txt histograms "
                             "(default mode; cf*/ec*/ev* sample names)")
    parser.add_argument("--queue", type=Path, default=None,
                        help="sample queue TSV (sample_id/pair_id/extraction_method, "
                             "optional insert_size_txt/disease_group columns); "
                             "histograms default to <pb-qc-dir>/<sample_id>/insert_size.txt")
    parser.add_argument("--audit-tsv", type=Path, default=None,
                        help="audit TSV with an included_in_strict_replacement_queue "
                             "(or included_after_exclusions) flag plus source_sample/"
                             "pair_key/extraction_method/source_batch columns; "
                             "requires --picard-base")
    parser.add_argument("--picard-base", type=Path, default=None,
                        help="Picard output root for --audit-tsv histogram lookup")
    parser.add_argument("--disease", default=None,
                        help="disease_group / disease filter of the cohort source "
                             "(audit mode defaults to 'Cancer')")
    parser.add_argument("--exclude-pairs", default="",
                        help="comma-separated pair ids to drop whole pairs")
    parser.add_argument("--pair-alias-tsv", type=Path, default=None,
                        help="TSV mapping alias pair ids to canonical pair ids, "
                             "applied before pairing and exclusions")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-insert-size", type=int, default=1000)
    parser.add_argument("--min-insert-size", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--overwrite", action="store_true",
                        help="allow writing into a non-empty existing output directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        f4d.guard_output_dir(args.out_dir, args.overwrite)
        alias_map = f4d.load_pair_alias_map(args.pair_alias_tsv)
        exclude_pairs = {p.strip() for p in args.exclude_pairs.split(",") if p.strip()}
        samples, cohort_notes = load_cohort_samples(
            args.pb_qc_dir,
            queue_tsv=args.queue,
            audit_tsv=args.audit_tsv,
            picard_base=args.picard_base,
            disease=args.disease,
            max_insert_size=args.max_insert_size,
            alias_map=alias_map,
            exclude_pairs=exclude_pairs,
        )
        table = build_task3_curve_table(samples, args.max_insert_size, args.min_insert_size)
        if table.empty:
            raise f4d.InputError("no insert-size curve rows were generated")
        summary_cols = ["sample", "sample_id"]
        if "pair_id" in table.columns:
            summary_cols.append("pair_id")
        summary = table[summary_cols + ["group", "mean_insert_size"]].drop_duplicates()
        # Validate pairing BEFORE any output file is written: a failure here
        # must leave no half-written panel behind.
        wide, groups = _prepare_paired_mean_wide(summary)
        stats = _paired_test_stats(wide, label="mean insert size")
        bins = _prepare_length_bins(samples)
    except f4d.InputError as exc:
        print(f"[ERROR] Panel B: {exc}", file=sys.stderr)
        return 2
    for note in cohort_notes:
        print(f"[panel B] {note}")
    write_summaries(table, args.out_dir)
    plot_task3_overall(table, args.out_dir, args.dpi)
    plot_task3_percentage(table, args.out_dir, args.dpi)
    _draw_mean_box(wide, groups, stats, args.out_dir, args.dpi)
    _draw_length_bins(*bins, args.out_dir, args.dpi)
    print(f"Loaded samples: {table['sample'].nunique()}")
    print(f"By group: {table[['sample', 'group']].drop_duplicates()['group'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
