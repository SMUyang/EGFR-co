#!/usr/bin/env python3
"""Build TSS/promoter and CpG feature BEDs for fragmentomics analysis.

Output filename contract (aligned with ``fragmentomics_common.FEATURE_PATHS``):
  * ``--promoter-flank 500`` (default) writes the canonical triplet
    ``promoter_500bp.hg38.bed`` / ``promoter_500bp_cpg.hg38.bed`` /
    ``promoter_500bp_non_cpg.hg38.bed`` — exactly the names the per-sample
    pipeline resolves under ``<features_root>/generated/``.
  * A non-default flank additionally writes the
    ``promoter_flank<N>bp[_cpg|_non_cpg].hg38.bed`` triplet while keeping the
    500 bp triplet.
  * ``cpg_all.hg38.bed`` / ``cpg_high_gc70.hg38.bed`` and the TSS tables
    (``tss_unique`` / ``tss_cpg_associated`` / ``tss_non_cpg``) are always
    written.

Default paths resolve through ``pathconfig.py`` (paths.yaml ->
EGFR_CO_* environment variables -> repository-relative defaults).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pathconfig as _pc

try:
    from .tss_coordinates import tss_interval_from_half_open
except ImportError:
    from tss_coordinates import tss_interval_from_half_open

Interval = tuple[str, int, int, str, str, str]

STANDARD_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}

_DEFAULT_CHROM_SIZES = {
    f"chr{i}": 250_000_000 for i in range(1, 23)
} | {"chrX": 155_000_000, "chrY": 59_000_000}

DEFAULT_GENE_BED = _pc.get("gene_bed", "data/features/hg38_genes.chr_only.bed")
DEFAULT_CPG_BED = _pc.get("cpg_bed", "data/features/cpg_islands.hg38.bed")
DEFAULT_OUT_DIR = Path(str(_pc.get("features_root", "data/features"))) / "generated"
DEFAULT_PROMOTER_FLANK = 500


def tss_from_bed12_fields(fields: list[str]) -> Interval:
    if len(fields) < 6:
        raise ValueError("BED row must contain at least 6 columns")
    chrom = fields[0]
    start = int(fields[1])
    end = int(fields[2])
    name = fields[3]
    score = fields[4]
    strand = fields[5]
    tss_start, tss_end = tss_interval_from_half_open(start, end, strand)
    return chrom, tss_start, tss_end, name, score, strand


def promoter_from_tss(tss: Interval, flank: int) -> Interval:
    chrom, start, _end, name, score, strand = tss
    promoter_start = max(0, start - flank)
    promoter_end = start + flank
    return chrom, promoter_start, promoter_end, name, score, strand


def promoter_from_tss_clipped(
    tss: Interval, flank: int, chrom_sizes: Mapping[str, int]
) -> Interval:
    chrom, start, _end, name, score, strand = tss
    chrom_len = chrom_sizes.get(chrom)
    promoter_start = max(0, start - flank)
    promoter_end = start + flank
    if chrom_len is not None:
        promoter_end = min(promoter_end, chrom_len)
    return chrom, promoter_start, promoter_end, name, score, strand


def promoter_filename(flank: int, partition: str | None = None) -> str:
    """Canonical naming: flank 500 -> promoter_500bp*, otherwise promoter_flank<N>bp*."""
    label = "500bp" if flank == 500 else f"flank{flank}bp"
    base = f"promoter_{label}.hg38.bed"
    if partition is None:
        return base
    stem, _, _ext = base.partition(".hg38.bed")
    return f"{stem}_{partition}.hg38.bed"


def unique_by_coordinate(rows: Iterable[Interval]) -> list[Interval]:
    seen: set[tuple[str, int, int, str]] = set()
    unique: list[Interval] = []
    for row in sorted(rows, key=lambda item: (item[0], item[1], item[2], item[5], item[3])):
        key = (row[0], row[1], row[2], row[5])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def partition_by_overlap(
    query: list[Interval], features: list[Interval]
) -> tuple[list[Interval], list[Interval]]:
    feature_by_chrom: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for chrom, start, end, *_rest in features:
        feature_by_chrom[chrom].append((start, end))
    for chrom in feature_by_chrom:
        feature_by_chrom[chrom].sort()

    overlapping: list[Interval] = []
    non_overlapping: list[Interval] = []
    for row in query:
        chrom, start, end, *_rest = row
        has_overlap = False
        for feature_start, feature_end in feature_by_chrom.get(chrom, []):
            if feature_start >= end:
                break
            if feature_end > start:
                has_overlap = True
                break
        if has_overlap:
            overlapping.append(row)
        else:
            non_overlapping.append(row)
    return overlapping, non_overlapping


def read_gene_bed_tss(path: Path) -> list[Interval]:
    rows: list[Interval] = []
    with path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if fields[0] not in STANDARD_CHROMS:
                continue
            rows.append(tss_from_bed12_fields(fields))
    return unique_by_coordinate(rows)


def read_cpg_bed(path: Path, high_gc_min: float | None = None) -> list[Interval]:
    rows: list[Interval] = []
    with path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            chrom = fields[0]
            if chrom not in STANDARD_CHROMS:
                continue
            if high_gc_min is not None:
                if len(fields) < 11:
                    continue
                per_gc = float(fields[10])
                if per_gc < high_gc_min:
                    continue
            rows.append(
                (
                    chrom,
                    int(fields[1]),
                    int(fields[2]),
                    fields[3] if len(fields) > 3 else ".",
                    fields[4] if len(fields) > 4 else "0",
                    fields[5] if len(fields) > 5 else ".",
                )
            )
    return sorted(rows, key=lambda item: (item[0], item[1], item[2], item[3]))


def write_bed(path: Path, rows: Iterable[Interval]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w") as handle:
        for row in rows:
            handle.write("\t".join(map(str, row)) + "\n")
            count += 1
    return count


def build_feature_rows(
    gene_bed: Path,
    cpg_bed: Path,
    chrom_sizes: Mapping[str, int],
    promoter_flanks: Sequence[int] = (),
) -> dict[str, list[Interval]]:
    """Return a deterministic mapping of output filename -> BED6 rows."""
    tss = read_gene_bed_tss(gene_bed)
    cpg_all = read_cpg_bed(cpg_bed)
    tss_cpg, tss_non_cpg = partition_by_overlap(tss, cpg_all)

    outputs: dict[str, list[Interval]] = {
        "tss_unique.hg38.bed": tss,
        "tss_cpg_associated.hg38.bed": tss_cpg,
        "tss_non_cpg.hg38.bed": tss_non_cpg,
    }
    for flank in promoter_flanks:
        promoters = [promoter_from_tss_clipped(row, flank, chrom_sizes) for row in tss]
        cpg_rows, non_cpg_rows = partition_by_overlap(promoters, cpg_all)
        outputs[promoter_filename(flank)] = promoters
        outputs[promoter_filename(flank, "cpg")] = cpg_rows
        outputs[promoter_filename(flank, "non_cpg")] = non_cpg_rows
    return outputs


def build_features(
    gene_bed: Path,
    cpg_bed: Path,
    out_dir: Path,
    promoter_flank: int = DEFAULT_PROMOTER_FLANK,
    chrom_sizes: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Build every feature BED; the 500 bp promoter triplet is always written."""
    if chrom_sizes is None:
        chrom_sizes = _DEFAULT_CHROM_SIZES
    flanks = sorted({DEFAULT_PROMOTER_FLANK, promoter_flank})
    rows = build_feature_rows(gene_bed, cpg_bed, chrom_sizes, promoter_flanks=flanks)
    cpg_all = read_cpg_bed(cpg_bed)
    cpg_high_gc = read_cpg_bed(cpg_bed, high_gc_min=70.0)
    rows["cpg_all.hg38.bed"] = cpg_all
    rows["cpg_high_gc70.hg38.bed"] = cpg_high_gc
    counts = {name: write_bed(out_dir / name, sorted(value)) for name, value in rows.items()}
    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gene-bed", type=Path, default=Path(DEFAULT_GENE_BED))
    parser.add_argument("--cpg-bed", type=Path, default=Path(DEFAULT_CPG_BED))
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--promoter-flank", type=int, default=DEFAULT_PROMOTER_FLANK,
                        help="promoter flank in bp (default 500; the canonical "
                             "promoter_500bp* triplet is always written)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    counts = build_features(args.gene_bed, args.cpg_bed, args.out_dir, args.promoter_flank)
    for name, count in sorted(counts.items()):
        print(f"{name}\t{count}")


if __name__ == "__main__":
    main()
