#!/usr/bin/env python3
"""Standard sample queue runner for EGFR-co fragmentomics pipeline.

Parses sample queue manifests (TSV format, see queue.template.tsv), validates paired
sample integrity (Single vs. Co-extraction), and generates or executes commands for
motif counting, matrix generation, and manuscript figure rendering.

Usage:
    # Print commands for downstream execution
    python scripts/queue_runner.py --queue queue.tsv --action all

    # Execute end-mer extraction directly for queued samples
    python scripts/queue_runner.py --queue queue.tsv --action endmer --run
"""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
REQUIRED_COLUMNS = {"sample_id", "pair_id", "extraction_method"}


def load_queue(path: str | Path) -> pd.DataFrame:
    """Load and validate sample queue TSV table."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Queue file not found: {p}")
    # dtype=str + keep_default_na=False keeps numeric ids as text and empty
    # cells as "" (never float NaN), so downstream `or`/filtering cannot
    # mistake a missing value for a real one.
    df = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Queue file {p} missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"Queue file {p} has no sample rows (header-only table)")
    blank = {
        col: int((df[col].astype(str).str.strip() == "").sum())
        for col in REQUIRED_COLUMNS
    }
    if any(blank.values()):
        raise ValueError(
            f"Queue file {p} has blank cells in required columns {blank}; "
            "every row needs sample_id/pair_id/extraction_method"
        )
    dup_sample = df["sample_id"].duplicated(keep=False)
    if dup_sample.any():
        bad = sorted(df.loc[dup_sample, "sample_id"].astype(str).unique())[:10]
        raise ValueError(f"Queue file {p} has duplicate sample_id values: {bad}")
    dup_arm = df.duplicated(subset=["pair_id", "extraction_method"], keep=False)
    if dup_arm.any():
        bad = (df.loc[dup_arm, ["pair_id", "extraction_method"]]
               .drop_duplicates().values.tolist()[:10])
        raise ValueError(
            f"Queue file {p} has duplicate (pair_id, extraction_method) rows: {bad}"
        )
    return df


def validate_pairs(df: pd.DataFrame) -> dict[str, set[str]]:
    """Verify that each pair has both Single and Co-extraction arms."""
    pairs = df.groupby("pair_id")["extraction_method"].agg(set).to_dict()
    incomplete = {pid: methods for pid, methods in pairs.items() if not {"Single", "Co-extraction"}.issubset(methods)}
    if incomplete:
        print(f"[WARN] Incomplete pairs found (missing Single or Co-extraction arm): {incomplete}", file=sys.stderr)
    return pairs


def cmd_endmer(df: pd.DataFrame, *, threads: int = 4, reference: str | None = None) -> list[str]:
    """Generate end_mer_analysis.py commands for samples with bam_path."""
    if "bam_path" not in df.columns:
        print("[WARN] No 'bam_path' column in queue file; skipping BAM processing.", file=sys.stderr)
        return []

    cmds = []
    outdir = REPO / "data" / "endmer"
    ref_arg = f"--reference {shlex.quote(reference)} " if reference else ""

    for _, row in df[df["bam_path"].astype(str).str.strip() != ""].iterrows():
        sample = row["sample_id"]
        bam = row["bam_path"]
        csv_out = row.get("endmer_csv") or str(outdir / f"{sample}.recal.end_mer.csv")
        plot_out = str(outdir / f"{sample}.end_mer.png")
        cmd = (
            f"python {shlex.quote(str(SCRIPTS / 'end_mer_analysis.py'))} "
            f"--bam {shlex.quote(str(bam))} "
            f"--output {shlex.quote(str(csv_out))} "
            f"--plot {shlex.quote(plot_out)} "
            f"{ref_arg}--mer-length 4 --threads {threads} --mode fragment --min-mapq 20"
        )
        cmds.append(cmd)
    return cmds


def cmd_figures(out_dir: str | Path | None = None, queue_path: str | Path | None = None,
                queue_df: pd.DataFrame | None = None, strict_cohort: bool = False) -> list[str]:
    """Generate figure commands for Panels A, B, C, D, E, F, and the full composite figure.

    When ``queue_path`` (and its loaded ``queue_df``) is supplied, the queue
    manifest is passed explicitly to the panels that can consume it (Panel C
    cohort, Panel E end-mer CSV locations) so the figures are driven by the
    same real sample list instead of a directory scan.  All other inputs still
    resolve through paths.yaml / EGFR_CO_* environment variables.

    With ``strict_cohort=True`` (CLI: ``--queue X --strict-cohort``) the same
    manifest is additionally passed to Panels A, B, D and F (``--queue`` /
    ``--panel-b-queue`` for the composite's Panel B), so *every* panel is
    restricted to the queue's cohort.  Without it the command list is kept
    exactly as before for backward compatibility.
    """
    out_base = Path(out_dir) if out_dir else REPO / "outputs"
    if queue_path and queue_df is None:
        # Direct API callers may pass only the path; load (and validate) it here
        # so column detection below cannot silently degrade to no-queue mode.
        queue_df = load_queue(queue_path)
    queue_arg = ""
    strict_args = ""
    composite_args = ""
    if queue_path:
        missing = {"disease_group", "endmer_csv"} - set(queue_df.columns)
        if missing:
            raise ValueError(f"Figure queue {queue_path} missing required columns: {sorted(missing)}")
        quoted_queue = shlex.quote(str(queue_path))
        queue_arg = f" --queue {quoted_queue}"
        if strict_cohort:
            strict_args = f" --queue {quoted_queue}"
            composite_args = (
                f"{queue_arg} --endmer-queue {quoted_queue} --panel-b-queue {quoted_queue}"
            )
        else:
            composite_args = f"{queue_arg} --endmer-queue {quoted_queue}"
    return [
        f"python {shlex.quote(str(SCRIPTS / 'panel_a_pca.py'))}{strict_args} --out {shlex.quote(str(out_base / 'panel_a'))}",
        f"python {shlex.quote(str(SCRIPTS / 'panel_b_insert_size.py'))}{strict_args} --out-dir {shlex.quote(str(out_base / 'panel_b'))}",
        f"python {shlex.quote(str(SCRIPTS / 'panel_c_fragment_bins.py'))}{queue_arg} --out {shlex.quote(str(out_base / 'panel_c'))}",
        f"python {shlex.quote(str(SCRIPTS / 'panel_d_cluster_heatmap.py'))}{strict_args} --out-dir {shlex.quote(str(out_base / 'cluster_heatmap'))}",
        f"python {shlex.quote(str(SCRIPTS / 'panel_e_mer_leading_bases.py'))}{queue_arg} --out {shlex.quote(str(out_base / 'panel_e'))}",
        f"python {shlex.quote(str(SCRIPTS / 'panel_f_epigenomic_enrichment.py'))}{strict_args} --out {shlex.quote(str(out_base / 'panel_f'))}",
        f"python {shlex.quote(str(SCRIPTS / 'generate_main_figure.py'))}{composite_args} --out {shlex.quote(str(out_base / 'main_figure'))}",
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sample queue runner for EGFR-co analyses")
    ap.add_argument("--queue", default="queue.template.tsv", help="Path to sample queue TSV file")
    ap.add_argument("--action", choices=["validate", "endmer", "figures", "all"], default="validate",
                    help="Action to execute: validate queue, run endmer, generate figures, or all")
    ap.add_argument("--threads", type=int, default=4, help="Threads for BAM processing")
    ap.add_argument("--reference", help="Path to reference FASTA for O/E normalization")
    ap.add_argument("--out-dir", help="Output directory for generated figures")
    ap.add_argument("--strict-cohort", action="store_true",
                    help="with --queue: pass the same manifest to Panels A, B, D and F "
                         "(and --panel-b-queue to the composite) so every panel is "
                         "restricted to the queue's cohort; without it only Panels "
                         "C/E receive the manifest (legacy behaviour)")
    ap.add_argument("--run", action="store_true", help="Execute generated commands via subprocess directly")

    args = ap.parse_args(argv)
    try:
        df = load_queue(args.queue)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    validate_pairs(df)

    if args.action == "validate":
        print(f"[OK] Queue {args.queue} valid: {len(df)} samples across {df['pair_id'].nunique()} pairs.")
        return 0

    cmds: list[str] = []
    if args.action in ("endmer", "all"):
        cmds.extend(cmd_endmer(df, threads=args.threads, reference=args.reference))
    if args.action in ("figures", "all"):
        try:
            cmds.extend(cmd_figures(out_dir=args.out_dir, queue_path=args.queue, queue_df=df,
                                    strict_cohort=args.strict_cohort))
        except ValueError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2

    if not cmds:
        print("[INFO] No commands generated.", file=sys.stderr)
        return 0

    if args.run:
        import subprocess
        for c in cmds:
            print(f"Executing: {c}")
            argv = shlex.split(c)
            proc = subprocess.run([sys.executable, *argv[1:]])
            if proc.returncode != 0:
                print(
                    f"[ERROR] figure command failed with exit {proc.returncode}; "
                    f"stopping (no success is reported): {c}",
                    file=sys.stderr,
                )
                return proc.returncode if proc.returncode > 0 else 2
    else:
        print("\n".join(cmds))

    return 0


if __name__ == "__main__":
    sys.exit(main())
