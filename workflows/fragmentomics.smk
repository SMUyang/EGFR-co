"""Fragmentomics pipeline Snakemake workflow.

Phases:
  1. per-analysis single-pass (parallel across sample/source/extraction units)
  2. aggregate (q90 thresholds, raw overlap, paired delta, matched OR)

Threading model:
  Each per_sample job uses N_WORKERS fork processes (chrom parallelism),
  each with BAM_THREADS_PER_WORKER htslib decompression threads.
  Snakemake threads = N_WORKERS * BAM_THREADS_PER_WORKER per sample.
  With -j TOTAL_CORES: TOTAL_CORES / THREADS_PER_SAMPLE samples run in parallel.

All paths are repository-relative; copy ``configs/fragmentomics.yaml.example``
to ``configs/fragmentomics.yaml`` and adjust for your environment.
"""

import pandas as pd
from pathlib import Path

configfile: "configs/fragmentomics.yaml"

OUTDIR = Path(config.get("output_dir", "data/fragmentomics_genome_wide_v2"))
MANIFEST_PATH = Path(config.get("manifest", str(OUTDIR / "sample_manifest.tsv")))
FEATURES = config.get("features", "ccre_all,cpg_all,cpg_high_gc70,promoter_500bp_cpg,promoter_500bp_non_cpg,dnase_footprint")
N_WORKERS = int(config.get("n_workers", 8))
BAM_THREADS_PER_WORKER = int(config.get("bam_threads_per_worker", 2))
THREADS_PER_SAMPLE = N_WORKERS * BAM_THREADS_PER_WORKER

if MANIFEST_PATH.exists():
    _manifest = pd.read_csv(MANIFEST_PATH, sep="\t")
    required = {"analysis_id", "sample", "source", "bam", "extraction", "disease", "pair_id"}
    missing = required - set(_manifest.columns)
    if missing:
        raise ValueError(f"manifest missing required columns: {sorted(missing)}")
    if _manifest["analysis_id"].duplicated().any():
        dups = _manifest[_manifest["analysis_id"].duplicated(keep=False)]
        raise ValueError("duplicate analysis_id values:\n" + dups.to_string(index=False))
    ANALYSES = sorted(_manifest["analysis_id"].tolist())
    MANIFEST_ROWS = {row["analysis_id"]: row.to_dict() for _, row in _manifest.iterrows()}
else:
    ANALYSES = []
    MANIFEST_ROWS = {}

rule all:
    input:
        OUTDIR / "final/gc_thresholds.tsv",
        OUTDIR / "final/raw_overlap_summary.tsv",
        OUTDIR / "final/paired_delta.tsv",
        OUTDIR / "final/assignment_exclusive.tsv",
        OUTDIR / "final/matched_or_summary.tsv",
        OUTDIR / "final/matched_or_paired_delta.tsv",

rule per_sample:
    output:
        OUTDIR / "per_sample/{analysis_id}/done.flag",
    input:
        bam = lambda wc: MANIFEST_ROWS[wc.analysis_id]["bam"],
    params:
        sample = lambda wc: MANIFEST_ROWS[wc.analysis_id]["sample"],
        source = lambda wc: MANIFEST_ROWS[wc.analysis_id]["source"],
        extraction = lambda wc: MANIFEST_ROWS[wc.analysis_id]["extraction"],
        disease = lambda wc: MANIFEST_ROWS[wc.analysis_id]["disease"],
        pair_id = lambda wc: str(MANIFEST_ROWS[wc.analysis_id]["pair_id"]),
    threads: THREADS_PER_SAMPLE
    shell:
        r"""
        python scripts/fragmentomics_sample_pipeline.py \
            --analysis-id {wildcards.analysis_id} \
            --sample {params.sample} \
            --source {params.source} \
            --bam {input.bam} \
            --extraction {params.extraction} \
            --disease {params.disease} \
            --pair-id {params.pair_id} \
            --out-dir {OUTDIR}/per_sample/{wildcards.analysis_id} \
            --reference {config[reference_fasta]} \
            --features {FEATURES} \
            --bam-threads {BAM_THREADS_PER_WORKER} \
            --n-workers {N_WORKERS}
        """

rule aggregate:
    input:
        expand(OUTDIR / "per_sample/{analysis_id}/done.flag", analysis_id=ANALYSES)
    output:
        OUTDIR / "final/gc_thresholds.tsv",
        OUTDIR / "final/raw_overlap_summary.tsv",
        OUTDIR / "final/paired_delta.tsv",
        OUTDIR / "final/assignment_exclusive.tsv",
        OUTDIR / "final/matched_or_summary.tsv",
        OUTDIR / "final/matched_or_paired_delta.tsv",
    shell:
        r"""
        python scripts/fragmentomics_aggregate.py \
            --pipeline-dir {OUTDIR} \
            --out-dir {OUTDIR}/final \
            --features {FEATURES}
        """
