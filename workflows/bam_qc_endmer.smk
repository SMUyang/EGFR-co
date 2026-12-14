"""BAM QC + 5' end 4-mer workflow.

This workflow is designed for post-BAM QC on already generated BAMs.
It combines:

1. `pbrun collectmultiplemetrics` for GPU-accelerated BAM QC
2. `samtools flagstat`
3. `samtools stats`
4. custom 5'/3' end-mer counting via the repository's `scripts/end_mer_analysis.py`

The end-mer script already performs a single-pass BAM scan and writes CSV + plot.
Consumers who only need 5' 4-mer metrics can read the `count_5prime` / `percent_5prime`
columns from the generated CSV.

All paths are repository-relative; copy ``configs/bam_qc_endmer.yaml.example``
to ``configs/bam_qc_endmer.yaml`` and adjust for your environment.
"""

import json
import re
import sys
from pathlib import Path


INPUT = config.get("input", {})
OUTPUT = config.get("output", {})
REFERENCE = config.get("reference", {})
TOOLS = config.get("tools", {})
RESOURCES = config.get("resources", {})
OPTIONS = config.get("options", {})


BAM_DIR = Path(INPUT.get("bam_dir", ""))
RECURSIVE = bool(INPUT.get("recursive", False))
BAM_REGEX = INPUT.get("bam_regex", r".*\.bam$")
SAMPLE_REGEX = INPUT.get("sample_regex")

OUTPUT_DIR = Path(OUTPUT.get("output_dir", "outputs/bam_qc_endmer"))
PB_QC_DIR = OUTPUT_DIR / OUTPUT.get("pb_qc_dir_name", "pb_qc")
SAMTOOLS_DIR = OUTPUT_DIR / OUTPUT.get("samtools_dir_name", "samtools")
ENDMER_DIR = OUTPUT_DIR / OUTPUT.get("endmer_dir_name", "end_mer")
MANIFEST_PATH = OUTPUT_DIR / OUTPUT.get("manifest_name", "bam_qc_endmer_manifest.json")

REFERENCE_FASTA = Path(REFERENCE.get("fasta", ""))
INTERVALS = REFERENCE.get("intervals")


PBRUN = TOOLS.get("pbrun", "pbrun")
SAMTOOLS = TOOLS.get("samtools", "samtools")
PYTHON = TOOLS.get("python", "python")
ENDMER_SCRIPT = Path(TOOLS.get("endmer_script", "scripts/end_mer_analysis.py"))

QC_THREADS = int(RESOURCES.get("qc_threads", 8))
ENDMER_THREADS = int(RESOURCES.get("endmer_threads", 4))
GPU_SLOTS = int(RESOURCES.get("gpu_slots_per_task", 1))

MER_LENGTH = int(OPTIONS.get("mer_length", 4))
ENDMER_MODE = OPTIONS.get("endmer_mode", "fragment")
MIN_MAPQ = int(OPTIONS.get("min_mapq", 20))
MAX_INSERT_SIZE = int(OPTIONS.get("max_insert_size", 1000))


if not BAM_DIR.exists() or not BAM_DIR.is_dir():
    sys.exit(f"[ERROR] BAM directory not found: {BAM_DIR}")

if not REFERENCE_FASTA.exists():
    sys.exit(f"[ERROR] Reference FASTA not found: {REFERENCE_FASTA}")

if not ENDMER_SCRIPT.exists():
    sys.exit(f"[ERROR] end_mer_analysis.py not found: {ENDMER_SCRIPT}")

try:
    bam_pattern = re.compile(BAM_REGEX)
except re.error as exc:
    sys.exit(f"[ERROR] Invalid bam_regex: {exc}")

sample_pattern = None
if SAMPLE_REGEX:
    try:
        sample_pattern = re.compile(SAMPLE_REGEX)
    except re.error as exc:
        sys.exit(f"[ERROR] Invalid sample_regex: {exc}")


def discover_bams() -> list[Path]:
    walker = BAM_DIR.rglob("*.bam") if RECURSIVE else BAM_DIR.glob("*.bam")
    discovered = [path.resolve() for path in walker if path.is_file() and bam_pattern.search(path.name)]
    if sample_pattern is not None:
        discovered = [path for path in discovered if sample_pattern.search(path.name)]
    return sorted(discovered)


DISCOVERED_BAMS = discover_bams()
if not DISCOVERED_BAMS:
    sys.exit("[ERROR] No BAMs selected for BAM QC workflow")

BAM_BY_SAMPLE = {path.stem: str(path) for path in DISCOVERED_BAMS}
SAMPLES = sorted(BAM_BY_SAMPLE.keys())


def pb_qc_dir(sample: str) -> str:
    return str((PB_QC_DIR / sample).resolve())


def flagstat_output(sample: str) -> str:
    return str((SAMTOOLS_DIR / f"{sample}.flagstat.txt").resolve())


def stats_output(sample: str) -> str:
    return str((SAMTOOLS_DIR / f"{sample}.stats.txt").resolve())


def endmer_csv(sample: str) -> str:
    return str((ENDMER_DIR / f"{sample}.end_mer.csv").resolve())


def endmer_plot(sample: str) -> str:
    return str((ENDMER_DIR / f"{sample}.end_mer.png").resolve())


rule all:
    input:
        str(MANIFEST_PATH.resolve()),
        expand(flagstat_output("{sample}"), sample=SAMPLES),
        expand(stats_output("{sample}"), sample=SAMPLES),
        expand(endmer_csv("{sample}"), sample=SAMPLES),
        expand(endmer_plot("{sample}"), sample=SAMPLES)


rule pb_collectmultiplemetrics:
    input:
        bam=lambda wc: BAM_BY_SAMPLE[wc.sample],
        ref=str(REFERENCE_FASTA.resolve())
    output:
        directory(str((PB_QC_DIR / "{sample}").resolve()))
    params:
        sample="{sample}"
    threads: QC_THREADS
    resources:
        gpu_slots=GPU_SLOTS
    shell:
        """
        mkdir -p {output}
        {PBRUN} collectmultiplemetrics \
            --ref {input.ref} \
            --bam {input.bam} \
            --out-qc-metrics-dir {output} \
            --gen-all-metrics
        """

rule samtools_flagstat:
    input:
        bam=lambda wc: BAM_BY_SAMPLE[wc.sample]
    output:
        flagstat=flagstat_output("{sample}")
    threads: QC_THREADS
    shell:
        """
        mkdir -p "$(dirname {output.flagstat})"
        {SAMTOOLS} flagstat {input.bam} > {output.flagstat}
        """

rule samtools_stats:
    input:
        bam=lambda wc: BAM_BY_SAMPLE[wc.sample],
        ref=str(REFERENCE_FASTA.resolve())
    output:
        stats=stats_output("{sample}")
    threads: QC_THREADS
    shell:
        """
        mkdir -p "$(dirname {output.stats})"
        {SAMTOOLS} stats -r {input.ref} {input.bam} > {output.stats}
        """

rule endmer_analysis:
    input:
        bam=lambda wc: BAM_BY_SAMPLE[wc.sample]
    output:
        csv=endmer_csv("{sample}"),
        plot=endmer_plot("{sample}")
    params:
        mer_length=str(MER_LENGTH),
        reference=str(REFERENCE_FASTA.resolve()),
        intervals=str(Path(INTERVALS).resolve()) if INTERVALS else "",
        mode=ENDMER_MODE,
        min_mapq=str(MIN_MAPQ),
        max_insert_size=str(MAX_INSERT_SIZE)
    threads: ENDMER_THREADS
    run:
        from snakemake.shell import shell
        import shlex

        regions_arg = f"--regions {shlex.quote(params.intervals)}" if params.intervals else ""
        shell(
            f'mkdir -p "$(dirname {shlex.quote(output.csv)})" && '
            f'{shlex.quote(PYTHON)} {shlex.quote(str(ENDMER_SCRIPT))} '
            f'--bam {shlex.quote(input.bam)} '
            f'--output {shlex.quote(output.csv)} '
            f'--plot {shlex.quote(output.plot)} '
            f'--mer-length {shlex.quote(params.mer_length)} '
            f'--threads {threads} '
            f'--reference {shlex.quote(params.reference)} '
            f'--mode {shlex.quote(params.mode)} '
            f'--min-mapq {shlex.quote(params.min_mapq)} '
            f'--max-insert-size {shlex.quote(params.max_insert_size)} '
            f'{regions_arg}'
        )


rule write_manifest:
    input:
        pb_qc=expand(str((PB_QC_DIR / "{sample}").resolve()), sample=SAMPLES),
        flagstat=expand(flagstat_output("{sample}"), sample=SAMPLES),
        stats=expand(stats_output("{sample}"), sample=SAMPLES),
        endmer=expand(endmer_csv("{sample}"), sample=SAMPLES)
    output:
        manifest=str(MANIFEST_PATH.resolve())
    run:
        payload = {
            "workflow": "bam_qc_endmer",
            "bam_dir": str(BAM_DIR.resolve()),
            "reference_fasta": str(REFERENCE_FASTA.resolve()),
            "sample_count": len(SAMPLES),
            "mer_length": MER_LENGTH,
            "samples": {
                sample: {
                    "bam": BAM_BY_SAMPLE[sample],
                    "pb_qc_dir": pb_qc_dir(sample),
                    "flagstat": flagstat_output(sample),
                    "stats": stats_output(sample),
                    "end_mer_csv": endmer_csv(sample),
                    "end_mer_plot": endmer_plot(sample),
                    "mer_length": MER_LENGTH,
                    "endmer_mode": ENDMER_MODE,
                    "min_mapq": MIN_MAPQ,
                    "max_insert_size": MAX_INSERT_SIZE,
                }
                for sample in SAMPLES
            },
        }
        Path(output.manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(output.manifest).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
