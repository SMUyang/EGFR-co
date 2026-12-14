# EGFR-co: Comparative Fragmentomics Analysis (cfDNA Single Extraction vs. Co-Extraction)

[![Repository](https://img.shields.io/badge/GitHub-SMUyang%2FEGFR--co-blue)](https://github.com/SMUyang/EGFR-co)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Analytical and figure generation codebase for the manuscript comparing **cell-free DNA (cfDNA) single extraction** versus **co-extraction (CoDNA)** across multiple fragmentomic dimensions (Panels A–F).

---

## Overview & Manuscript Figure Panels

This repository provides self-contained, reproducible Python scripts in `scripts/` to generate each panel of the manuscript main figure with unified publication-standard styling:

| Panel | Analytical Dimension | Target Output | Primary Script |
| :---: | :--- | :--- | :--- |
| **A** | Cohort QC PCA | PCA of 8 standardized QC metrics (log10_reads, mapping_rate_pct, PCT_CHIMERAS, AT_DROPOUT, GC_DROPOUT, MEAN_INSERT_SIZE, duplication_pct, log10_depth) with 95% confidence ellipses; explained variance is taken from the fitted PCA, never hardcoded | `scripts/panel_a_pca.py` |
| **B** | Fragment size profile | cfDNA vs. CoDNA insert size distribution curves from real Picard/Parabricks histograms | `scripts/panel_b_insert_size.py` |
| **C** | Fragment length bin fractions | Paired comparisons across 90–150 bp, 151–220 bp, and 221–500 bp; counts and fractions (denominator = full histogram total) are reported separately | `scripts/panel_c_fragment_bins.py` |
| **D** | 5' 4-mer motif clustering | Clustered heatmap of batch-corrected differential motifs with Retrospective & Prospective cohort annotations from the correct-pairs table | `scripts/panel_d_cluster_heatmap.py` |
| **E** | Leading base 4-mer frequencies | 2x2 faceted boxplots for 5' leading bases (`A---`, `T---`, `C---`, `G---`) using only `normalized_5prime` values | `scripts/panel_e_mer_leading_bases.py` |
| **F** | Epigenomic feature enrichment | 1x4 subplots of high-GC fragment enrichment $\ln(\text{OR})$ across 4 regulatory features, from `matched_or_summary.tsv` (or the paired-delta table) with an explicitly selected single layer | `scripts/panel_f_epigenomic_enrichment.py` |
| **Full**| **Composite Main Figure** | **Assembles the complete 6-panel publication figure (Panels A–F in one layout) by reusing each panel's own computation** | `scripts/generate_main_figure.py` |

---

## Real-Input Contract (fail-fast, no simulation)

Every figure script reads the same real upstream tables as the standalone panel
scripts and **aborts with exit code 2 and an `[ERROR] ...` message when
anything is missing or malformed** — there is no demo mode, no simulated
cohort, no median imputation, no hardcoded p-values, and no fitting to the
published figures.  In particular:

* **Missing files / columns / arms, duplicate (pair, arm) rows, non-finite or
  non-positive values where they are meaningless, empty cohorts, or degenerate
  statistical tests** all abort with a specific message instead of producing a
  partial or fake-success result.
* **Paired statistics are whole-pair aligned**: a pair missing one extraction
  arm is dropped (and reported by name), never filled or dropped per arm.
* **Raw p-values, the test definition, and the effective n are always written**
  to the per-panel `*_stats.tsv` next to each figure.  BH q-values are
  computed over the *entire family of tests in that output table*, not a
  hand-picked subset.
* **Existing results are never overwritten**: writing into a non-empty output
  directory requires `--overwrite`.

### Input files per panel

| Panel | Input (paths.yaml key / default) | Required content |
| :---: | :--- | :--- |
| A | `qc_strict_queue` → `data/qc_cohort_strict_queue.tsv` | 29-column strict-replacement QC cohort table: `pair_key`, `extraction_method` (`Single`/`Co-extraction`), `disease_group`, `source_batch` (`co_raw`/`b2_single`/`first_FQ`), `included_in_strict_replacement_queue` / `included_after_exclusions`, and the 8 QC metric columns |
| B | `pb_qc_dir` → `data/pb_qc` | one `<sample>/insert_size.txt` per sample with a Picard `## HISTOGRAM` section; sample ids follow the `cf*`/`ec*`/`ev*` convention |
| C | `audit_tsv` → `outputs/qc_raincloud_sample_cohort_queue_full_audit.tsv` **or** `--queue` | audit table with `display_sample`, `source_sample`, `pair_key`, `disease_group`, `extraction_method`, `source_batch` and an `included_*` boolean column; histograms resolved as `<picard_base>/<batch>/pb_qc/<sample>.recal/insert_size.txt`; an explicitly passed `--queue` wins over the audit TSV |
| D | `value_matrix`, `endmer_pairs`, `endmer_diff` | `latest_paired_ordered_value_matrix_normalized_5prime.tsv` (rows `pair_id\|extraction`), `latest_end_mer_correct_pairs.tsv` (`pair_set`/`pair_id`/`disease`), optional differential table for motif ranking |
| E | `Discovery` → `data/endmer/Discovery` **or** `--queue` with an `endmer_csv` column | per-sample CSVs with `mer` + `normalized_5prime` (O/E-normalized, per-sample sum ≈ 100); counts/frequencies are NOT accepted as a fallback |
| F | `frag_v2_fSinal_dir` → `data/fragmentomics_genome_wide_v2/final` | `matched_or_summary.tsv` long table (`pair_id`/`extraction`/`disease`/`length_bin`/`gc_definition`/`local_gc_control`/`feature`/`or`) or `matched_or_paired_delta.tsv` (`single_or`/`co_or`); one layer of each stratification variable is selected explicitly (defaults `mono_151_220` / `q90` / `flank_500bp` / `Cancer` — the manuscript's reported layer) |

All keys resolve through `pathconfig.py` (paths.yaml → `EGFR_CO_*` environment
variables → built-in defaults), so absolute server paths never appear in the
code.  Sample exclusions for Panel D are passed explicitly with
`--exclude-samples` — no exclusion list is hardcoded.

---

## Standardized Terminology & Unified Color Palette

All figures strictly follow a **100% unified Nature-grade color palette** across every panel:

| Entity | Display Label | Hex Color Code | Visual Role |
| :--- | :--- | :--- | :--- |
| **Single extraction (cfDNA)** | `cfDNA` | `#524682` | **Deep Violet / Purple** (Panels A, B, C, D, E, F) |
| **Co-extraction (CoDNA)** | `CoDNA` | `#BD507D` | **Berry Pink / Rose Magenta** (Panels A, B, C, D, E, F) |
| **Retrospective cohort** | `Retrospective cohort` | `#8ECAE6` | **Soft Sky Blue** (Panel D cohort track) |
| **Prospective cohort** | `Prospective cohort` | `#264653` | **Deep Slate Navy** (Panel D cohort track) |
| **Paired trajectories** | Matched pair lines | `#A0A0A0` | Thin connecting line (`alpha=0.35`) between matched patient arms |

---

## Project Structure

```
EGFR-co/
├── scripts/                               # Core figure generation scripts (Panels A–F)
│   ├── panel_a_pca.py                     # Panel A: 8-metric standardized QC PCA with confidence ellipses
│   ├── panel_b_insert_size.py             # Panel B: Insert size distribution curves
│   ├── panel_c_fragment_bins.py           # Panel C: Three-bin length comparison boxplots
│   ├── panel_d_cluster_heatmap.py         # Panel D: 5' 4-mer motif hierarchical clustermap
│   ├── panel_e_mer_leading_bases.py       # Panel E: 2x2 leading bases (A---, T---, C---, G---)
│   ├── panel_f_epigenomic_enrichment.py   # Panel F: 1x4 regulatory feature enrichment ln(OR)
│   ├── generate_main_figure.py            # Master script: composite figure reusing each panel's computation
│   ├── figure4_data.py                    # Shared real-input loading / pairing / statistics helpers
│   ├── end_mer_analysis.py                # Core 256-motif frequency extractor from BAMs
│   ├── end_mer_latest_paired_analysis.py  # Paired matrix builder (Discovery & Validation)
│   └── queue_runner.py                    # Batch sample queue executor (duplicate-checked)
├── queue.template.tsv                     # Standard sample queue interface template
├── pathconfig.py                          # Centralized 3-tier path resolution library
├── paths.yaml.example                     # Local path configuration template (Two cohorts)
├── data/                                  # Input data directory (git-ignored)
├── outputs/                               # Generated figures and tables (git-ignored)
│   └── main_figure/                       # figure_1_composite.png & figure_1_composite.pdf
├── tests/                                 # Automated unit tests (pytest)
├── README.md                              # Self-contained documentation & guide
└── LICENSE                                # MIT License
```

---

## Quick Start (3 Steps)

```bash
# 1. Clone repository and install dependencies
git clone https://github.com/SMUyang/EGFR-co.git
cd EGFR-co
python3 -m venv .venv && source .venv/bin/activate
pip install pyyaml pandas numpy scipy matplotlib seaborn pysam scikit-learn pytest

# 2. Configure data paths (optional; default relative paths in data/ and outputs/ work out-of-the-box)
cp paths.yaml.example paths.yaml
$EDITOR paths.yaml

# 3. Run automated tests and generate the complete 6-panel main figure
python3 -m pytest tests/ -q
python scripts/generate_main_figure.py --out outputs/main_figure  # figure_1_composite.png/.pdf + per-panel stats
```

The figure scripts require the real input tables listed above.  If an input is
missing, malformed, or insufficient the run exits with code 2 and prints
`[ERROR] ...` explaining exactly what is wrong — no figure is produced from
invented data.

---

## Sample Queue Interface (`queue.template.tsv`)

Copy `queue.template.tsv` to `queue.tsv` and populate it with your samples.
For `--action figures`, Panel C reads `disease_group` and Panel E reads `endmer_csv`
from this manifest. Relative `insert_size_txt` and `endmer_csv` paths resolve from the
manifest directory. Configure A, B, D and F inputs using the table above.
Omit `--run` to preview the generated commands.

For historical cohort reproduction, supply the original private alias and exclusion
rules to `end_mer_latest_paired_analysis.py` using `--alias-tsv` and `--exclude-samples`.
The legacy server script reads its exclusion list from `EGFR_CO_EXCLUDE_SAMPLES`.

```bash
# 1. Validate sample queue pairs (ensures each biological pair has Single & Co-extraction arms)
python scripts/queue_runner.py --queue queue.template.tsv --action validate

# Preview the extraction commands
python scripts/queue_runner.py --queue queue.template.tsv --action endmer

# Run all six panels and the composite with a populated manifest and a fresh output directory
python scripts/queue_runner.py --queue queue.tsv --action figures --run --out-dir outputs/run_01
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
