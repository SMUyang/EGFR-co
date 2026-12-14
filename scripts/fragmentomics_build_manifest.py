#!/usr/bin/env python3
"""Build sample manifest from corrected pair table.

Default paths resolve through ``pathconfig.py`` (paths.yaml ->
EGFR_CO_* environment variables -> repository-relative defaults).
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pathconfig as _pc

try:
    from scripts.fragmentomics_common import build_sample_manifest
except ImportError:
    try:
        from upstream.fragmentomics_common import build_sample_manifest
    except ImportError:
        from fragmentomics_common import build_sample_manifest

DEFAULT_PAIR_TABLE = _pc.get("endmer_pairs", "outputs/end_mer_latest_paired_analysis/latest_end_mer_correct_pairs.tsv")
DEFAULT_OUT = _pc.get("frag_v2_manifest", "data/fragmentomics_genome_wide_v2/sample_manifest.tsv")

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair-table", default=str(DEFAULT_PAIR_TABLE))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    a = p.parse_args()

    manifest = build_sample_manifest(Path(a.pair_table))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, sep="\t", index=False)
    print(f"manifest_written\t{out}\tanalyses={len(manifest)}\tpairs={manifest['pair_id'].nunique()}", flush=True)
    for _, row in manifest.iterrows():
        bam = Path(row["bam"])
        print(
            f"  {row['analysis_id']:70s} sample={row['sample']:20s} "
            f"{row['extraction']:15s} {row['disease']:10s} pair={row['pair_id']:5s} "
            f"bam_exists={bam.exists()}",
            flush=True,
        )
