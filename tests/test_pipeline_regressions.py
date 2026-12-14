"""Regression tests for the 2026-12 code-completion round.

Covers the newly added / reworked pipeline pieces:

1. ``build_fragmentomics_tss_cpg_features`` output-file naming contract and
   TSS / promoter / CpG partitioning semantics.
2. Mini-BAM end-to-end chain: ``fragmentomics_sample_pipeline`` ->
   ``fragmentomics_aggregate`` -> ``panel_f_epigenomic_enrichment`` on
   synthetic pysam fixtures with hand-computed expected numbers.
3. Panel D rectangular (non-square) matrices: differential ranking ->
   batch-corrected clustering -> annotation tracks -> composite figure.
4. Panel A alias / queue / exclude-pairs cohort filtering.
5. Panel B half-open length-bin boundaries and queue-mode sample names.
6. Privacy scan: no patient identifiers / private paths / IP literals in any
   git-tracked file.
7. ``queue_runner`` --strict-cohort command wiring vs legacy behaviour.

All fixtures are synthetic and live under ``tmp_path``; the repository working
tree is never written.  No patient identifiers appear anywhere in this file.
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import figure4_data as f4d
import panel_a_pca
import analyze_task3_insert_size_mean_curves as insert_curves
import queue_runner
from test_real_input_guards import (
    make_endmer_csv,
    make_or_rows,
    make_qc_rows,
    write_picard_histogram,
)


# ── 1. feature-file naming + TSS/promoter/CpG semantics ─────────────────────

def test_build_features_file_names_and_semantics(tmp_path):
    import build_fragmentomics_tss_cpg_features as tss_feats

    gene = tmp_path / "genes.bed"
    gene.write_text(
        "chr1\t5000\t6000\tG1\t0\t+\n"
        "chr1\t10000\t11000\tG2\t0\t-\n"
    )
    # 11-column UCSC-style CpG island table; fields[10] is the per-base GC
    cpg = tmp_path / "cpg.bed"
    cpg.write_text(
        "chr1\t4800\t5200\tis1\t1000\t+\t4800\t5200\t0\t400\t75\n"
        "chr1\t15000\t16000\tis2\t1000\t+\t15000\t16000\t0\t500\t65\n"
    )
    out = tmp_path / "feat"
    counts = tss_feats.build_features(
        gene, cpg, out, promoter_flank=500, chrom_sizes={"chr1": 20000}
    )
    expected = {
        "promoter_500bp.hg38.bed",
        "promoter_500bp_cpg.hg38.bed",
        "promoter_500bp_non_cpg.hg38.bed",
        "cpg_all.hg38.bed",
        "cpg_high_gc70.hg38.bed",
        "tss_unique.hg38.bed",
        "tss_cpg_associated.hg38.bed",
        "tss_non_cpg.hg38.bed",
    }
    assert expected <= set(counts), sorted(set(counts))

    def read_bed(path):
        rows = []
        for line in (out / path).read_text().splitlines():
            f = line.split("\t")
            if f and f[0]:
                rows.append((f[0], int(f[1]), int(f[2]), f[3] if len(f) > 3 else ""))
        return rows

    # + strand TSS at 5000 -> [4500, 5500); - strand TSS at 10999 -> [10499, 11499)
    assert read_bed("promoter_500bp.hg38.bed") == [
        ("chr1", 4500, 5500, "G1"),
        ("chr1", 10499, 11499, "G2"),
    ]
    # island1 [4800, 5200) overlaps only promoter 1; island2 (GC 65 < 70) never high-GC
    assert [r[3] for r in read_bed("promoter_500bp_cpg.hg38.bed")] == ["G1"]
    assert [r[3] for r in read_bed("promoter_500bp_non_cpg.hg38.bed")] == ["G2"]
    assert read_bed("cpg_high_gc70.hg38.bed") == [("chr1", 4800, 5200, "is1")]
    assert [r[3] for r in read_bed("tss_cpg_associated.hg38.bed")] == ["G1"]
    assert [r[3] for r in read_bed("tss_non_cpg.hg38.bed")] == ["G2"]
    # the reported counts equal the real line counts
    assert counts["promoter_500bp.hg38.bed"] == 2
    assert counts["tss_unique.hg38.bed"] == 2
    assert counts["cpg_high_gc70.hg38.bed"] == 1

    # a non-default flank keeps the canonical 500 triplet and adds flank1000 files
    counts2 = tss_feats.build_features(gene, cpg, tmp_path / "feat2", promoter_flank=1000)
    assert {"promoter_flank1000bp.hg38.bed", "promoter_flank1000bp_cpg.hg38.bed"} <= set(counts2)
    assert {"promoter_500bp.hg38.bed", "promoter_500bp_cpg.hg38.bed"} <= set(counts2)


# ── 2. mini-BAM end-to-end fragmentomics chain ───────────────────────────────

FEAT_NAMES = [
    "ccre_all", "cpg_all", "cpg_high_gc70",
    "promoter_500bp_cpg", "promoter_500bp_non_cpg", "dnase_footprint",
]

# feature windows on chr1 (half-open).  every feature includes the shared
# window [2000, 2900) which contains both midpoints of the high-GC fragments.
FEATURE_WINDOWS = {
    "ccre_all": [(2000, 8000)],
    "cpg_all": [(2000, 2900), (3500, 4100)],
    "cpg_high_gc70": [(2000, 2900), (4100, 4700)],
    "promoter_500bp_cpg": [(2000, 2900), (4700, 5300)],
    "promoter_500bp_non_cpg": [(2000, 2900), (5300, 5900)],
    "dnase_footprint": [(2000, 2900), (5900, 6500)],
}


def _write_reference(tmp_path):
    import pysam

    fasta = tmp_path / "ref.fa"
    chr1 = ("G" * 10 + "T" * 10) * 1000      # period 20, 50% GC at every offset
    chr_m = "A" * 1000
    lines = [">chr1"]
    lines += [chr1[i:i + 60] for i in range(0, len(chr1), 60)]
    lines += [">chrM"]
    lines += [chr_m[i:i + 60] for i in range(0, len(chr_m), 60)]
    fasta.write_text("\n".join(lines) + "\n")
    pysam.faidx(str(fasta))
    return fasta


def _write_feature_beds(tmp_path):
    d = tmp_path / "featbed"
    d.mkdir()
    for name, windows in FEATURE_WINDOWS.items():
        with open(d / f"{name}.bed", "w") as fh:
            for j, (s, e) in enumerate(windows):
                fh.write(f"chr1\t{s}\t{e}\t{name}_{j}\n")
    return {name: str(d / f"{name}.bed") for name in FEATURE_WINDOWS}


def _mkread(header, name, flag, tid, start, mapq=60, tlen=0, mtid=None, mstart=-1):
    import pysam

    a = pysam.AlignedSegment(header)
    a.query_name = name
    a.flag = flag
    a.reference_id = tid
    a.reference_start = start
    a.mapping_quality = mapq
    a.cigartuples = [(0, 100)]
    a.next_reference_id = mtid if mtid is not None else tid
    a.next_reference_start = mstart
    a.template_length = tlen
    return a


def _pair_reads(header, tid, name, start, length=170, flag_extra=0, mapq=60):
    mstart = start + length - 100
    r1 = _mkread(header, name, 99 + flag_extra, tid, start, mapq=mapq,
                 tlen=length, mstart=mstart)
    r2 = _mkread(header, name, 147 + flag_extra, tid, mstart, mapq=mapq,
                 tlen=-length, mstart=start)
    return [r1, r2]


def _write_sample_bam(path, header, tid1, tid_m, n_high_in, k_in):
    """One synthetic BAM with hand-computed statistics.

    Valid fragments (all 170 bp, mono_151_220), 11 per arm: 3 high-GC
    fragments (start == 0 mod 20 -> 90/170 GC -> bin 529) of which
    ``n_high_in`` have midpoints inside the shared overlap window
    [2000, 2900) and the rest sit outside every window, plus a fixed
    background of 8 fragments (start == 10 mod 20 -> 80/170 GC -> bin 471):
    ``k_in`` inside the ccre window, one straddler at 7950 whose midpoint
    (8035) is outside every window, and 7 - k_in outside windows.  Nine
    rejection-control pairs (all phase 0, i.e. inside the high-GC bin and the
    shared overlap window) must be dropped by the read filters; a pair on
    chrM must never be visited because only chr1 is processed.
    """
    import pysam

    header = pysam.AlignmentHeader.from_dict(header)
    reads = []
    counter = [0]

    def name():
        counter[0] += 1
        return f"q{counter[0]:04d}"

    def add_pair(start, **kw):
        reads.extend(_pair_reads(header, tid1, name(), start, **kw))

    for start in (2100, 2700)[:n_high_in]:       # midpoints 2185 / 2785 inside [2000, 2900)
        add_pair(start)
    for start in (9000, 9060)[:3 - n_high_in]:   # midpoints 9085 / 9145 outside every window
        add_pair(start)
    for j in range(k_in):                        # inside background
        add_pair(2010 + 300 * j)
    add_pair(7950)                               # midpoint 8035: outside every window
    for j in range(7 - k_in):                    # outside background
        add_pair(9010 + 300 * j)

    # rejection controls: every one is phase 0 (high-GC bin 529) and inside the
    # shared window, so any surviving read would corrupt the exact counts below
    add_pair(2200, flag_extra=1024)              # duplicate
    add_pair(2300, flag_extra=512)               # qcfail
    add_pair(2400, flag_extra=256)               # secondary
    add_pair(2500, mapq=5)                       # MAPQ < 20
    reads.append(_mkread(header, name(), 163, tid1, 2600, tlen=170, mstart=2600))  # read2 only
    reads.append(_mkread(header, name(), 97, tid1, 2640, tlen=170, mstart=2710))   # improper pair
    reads.append(_mkread(header, name(), 99, tid1, 2660, tlen=170,
                         mtid=tid_m, mstart=100))  # mate on chrM
    add_pair(2800, length=80)                    # below the 90-500 range
    add_pair(3000, length=600)                   # above the 90-500 range
    # chrM control pair: only chr1 is requested, so this must never be counted
    reads.extend(_pair_reads(header, tid_m, name(), 100))

    with pysam.AlignmentFile(str(path), "wb", header=header) as out:
        for r in sorted(reads, key=lambda x: (x.reference_id, x.reference_start)):
            out.write(r)
    pysam.index(str(path))


def _parse_int_vector(cell):
    return np.array([int(x) for x in str(cell).split(",")], dtype=np.int64)


def _parse_int_matrix(cell):
    return np.array(
        [[int(v) for v in row.split(",")] for row in str(cell).split(";")],
        dtype=np.int64,
    )


def test_fragmentomics_end_to_end_mini_bam(tmp_path, monkeypatch, capsys):
    import fragmentomics_aggregate as fagg
    import fragmentomics_common as fcom
    import fragmentomics_sample_pipeline as fsp
    import panel_f_epigenomic_enrichment as panel_f

    fasta = _write_reference(tmp_path)
    overrides = _write_feature_beds(tmp_path)
    feats = fcom.load_feature_intervals(FEAT_NAMES, overrides)

    header = {"HD": {"VN": "1.6", "SO": "coordinate"},
              "SQ": [{"SN": "chr1", "LN": 20000}, {"SN": "chrM", "LN": 1000}]}
    tid1, tid_m = 0, 1

    pipeline_dir = tmp_path / "pipeline"
    for i in range(1, 5):
        # k_in background-inside count grows with the pair index; only the
        # ccre_all and cpg_all windows capture additional midpoints
        k_in = i + 3
        for token, extraction, n_high_in in (("single", "Single", 1), ("co", "Co-extraction", 2)):
            sample = f"S{i:02d}{token}"
            aid = fcom.make_analysis_id(f"P{i:02d}", extraction, sample, "test")
            bam = tmp_path / f"{aid}.bam"
            _write_sample_bam(bam, header, tid1, tid_m, n_high_in, k_in)
            fsp.run(
                aid, sample, "test", str(bam), extraction, "Cancer", f"P{i:02d}",
                str(pipeline_dir / "per_sample" / aid), str(fasta),
                feats, FEAT_NAMES, 1, 100000, ["chr1"], 1,
            )

    # per-sample checkpoint contract: exact histograms for every (pair, arm)
    for i in range(1, 5):
        k_in = i + 3
        for token, extraction, n_high_in in (("single", "Single", 1), ("co", "Co-extraction", 2)):
            sample = f"S{i:02d}{token}"
            aid = fcom.make_analysis_id(f"P{i:02d}", extraction, sample, "test")
            cp = pd.read_csv(pipeline_dir / "per_sample" / aid / "chr1.tsv", sep="\t", encoding="latin-1")
            # chrM is never processed
            assert not (pipeline_dir / "per_sample" / aid / "chrM.tsv").exists()
            mono = cp[cp["length_bin"] == "mono_151_220"].iloc[0]
            gh = _parse_int_vector(mono["gc_hist"])
            assert gh.sum() == 11                # 8 background + 3 high-GC; 9 controls dropped
            assert gh[471] == 8                  # background fragments
            assert gh[529] == 3                  # high-GC fragments
            oh = _parse_int_vector(mono["overlap_hist_ccre_all"])
            assert oh.sum() == n_high_in + k_in  # only midpoints inside [2000, 8000)
            assert oh[529] == n_high_in and oh[471] == k_in
            # both control windows are 50% GC on the period-20 reference
            f2 = _parse_int_matrix(mono["flank_2d"])
            l2 = _parse_int_matrix(mono["local_2d"])
            assert f2.shape == (1001, 100) and f2.sum() == 11
            assert l2.shape == (1001, 100) and l2.sum() == 11
            assert set(np.nonzero(f2.sum(axis=0))[0]) == {50}
            assert set(np.nonzero(l2.sum(axis=0))[0]) == {50}
            # short / long bins are empty by construction
            for lb in ("short_90_150", "long_221_500"):
                row = cp[cp["length_bin"] == lb].iloc[0]
                assert _parse_int_vector(row["gc_hist"]).sum() == 0

    agg_out = tmp_path / "aggregate"
    monkeypatch.setattr(fagg, "EXPECTED_CHROMS", {"chr1"})
    fagg.aggregate(pipeline_dir, agg_out, FEAT_NAMES)

    # q90 threshold: ceil(0.9*n) lands above the 8 background fragments
    thr = pd.read_csv(agg_out / "gc_thresholds.tsv", sep="\t")
    mono_thr = thr[thr["length_bin"] == "mono_151_220"]
    assert len(mono_thr) == 8
    assert np.allclose(mono_thr["q90_gc"], 0.529, atol=1e-9)
    assert (mono_thr["n_fragments"] == 11).all()

    # Mantel-Haenszel ORs on the selected layer: hand-computed fractions
    mh = pd.read_csv(agg_out / "matched_or_summary.tsv", sep="\t")
    sub = mh[(mh["length_bin"] == "mono_151_220") & (mh["gc_definition"] == "q90")
             & (mh["local_gc_control"] == "flank_500bp") & (mh["disease"] == "Cancer")]
    assert len(sub) == 48                       # 4 pairs x 2 arms x 6 features
    assert np.isfinite(sub["or"]).all()
    assert (sub["ci_low"] < sub["or"]).all() and (sub["or"] < sub["ci_high"]).all()
    cc = sub[sub["feature"] == "ccre_all"].set_index(["pair_id", "extraction"])["or"]
    ca = sub[sub["feature"] == "cpg_all"].set_index(["pair_id", "extraction"])["or"]
    for i in range(1, 5):
        c_ccre, d = i + 3, 5 - i                # inside-count and 8 - c complement
        assert cc[(f"P{i:02d}", "Single")] == pytest.approx(1.0 * d / (2 * c_ccre), rel=1e-9)
        assert cc[(f"P{i:02d}", "Co-extraction")] == pytest.approx(2.0 * d / (1 * c_ccre), rel=1e-9)
        c_cpg = 3 + (i >= 3) + (i >= 4)
        assert ca[(f"P{i:02d}", "Single")] == pytest.approx(1.0 * (8 - c_cpg) / (2 * c_cpg), rel=1e-9)
        assert ca[(f"P{i:02d}", "Co-extraction")] == pytest.approx(2.0 * (8 - c_cpg) / (1 * c_cpg), rel=1e-9)

    # every feature/pair shows the exact ln 4 paired enrichment
    delta = pd.read_csv(agg_out / "matched_or_paired_delta.tsv", sep="\t")
    subd = delta[(delta["length_bin"] == "mono_151_220") & (delta["gc_definition"] == "q90")
                 & (delta["local_gc_control"] == "flank_500bp")]
    assert len(subd) == 24                      # 4 pairs x 6 features
    assert np.allclose(subd["log_or_delta"], math.log(4.0), rtol=1e-9)

    # panel F: constant positive delta over 4 pairs -> one exact Wilcoxon p
    res = panel_f.compute_panel_f(agg_out, min_pairs=3)
    stats = res["stats"]
    assert len(stats) == 4                      # the 4 display features
    assert (stats["n_pairs"] == 4).all()
    assert np.allclose(stats["p_raw"], 0.125, rtol=1e-9)
    assert np.allclose(stats["bh_q_within_table"], 0.125, rtol=1e-9)
    assert np.allclose(stats["bh_q_18_family"], 0.125, rtol=1e-9)
    notes_text = "\n".join(res["notes"])
    assert "= 18 tests" in notes_text           # 6 features x 3 length layers
    assert "12 (feature, layer) test(s) recorded as NaN" in notes_text


# ── 3. Panel D rectangular matrices + composite ─────────────────────────────

MERS6 = ["AAAA", "ACAC", "CCCC", "CGCG", "GGGG", "GTGT"]


def _panel_d_csv(path, m0):
    rest = (100.0 - m0) / 5.0
    rows = [
        {"mer": m, "count_5prime": 100,
         "normalized_5prime": m0 if m == MERS6[0] else rest}
        for m in MERS6
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def _panel_d_fixture(tmp_path, n_pairs):
    """Return (diff_tsv, matrix_tsv, pairs_tsv, expected_by_arm) for n_pairs."""
    import end_mer_paired_differential as empd

    endmer = tmp_path / "endmer"
    endmer.mkdir()
    values = {}          # (pair, arm) -> {mer: value}
    for i in range(1, n_pairs + 1):
        pair = f"R{i:02d}"
        m0_single, m0_co = 10.0 - 0.4 * i, 10.0 + 1.6 * i
        for token, m0 in (("single", m0_single), ("co", m0_co)):
            csv_path = endmer / f"{pair}_{token}.csv"
            _panel_d_csv(csv_path, m0)
            values[(pair, token)] = {
                m: (m0 if m == MERS6[0] else (100.0 - m0) / 5.0) for m in MERS6
            }
    # build the correct-pairs table (single_path / co_path columns)
    pairs_tbl = []
    for i in range(1, n_pairs + 1):
        pair = f"R{i:02d}"
        pairs_tbl.append({
            "pair_id": pair,
            "single_path": str(endmer / f"{pair}_single.csv"),
            "co_path": str(endmer / f"{pair}_co.csv"),
        })
    pairs_tsv = tmp_path / "diff_pairs.tsv"
    pd.DataFrame(pairs_tbl).to_csv(pairs_tsv, sep="\t", index=False)
    diff_tsv = tmp_path / "diff.tsv"
    rc = empd.main(["--pairs", str(pairs_tsv), "--out", str(diff_tsv)])
    assert rc == 0

    # rectangular value matrix: add one unmatched Healthy pair beyond the cancer cohort
    matrix_rows = []
    for i in range(1, n_pairs + 1):
        pair = f"R{i:02d}"
        for token, extraction in (("single", "Single"), ("co", "Co-extraction")):
            matrix_rows.append({"sample": f"{pair}|{extraction}",
                                **{m: values[(pair, token)][m] for m in MERS6}})
    healthy = endmer / "R99_single.csv"
    _panel_d_csv(healthy, 10.0)
    hvals = pd.read_csv(healthy).set_index("mer")["normalized_5prime"]
    for token, extraction in (("single", "Single"), ("co", "Co-extraction")):
        matrix_rows.append({"sample": f"R99|{extraction}",
                            **{m: float(hvals[m]) for m in MERS6}})
    matrix_tsv = tmp_path / "matrix.tsv"
    pd.DataFrame(matrix_rows).set_index("sample").to_csv(matrix_tsv, sep="\t")

    correct_pairs = tmp_path / "correct_pairs.tsv"
    cp_rows = []
    for i in range(1, n_pairs + 1):
        cp_rows.append({"pair_set": "first_FQ", "pair_id": f"R{i:02d}", "disease": "Cancer"})
    cp_rows.append({"pair_set": "first_FQ", "pair_id": "R99", "disease": "Healthy"})
    pd.DataFrame(cp_rows).to_csv(correct_pairs, sep="\t", index=False)
    return diff_tsv, matrix_tsv, correct_pairs, values


def test_panel_d_rectangular_cluster_and_annotation(tmp_path):
    import end_mer_corrected_cluster_heatmap as panel_d
    import generate_main_figure as gmf

    n_pairs = 5
    diff_tsv, matrix_tsv, pairs_tsv, _ = _panel_d_fixture(tmp_path, n_pairs)

    diff = pd.read_csv(diff_tsv, sep="\t")
    assert len(diff) == 256                      # full 4-mer family ranked
    assert diff["pvalue_ttest"].is_monotonic_increasing
    top6 = diff.head(6)
    assert set(top6["mer"]) == set(MERS6)        # the 6 informative motifs first
    assert top6["pvalue_ttest"].max() < 1.0

    for arm_order, expect_cols in (("co-first", 10), ("cfdna-first", 11)):
        data = panel_d.compute_cluster(
            matrix_tsv, pairs_tsv, diff_tsv, top_n=6,
            disease="Cancer", arm_order=arm_order,
        )
        assert data["n_samples"] == 10           # 5 pairs x 2 arms, Healthy pair excluded
        assert data["selected"].shape == (10, 6)
        assert data["z"].shape == (6, 10)        # transposed: motifs x displayed samples
        assert set(data["mers"]) == set(MERS6)
        extraction_seq = data["metadata"]["extraction"].tolist()
        if arm_order == "cfdna-first":
            assert extraction_seq[:5] == ["Single"] * 5
            assert extraction_seq[5:] == ["Co-extraction"] * 5
        else:
            assert extraction_seq[:5] == ["Co-extraction"] * 5
            assert extraction_seq[5:] == ["Single"] * 5

        png = tmp_path / f"heatmap_{arm_order.replace('-', '')}.png"
        panel_d.plot_clustered_heatmap(
            data["selected"], data["metadata"], png,
            z=data["z"], row_linkage=data["row_linkage"], arm_order=arm_order,
        )
        assert png.exists() and png.stat().st_size > 0

        # composite drawing contract: annotation strip shape and heatmap cells
        fig = plt.figure(figsize=(6, 4))
        gs = fig.add_gridspec(2, 1, height_ratios=[0.07, 1.0])
        ann_ax = fig.add_subplot(gs[0])
        ax = fig.add_subplot(gs[1])
        gmf._draw_panel_d(ax, ann_ax, data, arm_order=arm_order)
        assert ann_ax.images[0].get_array().shape[:2] == (2, expect_cols)
        assert ax.images[0].get_array().shape == (6, expect_cols)
        plt.close(fig)


def test_main_figure_composite_rectangular_panel_d(tmp_path):
    import generate_main_figure as gmf

    n_pairs = 4
    diff_tsv, matrix_tsv, correct_pairs, _ = _panel_d_fixture(tmp_path, n_pairs)

    qc = tmp_path / "qc.tsv"
    make_qc_rows(6).to_csv(qc, sep="\t", index=False)

    pb = tmp_path / "pb_qc"
    for i in range(1, n_pairs + 1):
        write_picard_histogram(pb / f"cf{i:02d}" / "insert_size.txt",
                               count_base=10, mean=160.0 + i)
        write_picard_histogram(pb / f"ec{i:02d}" / "insert_size.txt",
                               count_base=20, mean=170.0 + i)

    endmer = tmp_path / "panel_e_endmer"
    endmer.mkdir()
    queue_rows = []
    for i in range(1, n_pairs + 1):
        for prefix, token, base in (("cf", "Single", 1.0), ("ec", "Co-extraction", 1.05)):
            sample = f"{prefix}{i:02d}"
            csv_path = endmer / f"{sample}.csv"
            make_endmer_csv(csv_path, scale=base)
            queue_rows.append({
                "sample_id": sample,
                "pair_id": f"P{i:02d}",
                "extraction_method": token,
                "disease_group": "Cancer",
                "endmer_csv": f"panel_e_endmer/{sample}.csv",
                "insert_size_txt": f"pb_qc/{sample}/insert_size.txt",
            })
    queue_tsv = tmp_path / "queue.tsv"
    pd.DataFrame(queue_rows).to_csv(queue_tsv, sep="\t", index=False)

    frag = tmp_path / "frag"
    frag.mkdir()
    make_or_rows(n_pairs).to_csv(frag / "matched_or_summary.tsv", sep="\t", index=False)

    out = tmp_path / "main_figure"
    argv = [
        "--qc-tsv", str(qc),
        "--pb-qc-dir", str(pb),
        "--queue", str(queue_tsv),
        "--value-matrix", str(matrix_tsv), "--pairs", str(correct_pairs),
        "--diff-table", str(diff_tsv), "--top-n", "6",
        "--panel-d-disease", "Cancer", "--panel-d-arm-order", "cfdna-first",
        "--endmer-queue", str(queue_tsv),
        "--frag-input", str(frag),
        "--out", str(out),
    ]
    assert gmf.main(argv) == 0
    assert (out / "figure_1_composite.png").exists()
    d_stats = pd.read_csv(out / "panel_d_stats.tsv", sep="\t")
    assert int(d_stats["n_samples"].iloc[0]) == 8     # 4 pairs x 2 cancer arms
    assert int(d_stats["n_mers"].iloc[0]) == 6
    assert d_stats["disease_counts"].iloc[0] == "Cancer=8"
    # value_counts order is not fixed for tied counts -> compare as a set
    assert set(d_stats["extraction_counts"].iloc[0].split(";")) == {
        "Single=4", "Co-extraction=4"}


# ── 4. Panel A cohort filtering ──────────────────────────────────────────────

def test_panel_a_alias_queue_exclude_and_unknown_arm(tmp_path):
    # queue-style arm aliases normalize to cfDNA / CoDNA
    df = make_qc_rows(6)
    arms = []
    for value in df["extraction_method"]:
        arms.append({"Single": "cfDNA only", "Co-extraction": "cfDNA+evDNA"}[value])
    df["extraction_method"] = arms
    qc = tmp_path / "qc_alias_arms.tsv"
    df.to_csv(qc, sep="\t", index=False)
    res = panel_a_pca.compute_panel_a(qc, disease="Cancer", min_pairs=5)
    assert res["n_pairs"] == 6
    assert set(res["scores"]["group"]) == {"cfDNA", "CoDNA"}

    # alias pair ids remap first, then queue restricts and exclude-pairs drops
    alias = tmp_path / "alias.tsv"
    pd.DataFrame({
        "alias_id": [f"A{i:02d}" for i in range(1, 7)],
        "pair_id": [f"P{i:02d}" for i in range(1, 7)],
    }).to_csv(alias, sep="\t", index=False)
    df2 = make_qc_rows(6)
    df2["pair_key"] = [f"A{i:02d}" for i in range(1, 7) for _ in ("Single", "Co-extraction")]
    qc2 = tmp_path / "qc_alias_ids.tsv"
    df2.to_csv(qc2, sep="\t", index=False)
    amap = f4d.load_pair_alias_map(alias)
    res2 = panel_a_pca.compute_panel_a(qc2, disease="Cancer", alias_map=amap,
                                       exclude_pairs="P06", min_pairs=5)
    assert res2["n_pairs"] == 5
    assert any("pair alias remap applied to 6 alias id(s)" in n for n in res2["notes"])
    assert not (res2["scores"]["pair_key"] == "P06").any()

    # a queue manifest keeps only its own pairs
    queue_rows = []
    for i in range(1, 6):
        queue_rows += [
            {"sample_id": f"s{i}a", "pair_id": f"P{i:02d}", "extraction_method": "Single"},
            {"sample_id": f"s{i}b", "pair_id": f"P{i:02d}", "extraction_method": "Co-extraction"},
        ]
    queue = tmp_path / "queue.tsv"
    pd.DataFrame(queue_rows).to_csv(queue, sep="\t", index=False)
    res3 = panel_a_pca.compute_panel_a(qc, disease="Cancer", queue_tsv=queue, min_pairs=5)
    assert res3["n_pairs"] == 5
    assert any(n.startswith("queue filter: kept") for n in res3["notes"])

    # an arm label outside the alias table aborts (no silent coercion)
    bad = make_qc_rows(6)
    bad.loc[0, "extraction_method"] = "Plasma"
    qc_bad = tmp_path / "qc_bad_arm.tsv"
    bad.to_csv(qc_bad, sep="\t", index=False)
    with pytest.raises(f4d.InputError, match="alias"):
        panel_a_pca.compute_panel_a(qc_bad, disease="Cancer", min_pairs=5)


# ── 5. insert-size half-open bins + queue-mode names ─────────────────────────

def test_insert_size_half_open_bin_boundaries():
    sizes = (89, 90, 150, 151, 220, 221, 500, 501)
    total = 16
    samples = [
        insert_curves.InsertSizeSample(
            sample=sample_id, insert_sizes=list(sizes), counts=[2] * 8,
            fractions=[2 / total] * 8, mean_insert_size=200.0,
            group=group, pair_id="Q01",
        )
        for sample_id, group in (
            ("SAMP-101A", "Single"), ("SAMP-101B", "Co-extraction"),
        )
    ]
    table = insert_curves.build_task3_length_bin_table(samples)
    assert len(table) == 6                       # 2 samples x 3 bins
    for _, row in table.iterrows():
        assert row["count"] == 4                 # 89 and 501 fall outside every bin
        assert row["fraction"] == pytest.approx(0.25)
    assert set(table["group"]) == {"Single", "Co-extraction"}
    assert (table["pair_id"] == "Q01").all()     # explicit pair ids survive
    assert set(table["sample"]) == {"SAMP-101A", "SAMP-101B"}


def test_load_cohort_samples_queue_non_cf_ec_names(tmp_path):
    sizes = (89, 90, 150, 151, 220, 221, 500, 501)
    pb = tmp_path / "pb_qc"
    write_picard_histogram(pb / "SAMP-101A" / "insert_size.txt",
                           sizes=sizes, count_base=10, mean=210.0)
    write_picard_histogram(pb / "SAMP-101B" / "insert_size.txt",
                           sizes=sizes, count_base=20, mean=190.0)
    queue = tmp_path / "queue.tsv"
    pd.DataFrame({
        "sample_id": ["SAMP-101A", "SAMP-101B"],
        "pair_id": ["Q01", "Q01"],
        "extraction_method": ["cfDNA only", "cfDNA+evDNA"],
        "disease_group": ["Cancer", "Cancer"],
    }).to_csv(queue, sep="\t", index=False)
    samples, _ = insert_curves.load_cohort_samples(pb, queue_tsv=queue, disease="Cancer")
    assert len(samples) == 2
    assert {s.sample: s.group for s in samples} == {
        "SAMP-101A": "Single", "SAMP-101B": "Co-extraction",
    }
    assert all(s.pair_id == "Q01" for s in samples)


def test_load_cohort_samples_audit_batch_dedup(tmp_path):
    """Audit-mode cohort loading must resolve the same (pair, arm) reported
    under two source batches with the co_raw > b2_single > first_FQ priority
    (the ordering panel C uses) instead of failing pair alignment."""
    sizes = (89, 90, 150, 151, 220, 221, 500, 501)
    base = tmp_path
    write_picard_histogram(base / "bam_qc_endmer/pb_qc/CO-A01.recal/insert_size.txt",
                           sizes=sizes, count_base=10, mean=205.0)
    write_picard_histogram(base / "bam_qc_endmer_b2/pb_qc/B2-A01.recal/insert_size.txt",
                           sizes=sizes, count_base=20, mean=185.0)
    write_picard_histogram(base / "bam_qc_endmer/pb_qc/CO-A01E.recal/insert_size.txt",
                           sizes=sizes, count_base=30, mean=215.0)
    audit = tmp_path / "audit.tsv"
    pd.DataFrame({
        "included_in_strict_replacement_queue": ["yes", "yes", "yes"],
        "disease_group": ["Cancer", "Cancer", "Cancer"],
        "extraction_method": ["cfDNA only", "cfDNA only", "cfDNA+evDNA"],
        "source_batch": ["co_raw", "b2_single", "co_raw"],
        "source_sample": ["CO-A01", "B2-A01", "CO-A01E"],
        "pair_key": ["A01", "A01", "A01"],
    }).to_csv(audit, sep="\t", index=False)
    samples, notes = insert_curves.load_cohort_samples(
        base / "bam_qc_endmer/pb_qc", queue_tsv=None, audit_tsv=audit,
        picard_base=base, disease="Cancer")
    assert len(samples) == 2
    by_group = {s.group: s for s in samples}
    assert by_group["Single"].sample == "CO-A01"
    assert by_group["Single"].mean_insert_size == pytest.approx(205.0)
    assert by_group["Co-extraction"].mean_insert_size == pytest.approx(215.0)
    assert any("audit batch dedup" in n for n in notes)


# ── 6. privacy scan over tracked files ───────────────────────────────────────

def test_tracked_files_carry_no_private_identifiers():
    # tokens are built by string concatenation so this test file itself never
    # carries the literals it scans for
    private_roots = ("/work" "space/data" "set/private", "/ho" "me/hx", "/Use" "rs/hyan")
    patient_ids = ("B" "1", "B" "13", "B" "14", "B" "31", "SB" "31",
                   "NA-P" "1", "NA-2-SP" "4", "E" "31")
    ip_re = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])")

    proc = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files"],
                          capture_output=True, text=True, check=True)
    files = [f for f in proc.stdout.splitlines() if f.strip()]
    assert len(files) >= 30                      # the scan actually covers the repo

    offenders = []
    for rel in files:
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for root in private_roots:
            if root in text:
                offenders.append(f"{rel}: private path root")
        for pid in patient_ids:
            if re.search(rf"(?<![A-Za-z0-9-]){re.escape(pid)}(?![A-Za-z0-9-])", text):
                offenders.append(f"{rel}: patient id {pid[:2]}**")
        if ip_re.search(text):
            offenders.append(f"{rel}: ipv4-like literal")
    assert not offenders, sorted(set(offenders))[:20]


# ── 7. queue_runner strict vs legacy command wiring ──────────────────────────

def test_queue_runner_strict_vs_legacy_figure_commands(tmp_path):
    queue_rows = []
    for i in (1, 2):
        queue_rows += [
            {"sample_id": f"cf{i:02d}", "pair_id": f"P{i:02d}",
             "extraction_method": "Single", "disease_group": "Cancer",
             "endmer_csv": f"endmer/s{i}.csv"},
            {"sample_id": f"ec{i:02d}", "pair_id": f"P{i:02d}",
             "extraction_method": "Co-extraction", "disease_group": "Cancer",
             "endmer_csv": f"endmer/s{i}c.csv"},
        ]
    queue = tmp_path / "queue.tsv"
    pd.DataFrame(queue_rows).to_csv(queue, sep="\t", index=False)

    legacy = queue_runner.cmd_figures(out_dir=tmp_path / "out", queue_path=queue)
    strict = queue_runner.cmd_figures(out_dir=tmp_path / "out", queue_path=queue,
                                      strict_cohort=True)
    assert len(legacy) == 7 and len(strict) == 7

    qq = str(queue)
    # legacy: only panels C and E receive the manifest
    for idx, letter in enumerate("ABCDEFG"[:6]):
        carries = f"--queue {qq}" in legacy[idx]
        assert carries == (letter in "CE"), (letter, legacy[idx])
    # strict: panels A, B, C, D, E and F all receive it
    for idx, letter in enumerate("ABCDEFG"[:6]):
        assert f"--queue {qq}" in strict[idx], (letter, strict[idx])
    # composite: strict additionally wires --panel-b-queue
    assert f"--panel-b-queue {qq}" not in legacy[6]
    assert f"--panel-b-queue {qq}" in strict[6]
    assert f"--endmer-queue {qq}" in legacy[6] and f"--endmer-queue {qq}" in strict[6]
    # the wiring is deterministic
    assert legacy == queue_runner.cmd_figures(out_dir=tmp_path / "out", queue_path=queue)
