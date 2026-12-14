"""Regression tests for the real-input (fail-fast, no-simulation) contracts.

All fixtures are small synthetic tables (pair ids P01.., samples cf01/ec01..)
written into tmp_path — no patient identifiers, no repository paths touched.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import figure4_data as f4d
import panel_a_pca
import analyze_task3_insert_size_mean_curves as panel_b
import fragment_size_boxplot as panel_c
import end_mer_corrected_cluster_heatmap as panel_d
import panel_e_mer_leading_bases as panel_e
import panel_f_epigenomic_enrichment as panel_f


# ── shared fixture builders ──────────────────────────────────────────────────

QC_COLUMNS = [
    "pair_key", "extraction_method", "disease_group", "source_batch",
    "included_in_strict_replacement_queue", "included_after_exclusions",
    "ALIGNED_READS", "mapping_rate_pct", "PCT_CHIMERAS", "AT_DROPOUT",
    "GC_DROPOUT", "MEAN_INSERT_SIZE", "fastp_duplication_rate", "approx_depth",
]


def make_qc_rows(n_pairs=6, disease="Cancer"):
    # default n_pairs=6 keeps >= 5 complete pairs when one arm is removed below
    rng = np.random.default_rng(7)
    rows = []
    for i in range(1, n_pairs + 1):
        for method in ("Single", "Co-extraction"):
            shift = 0.0 if method == "Single" else 0.4
            rows.append({
                "pair_key": f"P{i:02d}",
                "extraction_method": method,
                "disease_group": disease,
                "source_batch": "first_FQ",
                "included_in_strict_replacement_queue": "True",
                "included_after_exclusions": "True",
                "ALIGNED_READS": str(int(2e7 + rng.integers(0, 5e6))),
                "mapping_rate_pct": f"{97 + shift:.2f}",
                "PCT_CHIMERAS": f"{2.1 + 0.1 * i + shift:.3f}",
                "AT_DROPOUT": f"{1.5 + 0.05 * i + shift:.3f}",
                "GC_DROPOUT": f"{1.2 + 0.04 * i + shift:.3f}",
                "MEAN_INSERT_SIZE": f"{165 + shift + rng.normal(0, 2):.2f}",
                "fastp_duplication_rate": f"{0.12 + 0.01 * i + shift:.4f}",
                "approx_depth": f"{300 + shift * 50 + rng.integers(0, 40):.1f}",
            })
    return pd.DataFrame(rows, columns=QC_COLUMNS)


def write_picard_histogram(path: Path, extra_header=True, sizes=(60, 90, 120, 150, 167, 200, 220, 300, 501),
                           count_base=10, mean=None):
    """count_base shifts counts so cf/ec fixtures differ (non-degenerate tests).

    ``mean`` supplies the Picard METRICS-section MEAN_INSERT_SIZE data row.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if extra_header:
        lines += ["## htsjdk.samtools.metrics", "## METRICS CLASS picard.analysis.InsertSizeMetrics"]
        lines += ["insert_size\tMEAN_INSERT_SIZE"]  # metric header
        if mean is not None:
            lines += [f"0\t{mean}"]  # metric data row (first non-# row after header)
    lines.append("## HISTOGRAM")
    lines.append("insert_size\tcount")
    for j, size in enumerate(sizes):
        lines.append(f"{size}\t{count_base + 3 * j}")
    path.write_text("\n".join(lines) + "\n")


def make_endmer_csv(path: Path, scale=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    mers = ["AAAA", "ACAC", "AGAG", "ATAT",
            "TTTT", "TGTC", "TATA", "TCGC",
            "CCCC", "CACA", "CGCG", "CTCT",
            "GGGG", "GAGA", "GTGT", "GCGC"]
    # per-leading-base totals (28+24+20+28) sum to 100: values are percentages
    values = {"A": 28.0, "T": 24.0, "C": 20.0, "G": 28.0}
    rows = [{"mer": m, "count_5prime": 100,
             "percent_5prime": values[m[0]] / 4,
             "oe_ratio_5prime": 1.0,
             "normalized_5prime": values[m[0]] / 4 * scale}
            for m in mers]
    pd.DataFrame(rows).to_csv(path, index=False)


SUMMARY_COLUMNS = ["pair_id", "extraction", "disease", "length_bin",
                   "gc_definition", "local_gc_control", "feature", "or"]


def make_or_rows(n_pairs=4, or_zero_pair=None, second_layer=True):
    feats = ["ccre_all", "dnase_footprint", "promoter_500bp_cpg", "promoter_500bp_non_cpg"]
    rows = []
    layers = [("mono_151_220", "q90", "flank_500bp", "Cancer")]
    if second_layer:
        layers.append(("mono_90_150", "fixed_0p60", "local_1kb", "Cancer"))
    for (lb, gc, ctrl, dis) in layers:
        for feat in feats:
            for i in range(1, n_pairs + 1):
                for j, ext in enumerate(("Single", "Co-extraction")):
                    orv = 1.0 + 0.15 * i + 0.2 * j + 0.05 * len(feat)
                    if or_zero_pair is not None and i == or_zero_pair and ext == "Single":
                        orv = 0.0
                    rows.append({
                        "pair_id": f"P{i:02d}", "extraction": ext, "disease": dis,
                        "length_bin": lb, "gc_definition": gc,
                        "local_gc_control": ctrl, "feature": feat, "or": f"{orv:.4f}",
                    })
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


# ── figure4_data helpers ─────────────────────────────────────────────────────

def test_as_bool_rejects_ambiguous_tokens():
    out = f4d.as_bool(pd.Series(["True", "False", "0", "1", "yes", "no"]))
    assert out.tolist() == [True, False, False, True, True, False]
    with pytest.raises(f4d.InputError):
        f4d.as_bool(pd.Series(["maybe"]))


def test_bin_length_counts_boundaries_and_denominator():
    hist = {89: 1, 90: 2, 150: 3, 151: 4, 220: 5, 221: 6, 500: 7, 501: 8}
    rows = f4d.bin_length_counts(hist)
    by = {r["length_bin"]: r for r in rows}
    assert by["90-150"]["count"] == 5      # 90 + 150, excludes 89 and 151
    assert by["151-220"]["count"] == 9     # 151 + 220
    assert by["221-500"]["count"] == 13    # 221 + 500, excludes 501
    total = 36.0
    assert all(abs(r["fraction"] - r["count"] / total) < 1e-12 for r in rows)


def test_parse_picard_histogram_rejections(tmp_path):
    good = tmp_path / "good" / "insert_size.txt"
    write_picard_histogram(good)
    assert sum(f4d.parse_picard_histogram(good).values()) > 0

    no_hist = tmp_path / "nohist.txt"
    no_hist.write_text("## METRICS\nfoo\tbar\n")
    with pytest.raises(f4d.InputError):
        f4d.parse_picard_histogram(no_hist)

    negative = tmp_path / "neg.txt"
    negative.write_text("## HISTOGRAM\ninsert_size\tcount\n100\t-5\n")
    with pytest.raises(f4d.InputError):
        f4d.parse_picard_histogram(negative)


def test_align_paired_whole_pair_and_duplicate(tmp_path):
    df = pd.DataFrame({
        "pair_id": ["P01", "P01", "P02", "P03"],
        "arm": ["cfDNA", "CoDNA", "cfDNA", "cfDNA"],
        "value": [1.0, 2.0, 3.0, 4.0],
    })
    wide, dropped = f4d.align_paired(df, "pair_id", "arm", ["value"], "t")
    assert list(wide.index) == ["P01"]
    assert dropped == ["P02", "P03"]

    dup = pd.DataFrame({
        "pair_id": ["P01", "P01", "P01"],
        "arm": ["cfDNA", "CoDNA", "CoDNA"],
        "value": [1.0, 2.0, 3.0],
    })
    with pytest.raises(f4d.InputError):
        f4d.align_paired(dup, "pair_id", "arm", ["value"], "t")


def test_paired_wilcoxon_failures_and_result():
    co = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    same = co.copy()
    with pytest.raises(f4d.InputError):  # all-zero differences
        f4d.paired_wilcoxon(co, same, "t")
    with pytest.raises(f4d.InputError):  # n below minimum
        f4d.paired_wilcoxon(np.array([1.0, 2.0]), np.array([2.0, 1.0]), "t", min_n=3)
    res = f4d.paired_wilcoxon(co, co + 1.0, "t")
    assert 0.0 < res["p"] <= 1.0 and res["n"] == 5
    assert res["test"] == f4d.WILCOXON_DEF


def test_bh_adjust_known_sequence():
    q = f4d.bh_adjust([0.01, 0.04, 0.03])
    assert q == pytest.approx([0.03, 0.04, 0.04])


def test_guard_output_dir(tmp_path):
    out = tmp_path / "out"
    f4d.guard_output_dir(out, overwrite=False)          # fresh dir OK
    (out / "x.txt").write_text("x")
    with pytest.raises(f4d.InputError):
        f4d.guard_output_dir(out, overwrite=False)      # non-empty refused
    f4d.guard_output_dir(out, overwrite=True)           # explicit overwrite OK


def test_queue_manifest_duplicates_rejected(tmp_path):
    q = tmp_path / "q.tsv"
    pd.DataFrame({
        "sample_id": ["cf01", "ec01", "cf01"],
        "pair_id": ["P01", "P01", "P01"],
        "extraction_method": ["Single", "Co-extraction", "Single"],
    }).to_csv(q, sep="\t", index=False)
    with pytest.raises(f4d.InputError):
        f4d.load_queue_manifest(q)


# ── Panel A ──────────────────────────────────────────────────────────────────

def test_panel_a_dynamic_explained_variance(tmp_path):
    qc = tmp_path / "qc.tsv"
    make_qc_rows(6).to_csv(qc, sep="\t", index=False)
    data = panel_a_pca.compute_panel_a(qc, disease="Cancer")
    assert data["n_pairs"] == 6
    pc1 = float(data["stats"]["PC1_var"].iloc[0])
    pc2 = float(data["stats"]["PC2_var"].iloc[0])
    assert 0 < pc1 < 1 and 0 < pc2 < 1 and pc1 >= pc2
    # fitted values are data-driven, not the old hardcoded 29.6% / 23.2%
    assert not (abs(pc1 - 0.296) < 1e-9 and abs(pc2 - 0.232) < 1e-9)


def test_panel_a_missing_metric_column(tmp_path):
    df = make_qc_rows(4).drop(columns=["MEAN_INSERT_SIZE"])
    qc = tmp_path / "qc.tsv"
    df.to_csv(qc, sep="\t", index=False)
    with pytest.raises(f4d.InputError, match="MEAN_INSERT_SIZE"):
        panel_a_pca.compute_panel_a(qc, disease="Cancer")


def test_panel_a_nonfinite_aborts_without_imputation(tmp_path):
    df = make_qc_rows(5)
    df.loc[0, "GC_DROPOUT"] = "NaN"
    qc = tmp_path / "qc.tsv"
    df.to_csv(qc, sep="\t", index=False)
    with pytest.raises(f4d.InputError, match="non-finite"):
        panel_a_pca.compute_panel_a(qc, disease="Cancer")


def test_panel_a_incomplete_pair_dropped_whole(tmp_path):
    df = make_qc_rows(6)
    df = df[~((df["pair_key"] == "P03") & (df["extraction_method"] == "Co-extraction"))]
    qc = tmp_path / "qc.tsv"
    df.to_csv(qc, sep="\t", index=False)
    data = panel_a_pca.compute_panel_a(qc, disease="Cancer")
    assert data["n_pairs"] == 5  # 6 pairs minus the one missing its Co-extraction arm
    assert any("incomplete" in n for n in data["notes"])


# ── Panel B ──────────────────────────────────────────────────────────────────

def test_panel_b_loads_real_histograms(tmp_path):
    pb = tmp_path / "pb_qc"
    for s in ("cf01", "ec01", "cf02", "ec02", "cf03", "ec03"):
        write_picard_histogram(pb / s / "insert_size.txt")
    samples = panel_b.load_samples(pb, max_insert_size=1000)
    table = panel_b.build_task3_curve_table(samples, 1000, 0)
    assert table["sample"].nunique() == 6
    assert set(table["group"].unique()) <= {"Single", "Co-extraction", "Exosome"}


def test_panel_b_rejects_unclassifiable_sample(tmp_path):
    pb = tmp_path / "pb_qc"
    for s in ("cf01", "ec01", "zz01"):
        write_picard_histogram(pb / s / "insert_size.txt")
    with pytest.raises(f4d.InputError, match="cf, ec, or ev"):
        panel_b.load_samples(pb, max_insert_size=1000)


# ── Panel C ──────────────────────────────────────────────────────────────────

def _write_queue(tmp_path, samples):
    q = tmp_path / "queue.tsv"
    pd.DataFrame(samples).to_csv(q, sep="\t", index=False)
    return q


def test_panel_c_refuses_without_cohort(tmp_path):
    with pytest.raises(f4d.InputError, match="refusing to invent"):
        panel_c.load_cohort_rows(tmp_path / "missing_audit.tsv", None)


def test_panel_c_unknown_extraction_method(tmp_path):
    q = _write_queue(tmp_path, [
        {"sample_id": "cf01", "pair_id": "P01", "extraction_method": "Weird",
         "disease_group": "Cancer"},
    ])
    with pytest.raises(f4d.InputError, match="extraction_method"):
        panel_c.load_cohort_rows(None, q)


def test_panel_c_missing_histogram_aborts(tmp_path):
    q = _write_queue(tmp_path, [
        {"sample_id": "cf01", "pair_id": "P01", "extraction_method": "Single",
         "disease_group": "Cancer"},
        {"sample_id": "ec01", "pair_id": "P01", "extraction_method": "Co-extraction",
         "disease_group": "Cancer"},
    ])
    cohort, _ = panel_c.load_cohort_rows(None, q)
    cohort, _ = panel_c.dedup_cohort(cohort)
    with pytest.raises(f4d.InputError, match="missing insert_size"):
        panel_c.compute_fragment_bins(cohort, tmp_path / "picard", ["Cancer"])


def test_panel_c_fractions_from_full_histogram(tmp_path):
    q = _write_queue(tmp_path, [
        {"sample_id": "cf01", "pair_id": "P01", "extraction_method": "Single",
         "disease_group": "Cancer"},
        {"sample_id": "ec01", "pair_id": "P01", "extraction_method": "Co-extraction",
         "disease_group": "Cancer"},
        {"sample_id": "cf02", "pair_id": "P02", "extraction_method": "Single",
         "disease_group": "Cancer"},
        {"sample_id": "ec02", "pair_id": "P02", "extraction_method": "Co-extraction",
         "disease_group": "Cancer"},
        {"sample_id": "cf03", "pair_id": "P03", "extraction_method": "Single",
         "disease_group": "Cancer"},
        {"sample_id": "ec03", "pair_id": "P03", "extraction_method": "Co-extraction",
         "disease_group": "Cancer"},
    ])
    picard = tmp_path / "picard"
    for s in ("cf01", "ec01", "cf02", "ec02", "cf03", "ec03"):
        base = 10 if s.startswith("cf") else 15  # arms must differ for a real test
        write_picard_histogram(picard / "bam_qc_endmer_first_FQ" / "pb_qc" / f"{s}.recal" / "insert_size.txt",
                               count_base=base)
    cohort, _ = panel_c.load_cohort_rows(None, q)
    cohort, _ = panel_c.dedup_cohort(cohort)
    fractions, _ = panel_c.compute_fragment_bins(cohort, picard, ["Cancer"])
    per_sample = fractions.groupby("display_sample")["fraction"].sum()
    # denominators are the full histogram: bins never sum above 1
    assert (per_sample <= 1 + 1e-9).all()
    assert (fractions["fraction"] >= 0).all()
    stats = panel_c.length_bin_stats(fractions)
    assert set(stats["length_bin"]) == {"90-150", "151-220", "221-500"}
    assert (stats["n_pairs"] == 3).all()
    assert stats["p_raw"].between(0, 1).all()


# ── Panel E ──────────────────────────────────────────────────────────────────

def _endmer_dir(tmp_path, n_pairs=4):
    d = tmp_path / "endmer"
    for i in range(1, n_pairs + 1):
        make_endmer_csv(d / f"cf{i:02d}.recal.end_mer.csv", scale=1.0 + 0.01 * i)
        make_endmer_csv(d / f"ec{i:02d}.recal.end_mer.csv", scale=1.0 - 0.01 * i)
    return d


def test_panel_e_rejects_missing_normalized_column(tmp_path):
    d = tmp_path / "endmer"
    path = d / "cf01.recal.end_mer.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"mer": ["AAAA"], "count_5prime": [10]}).to_csv(path, index=False)
    with pytest.raises(f4d.InputError, match="normalized_5prime"):
        panel_e.compute_panel_e(d, None, min_pairs=3)


def test_panel_e_rejects_wrong_normalization_total(tmp_path):
    d = _endmer_dir(tmp_path, 4)
    # break one sample: values now sum to ~50
    make_endmer_csv(d / "cf01.recal.end_mer.csv", scale=0.5)
    with pytest.raises(f4d.InputError, match="sums to"):
        panel_e.compute_panel_e(d, None, min_pairs=3)


def test_panel_e_stats_never_hardcode_p(tmp_path):
    d = _endmer_dir(tmp_path, 4)
    data = panel_e.compute_panel_e(d, None, min_pairs=3)
    assert data["n_pairs"] == 4
    assert len(data["stats"]) == 4  # one test per leading base
    assert data["stats"]["p_raw"].between(0, 1).all()
    assert "bh_q_within_table" in data["stats"].columns
    # no fabricated 0.0001 placeholders
    assert not (data["stats"]["p_raw"] == 0.0001).all()


# ── Panel F ──────────────────────────────────────────────────────────────────

def _write_summary(tmp_path, rows):
    p = tmp_path / "matched_or_summary.tsv"
    rows.to_csv(p, sep="\t", index=False)
    return tmp_path


def test_panel_f_layer_selection_isolation(tmp_path):
    d = _write_summary(tmp_path, make_or_rows(4, second_layer=True))
    data = panel_f.compute_panel_f(d)
    assert len(data["stats"]) == 4
    assert (data["stats"]["n_pairs"] == 4).all()
    # a non-existent layer aborts with the available values listed
    with pytest.raises(f4d.InputError, match="length_bin"):
        panel_f.compute_panel_f(d, length_bin="mono_9_9")


def test_panel_f_nonpositive_or_drops_whole_pair(tmp_path):
    d = _write_summary(tmp_path, make_or_rows(4, or_zero_pair=2))
    data = panel_f.compute_panel_f(d)
    # pair P02 is dropped for every feature (whole pair, not per-feature arm)
    assert (data["stats"]["n_pairs"] == 3).all()
    assert any("excluded" in n for n in data["notes"])


def test_panel_f_duplicate_rows_abort(tmp_path):
    rows = make_or_rows(4)
    dup = rows.iloc[[0]].copy()  # same (pair, extraction, feature, layer)
    pd.concat([rows, dup]).to_csv(tmp_path / "matched_or_summary.tsv", sep="\t", index=False)
    with pytest.raises(f4d.InputError, match="duplicate"):
        panel_f.compute_panel_f(tmp_path)


def test_panel_f_paired_delta_source_matches_summary(tmp_path):
    rows = make_or_rows(4)
    _write_summary(tmp_path, rows)
    summary_stats = panel_f.compute_panel_f(tmp_path, source="summary")["stats"]

    wide = rows[rows["length_bin"] == "mono_151_220"].pivot(
        index=["pair_id", "feature"], columns="extraction", values="or").reset_index()
    delta = pd.DataFrame({
        "pair_id": wide["pair_id"], "disease": "Cancer",
        "length_bin": "mono_151_220", "gc_definition": "q90",
        "local_gc_control": "flank_500bp", "feature": wide["feature"],
        "co_or": wide["Co-extraction"], "single_or": wide["Single"],
    })
    delta.to_csv(tmp_path / "matched_or_paired_delta.tsv", sep="\t", index=False)
    delta_stats = panel_f.compute_panel_f(tmp_path, source="paired-delta")["stats"]

    merged = summary_stats.merge(delta_stats, on="feature", suffixes=("_s", "_d"))
    assert np.allclose(merged["p_raw_s"], merged["p_raw_d"])
    assert (merged["n_pairs_s"] == merged["n_pairs_d"]).all()


# ── Panel D ──────────────────────────────────────────────────────────────────

def test_panel_d_metadata_from_pairs_table_only(tmp_path):
    rng = np.random.default_rng(3)
    pairs = ["P01", "P02", "P03", "P04"]
    index, rows = [], []
    for p in pairs:
        for ext in ("Single", "Co-extraction"):
            index.append(f"{p}|{ext}")
            rows.append(rng.normal(0, 1, 8))
    matrix = pd.DataFrame(rows, index=index,
                          columns=[f"M{k}" for k in range(8)])
    matrix_path = tmp_path / "matrix.tsv"
    matrix.to_csv(matrix_path, sep="\t")
    pairs_path = tmp_path / "pairs.tsv"
    pd.DataFrame({"pair_set": ["first_FQ"] * 4, "pair_id": pairs,
                  "disease": ["Cancer"] * 4}).to_csv(pairs_path, sep="\t", index=False)

    result = panel_d.compute_cluster(matrix_path, pairs_path, None, top_n=8)
    assert result["n_samples"] == 8

    # a matrix row absent from the pairs table aborts (no prefix guessing)
    matrix.loc["ZZ99|Single"] = rng.normal(0, 1, 8)
    matrix.to_csv(matrix_path, sep="\t")
    with pytest.raises(f4d.InputError, match="correct-pairs"):
        panel_d.compute_cluster(matrix_path, pairs_path, None, top_n=8)


# ── composite figure smoke tests (mini full-input fixtures) ─────────────────

def _build_full_fixture(tmp_path):
    root = tmp_path / "fx"
    root.mkdir()

    qc = root / "qc.tsv"
    make_qc_rows(6).to_csv(qc, sep="\t")

    pb = root / "pb_qc"
    for i in range(1, 5):
        for s in (f"cf{i:02d}", f"ec{i:02d}"):
            is_cf = s.startswith("cf")
            write_picard_histogram(pb / s / "insert_size.txt",
                                   count_base=10 if is_cf else 15,
                                   mean=165.2 + i if is_cf else 172.7 + i)

    endmer = root / "endmer"
    for i in range(1, 5):
        make_endmer_csv(endmer / f"cf{i:02d}.recal.end_mer.csv", scale=1.0 + 0.01 * i)
        make_endmer_csv(endmer / f"ec{i:02d}.recal.end_mer.csv", scale=1.0 - 0.01 * i)

    picard = root / "picard"
    for i in range(1, 5):
        for s in (f"cf{i:02d}", f"ec{i:02d}"):
            write_picard_histogram(
                picard / "bam_qc_endmer_first_FQ" / "pb_qc" / f"{s}.recal" / "insert_size.txt",
                count_base=10 if s.startswith("cf") else 15)

    queue_rows = []
    for i in range(1, 5):
        queue_rows.append({
            "sample_id": f"cf{i:02d}", "pair_id": f"P{i:02d}", "extraction_method": "Single",
            "disease_group": "Cancer",
            "endmer_csv": str(endmer / f"cf{i:02d}.recal.end_mer.csv"),
        })
        queue_rows.append({
            "sample_id": f"ec{i:02d}", "pair_id": f"P{i:02d}", "extraction_method": "Co-extraction",
            "disease_group": "Cancer",
            "endmer_csv": str(endmer / f"ec{i:02d}.recal.end_mer.csv"),
        })
    queue = root / "queue.tsv"
    pd.DataFrame(queue_rows).to_csv(queue, sep="\t", index=False)

    rng = np.random.default_rng(11)
    matrix_index = [f"P{i:02d}|{ext}" for i in range(1, 5)
                    for ext in ("Single", "Co-extraction")]
    matrix = pd.DataFrame(rng.normal(0, 1, (8, 8)), index=matrix_index,
                          columns=[f"M{k}" for k in range(8)])
    value_matrix = root / "matrix.tsv"
    matrix.to_csv(value_matrix, sep="\t")
    pairs = root / "pairs.tsv"
    pd.DataFrame({"pair_set": ["first_FQ"] * 4,
                  "pair_id": [f"P{i:02d}" for i in range(1, 5)],
                  "disease": ["Cancer"] * 4}).to_csv(pairs, sep="\t", index=False)

    frag = root
    make_or_rows(4).to_csv(frag / "matched_or_summary.tsv", sep="\t", index=False)
    return {
        "qc": qc, "pb": pb, "queue": queue, "picard": picard,
        "endmer": endmer, "value_matrix": value_matrix, "pairs": pairs, "frag": frag,
    }


def _composite_argv(fx, out):
    return [
        "--qc-tsv", str(fx["qc"]),
        "--pb-qc-dir", str(fx["pb"]),
        "--queue", str(fx["queue"]),
        "--picard-base", str(fx["picard"]),
        "--include-diseases", "Cancer",
        "--value-matrix", str(fx["value_matrix"]),
        "--pairs", str(fx["pairs"]),
        # no --diff-table: the configured default is absent here, so Panel D
        # ranks motifs by variance (never a fabricated table)
        "--top-n", "8",
        "--endmer-queue", str(fx["queue"]),
        "--frag-input", str(fx["frag"]),
        "--disease", "Cancer",
        "--out", str(out),
        "--dpi", "72",
    ]


def test_composite_figure_from_real_inputs(tmp_path):
    import generate_main_figure as gmf
    fx = _build_full_fixture(tmp_path)
    out = tmp_path / "main_out"
    rc = gmf.main(_composite_argv(fx, out))
    assert rc == 0
    assert (out / "figure_1_composite.png").is_file()
    for panel in "abcdef":
        assert (out / f"panel_{panel}_stats.tsv").is_file()


def test_composite_figure_aborts_when_input_missing(tmp_path):
    import generate_main_figure as gmf
    fx = _build_full_fixture(tmp_path)
    # remove one end-mer CSV -> Panel E must fail loudly
    next(fx["endmer"].glob("cf01*.csv")).unlink()
    out = tmp_path / "main_missing"
    rc = gmf.main(_composite_argv(fx, out))
    assert rc == 2
    assert not (out / "figure_1_composite.png").exists()


def test_composite_figure_refuses_to_overwrite(tmp_path):
    import generate_main_figure as gmf
    fx = _build_full_fixture(tmp_path)
    out = tmp_path / "main_out"
    assert gmf.main(_composite_argv(fx, out)) == 0
    assert gmf.main(_composite_argv(fx, out)) == 2  # non-empty without --overwrite
    argv = _composite_argv(fx, out)[:-2] + ["--overwrite", "--dpi", "72"]
    assert gmf.main(argv) == 0


# ── explicit duplicate / partial-metric rejection (advisor round) ────────────

def test_panel_e_duplicate_sample_per_arm_rejected(tmp_path):
    d = tmp_path / "endmer"
    # both files normalize to sample cf01 -> duplicate (pair 01, cfDNA arm)
    make_endmer_csv(d / "cf01.recal.end_mer.csv")
    make_endmer_csv(d / "cf01.end_mer.csv")
    make_endmer_csv(d / "ec01.recal.end_mer.csv")
    with pytest.raises(f4d.InputError, match="duplicate input files"):
        panel_e.compute_panel_e(d, None, min_pairs=3)


def test_panel_b_missing_metrics_mean_rejected(tmp_path):
    pb = tmp_path / "pb_qc"
    for i in range(1, 4):
        for s in (f"cf{i:02d}", f"ec{i:02d}"):
            write_picard_histogram(pb / s / "insert_size.txt", mean=None,
                                   count_base=10 if s.startswith("cf") else 15)
    samples = panel_b.load_samples(pb, max_insert_size=1000)
    table = panel_b.build_task3_curve_table(samples, 1000, 0)
    with pytest.raises(f4d.InputError, match="MEAN_INSERT_SIZE"):
        panel_b.plot_task3_mean_insert_box(
            table[["sample", "sample_id", "group", "mean_insert_size"]].drop_duplicates(),
            tmp_path / "out",
        )


def test_panel_b_duplicate_pair_arm_rejected(tmp_path):
    pb = tmp_path / "pb_qc"
    for s in ("cf01", "cf01b", "ec01", "ec02", "ec03"):  # cf01b duplicates pair 01 / Single
        write_picard_histogram(pb / s / "insert_size.txt", mean=170.0)
    samples = panel_b.load_samples(pb, max_insert_size=1000)
    table = panel_b.build_task3_curve_table(samples, 1000, 0)
    with pytest.raises(f4d.InputError, match="same \\(pair, arm\\)"):
        panel_b.plot_task3_mean_insert_box(
            table[["sample", "sample_id", "group", "mean_insert_size"]].drop_duplicates(),
            tmp_path / "out",
        )


def test_panel_d_explicit_diff_table_validation(tmp_path):
    rng = np.random.default_rng(5)
    matrix = pd.DataFrame(
        rng.normal(0, 1, (8, 8)),
        index=[f"P{i:02d}|{e}" for i in range(1, 5) for e in ("Single", "Co-extraction")],
        columns=[f"M{k}" for k in range(8)])
    matrix_path = tmp_path / "matrix.tsv"
    matrix.to_csv(matrix_path, sep="\t")
    pairs_path = tmp_path / "pairs.tsv"
    pd.DataFrame({"pair_set": ["first_FQ"] * 4, "pair_id": [f"P{i:02d}" for i in range(1, 5)],
                  "disease": ["Cancer"] * 4}).to_csv(pairs_path, sep="\t", index=False)

    # explicitly passed but absent -> InputError, not a silent variance fallback
    with pytest.raises(f4d.InputError, match="differential motif table"):
        panel_d.compute_cluster(matrix_path, pairs_path, tmp_path / "nope.tsv", top_n=8)
    # exists but malformed (no mer column) -> InputError
    bad_diff = tmp_path / "bad_diff.tsv"
    pd.DataFrame({"foo": [1, 2]}).to_csv(bad_diff, sep="\t", index=False)
    with pytest.raises(f4d.InputError, match="no 'mer' column"):
        panel_d.compute_cluster(matrix_path, pairs_path, bad_diff, top_n=8)
    # not provided at all -> variance ranking is the documented fallback
    result = panel_d.compute_cluster(matrix_path, pairs_path, None, top_n=8)
    assert len(result["mers"]) == 8


def test_panel_c_honours_explicit_insert_size_txt(tmp_path):
    hist_root = tmp_path / "hists"
    for s in ("cf01", "ec01", "cf02", "ec02", "cf03", "ec03"):
        write_picard_histogram(hist_root / f"{s}.txt",
                               count_base=10 if s.startswith("cf") else 15, mean=165.0)
    q = _write_queue(tmp_path, [
        {"sample_id": s, "pair_id": f"P{i:02d}",
         "extraction_method": "Single" if s.startswith("cf") else "Co-extraction",
         "disease_group": "Cancer", "insert_size_txt": str(hist_root / f"{s}.txt")}
        for i in range(1, 4) for s in (f"cf{i:02d}", f"ec{i:02d}")
    ])
    cohort, load_notes = panel_c.load_cohort_rows(None, q)
    cohort, _ = panel_c.dedup_cohort(cohort)
    # picard_base deliberately has no per-batch layout: only the explicit paths resolve
    fractions, _ = panel_c.compute_fragment_bins(cohort, tmp_path / "picard_empty", ["Cancer"])
    assert fractions["display_sample"].nunique() == 6
    assert any("insert_size_txt" in n for n in load_notes)


# ── standalone panel CLI entrypoints: exit 0 on the mini fixture, 2 when inputs are missing ──

def _standalone_cases(fx):
    return [
        (panel_a_pca, ["--input", str(fx["qc"]), "--disease", "Cancer",
                       "--out", "{out}", "--dpi", "72"]),
        (panel_b, ["--pb-qc-dir", str(fx["pb"]), "--out-dir", "{out}", "--dpi", "72"]),
        (panel_c, ["--queue", str(fx["queue"]), "--picard-base", str(fx["picard"]),
                   "--include-diseases", "Cancer", "--out", "{out}", "--dpi", "72"]),
        (panel_d, ["--value-matrix", str(fx["value_matrix"]), "--pairs", str(fx["pairs"]),
                   "--out-dir", "{out}", "--top-n", "8"]),
        (panel_e, ["--queue", str(fx["queue"]), "--out", "{out}", "--dpi", "72"]),
        (panel_f, ["--input", str(fx["frag"]), "--source", "summary",
                   "--disease", "Cancer", "--out", "{out}", "--dpi", "72"]),
    ]


def test_standalone_panel_clis_succeed_then_fail(tmp_path):
    fx = _build_full_fixture(tmp_path)
    for module, tmpl in _standalone_cases(fx):
        out = tmp_path / f"cli_out_{module.__name__}"
        argv = [a.format(out=out) for a in tmpl]
        assert module.main(argv) == 0, f"{module.__name__} CLI should succeed on the fixture"
        assert out.exists() and any(out.iterdir()), f"{module.__name__} wrote no outputs"

    # every entrypoint must exit 2 (not traceback) when its real input is missing
    missing_cases = [
        (panel_a_pca, ["--input", str(tmp_path / "no_qc.tsv"), "--out", "{out}"]),
        (panel_b, ["--pb-qc-dir", str(tmp_path / "no_pb"), "--out-dir", "{out}"]),
        (panel_c, ["--queue", str(tmp_path / "no_queue.tsv"), "--out", "{out}"]),
        (panel_d, ["--value-matrix", str(tmp_path / "no_matrix.tsv"),
                   "--pairs", str(tmp_path / "no_pairs.tsv"), "--out-dir", "{out}"]),
        (panel_e, ["--endmer-dir", str(tmp_path / "no_endmer"), "--out", "{out}"]),
        (panel_f, ["--input", str(tmp_path / "no_frag"), "--source", "summary", "--out", "{out}"]),
    ]
    for module, tmpl in missing_cases:
        out = tmp_path / f"cli_missing_{module.__name__}"
        argv = [a.format(out=out) for a in tmpl]
        assert module.main(argv) == 2, f"{module.__name__} should exit 2 on missing input"


# ── queue_runner --action figures --run: real execution under isolated fixtures ──

import os
import subprocess

import queue_runner

SYMLINK_ENTRIES = {
    "panel_a_pca_similarity.py": "panel_a_pca.py",
    "panel_b_insert_size.py": "analyze_task3_insert_size_mean_curves.py",
    "panel_c_fragment_bins.py": "fragment_size_boxplot.py",
    "panel_d_cluster_heatmap.py": "end_mer_corrected_cluster_heatmap.py",
    "panel_e_gc_bias_4mer.py": "panel_e_mer_leading_bases.py",
    "panel_h_epigenomic_enrichment.py": "panel_f_epigenomic_enrichment.py",
}


def _isolate_paths_via_env(monkeypatch, fx):
    """Point every panel's pathconfig default at the tmp fixture via EGFR_CO_*."""
    for key, value in [
        ("EGFR_CO_QC_STRICT_QUEUE", fx["qc"]),
        ("EGFR_CO_PB_QC_DIR", fx["pb"]),
        ("EGFR_CO_PICARD_BASE", fx["picard"]),
        ("EGFR_CO_VALUE_MATRIX", fx["value_matrix"]),
        ("EGFR_CO_ENDMER_PAIRS", fx["pairs"]),
        ("EGFR_CO_FRAG_V2_FSINAL_DIR", fx["frag"]),
    ]:
        monkeypatch.setenv(key, str(value))


def test_queue_runner_figures_run_executes_all_panels(tmp_path, monkeypatch):
    fx = _build_full_fixture(tmp_path)
    _isolate_paths_via_env(monkeypatch, fx)
    manifest = pd.read_csv(fx["queue"], sep="\t").iloc[:6].copy()
    manifest["endmer_csv"] = [str(Path(csv).relative_to(fx["queue"].parent)) for csv in manifest["endmer_csv"]]
    manifest.to_csv(fx["queue"], sep="\t", index=False)
    monkeypatch.setenv("EGFR_CO_AUDIT_TSV", str(fx["pairs"]))
    out = tmp_path / "figrun"
    rc = queue_runner.main([
        "--queue", str(fx["queue"]), "--action", "figures",
        "--run", "--out-dir", str(out),
    ])
    assert rc == 0
    # every panel entrypoint actually ran and wrote real outputs
    for sub in ("panel_a", "panel_b", "panel_c", "cluster_heatmap", "panel_e", "panel_f"):
        d = out / sub
        assert d.is_dir() and any(d.iterdir()), f"{sub} produced no outputs"
    assert (out / "main_figure" / "figure_1_composite.png").is_file()
    expected = set(manifest["sample_id"])
    for table, col in [("panel_c/fig8_fragment_size_fractions.tsv", "display_sample"),
                       ("panel_e/panel_e_leading_base_values.tsv", "sample")]:
        assert set(pd.read_csv(out / table, sep="\t")[col]) == expected
    stats = pd.read_csv(out / "main_figure/panel_e_stats.tsv", sep="\t")
    assert set(stats["n_pairs"]) == {3}


def test_queue_runner_figures_run_propagates_subprocess_failure(tmp_path, monkeypatch):
    fx = _build_full_fixture(tmp_path)
    _isolate_paths_via_env(monkeypatch, fx)
    monkeypatch.setenv("EGFR_CO_QC_STRICT_QUEUE", str(tmp_path / "missing_qc.tsv"))
    out = tmp_path / "figrun_fail"
    rc = queue_runner.main([
        "--queue", str(fx["queue"]), "--action", "figures",
        "--run", "--out-dir", str(out),
    ])
    assert rc != 0  # panel A (first command) exits 2; runner must not report success
    assert not (out / "main_figure" / "figure_1_composite.png").exists()


def test_queue_runner_missing_queue_file_is_clean_error(tmp_path):
    rc = queue_runner.main(["--queue", str(tmp_path / "nope.tsv"), "--action", "figures"])
    assert rc == 2


def test_symlink_entrypoints_resolve_and_answer_cli():
    for link, target in SYMLINK_ENTRIES.items():
        lp = REPO_ROOT / "scripts" / link
        assert lp.is_symlink(), f"{link} is not a symlink anymore"
        assert os.path.samefile(lp, REPO_ROOT / "scripts" / target), \
            f"{link} no longer points at {target}"
        proc = subprocess.run(
            [sys.executable, str(lp), "--help"], capture_output=True, text=True)
        assert proc.returncode == 0, f"{link} --help failed: {proc.stderr[:200]}"


def test_official_figure_entrypoints_avoid_legacy_script():
    cmds = "\n".join(queue_runner.cmd_figures())
    assert "generate_final_figures" not in cmds
    assert "generate_main_figure.py" in cmds
    # every script the runner invokes must be a real file (or symlink) in scripts/
    import re as _re
    for name in set(_re.findall(r"scripts/([A-Za-z0-9_]+\.py)", cmds)):
        assert (REPO_ROOT / "scripts" / name).exists(), f"runner invokes missing {name}"


# ── round 2: queue strictness, precedence, no partial outputs, legacy guards ──

def test_queue_runner_rejects_degenerate_queue_tables(tmp_path):
    header = "sample_id\tpair_id\textraction_method\n"
    empty_q = tmp_path / "empty.tsv"
    empty_q.write_text(header, encoding="utf-8")
    with pytest.raises(ValueError, match="no sample rows"):
        queue_runner.load_queue(empty_q)

    blank_q = tmp_path / "blank.tsv"
    blank_q.write_text(
        "sample_id\tpair_id\textraction_method\n"
        "cf01\t\tSingle\n"
        "ec01\tP01\tCo-extraction\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="blank cells"):
        queue_runner.load_queue(blank_q)

    # numeric-looking ids stay verbatim strings; a blank endmer_csv must fall
    # back to the default output path, never produce "--output nan"
    q = tmp_path / "ok.tsv"
    q.write_text(
        "sample_id\tpair_id\textraction_method\tbam_path\tendmer_csv\n"
        "cf01\t01\tSingle\t/bam/cf01.bam\t\n"
        "ec01\t01\tCo-extraction\t/bam/ec01.bam\t\n",
        encoding="utf-8",
    )
    df = queue_runner.load_queue(q)
    assert df["pair_id"].tolist() == ["01", "01"]  # not coerced to int 1
    cmds = queue_runner.cmd_endmer(df, threads=2)
    assert len(cmds) == 2
    joined = " ".join(cmds)
    assert "nan" not in joined
    assert "cf01.recal.end_mer.csv" in joined  # blank cell -> default path


def test_panel_c_explicit_queue_overrides_audit_tsv(tmp_path):
    # an audit TSV that, if (wrongly) used, points at samples with no
    # histograms and must fail — proving the explicit --queue wins
    audit = tmp_path / "audit.tsv"
    pd.DataFrame({
        "display_sample": ["AX01", "EX01"],
        "source_sample": ["AX01", "EX01"],
        "pair_key": ["PX01", "PX01"],
        "disease_group": ["Cancer", "Cancer"],
        "extraction_method": ["Single", "Co-extraction"],
        "source_batch": ["first_FQ", "first_FQ"],
        "included_in_strict_replacement_queue": [True, True],
    }).to_csv(audit, sep="\t", index=False)

    fx = _build_full_fixture(tmp_path)
    out = tmp_path / "panel_c_queue_wins"
    rc = panel_c.main([
        "--audit-tsv", str(audit),       # exists and would be picked by default
        "--queue", str(fx["queue"]),     # explicit queue is the cohort authority
        "--picard-base", str(fx["picard"]),
        "--include-diseases", "Cancer",
        "--out", str(out), "--dpi", "72",
    ])
    assert rc == 0
    frac = pd.read_csv(out / "fig8_fragment_size_fractions.tsv", sep="\t")
    samples = set(frac["display_sample"].astype(str))
    assert {"cf01", "ec01"}.issubset(samples)   # queue samples rendered
    assert not any(s.startswith(("AX", "EX")) for s in samples)  # audit ignored


def test_composite_panel_c_explicit_queue_overrides_audit(tmp_path):
    import generate_main_figure as gmf
    audit = tmp_path / "audit.tsv"
    pd.DataFrame({
        "display_sample": ["AX01", "EX01"],
        "source_sample": ["AX01", "EX01"],
        "pair_key": ["PX01", "PX01"],
        "disease_group": ["Cancer", "Cancer"],
        "extraction_method": ["Single", "Co-extraction"],
        "source_batch": ["first_FQ", "first_FQ"],
        "included_in_strict_replacement_queue": [True, True],
    }).to_csv(audit, sep="\t", index=False)
    fx = _build_full_fixture(tmp_path)
    out = tmp_path / "main_queue_wins"
    rc = gmf.main(_composite_argv(fx, out) + ["--audit-tsv", str(audit)])
    assert rc == 0
    assert (out / "figure_1_composite.png").is_file()


def test_queue_runner_run_midway_failure_leaves_no_partial_panel_outputs(
        tmp_path, monkeypatch):
    fx = _build_full_fixture(tmp_path)
    _isolate_paths_via_env(monkeypatch, fx)
    # strip MEAN_INSERT_SIZE from every Panel B histogram -> the pairing
    # validation fails BEFORE any Panel B output file is written
    for i in range(1, 5):
        for s in (f"cf{i:02d}", f"ec{i:02d}"):
            write_picard_histogram(fx["pb"] / s / "insert_size.txt", mean=None,
                                   count_base=10 if s.startswith("cf") else 15)
    out = tmp_path / "figrun_midway"
    rc = queue_runner.main([
        "--queue", str(fx["queue"]), "--action", "figures",
        "--run", "--out-dir", str(out),
    ])
    assert rc != 0  # panel A succeeded, panel B failed -> runner reports failure
    assert any((out / "panel_a").iterdir())  # completed panels keep their outputs
    panel_b_out = out / "panel_b"
    assert not panel_b_out.exists() or not any(panel_b_out.iterdir()), \
        "failed Panel B must not leave partial outputs behind"
    assert not (out / "main_figure" / "figure_1_composite.png").exists()


def test_panel_b_writes_nothing_when_pairing_fails(tmp_path):
    pb = tmp_path / "pb_qc"
    for i in range(1, 4):
        for s in (f"cf{i:02d}", f"ec{i:02d}"):
            write_picard_histogram(pb / s / "insert_size.txt", mean=None,
                                   count_base=10 if s.startswith("cf") else 15)
    out = tmp_path / "panel_b_out"
    assert panel_b.main(["--pb-qc-dir", str(pb), "--out-dir", str(out)]) == 2
    assert not out.exists() or not any(out.iterdir()), \
        "Panel B must fail before writing any file"


def test_legacy_generate_final_figures_fails_fast(tmp_path):
    import importlib.util as _ilu
    if _ilu.find_spec("fragmentomics_figure_counts") is not None:
        pytest.skip("server-side companion modules present; guard is a no-op here")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate_final_figures.py")],
        capture_output=True, text=True, cwd=str(tmp_path), timeout=120,
    )
    assert proc.returncode == 2
    assert "generate_main_figure.py" in proc.stderr  # points at the supported entry
    assert not (tmp_path / "outputs" / "final_figures").exists()  # died before mkdir


def test_end_mer_latest_paired_analysis_rules_are_explicit(tmp_path):
    import end_mer_latest_paired_analysis as empa
    assert empa.parse_exclude_samples("DEMO_A, DEMO_B,, ") == {"DEMO_A", "DEMO_B"}
    assert empa.parse_exclude_samples("") == set()

    alias_tsv = tmp_path / "aliases.tsv"
    pd.DataFrame({
        "source": ["raw03_endmer", "stage1_b2_endmer"],
        "sample": ["DEMO_ALIAS_A.recal", "DEMO_ALIAS_B.recal"],
        "pair_id": ["DEMO_PAIR_A", "DEMO_PAIR_B"],
        "arm": ["co", "single"],
        "disease": ["Cancer", ""],
    }).to_csv(alias_tsv, sep="\t", index=False)
    rules = empa.load_alias_table(alias_tsv)
    assert rules[("raw03_endmer", "DEMO_ALIAS_A.recal")] == ("DEMO_PAIR_A", "co", "Cancer")
    assert rules[("stage1_b2_endmer", "DEMO_ALIAS_B.recal")] == ("DEMO_PAIR_B", "single", None)
    # main() injects the loaded rules the same way before load_inventory()
    empa.SOURCE_SAMPLE_ALIASES.update(rules)
    try:
        assert empa.classify_sample_for_source("DEMO_ALIAS_A.recal", "raw03_endmer") == ("DEMO_PAIR_A", "co", "Cancer")
        assert empa.is_alias_sample("DEMO_ALIAS_B.recal", "stage1_b2_endmer")
    finally:
        empa.SOURCE_SAMPLE_ALIASES.clear()
    assert empa.load_alias_table(None) == {}

    bad = tmp_path / "bad.tsv"
    pd.DataFrame({"source": ["raw03_endmer"], "sample": ["X.recal"]}).to_csv(bad, sep="\t", index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        empa.load_alias_table(bad)
    dup = tmp_path / "dup.tsv"
    pd.DataFrame({
        "source": ["raw03_endmer", "raw03_endmer"],
        "sample": ["X.recal", "X.recal"],
        "pair_id": ["DEMO_A", "DEMO_B"], "arm": ["co", "co"],
    }).to_csv(dup, sep="\t", index=False)
    with pytest.raises(ValueError, match="duplicate rules"):
        empa.load_alias_table(dup)


def test_symlink_alias_entrypoints_execute_on_fixture(tmp_path):
    # the three historical alias names must behave like their targets under
    # real subprocess execution: exit 0 on the fixture, exit 2 on missing input
    fx = _build_full_fixture(tmp_path)
    cases = [
        ("panel_a_pca_similarity.py",
         ["--input", str(fx["qc"]), "--disease", "Cancer"],
         ["--input", str(tmp_path / "no_qc.tsv")]),
        ("panel_e_gc_bias_4mer.py",
         ["--queue", str(fx["queue"])],
         ["--endmer-dir", str(tmp_path / "no_endmer")]),
        ("panel_h_epigenomic_enrichment.py",
         ["--input", str(fx["frag"]), "--source", "summary", "--disease", "Cancer"],
         ["--input", str(tmp_path / "no_frag"), "--source", "summary"]),
    ]
    for link, ok_argv, missing_argv in cases:
        out_ok = tmp_path / f"alias_ok_{link}"
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / link)] + ok_argv
            + ["--out", str(out_ok), "--dpi", "72"],
            capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, f"{link} failed on fixture: {proc.stderr[-400:]}"
        assert out_ok.exists() and any(out_ok.iterdir()), f"{link} wrote nothing"

        out_missing = tmp_path / f"alias_missing_{link}"
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / link)] + missing_argv
            + ["--out", str(out_missing)],
            capture_output=True, text=True, timeout=300)
        assert proc.returncode == 2, f"{link} should exit 2 on missing input"
        assert "[ERROR]" in proc.stderr


def test_figure_queue_requires_panel_columns(tmp_path):
    q = tmp_path / "manifest.tsv"
    q.write_text("sample_id\tpair_id\textraction_method\nDEMO_A\tDEMO_PAIR\tSingle\n")
    out = tmp_path / "outputs"
    assert queue_runner.main(["--action", "figures", "--run", "--queue", str(q), "--out-dir", str(out)]) == 2
    assert not out.exists()


def test_panel_b_degenerate_bin_precedes_all_output(tmp_path):
    pb = tmp_path / "histograms"
    for i in range(1, 5):
        for prefix, mean in [("cf", 160), ("ec", 170)]:
            write_picard_histogram(pb / f"{prefix}{i}" / "insert_size.txt", count_base=10, mean=mean+i)
    out = tmp_path / "panel_b"
    assert panel_b.main(["--pb-qc-dir", str(pb), "--out-dir", str(out)]) == 2
    assert not any(out.iterdir())


def test_missing_alias_manifest_exits_cleanly(tmp_path):
    script = REPO_ROOT / "scripts/end_mer_latest_paired_analysis.py"
    proc = subprocess.run([sys.executable, str(script), "--alias-tsv", str(tmp_path / "missing.tsv")],
                          cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 2
    assert "[ERROR]" in proc.stderr and "Traceback" not in proc.stderr
