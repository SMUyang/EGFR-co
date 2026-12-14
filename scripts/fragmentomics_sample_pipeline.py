#!/usr/bin/env python3
"""Per-sample fragmentomics: GC hist + feature overlap + local/flank GC 2D hist.

Multi-processes across chromosomes using fork (when available) to maximize CPU.
Each chrom worker independently opens FASTA + BAM, processes reads, writes checkpoint.

Default reference path resolves through ``pathconfig.py`` (paths.yaml ->
EGFR_CO_* environment variables -> repository-relative default).
"""
from __future__ import annotations
import argparse, sys, time
import multiprocessing as mp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pathconfig as _pc
import numpy as np, pandas as pd, pysam

try:
    from scripts.fragmentomics_common import (CHROMS, GC_BINS, LENGTH_BINS,
        assign_length_bin, gc_prefix_for, load_feature_intervals, point_overlap)
except ImportError:
    try:
        from upstream.fragmentomics_common import (CHROMS, GC_BINS, LENGTH_BINS,
            assign_length_bin, gc_prefix_for, load_feature_intervals, point_overlap)
    except ImportError:
        from fragmentomics_common import (CHROMS, GC_BINS, LENGTH_BINS,
            assign_length_bin, gc_prefix_for, load_feature_intervals, point_overlap)

LOCAL_GC_BINS = 100
FLANK_BP = 500
PRIORITY = ["promoter_500bp_cpg", "cpg_high_gc70", "cpg_all", "ccre_all",
            "promoter_500bp_non_cpg", "dnase_footprint"]

DEFAULT_REFERENCE = _pc.get("reference_fasta", "data/ref/hg38.fa")

# Module-level holder for feature intervals, set before Pool creation.
# Fork children inherit this via copy-on-write (no pickling cost).
_FEATURES = None


def _process_chrom(args):
    """Process one chromosome: FASTA → BAM → histograms → checkpoint.

    Uses _FEATURES from module scope (inherited via fork).
    Returns (chrom, passed, elapsed_sec, skipped).
    """
    chrom, bam, ref, out_dir_str, analysis_id, sample, source, extraction, \
        disease, pair_id, feat_names, bam_threads, max_frag = args

    out_dir = Path(out_dir_str)
    cp = out_dir / f"{chrom}.tsv"
    tmp = out_dir / f"{chrom}.tsv.tmp"

    if cp.exists() and cp.stat().st_size > 0:
        return (chrom, 0, 0, True)
    if tmp.exists():
        tmp.unlink()

    t0 = time.time()
    features = _FEATURES  # inherited via fork

    # FASTA: open per chrom (each worker is independent)
    fa = pysam.FastaFile(ref)
    sl = fa.get_reference_length(chrom)
    pref = gc_prefix_for(fa.fetch(chrom, 0, sl))
    fa.close()

    # Accumulators
    gc_h = {lb: np.zeros(GC_BINS, np.int64) for lb in LENGTH_BINS}
    ov_h = {f: {lb: np.zeros(GC_BINS, np.int64) for lb in LENGTH_BINS} for f in feat_names}
    l2d = {lb: np.zeros((GC_BINS, LOCAL_GC_BINS), np.int64) for lb in LENGTH_BINS}
    lv2d = {f: {lb: np.zeros((GC_BINS, LOCAL_GC_BINS), np.int64) for lb in LENGTH_BINS} for f in feat_names}
    f2d = {lb: np.zeros((GC_BINS, LOCAL_GC_BINS), np.int64) for lb in LENGTH_BINS}
    fv2d = {f: {lb: np.zeros((GC_BINS, LOCAL_GC_BINS), np.int64) for lb in LENGTH_BINS} for f in feat_names}
    assign = {lb: {a: 0 for a in PRIORITY + ["other_genome"]} for lb in LENGTH_BINS}
    sg = {lb: 0.0 for lb in LENGTH_BINS}
    slen = {lb: 0.0 for lb in LENGTH_BINS}
    seen = passed = 0

    with pysam.AlignmentFile(bam, "rb", threads=bam_threads) as bf:
        for read in bf.fetch(chrom):
            seen += 1
            if not read.is_read1 or read.is_unmapped or read.mate_is_unmapped:
                continue
            if not read.is_proper_pair:
                continue
            if read.is_secondary or read.is_supplementary or read.is_qcfail or read.is_duplicate:
                continue
            if read.mapping_quality < 20 or read.next_reference_name != chrom:
                continue
            tlen = read.template_length
            length = abs(tlen)
            lb = assign_length_bin(length)
            if lb is None:
                continue
            if tlen > 0:
                s, e = read.reference_start, read.reference_start + tlen
            else:
                s, e = read.next_reference_start, read.next_reference_start + length
            if s < 0 or e <= s or e > sl:
                continue
            fgc = int(pref[e] - pref[s]) / length
            mid = (s + e) // 2
            gb = min(GC_BINS - 1, max(0, int(round(fgc * 1000))))
            ls = max(0, mid - 1000)
            le = min(sl, mid + 1000)
            lgc = int(pref[le] - pref[ls]) / max(1, le - ls)
            lbi = min(LOCAL_GC_BINS - 1, max(0, int(round(lgc * (LOCAL_GC_BINS - 1)))))
            lf_s = max(0, s - FLANK_BP)
            rf_e = min(sl, e + FLANK_BP)
            flank_count = int(pref[s] - pref[lf_s]) + int(pref[rf_e] - pref[e])
            flank_len = (s - lf_s) + (rf_e - e)
            fgcv = flank_count / flank_len if flank_len > 0 else 0.0
            fbi = min(LOCAL_GC_BINS - 1, max(0, int(round(fgcv * (LOCAL_GC_BINS - 1)))))

            gc_h[lb][gb] += 1
            l2d[lb][gb, lbi] += 1
            f2d[lb][gb, fbi] += 1
            sg[lb] += fgc
            slen[lb] += length
            passed += 1

            ovs = {}
            for fn in feat_names:
                sts, eds = features[fn][chrom]
                ov = point_overlap(sts, eds, mid)
                ovs[fn] = ov
                if ov:
                    ov_h[fn][lb][gb] += 1
                    lv2d[fn][lb][gb, lbi] += 1
                    fv2d[fn][lb][gb, fbi] += 1

            if fgc >= 0.60:
                assigned = "other_genome"
                for cand in PRIORITY:
                    if cand in ovs and ovs[cand]:
                        assigned = cand
                        break
                assign[lb][assigned] += 1

            if passed % 2_000_000 == 0:
                print(f"progress\t{chrom}\t{analysis_id}\tpassed={passed}\tsec={time.time() - t0:.0f}", flush=True)
            if max_frag is not None and passed >= max_frag:
                break

    # Write checkpoint (atomic)
    rows = []
    for lb in LENGTH_BINS:
        r = {
            "chrom": chrom, "analysis_id": analysis_id, "sample": sample,
            "source": source, "extraction": extraction,
            "disease": disease, "pair_id": pair_id, "length_bin": lb,
            "sum_gc": sg[lb], "sum_len": slen[lb],
            "gc_hist": ",".join(map(str, gc_h[lb].tolist())),
        }
        for fn in feat_names:
            r[f"overlap_hist_{fn}"] = ",".join(map(str, ov_h[fn][lb].tolist()))
            r[f"local_overlap_2d_{fn}"] = ";".join(
                ",".join(map(str, lv2d[fn][lb][g, :])) for g in range(GC_BINS))
            r[f"flank_overlap_2d_{fn}"] = ";".join(
                ",".join(map(str, fv2d[fn][lb][g, :])) for g in range(GC_BINS))
        r["local_2d"] = ";".join(
            ",".join(map(str, l2d[lb][g, :])) for g in range(GC_BINS))
        r["flank_2d"] = ";".join(
            ",".join(map(str, f2d[lb][g, :])) for g in range(GC_BINS))
        for a in PRIORITY + ["other_genome"]:
            r[f"assign_{a}"] = assign[lb][a]
        rows.append(r)
    pd.DataFrame(rows).to_csv(tmp, sep="\t", index=False)
    tmp.replace(cp)

    elapsed = time.time() - t0
    print(f"chrom_done\t{chrom}\t{analysis_id}\tpassed={passed}\tsec={elapsed:.0f}", flush=True)
    return (chrom, passed, elapsed, False)


def run(analysis_id, sample, source, bam, extraction, disease, pair_id, out_dir,
        ref, features, feat_names, bam_threads, max_frag, chroms, n_workers):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    global _FEATURES
    _FEATURES = features  # fork children inherit this

    todo = []
    for chrom in chroms:
        cp = out / f"{chrom}.tsv"
        if cp.exists() and cp.stat().st_size > 0:
            print(f"reuse\t{chrom}", flush=True)
        else:
            todo.append(chrom)

    if not todo:
        print(f"all_chroms_cached\t{analysis_id}", flush=True)
    else:
        args_list = [
            (chrom, bam, ref, str(out), analysis_id, sample, source, extraction,
             disease, pair_id, feat_names, bam_threads, max_frag)
            for chrom in todo
        ]

        use_pool = n_workers > 1 and len(todo) > 1 and "fork" in mp.get_all_start_methods()
        if use_pool:
            nw = min(n_workers, len(todo))
            print(f"parallel\tn_workers={n_workers}\tactive={nw}\tbam_threads={bam_threads}\ttodo={len(todo)}", flush=True)
            ctx = mp.get_context("fork")
            with ctx.Pool(nw) as pool:
                results = pool.map(_process_chrom, args_list)
            for chrom, passed, elapsed, skipped in results:
                status = "skipped" if skipped else f"passed={passed} sec={elapsed:.0f}"
                print(f"result\t{chrom}\t{status}", flush=True)
        else:
            if n_workers > 1 and len(todo) > 1:
                print(f"fork_unavailable\tn_workers={n_workers}\texecuting sequentially", flush=True)
            print(f"sequential\ttodo={len(todo)}\tbam_threads={bam_threads}", flush=True)
            for args in args_list:
                _process_chrom(args)

    # Completeness check
    missing = [chrom for chrom in chroms if not (out / f"{chrom}.tsv").exists()]
    empty = [chrom for chrom in chroms if (out / f"{chrom}.tsv").exists() and (out / f"{chrom}.tsv").stat().st_size == 0]
    if missing or empty:
        raise RuntimeError(f"incomplete chromosome outputs for {analysis_id}: missing={missing} empty={empty}")
    (out / "done.flag").touch()
    print(f"sample_complete\t{analysis_id}\t{sample}\telapsed={time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--source", default="Unknown")
    p.add_argument("--bam", required=True)
    p.add_argument("--extraction", required=True)
    p.add_argument("--disease", required=True)
    p.add_argument("--pair-id", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--reference", default=str(Path(str(DEFAULT_REFERENCE))))
    p.add_argument("--features", default="ccre_all,cpg_all,cpg_high_gc70,promoter_500bp_cpg,promoter_500bp_non_cpg,dnase_footprint")
    p.add_argument("--bam-threads", type=int, default=2, help="htslib decompression threads per chrom worker")
    p.add_argument("--n-workers", type=int, default=1, help="chrom parallelism (fork workers)")
    p.add_argument("--max-fragments-per-chrom", type=int, default=None)
    p.add_argument("--chroms", nargs="*", default=None)
    a = p.parse_args()
    fns = a.features.split(",")
    print(f"loading\t{len(fns)}\tfeatures", flush=True)
    feats = load_feature_intervals(fns)
    run(a.analysis_id, a.sample, a.source, a.bam, a.extraction, a.disease, a.pair_id,
        a.out_dir, a.reference, feats, fns, a.bam_threads, a.max_fragments_per_chrom,
        a.chroms or CHROMS, a.n_workers)


if __name__ == "__main__":
    main()
