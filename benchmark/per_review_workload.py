#!/usr/bin/env python3
"""
benchmark/per_review_workload.py

Per-review post-Boolean (Design 2) workload next to per-review recall, for Supplementary
Table S1 and Appendix B Table B.9. No model inference; reads the stored scores.

For each of the 62 primary reviews, over the review's own Boolean-search pool at theta* = 0.028:
  pool_size       number of retrieved records (N)
  pool_inclusions inclusions in the pool
  tp, fp, fn, tn  confusion counts
  recall          TP / (TP + FN)
  workload        (TP + FP) / N    share of the pool a human still reads
  exclusion       (TN + FN) / N    share of the pool removed (= 1 - workload)

Asserts that the pooled counts equal the Design 2 analysis (TP 2,313, FP 8,878, FN 118, TN 3,487)
and that per-review recall equals publication/tables/per_review_recall.csv.

Usage:
  .venv/bin/python benchmark/per_review_workload.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import threshold_analysis as ta  # noqa: E402

THETA = 0.028
SCORES = "outputs/soces_pico_laya_e2e_results.parquet"
CANDIDATES = "benchmark/benchmark_candidates.parquet"
OUT = "publication/tables/per_review_workload.csv"
RECALL_CSV = "publication/tables/per_review_recall.csv"


def norm(df):
    for k in ("sr_pmid", "pmid"):
        df[k] = df[k].astype(str).str.split(".").str[0]
    return df


def main():
    scores = norm(pd.read_parquet(SCORES))
    cand = norm(pd.read_parquet(CANDIDATES))
    cal = set(ta.CALIBRATION_SRS)
    excluded = set(cand[cand.excluded_from_study.astype(bool)].sr_pmid)
    pairs = cand[~cand.sr_pmid.isin(cal | excluded)][["sr_pmid", "pmid"]]
    d2 = pairs.merge(scores[["sr_pmid", "pmid", "relevance_score", "is_inclusion"]],
                     on=["sr_pmid", "pmid"], how="left")
    assert d2.relevance_score.notna().all()

    rows = []
    for s, g in d2.groupby("sr_pmid"):
        y = g.is_inclusion.astype(bool).values
        pred = g.relevance_score.values >= THETA
        tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
        fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
        n = len(g)
        rows.append({"sr_pmid": s, "pool_size": n, "pool_inclusions": tp + fn,
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "recall": (tp / (tp + fn)) if (tp + fn) else float("nan"),
                     "workload": (tp + fp) / n, "exclusion": (tn + fn) / n})
    df = pd.DataFrame(rows)

    assert len(df) == 62
    assert (df.tp.sum(), df.fp.sum(), df.fn.sum(), df.tn.sum()) == (2313, 8878, 118, 3487), \
        (df.tp.sum(), df.fp.sum(), df.fn.sum(), df.tn.sum())
    rec = pd.read_csv(RECALL_CSV, dtype={"sr_pmid": str})[["sr_pmid", "n_inclusions", "misses", "recall"]]
    m = df.merge(rec, on="sr_pmid", suffixes=("", "_d1"))
    assert len(m) == 62
    assert (m.pool_inclusions == m.n_inclusions).all() and (m.fn == m.misses).all()
    assert np.allclose(m.recall, m.recall_d1, atol=1e-4)

    df = df.sort_values("sr_pmid").reset_index(drop=True)
    df.round({"recall": 4, "workload": 4, "exclusion": 4}).to_csv(OUT, index=False)

    below = m.recall < 0.95
    print(f"wrote {OUT} ({len(df)} reviews)")
    print(f"pooled workload {(df.tp.sum() + df.fp.sum()) / df.pool_size.sum():.4f}; "
          f"macro workload {df.workload.mean():.4f}; median {df.workload.median():.4f}")
    print(f"workload range {df.workload.min():.4f} to {df.workload.max():.4f}; "
          f"exclusion range {df.exclusion.min():.4f} to {df.exclusion.max():.4f}")
    print(f"reviews meeting 95% recall: {(~below).sum()}; below: {below.sum()}")
    mb = m[below]
    print(f"below-95 reviews: workload median {mb.workload.median():.4f}, "
          f"min {mb.workload.min():.4f}, max {mb.workload.max():.4f}; misses {int(mb.fn.sum())}")
    ma = m[~below]
    print(f"meeting-95 reviews: workload median {ma.workload.median():.4f}, "
          f"min {ma.workload.min():.4f}, max {ma.workload.max():.4f}; misses {int(ma.fn.sum())}")
    print(f"reviews with exclusion < 10%: {(df.exclusion < 0.10).sum()}; "
          f"with workload >= 95%: {(df.workload >= 0.95).sum()}")
    print(f"reviews with exclusion < 10% AND recall >= 95%: {((df.exclusion < 0.10) & (m.recall >= 0.95)).sum()}")
    print(f"pool size: median {df.pool_size.median():.0f}, min {df.pool_size.min()}, max {df.pool_size.max()}")

    # Summary written next to the table (all values recomputed here, none typed by hand)
    n_all = int(df.pool_size.sum())
    lo, hi = 0.0203, 0.0279          # band of the 118 misses (fn_tn_score_overlap.json)
    in_band = (d2.relevance_score >= lo) & (d2.relevance_score <= hi)
    below_thr = d2.relevance_score < THETA
    summary = {
        "theta": THETA, "n_reviews": 62, "n_pairs": n_all,
        "pooled_workload": float((df.tp.sum() + df.fp.sum()) / n_all),
        "macro_workload": float(df.workload.mean()), "median_workload": float(df.workload.median()),
        "workload_min": float(df.workload.min()), "workload_max": float(df.workload.max()),
        "exclusion_min": float(df.exclusion.min()), "exclusion_max": float(df.exclusion.max()),
        "median_exclusion": float(df.exclusion.median()),
        "reviews_exclusion_below_10pct": int((df.exclusion < 0.10).sum()),
        "reviews_exclusion_below_10pct_all_meet_95": bool(((df.exclusion < 0.10) <= (m.recall >= 0.95)).all()),
        "pooled_exclusion_reviews_below_95": float((mb.tn.sum() + mb.fn.sum()) / mb.pool_size.sum()),
        "pooled_exclusion_reviews_meeting_95": float((ma.tn.sum() + ma.fn.sum()) / ma.pool_size.sum()),
        "median_exclusion_reviews_below_95": float(mb.exclusion.median()),
        "median_exclusion_reviews_meeting_95": float(ma.exclusion.median()),
        "spearman_recall_vs_exclusion": float(m.recall.corr(m.exclusion, method="spearman")),
        "misses": int(df.fn.sum()),
        "pooled_miss_share_of_excluded": float(df.fn.sum() / (df.tn.sum() + df.fn.sum())),
        "excluded_records": int(df.tn.sum() + df.fn.sum()),
        "reviews_exclusion_at_least_25pct": int((df.exclusion >= 0.25).sum()),
        "reviews_exclusion_at_least_25pct_meeting_95": int(((df.exclusion >= 0.25) & (m.recall >= 0.95)).sum()),
        "reviews_with_any_exclusion": int(((df.tn + df.fn) > 0).sum()),
        "miss_share_of_excluded_median_reviews": float((df.fn / (df.tn + df.fn))[(df.tn + df.fn) > 0].median()),
        "miss_share_of_excluded_max_review": float((df.fn / (df.tn + df.fn))[(df.tn + df.fn) > 0].max()),
        "miss_share_of_excluded_reviews_below_95": float(mb.fn.sum() / (mb.tn.sum() + mb.fn.sum())),
        "miss_share_of_excluded_reviews_meeting_95": float(ma.fn.sum() / (ma.tn.sum() + ma.fn.sum())),
        "inclusions_in_reviews_below_95": int(mb.pool_inclusions.sum()),
        "band_lo": lo, "band_hi": hi,
        "pool_records_in_band": int(in_band.sum()),
        "pool_records_in_band_share": float(in_band.mean()),
        "pool_inclusions_in_band": int((in_band & d2.is_inclusion.astype(bool)).sum()),
        "pool_records_below_theta": int(below_thr.sum()),
    }
    from scipy.stats import spearmanr
    rho, pval = spearmanr(m.recall, m.exclusion)
    summary["spearman_recall_vs_exclusion_p"] = float(pval)
    ex = df.tn + df.fn
    summary["excluded_per_review_mean"] = float(ex.mean())
    summary["excluded_per_review_median"] = float(ex.median())
    summary["excluded_per_review_max"] = int(ex.max())
    summary["tn_to_fn_post_boolean"] = float(df.tn.sum() / df.fn.sum())
    import math
    summary["excluded_in_reviews_below_95"] = int((mb.tn + mb.fn).sum())
    summary["excluded_in_reviews_meeting_95"] = int((ma.tn + ma.fn).sum())
    p_pool = float(df.fn.sum() / (df.tn.sum() + df.fn.sum()))
    p_med = float((df.fn / (df.tn + df.fn))[(df.tn + df.fn) > 0].median())
    summary["audit_n_for_95pct_detection_at_pooled_rate"] = math.ceil(math.log(0.05) / math.log(1 - p_pool))
    summary["audit_n_for_95pct_detection_at_median_review_rate"] = math.ceil(math.log(0.05) / math.log(1 - p_med))
    summary["inclusion_miss_share_of_all_inclusions"] = float(df.fn.sum() / (df.tp.sum() + df.fn.sum()))
    summary["excluded_in_band"] = int((in_band & below_thr).sum())
    sweep = []
    for th in (0.024, 0.025, 0.026, 0.027, 0.028):
        pr = d2.relevance_score.values >= th
        yy = d2.is_inclusion.astype(bool).values
        sweep.append({"theta": th,
                      "pooled_recall": float((pr & yy).sum() / yy.sum()),
                      "pooled_workload": float(pr.mean()),
                      "pooled_exclusion": float(1 - pr.mean())})
    summary["post_boolean_threshold_sweep"] = sweep
    import json
    with open("publication/tables/per_review_workload_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
