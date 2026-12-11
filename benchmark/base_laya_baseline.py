#!/usr/bin/env python3
"""
benchmark/base_laya_baseline.py

Evaluation of published base Laya (convaiinnovations/laya) against the fine-tuned model
and BM25 baselines on post-Boolean (Design 2) candidate pools (62 evaluation reviews,
14,796 candidate pairs).

Usage:
  .venv/bin/python benchmark/base_laya_baseline.py [--base-laya-scores outputs/base_laya/laya_published_results.parquet]
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import threshold_analysis as ta  # noqa: E402
from bm25_baseline import (  # noqa: E402
    BM25,
    CANDIDATES,
    K1,
    B,
    N_BOOT,
    OBJECTIVES,
    SCORES,
    SEED,
    THETA,
    boot_ci,
    doc_text_tokens,
    matched_recall,
    norm,
    review_rank_metrics,
    tokenize,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
MAIN_SUMMARY = os.path.join(PROJECT_DIR, "publication/tables/phase1_summary.json")
OUT_DIR = os.path.join(PROJECT_DIR, "publication/tables")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Base Laya and comparator baselines.")
    parser.add_argument(
        "--base-laya-scores",
        type=str,
        default=os.path.join(PROJECT_DIR, "outputs/base_laya/laya_published_results.parquet"),
        help="Path to base Laya scored results (.parquet or .csv)",
    )
    parser.add_argument(
        "--test-self",
        action="store_true",
        help="Test script self-consistency by evaluating fine-tuned model scores as base Laya",
    )
    return parser.parse_args()


def load_base_laya_scores(path, test_self=False):
    if test_self:
        df = pd.read_parquet(SCORES)
    elif path.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported score file format: {path}")
    return norm(df)


def main():
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    scores = norm(pd.read_parquet(SCORES))
    cand = norm(pd.read_parquet(CANDIDATES))
    cal = set(ta.CALIBRATION_SRS)
    excluded = set(cand[cand.excluded_from_study.astype(bool)].sr_pmid)

    # 1. Pool construction: exactly matching Design 2
    pairs = cand[~cand.sr_pmid.isin(cal | excluded)][["sr_pmid", "pmid", "is_inclusion"]].copy()
    d2 = pairs.merge(
        scores[["sr_pmid", "pmid", "relevance_score", "is_inclusion"]],
        on=["sr_pmid", "pmid"],
        how="left",
        suffixes=("_cand", ""),
    )
    assert d2.relevance_score.notna().all(), "Boolean candidate pair missing from score table"
    assert (d2.is_inclusion.astype(int) == d2.is_inclusion_cand.astype(int)).all(), "label mismatch"
    d2 = d2.drop(columns=["is_inclusion_cand"]).reset_index(drop=True)
    assert len(d2) == 14796, f"Expected 14,796 Design 2 pairs, got {len(d2)}"

    # Assertion against main analysis summary
    if os.path.exists(MAIN_SUMMARY):
        main_d2 = json.load(open(MAIN_SUMMARY))["design2"]
        objs_model = [
            ta.SRData(s, g.is_inclusion.values, g.relevance_score.values)
            for s, g in d2.groupby("sr_pmid", sort=True)
        ]
        mm = ta.compute_group_metrics(objs_model, THETA)
        for k_main, k_here in (
            ("n_pairs", "total_docs"),
            ("tp", "total_tp"),
            ("fp", "total_fp"),
            ("fn", "total_fn"),
            ("tn", "total_tn"),
        ):
            assert int(main_d2[k_main]) == int(mm[k_here]), f"mismatch vs main Design 2: {k_main}"
        assert mm["n_srs"] == 62
    else:
        objs_model = [
            ta.SRData(s, g.is_inclusion.values, g.relevance_score.values)
            for s, g in d2.groupby("sr_pmid", sort=True)
        ]
        mm = ta.compute_group_metrics(objs_model, THETA)

    # 2. Base Laya scores loading & merge
    has_base_laya = args.test_self or os.path.exists(args.base_laya_scores)
    if not has_base_laya:
        print(f"Base Laya score file not found at: {args.base_laya_scores}")
        print("Running in verification mode on fine-tuned model scores...")
        base_df = scores.copy()
    else:
        base_df = load_base_laya_scores(args.base_laya_scores, test_self=args.test_self)

    d2 = d2.merge(
        base_df[["sr_pmid", "pmid", "relevance_score"]].rename(columns={"relevance_score": "base_laya_score"}),
        on=["sr_pmid", "pmid"],
        how="left",
    )
    assert d2.base_laya_score.notna().all(), "Missing base Laya scores for some Design 2 pairs"

    # 3. BM25 calculation (re-computing or loading)
    objectives = {str(o["sr_pmid"]).split(".")[0]: o for o in json.load(open(OBJECTIVES))}
    q_primary, q_sens = {}, {}
    for s in d2.sr_pmid.unique():
        o = objectives[s]
        q_primary[s] = o.get("instruction_inclusive") or o.get("instruction", "")
        q_sens[s] = o.get("review_objective", "")
        assert q_primary[s] and q_sens[s], f"empty query for {s}"

    uniq = cand.drop_duplicates("pmid")[["pmid", "title", "abstract"]]
    docs = {p: doc_text_tokens(t, a) for p, t, a in zip(uniq.pmid, uniq.title, uniq.abstract)}
    bm = BM25(docs)

    rng = np.random.default_rng(SEED)
    d2["tiekey"] = rng.random(len(d2))
    for arm, queries in (("bm25p", q_primary), ("bm25s", q_sens)):
        qterms = {s: sorted(set(tokenize(q))) for s, q in queries.items()}
        d2[arm] = [bm.score(qterms[s], p) for s, p in zip(d2.sr_pmid, d2.pmid)]

    # 4. Per-review evaluation for all 4 arms
    rows = []
    norm_objs = {"bm25p": [], "bm25s": [], "base_laya": []}
    model_objs = {}

    for s, g in d2.groupby("sr_pmid", sort=True):
        y = g.is_inclusion.values.astype(int)
        row = {"sr_pmid": s, "n_total": len(g), "n_pos": int(y.sum())}

        # Fine-tuned model
        msr = ta.SRData(s, y, g.relevance_score.values)
        model_objs[s] = msr
        row.update({
            "model_wss95": msr.wss_95,
            "model_pr_auc": msr.pr_auc,
            "model_roc_auc": msr.roc_auc,
        })

        # Base Laya
        bsr = ta.SRData(s, y, g.base_laya_score.values)
        row.update({
            "base_laya_wss95": bsr.wss_95,
            "base_laya_pr_auc": bsr.pr_auc,
            "base_laya_roc_auc": bsr.roc_auc,
        })
        b_raw = g.base_laya_score.values
        b_mx = b_raw.max()
        b_nraw = b_raw / b_mx if b_mx > 0 else b_raw
        norm_objs["base_laya"].append(ta.SRData(s, y, b_nraw))

        # BM25 arms
        for arm in ("bm25p", "bm25s"):
            raw = g[arm].values
            met = review_rank_metrics(y, raw, g.tiekey.values)
            row.update({
                f"{arm}_wss95": met["wss95"],
                f"{arm}_pr_auc": met["pr_auc"],
                f"{arm}_roc_auc": met["roc_auc"],
                f"{arm}_zero_score_docs": int((raw == 0).sum()),
            })
            mx = raw.max()
            nraw = raw / mx if mx > 0 else raw
            norm_objs[arm].append(ta.SRData(s, y, nraw))

        rows.append(row)

    per = pd.DataFrame(rows)

    # 5. Matched-recall fixed-cutoff comparison
    model_recall = mm["pooled_recall"]
    matched = {arm: matched_recall(norm_objs[arm], model_recall) for arm in ("bm25p", "bm25s", "base_laya")}

    for arm in ("bm25p", "bm25s", "base_laya"):
        pr = matched[arm].pop("per_review")
        per[f"{arm}_matched_recall"] = per.sr_pmid.map(lambda s: pr[s]["recall"])
        per[f"{arm}_matched_specificity"] = per.sr_pmid.map(lambda s: pr[s]["specificity"])
        per[f"{arm}_matched_workload"] = per.sr_pmid.map(lambda s: pr[s]["workload"])

    mr = mm["sr_results"]
    per["model_recall"] = per.sr_pmid.map(lambda s: mr[s]["recall"])
    per["model_specificity"] = per.sr_pmid.map(lambda s: mr[s]["specificity"])
    per["model_workload"] = per.sr_pmid.map(lambda s: (mr[s]["tp"] + mr[s]["fp"]) / mr[s]["n_total"])

    # 6. Summary aggregation
    n = mm["total_docs"]
    summary = {
        "protocol_commit": "9f5188f",
        "n_reviews": int(len(per)),
        "n_pairs": int(n),
        "n_inclusions": int(mm["total_pos"]),
        "model_at_theta": {
            "theta": THETA,
            "pooled_recall": mm["pooled_recall"],
            "pooled_specificity": mm["pooled_specificity"],
            "pooled_workload": (mm["total_tp"] + mm["total_fp"]) / n,
            "overall_exclusion_fraction": (mm["total_tn"] + mm["total_fn"]) / n,
            "reviews_recall_ge_95": int(sum(r["recall"] >= 0.95 for r in mr.values())),
        },
        "matched_recall": matched,
        "rank_metrics": {},
        "paired_wss95_model_minus_arm": {},
    }

    arms = ["model", "base_laya", "bm25p", "bm25s"]
    for arm in arms:
        w = per[f"{arm}_wss95"].values
        p = per[f"{arm}_pr_auc"].values
        r = per[f"{arm}_roc_auc"].values
        summary["rank_metrics"][arm] = {
            "macro_wss95_mean": float(np.mean(w)),
            "macro_wss95_ci": boot_ci(w),
            "macro_wss95_median": float(np.median(w)),
            "macro_pr_auc_mean": float(np.mean(p)),
            "macro_pr_auc_ci": boot_ci(p),
            "macro_roc_auc_mean": float(np.nanmean(r)),
            "macro_roc_auc_ci": boot_ci(r[~np.isnan(r)]),
        }

    for arm in ("base_laya", "bm25p", "bm25s"):
        diff = per.model_wss95.values - per[f"{arm}_wss95"].values
        try:
            pval = float(wilcoxon(diff, alternative="two-sided").pvalue)
        except ValueError:
            pval = float("nan")
        summary["paired_wss95_model_minus_arm"][arm] = {
            "mean_diff": float(diff.mean()),
            "ci95": boot_ci(diff),
            "wilcoxon_p_two_sided": pval,
            "reviews_model_higher": int((diff > 0).sum()),
            "reviews_arm_higher": int((diff < 0).sum()),
            "reviews_equal": int((diff == 0).sum()),
        }

    # Save summary & per-review tables if real base Laya scores provided
    if has_base_laya and not args.test_self:
        per.round(6).to_csv(f"{OUT_DIR}/base_laya_per_review.csv", index=False)
        with open(f"{OUT_DIR}/base_laya_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    # Print summary report
    print(f"\n==================== BASELINE COMPARISON (62 REVIEWS, 14,796 PAIRS) ====================")
    m0 = summary["model_at_theta"]
    print(f"Model @ theta={THETA}: recall={m0['pooled_recall']:.4f}, spec={m0['pooled_specificity']:.4f}, "
          f"workload={m0['pooled_workload']:.4f}, excl={m0['overall_exclusion_fraction']:.4f}")
    print("-" * 88)
    for arm, lab in [("model", "Fine-tuned Model"), ("base_laya", "Base Laya"), ("bm25p", "BM25-P"), ("bm25s", "BM25-S")]:
        r = summary["rank_metrics"][arm]
        print(f"{lab:18s} | WSS@95: {r['macro_wss95_mean']:.4f} [{r['macro_wss95_ci'][0]:.4f}, {r['macro_wss95_ci'][1]:.4f}] "
              f"(med {r['macro_wss95_median']:.4f}) | PR-AUC: {r['macro_pr_auc_mean']:.4f} | ROC-AUC: {r['macro_roc_auc_mean']:.4f}")

    print("-" * 88)
    for arm, lab in [("base_laya", "Base Laya"), ("bm25p", "BM25-P"), ("bm25s", "BM25-S")]:
        d = summary["paired_wss95_model_minus_arm"][arm]
        print(f"Paired (Model - {lab:9s}): diff={d['mean_diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}], "
              f"p={d['wilcoxon_p_two_sided']:.4g} | Wins: Model={d['reviews_model_higher']}, {lab}={d['reviews_arm_higher']}, Ties={d['reviews_equal']}")
        m = summary["matched_recall"][arm]
        print(f"  Matched-Recall ({lab}): cutoff={m['cutoff']:.4f}, recall={m['pooled_recall']:.4f}, "
              f"spec={m['pooled_specificity']:.4f}, workload={m['pooled_workload']:.4f}, reviews>=95%={m['reviews_recall_ge_95']}/62")
    print("========================================================================================\n")


if __name__ == "__main__":
    main()
