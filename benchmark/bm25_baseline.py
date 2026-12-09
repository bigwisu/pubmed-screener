#!/usr/bin/env python3
"""
benchmark/bm25_baseline.py

BM25 baseline on the post-Boolean (Design 2) pools, implemented exactly as specified in
docs/bm25_baseline_protocol.md (frozen before the first run). No model inference,
no tuning, no hand-written keywords.

Arms:
  BM25-P : query = instruction_inclusive (fallback: instruction)   [pre-specified primary]
  BM25-S : query = review_objective                                [sensitivity]
  model  : existing relevance_score from outputs/soces_pico_laya_e2e_results.parquet

Usage:
  .venv/bin/python benchmark/bm25_baseline.py
"""

import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import threshold_analysis as ta  # noqa: E402

THETA = 0.028
K1, B = 1.5, 0.75
SEED = 42
N_BOOT = 5000

def find_file(candidates):
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
PARENT_DIR = os.path.dirname(PROJECT_DIR)

SCORES = find_file([
    os.path.join(PROJECT_DIR, "outputs/soces_pico_laya_e2e_results.parquet"),
    os.path.join(PARENT_DIR, "outputs/soces_pico_laya_e2e_results.parquet"),
])
# Withheld in the public repository (third-party corpus); place it in benchmark/.
CANDIDATES = find_file([
    os.path.join(PROJECT_DIR, "benchmark/benchmark_candidates.parquet"),
    os.path.join(PARENT_DIR, "benchmark/benchmark_candidates.parquet"),
])
OBJECTIVES = os.path.join(SCRIPT_DIR, "sr_review_objectives.json")
MAIN_SUMMARY = os.path.join(PROJECT_DIR, "publication/tables/phase1_summary.json")
OUT_DIR = os.path.join(PROJECT_DIR, "publication/tables")

TOKEN_RE = re.compile(r"[a-z0-9]+")


def norm(df):
    for k in ("sr_pmid", "pmid"):
        df[k] = df[k].astype(str).str.split(".").str[0]
    return df


def tokenize(text):
    return [t for t in TOKEN_RE.findall(str(text).lower())
            if len(t) > 1 and t not in ENGLISH_STOP_WORDS]


def doc_text_tokens(title, abstract):
    t = "" if pd.isna(title) else str(title)
    a = "" if pd.isna(abstract) else str(abstract)
    return tokenize(t + " " + a)


class BM25:
    """Okapi BM25 with the non-negative Lucene IDF; one global index (protocol Section 4)."""

    def __init__(self, docs):
        # docs: dict pmid -> token list
        self.tf = {p: Counter(toks) for p, toks in docs.items()}
        self.dl = {p: len(toks) for p, toks in docs.items()}
        self.N = len(docs)
        self.avgdl = float(np.mean(list(self.dl.values())))
        df = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        self.idf = {t: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, query_terms, pmid):
        tf = self.tf[pmid]
        dl = self.dl[pmid]
        s = 0.0
        for t in query_terms:  # unique query terms, query tf ignored
            f = tf.get(t, 0)
            if f:
                s += self.idf[t] * f * (K1 + 1.0) / (f + K1 * (1.0 - B + B * dl / self.avgdl))
        return s


def tie_broken_pseudo_scores(raw, tiekey):
    """Order by raw score desc, ties by fixed random key; return strictly decreasing pseudo-scores."""
    order = np.lexsort((tiekey, -raw))  # primary: -raw (desc), secondary: tiekey
    pseudo = np.empty(len(raw), dtype=float)
    pseudo[order] = -np.arange(len(raw), dtype=float)
    return pseudo


def review_rank_metrics(y, raw, tiekey):
    """WSS@95 and PR-AUC on tie-broken order; ROC-AUC with mid-rank ties on raw scores."""
    pseudo = tie_broken_pseudo_scores(raw, tiekey)
    sr = ta.SRData("x", y, pseudo)
    return {"wss95": sr.wss_95, "pr_auc": sr.pr_auc,
            "roc_auc": ta.compute_roc_auc_np(np.asarray(y, dtype=int), np.asarray(raw, dtype=float))}


def boot_ci(vals, n_boot=N_BOOT, seed=SEED):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    b = vals[idx].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def matched_recall(norm_objs, target_recall):
    """Largest single global cutoff on max-normalised scores with pooled recall >= target."""
    pos = np.concatenate([o.pos_scores for o in norm_objs])
    P = len(pos)
    k = int(math.ceil(target_recall * P - 1e-9))
    cutoff = float(np.sort(pos)[::-1][k - 1])
    m = ta.compute_group_metrics(norm_objs, cutoff)
    per = list(m["sr_results"].values())
    n = m["total_docs"]
    return {
        "cutoff": cutoff,
        "pooled_recall": m["pooled_recall"],
        "pooled_specificity": m["pooled_specificity"],
        "pooled_workload": (m["total_tp"] + m["total_fp"]) / n,
        "overall_exclusion_fraction": (m["total_tn"] + m["total_fn"]) / n,
        "reviews_recall_ge_95": int(sum(r["recall"] >= 0.95 for r in per)),
        "tp": m["total_tp"], "fp": m["total_fp"], "fn": m["total_fn"], "tn": m["total_tn"],
        "per_review": {s: {"recall": r["recall"], "specificity": r["specificity"],
                           "workload": (r["tp"] + r["fp"]) / r["n_total"]}
                       for s, r in m["sr_results"].items()},
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    scores = norm(pd.read_parquet(SCORES))
    cand = norm(pd.read_parquet(CANDIDATES))
    cal = set(ta.CALIBRATION_SRS)
    excluded = set(cand[cand.excluded_from_study.astype(bool)].sr_pmid)

    # ---- pools: identical construction to design2_and_supplementary_analysis.py ----
    pairs = cand[~cand.sr_pmid.isin(cal | excluded)][["sr_pmid", "pmid", "is_inclusion"]].copy()
    d2 = pairs.merge(scores[["sr_pmid", "pmid", "relevance_score", "is_inclusion"]],
                     on=["sr_pmid", "pmid"], how="left", suffixes=("_cand", ""))
    assert d2.relevance_score.notna().all(), "Boolean-search pair missing from score table"
    assert (d2.is_inclusion.astype(int) == d2.is_inclusion_cand.astype(int)).all(), "label mismatch"
    d2 = d2.drop(columns=["is_inclusion_cand"]).reset_index(drop=True)

    # assertion against the main analysis
    main_d2 = json.load(open(MAIN_SUMMARY))["design2"]
    objs_model = [ta.SRData(s, g.is_inclusion.values, g.relevance_score.values)
                  for s, g in d2.groupby("sr_pmid", sort=True)]
    mm = ta.compute_group_metrics(objs_model, THETA)
    for k_main, k_here in (("n_pairs", "total_docs"), ("tp", "total_tp"), ("fp", "total_fp"),
                           ("fn", "total_fn"), ("tn", "total_tn")):
        assert int(main_d2[k_main]) == int(mm[k_here]), f"mismatch vs main Design 2: {k_main}"
    assert mm["n_srs"] == 62

    # ---- queries (fixed, unedited text) ----
    objectives = {str(o["sr_pmid"]).split(".")[0]: o for o in json.load(open(OBJECTIVES))}
    q_primary, q_sens = {}, {}
    for s in d2.sr_pmid.unique():
        o = objectives[s]
        q_primary[s] = o.get("instruction_inclusive") or o.get("instruction", "")
        q_sens[s] = o.get("review_objective", "")
        assert q_primary[s] and q_sens[s], f"empty query for {s}"

    # ---- global index over all unique documents ----
    uniq = cand.drop_duplicates("pmid")[["pmid", "title", "abstract"]]
    docs = {p: doc_text_tokens(t, a) for p, t, a in zip(uniq.pmid, uniq.title, uniq.abstract)}
    bm = BM25(docs)

    # ---- score pairs ----
    rng = np.random.default_rng(SEED)
    d2["tiekey"] = rng.random(len(d2))  # one draw per (review, document) pair, in row order
    for arm, queries in (("bm25p", q_primary), ("bm25s", q_sens)):
        qterms = {s: sorted(set(tokenize(q))) for s, q in queries.items()}
        d2[arm] = [bm.score(qterms[s], p) for s, p in zip(d2.sr_pmid, d2.pmid)]

    # ---- per-review metrics ----
    rows = []
    norm_objs = {"bm25p": [], "bm25s": []}
    model_objs = {}
    for s, g in d2.groupby("sr_pmid", sort=True):
        y = g.is_inclusion.values.astype(int)
        row = {"sr_pmid": s, "n_total": len(g), "n_pos": int(y.sum())}
        msr = ta.SRData(s, y, g.relevance_score.values)
        model_objs[s] = msr
        row.update({"model_wss95": msr.wss_95, "model_pr_auc": msr.pr_auc, "model_roc_auc": msr.roc_auc})
        for arm in ("bm25p", "bm25s"):
            raw = g[arm].values
            met = review_rank_metrics(y, raw, g.tiekey.values)
            row.update({f"{arm}_wss95": met["wss95"], f"{arm}_pr_auc": met["pr_auc"],
                        f"{arm}_roc_auc": met["roc_auc"],
                        f"{arm}_zero_score_docs": int((raw == 0).sum())})
            mx = raw.max()
            nraw = raw / mx if mx > 0 else raw
            norm_objs[arm].append(ta.SRData(s, y, nraw))
        rows.append(row)
    per = pd.DataFrame(rows)

    # ---- matched-recall fixed-cutoff comparison ----
    model_recall = mm["pooled_recall"]
    matched = {arm: matched_recall(norm_objs[arm], model_recall) for arm in ("bm25p", "bm25s")}
    for arm in ("bm25p", "bm25s"):
        pr = matched[arm].pop("per_review")
        per[f"{arm}_matched_recall"] = per.sr_pmid.map(lambda s: pr[s]["recall"])
        per[f"{arm}_matched_specificity"] = per.sr_pmid.map(lambda s: pr[s]["specificity"])
        per[f"{arm}_matched_workload"] = per.sr_pmid.map(lambda s: pr[s]["workload"])
    mr = mm["sr_results"]
    per["model_recall"] = per.sr_pmid.map(lambda s: mr[s]["recall"])
    per["model_specificity"] = per.sr_pmid.map(lambda s: mr[s]["specificity"])
    per["model_workload"] = per.sr_pmid.map(lambda s: (mr[s]["tp"] + mr[s]["fp"]) / mr[s]["n_total"])

    # ---- summary ----
    n = mm["total_docs"]
    summary = {
        "protocol_commit": "9f5188f",
        "n_reviews": int(len(per)), "n_pairs": int(n), "n_inclusions": int(mm["total_pos"]),
        "bm25": {"k1": K1, "b": B, "n_indexed_documents": bm.N, "avgdl": bm.avgdl},
        "model_at_theta": {
            "theta": THETA, "pooled_recall": mm["pooled_recall"],
            "pooled_specificity": mm["pooled_specificity"],
            "pooled_workload": (mm["total_tp"] + mm["total_fp"]) / n,
            "overall_exclusion_fraction": (mm["total_tn"] + mm["total_fn"]) / n,
            "reviews_recall_ge_95": int(sum(r["recall"] >= 0.95 for r in mr.values())),
        },
        "matched_recall": matched,
        "rank_metrics": {},
        "paired_wss95_model_minus_arm": {},
    }
    for arm in ("model", "bm25p", "bm25s"):
        w, p, r = per[f"{arm}_wss95"].values, per[f"{arm}_pr_auc"].values, per[f"{arm}_roc_auc"].values
        summary["rank_metrics"][arm] = {
            "macro_wss95_mean": float(np.mean(w)), "macro_wss95_ci": boot_ci(w),
            "macro_wss95_median": float(np.median(w)),
            "macro_pr_auc_mean": float(np.mean(p)), "macro_pr_auc_ci": boot_ci(p),
            "macro_roc_auc_mean": float(np.nanmean(r)), "macro_roc_auc_ci": boot_ci(r[~np.isnan(r)]),
        }
    for arm in ("bm25p", "bm25s"):
        diff = per.model_wss95.values - per[f"{arm}_wss95"].values
        try:
            pval = float(wilcoxon(diff, alternative="two-sided").pvalue)
        except ValueError:
            pval = float("nan")
        summary["paired_wss95_model_minus_arm"][arm] = {
            "mean_diff": float(diff.mean()), "ci95": boot_ci(diff), "wilcoxon_p_two_sided": pval,
            "reviews_model_higher": int((diff > 0).sum()),
            "reviews_arm_higher": int((diff < 0).sum()),
            "reviews_equal": int((diff == 0).sum()),
        }

    per.round(6).to_csv(f"{OUT_DIR}/bm25_baseline_per_review.csv", index=False)
    with open(f"{OUT_DIR}/bm25_baseline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ---- console report ----
    print(f"Pairs: {n:,}  reviews: {len(per)}  inclusions: {mm['total_pos']:,}  indexed docs: {bm.N:,}")
    m0 = summary["model_at_theta"]
    print(f"Model @ {THETA}: recall {m0['pooled_recall']:.4f}  spec {m0['pooled_specificity']:.4f}  "
          f"workload {m0['pooled_workload']:.4f}  excl {m0['overall_exclusion_fraction']:.4f}")
    for arm, lab in (("model", "model"), ("bm25p", "BM25-P"), ("bm25s", "BM25-S")):
        r = summary["rank_metrics"][arm]
        print(f"{lab:7s} WSS95 {r['macro_wss95_mean']:.4f} [{r['macro_wss95_ci'][0]:.4f},{r['macro_wss95_ci'][1]:.4f}] "
              f"med {r['macro_wss95_median']:.4f}  PR-AUC {r['macro_pr_auc_mean']:.4f}  ROC-AUC {r['macro_roc_auc_mean']:.4f}")
    for arm, lab in (("bm25p", "BM25-P"), ("bm25s", "BM25-S")):
        d = summary["paired_wss95_model_minus_arm"][arm]
        print(f"paired model-{lab}: mean {d['mean_diff']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}] "
              f"p={d['wilcoxon_p_two_sided']:.4g}  model>arm {d['reviews_model_higher']}  arm>model {d['reviews_arm_higher']}")
        m = summary["matched_recall"][arm]
        print(f"matched-recall {lab}: cutoff {m['cutoff']:.4f}  recall {m['pooled_recall']:.4f}  "
              f"spec {m['pooled_specificity']:.4f}  workload {m['pooled_workload']:.4f}  "
              f"excl {m['overall_exclusion_fraction']:.4f}  reviews>=95 {m['reviews_recall_ge_95']}")


if __name__ == "__main__":
    main()
