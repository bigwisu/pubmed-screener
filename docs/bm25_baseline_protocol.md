# Pre-specified BM25 baseline protocol

**Status:** FROZEN before any baseline code was written or run (commit `9f5188f` in the authors' working repository). Later changes go only in the "Deviations / later decisions log" (Section 8) and are disclosed in the paper.
**Purpose:** A baseline on the paper's own post-Boolean pools at the same recall target, using an existing lexical method.
**Scope:** This is a single added experiment. It does not touch the RQ3 instruction counterfactual, which is final.

---

## 1. Question

Is the fine-tuned model's post-Boolean performance (pooled specificity 28.20% at pooled recall 95.15%, mean rank WSS@95 26.65%, macro PR-AUC 0.3530, macro ROC-AUC 0.7361) better than a trivial local lexical ranker that receives the same screening question?

The comparison is descriptive and paired over reviews. No outcome is treated as a pass or fail for the paper. Results are reported whichever way they fall.

## 2. Data (fixed, same as the main benchmark)

| Item | Value |
|---|---|
| Pools | Post-Boolean candidate pairs from `benchmark/benchmark_candidates.parquet`, built exactly as in `benchmark/design2_and_supplementary_analysis.py` (exclude the 4 calibration reviews in `threshold_analysis.CALIBRATION_SRS` and rows with `excluded_from_study`) |
| Reviews | The same 62 evaluation reviews |
| Labels | `is_inclusion` from the candidates file |
| Document text | `Title: {title}\nAbstract: {abstract}`, the same string the model receives (`benchmark/screen_with_model.py`); missing abstract becomes an empty string |
| Model scores | `outputs/soces_pico_laya_e2e_results.parquet` (`relevance_score`), unchanged |

An assertion must confirm that the pair set, its row count and the label vector match the main Design 2 analysis before any metric is computed.

## 3. Arms

| Arm | Query text (from `benchmark/sr_review_objectives.json`) | Role |
|---|---|---|
| **BM25-P** (primary) | `instruction_inclusive`, falling back to `instruction`. This is the exact string the model receives, as in `screen_with_model.py` lines 473-475 | Pre-specified main baseline |
| BM25-S (sensitivity) | `review_objective` | Tests whether the baseline was starved of vocabulary |
| Fine-tuned model | existing scores | Reference |

The baseline in this protocol is BM25 only. A base Laya ablation is deferred to a later stage (Section 8).

No keywords are written by hand. No Boolean string and no query expansion are used. The query text is not edited.

## 4. BM25 specification (no tuning)

- Implementation: Okapi BM25, written in plain Python and NumPy so there is no library-version dependence. Parameters k1 = 1.5, b = 0.75. IDF is the non-negative Lucene form, `idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))`. Term score is `idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`.
- Tokenisation: lowercase, regex `[a-z0-9]+`, drop tokens of length 1, scikit-learn English stop-word list, **no stemming**.
- IDF and average document length are computed once over the **global deduplicated document set** of the benchmark (all unique PMIDs in `benchmark_candidates.parquet`), so scores come from one index. This avoids unstable IDF on small per-review pools. Document length `dl` is the number of retained tokens (after stop-word removal and the length filter) in `Title: ... Abstract: ...`; the literal strings "title" and "abstract" are not counted.
- Query term frequency is ignored: each unique query term counts once.
- The score of a document is the BM25 score against the review's query. Documents with score 0 are ties.
- Tie-break for WSS@95 and PR-AUC: ties are ordered by a fixed random permutation (NumPy `default_rng(42)`, one draw per (review, document) pair). PMID order is not used, because PMID may correlate with publication date and so with the labels. ROC-AUC uses the usual mid-rank tie correction on the raw scores. The number of zero-score documents per review is reported.
- The model arm is evaluated on its raw `relevance_score`, exactly as in the main analysis. No tie-break is applied to it.
- Nothing is tuned on any evaluation or calibration review. Parameters are fixed here.

## 5. Metrics

Computed with the existing `threshold_analysis.SRData` and `compute_group_metrics` so that definitions match the paper.

**Primary (pre-specified): per-review rank WSS@95, macro mean.**
- Paired comparison, model vs BM25-P, over the 62 reviews.
- Report the mean paired difference with a 95% review-level percentile bootstrap CI (5,000 draws, seed 42) and a two-sided Wilcoxon signed-rank p-value.
- Note: rank WSS@95 uses a per-review oracle cut. This favours the baselines, so it is conservative for the model.

**Secondary (all reported):**
1. Macro PR-AUC and macro ROC-AUC, with bootstrap CIs.
2. Median per-review rank WSS@95.
3. Number of reviews where each arm has the higher WSS@95.
4. **Matched-recall fixed-cutoff comparison** (answers "same recall target"):
   - Normalise each review's BM25 scores by dividing by that review's maximum score (reviews with an all-zero pool keep zeros).
   - Choose the **single global cutoff** on the normalised score that gives pooled recall >= 95.15% (the model's pooled recall) across the 62 reviews, taking the largest such cutoff.
   - Report pooled specificity, workload (TP+FP)/N, per-review recall and reviews with recall >= 95%.
   - Disclosure: the cutoff is chosen on the evaluation reviews. This is an oracle for the baseline, so it favours BM25. The model's 0.028 was also selected on all 66 reviews (Section 3.3), so both are descriptive operating points, not independent validation.
5. Reciprocal definitions follow the revised text: specificity uses irrelevant records as the denominator, and overall exclusion fraction is reported separately.

## 6. Decision rules for reporting

- All arms and both query variants are reported in one table in the main text, with the full per-review table in the supplement.
- If BM25-P matches or beats the model on post-Boolean WSS@95 or specificity, the paper says so in the Abstract-level summary and in the Discussion, and reframes the contribution around local deployability and cross-topic discrimination under one operating point. It does not claim a post-Boolean workload advantage.
- If the model is better, the paper states the size of the paired difference with its CI. It does not call the result "significant" beyond the pre-specified test.
- No arm, query, parameter or metric is added, dropped or changed after seeing results. Any later deviation is listed in the paper as a deviation from this protocol.

## 7. Outputs

- `benchmark/bm25_baseline.py` (script; runs without GPU or model inference).
- `publication/tables/bm25_baseline_per_review.csv`
- `publication/tables/bm25_baseline_summary.json`
- A short attester in `knowledge/references/attesters/` that recomputes the headline numbers from the CSV.
- New baseline table in `publication/paper.md` and `latex/main.tex`; qualified comparative language in Table 1 and Section 4.4.3.

## 8. Base Laya arm (deferred until the BM25 result is known)

**Status:** not part of this protocol's pre-specified analysis. The decision to run it is taken after the BM25 result is in.

Because that decision follows an observed result, it is a post-hoc choice. To keep it honest:
- Whether to run base Laya, and the reason, is written into the "Deviations / later decisions" log below **before** the base Laya run starts.
- If run, base Laya is reported as an additional, post-BM25 ablation. It is not described as pre-specified.
- If run, it uses the same pools, the same text format, the same `instruction_inclusive` query and the same rank metrics as the BM25 arms. No settings are changed after seeing its outcome.
- The BM25 results are reported in full whether or not base Laya is run.

Purpose if run: ablation of the fine-tuning contribution. It is not the primary baseline.

Checks required **before** running:
1. Identify which checkpoint is the un-fine-tuned Laya on ModernBERT-large. Legacy checkpoints built on a different base encoder must not be used.
2. Confirm `benchmark/screen_with_model.py` loads it and produces `relevance_score` with the same text format and `instruction_inclusive` query.
3. Report by rank metrics only (WSS@95, PR-AUC, ROC-AUC). Do not apply 0.028 to it.

If any check fails, the arm is dropped and the omission is stated in the paper.

### Deviations / later decisions log

| Date | Decision | Reason | Made after seeing which results? |
|---|---|---|---|
| 2026-12-09 | Base Laya deferred until the BM25 result is known | Author decision | None yet |

## 9. What this protocol deliberately does not do

- No 7-8B generative LLM baseline. It conflicts with the local, low-cost framing and invites prompt-sensitivity analysis that cannot be settled now. Related LLM comparisons in the text are qualified as literature-based.
- No hand-crafted keywords or Boolean queries.
- No new instruction wording for the model, and no rerun of the RQ3 counterfactual.
- No re-tuning of the threshold 0.028.

## 10. Known limitations to state in the paper

- The question text was written by the authors with knowledge of each review's criteria, so BM25 is given an expert-written question. It is not a blind lexical baseline.
- BM25 is run once per query variant. Its quality depends on query wording, as the model's does.
- The review-level sample is the same 62 reviews, so results are conditional on this benchmark.
