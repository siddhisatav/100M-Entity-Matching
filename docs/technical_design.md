# Product Entity Matching - Technical Design

## 1. Project Overview

This project explores how to identify duplicate product records that describe the same real-world product. Product listings can differ in title wording, formatting, identifiers, brand availability, and price representation. Comparing every possible pair is expensive, so the solution uses a candidate-generation stage (blocking) followed by a pairwise matching stage.

The work is a small-scale prototype using the supplied computer-products dataset. It demonstrates the design and evaluation of a hybrid blocking strategy and a Logistic Regression matching model. **The experiments were not run on 100 million records.** The 100M scale is the target design context, and the production-scale architecture in this document is a proposed direction rather than a measured result.

## 2. Dataset and Experimental Scope

The notebook loads `computers_train_small.json.gz` as JSON Lines (one JSON object per line).

| Item | Observed value |
|---|---:|
| Labelled left-right pairs | 2,834 |
| Non-matching pairs (`label = 0`) | 2,112 |
| Matching pairs (`label = 1`) | 722 |
| Unique product records after unifying left and right sides | 2,790 |
| Unique product IDs | 2,790 |
| Possible unordered pairs among unified records | 3,890,655 |
| Ground-truth same-cluster pairs in unified records | 4,712 |

The original pair data contains product IDs, titles, descriptions, brands, prices, categories, cluster IDs, and pre-extracted identifier fields. Missing values are common, particularly in descriptions, brands, prices, specification text, and key-value attributes.

The notebook checks that the pair label agrees with cluster membership: all 722 positive pairs have equal left/right cluster IDs, and all 2,112 negative pairs have different cluster IDs. The `cluster_id` is used as ground truth for record-pair evaluation; it is not used to generate candidates.

## 3. Data Preparation

### 3.1 Identifier extraction

The notebook parses identifier dictionaries and extracts alphanumeric tokens from their values. Tokens are lowercased and tokens of length two or less are discarded. The resulting values are stored as sets to remove duplicates.

The original pair-level exploration showed that identifier overlap is a strong but incomplete signal:

| Label | No identifier overlap | Identifier overlap |
|---|---:|---:|
| Non-match | 2,096 | 16 |
| Match | 54 | 668 |

Therefore, exact identifier overlap alone would miss 54 of the 722 labelled matches in the original pair sample. This motivated combining identifiers with title-based evidence.

### 3.2 Unified product records

The left and right product columns are mapped into a common schema:

- `product_id`
- `title`
- `description`
- `brand`
- `price`
- `category`
- `clean_identifiers`
- `cluster_id`

The left and right records are concatenated, then deduplicated by `product_id`. This produces 2,790 unique product records. Here, `product_id` identifies a listing/record, while `clean_identifiers` contains product identifiers such as SKU/MPN/GTIN values. `cluster_id` is the ground-truth product group used for evaluation.

## 4. Blocking and Candidate Generation

The purpose of blocking is to reduce the number of record pairs sent to the more expensive matching stage while retaining as many true matches as possible.

### 4.1 Identifier-based blocking

An inverted index maps each normalized identifier to the indices of product records containing it:

`identifier -> [product_record_indices]`

All unordered pairs within each identifier block are generated. Pair indices are stored in canonical order `(min(i, j), max(i, j))`, and a set removes duplicates produced by multiple shared identifiers.

**Observed result:** identifier-based blocking generated 5,191 unique candidate pairs.

### 4.2 Character n-gram TF-IDF title index

Titles are vectorized with scikit-learn `TfidfVectorizer` using:

- `analyzer="char"`
- `ngram_range=(3, 5)`
- `min_df=1`

The resulting sparse matrix has 2,790 rows and 65,636 features. An inverted index maps each character n-gram to the product-record indices whose titles contain that feature.

The index contains 65,636 n-gram blocks. Block sizes are skewed: the average is approximately 8.33 records, while the largest block contains 1,246 records. Very common n-grams can therefore create a large number of pair combinations.

### 4.3 Oversized-block filtering

The notebook evaluates maximum block sizes of 50, 100, 200, 300, 500, and 1,000. Blocks larger than the selected limit are skipped. This controls candidate explosion caused by common n-grams.

For the main experiment, the maximum block size is 50. Candidate pairs are generated from all retained n-gram blocks and deduplicated in a set.

| Maximum block size | Retained blocks | Potential within-block pairs |
|---:|---:|---:|
| 50 | 63,649 | 2,272,470 |
| 100 | 64,847 | 5,383,843 |
| 200 | 65,391 | 10,928,284 |
| 300 | 65,552 | 15,923,571 |
| 500 | 65,619 | 20,598,295 |
| 1,000 | 65,635 | 23,485,374 |

The potential-pair counts above are the sum of combinations across blocks before global deduplication. The final unique title candidate counts are lower because a pair can share multiple n-grams.

### 4.4 Title-blocking results

There are 3,890,655 possible unordered pairs among 2,790 records. Ground truth contains 4,712 same-cluster pairs.

| Metric | Title blocking, max block 50 | Title blocking, max block 100 |
|---|---:|---:|
| Unique title candidates | 500,800 | 999,400 |
| True candidates | 4,568 | 4,632 |
| Candidate recall | 96.94% | 98.30% |
| Candidate precision | 0.91% | 0.46% |
| Pair-space reduction | 87.13% | 74.32% |

Candidate recall is the fraction of all ground-truth same-cluster pairs that appear in the candidate set. Candidate precision is the fraction of generated candidates that are true same-cluster pairs. Pair-space reduction is `1 - candidate_count / all_possible_pairs`.

### 4.5 Hybrid blocking

The hybrid candidate set is the union of identifier candidates and title candidates:

`hybrid_candidates = identifier_candidates ∪ title_candidates`

This allows a pair to become a candidate if it shares an extracted identifier or appears together in at least one retained title n-gram block.

| Metric | Hybrid, max block 50 | Hybrid, max block 100 |
|---|---:|---:|
| Identifier candidates | 5,191 | 5,191 |
| Unique hybrid candidates | 500,960 | 999,456 |
| True hybrid candidates | 4,680 | 4,688 |
| Candidate recall | 99.32% | 99.49% |
| Candidate precision | 0.93% | 0.47% |
| Pair-space reduction | 87.12% | 74.31% |

With a maximum block size of 50, adding identifier blocking to title blocking increases true candidates from 4,568 to 4,680, raising candidate recall from 96.94% to 99.32%. The union contains 500,960 unique candidates.

Increasing the maximum block size to 100 raises recall slightly to 99.49%, but nearly doubles the candidate set and reduces candidate precision to 0.47%. The block-size-50 setting is therefore used for the subsequent matching experiment as a practical recall/candidate-volume trade-off in this prototype.

## 5. Pairwise Matching

Blocking only retrieves plausible pairs; it does not decide whether a pair is a true match. The notebook calculates features for the 500,960 candidates generated by the hybrid strategy with maximum block size 50.

### 5.1 Features

The Logistic Regression model uses six features:

1. **Title similarity:** cosine similarity between character n-gram TF-IDF title vectors.
2. **Identifier overlap:** binary indicator that the two products share at least one extracted identifier.
3. **Brand similarity:** exact normalized brand agreement when both brands are available.
4. **Price similarity:** normalized price proximity when both prices are valid and have the same known currency.
5. **Brand availability:** indicator that both brand values are available for comparison.
6. **Price availability:** indicator that both prices are valid and comparable in the same known currency.

For valid same-currency prices, similarity is calculated as:

`1 - abs(price_left - price_right) / max(price_left, price_right)`

Prices are parsed from the source strings and currency codes are extracted for USD, CAD, EUR, and GBP. Comparisons without a known matching currency are treated as unavailable rather than comparing unlike currencies.

### 5.2 Missing feature handling

The candidate feature table contains 500,960 rows. Brand similarity is unavailable for 372,376 pairs, and price similarity is unavailable for 496,779 pairs. The notebook adds availability indicators and fills unavailable similarity values with zero. This allows the classifier to distinguish a genuine zero similarity from an unavailable comparison through the corresponding availability feature.

Observed feature diagnostics:

- Valid brand comparisons: 128,584.
- Exact brand agreements among those comparisons: 36,329 (28.25%).
- Valid same-currency price comparisons: 4,181.
- Mean same-currency price similarity: 0.4022.
- Median same-currency price similarity: 0.3308.

Price and brand information are therefore sparse in this dataset and should not be treated as universally available evidence.

### 5.3 Label distribution and train/test split

Ground-truth labels for candidate pairs are derived by checking whether the two records have the same `cluster_id`.

| Class | Candidate pairs |
|---|---:|
| Non-match | 496,280 |
| Match | 4,680 |

The data is strongly imbalanced: approximately 0.93% of candidates are true matches.

The notebook uses a stratified random 80/20 pair-level split with `random_state=42`:

| Split | Rows | Positive matches |
|---|---:|---:|
| Training | 400,768 | 3,744 |
| Testing | 100,192 | 936 |

### 5.4 Model and evaluation

The model is scikit-learn Logistic Regression configured with:

- `class_weight="balanced"`
- `max_iter=1000`
- `random_state=42`

At the default probability threshold of 0.50, the test-set results are:

| Metric | Result |
|---|---:|
| Accuracy | 98.32% |
| Precision | 35.37% |
| Recall | 96.37% |
| F1-score | 51.75% |

Because the positive class is rare, accuracy alone is not an adequate measure of matching quality. The notebook also evaluates probability thresholds from 0.50 to 0.95:

| Threshold | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 0.50 | 0.3537 | 0.9637 | 0.5175 |
| 0.60 | 0.4142 | 0.9594 | 0.5786 |
| 0.70 | 0.4741 | 0.9498 | 0.6325 |
| 0.80 | 0.5417 | 0.9370 | 0.6865 |
| 0.90 | 0.6378 | 0.9295 | 0.7565 |
| 0.95 | 0.6912 | 0.9231 | 0.7905 |

At the selected threshold of 0.95, the reported confusion matrix is:

```text
                 Predicted non-match   Predicted match
Actual non-match        98,870                386
Actual match                72                864
```

The positive-class precision is 69.12%, recall is 92.31%, and F1-score is 79.05%. The higher threshold reduces false positives compared with the default threshold while retaining high recall.

**Evaluation caveat:** the notebook compares thresholds on the test set and selects 0.95 based on those results. Consequently, the 0.95 metrics are useful as an experimental threshold comparison, but they are not an unbiased final estimate from an untouched test set. A stricter evaluation would select the threshold using a validation set and report final performance once on a separate test set.

The split is also pair-level and random. Product records or clusters may appear in multiple pairs across train and test. This can make the test set less independent than a product- or cluster-disjoint split. A group-aware split is recommended for a stronger generalization evaluation.

## 6. Saved Model Artifact

The notebook saves `product_entity_matching_model.pkl` using `joblib`. The artifact contains:

- the fitted Logistic Regression estimator;
- the ordered feature-name list;
- the selected probability threshold (0.95).

It does **not** package the complete preprocessing, candidate-generation, TF-IDF vectorizer, or feature-extraction pipeline. Those steps are currently implemented in the notebook. To reproduce the experiment, run the notebook from the beginning in an environment with the required dependencies and the supplied data files in the expected relative locations.

The artifact is sufficient to preserve the trained estimator and its feature contract, but it is not a standalone end-to-end inference package.

## 7. Proposed Architecture for Larger-Scale Use

The prototype demonstrates the logical stages below. It does not benchmark these stages at 100M records.

1. **Ingestion and normalization:** ingest product records and normalize titles, identifiers, brands, prices, and currencies.
2. **Identifier index:** build a distributed inverted index from normalized identifiers to product IDs.
3. **Title representation and index:** generate character n-gram features and maintain an inverted index for candidate retrieval.
4. **Block-size controls:** suppress or further subdivide extremely frequent n-gram blocks to prevent candidate explosion.
5. **Candidate union and deduplication:** combine identifier and title candidates, retaining a canonical pair key to avoid duplicates.
6. **Feature computation:** calculate title, identifier, brand, and price features only for candidate pairs.
7. **Matching model:** score candidate pairs with a trained classifier and apply a threshold selected on validation data.
8. **Entity clustering / resolution:** consolidate accepted pair links into product entities, with safeguards against inconsistent transitive merges.
9. **Monitoring:** track candidate volume, block-size distributions, candidate recall on labelled samples, precision/recall, latency, and drift.

At 100M records, a naive all-pairs comparison is infeasible. A production implementation would require distributed storage and indexing, partitioning, incremental updates, block-frequency controls, and careful resource/performance benchmarking. Those engineering components are proposed design considerations, not implemented or measured in the current notebook.

## 8. Limitations and Future Improvements

- **Small experimental sample:** the notebook uses 2,790 unique product records; it does not establish runtime or memory performance at 100M records.
- **Candidate precision is low:** hybrid blocking at block size 50 has 99.32% recall but only 0.93% candidate precision. The matcher is needed to filter false candidates.
- **Threshold selection:** the 0.95 threshold was selected after inspecting test-set threshold results. Use a validation set for threshold selection in a future evaluation.
- **Pair-level split:** use cluster-disjoint or product-disjoint splitting to reduce possible pair overlap between train and test.
- **Sparse attributes:** brand and especially price are frequently unavailable. Improve normalization and consider additional reliable attributes where present.
- **Price parsing:** the parser handles the observed formats but should be tested against a wider range of locale-specific formats and ambiguous currency values.
- **Block skew:** common n-grams create large blocks. Frequency-aware filtering, token weighting, secondary blocking keys, or block partitioning should be explored.
- **End-to-end packaging:** the saved `.pkl` contains the estimator, feature names, and threshold, not the complete pipeline. Packaging the full inference pipeline would be a useful next step if deployment is required.

## 9. Reproducibility

The experiments are implemented in `notebook/01_data_exploration.ipynb`. The notebook reads `../data/raw/computers_train_small.json.gz` relative to the notebook working directory and saves `product_entity_matching_model.pkl` when the model-training cells are run.

To reproduce the notebook:

1. Clone the repository.
2. Install dependencies from `requirements.txt`.
3. Keep the supplied data file in `data/raw/`.
4. Open and run `notebook/01_data_exploration.ipynb` from top to bottom.
5. Compare the printed dataset, blocking, feature, and model metrics with the results documented above.

The exact Python and package versions should be pinned in `requirements.txt` for stronger environment reproducibility.

## 10. Conclusion

The small-scale experiment shows that combining identifier-based blocking with character n-gram TF-IDF title blocking improves candidate recall over title blocking alone. With a maximum title block size of 50, hybrid blocking retrieves 99.32% of the ground-truth same-cluster pairs while reducing the possible pair space by 87.12%. A Logistic Regression matcher using six pairwise features achieves a positive-class F1-score of 79.05% at the experimentally selected 0.95 threshold.

These results support the hybrid approach as a promising prototype. Further validation with group-disjoint data splits, validation-based threshold selection, improved attribute coverage, and large-scale systems benchmarking is needed before making production or 100M-scale performance claims.
