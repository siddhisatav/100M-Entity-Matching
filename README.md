# 100M Entity Matching – Product Entity Matching

## Project Overview

This project explores how duplicate product listings from different sources can be identified and matched using entity resolution techniques.

The goal is to design a scalable product entity matching approach that can support datasets containing up to 100 million records. Since processing such a large dataset directly is resource-intensive, the implementation and experiments are conducted on a smaller dataset.

The project combines **hybrid blocking, TF-IDF-based title similarity, feature engineering, and Logistic Regression** to explore an efficient matching pipeline.

## Problem Statement

The same product may appear across different marketplaces with variations in:

- Product titles and descriptions
- Brand names
- Product identifiers (SKU, UPC, EAN, GTIN, MPN)
- Price and category information

Comparing every product against every other product is computationally expensive. The project investigates candidate-generation strategies that reduce unnecessary comparisons while retaining potential matches.

## Technical Approach

The proposed workflow consists of:

1. **Data exploration and preprocessing** – inspect and clean product records.
2. **Unified product dataset** – combine left and right product records into a common structure.
3. **Identifier-based blocking** – generate candidate pairs using shared product identifiers.
4. **Title-based blocking** – use character n-gram TF-IDF and an inverted index to identify potentially similar titles.
5. **Hybrid candidate generation** – combine candidates from multiple blocking strategies.
6. **Feature engineering** – calculate similarities and availability indicators for relevant product attributes.
7. **Classification** – use Logistic Regression to classify candidate pairs as matches or non-matches.
8. **Evaluation** – assess candidate-generation and matching performance using appropriate metrics.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Jupyter Notebook

## Repository Structure

```text
100M-Entity-Matching/
├── ai_conversation/
├── data/
│   └── raw/
├── docs/
│   └── technical_design.md
├── models/
│   └── product_entity_matching_model.pkl
├── notebook/
│   └── 01_data_exploration.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup and Execution

### 1. Clone the repository

```bash
git clone https://github.com/siddhisatav/100M-Entity-Matching
cd 100M-Entity-Matching
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

Open the notebook:

`notebook/01_data_exploration.ipynb`

Run the cells sequentially to explore the dataset, execute the experiments, and evaluate the matching approach.

## Scalability Considerations

The experiments are conducted on a smaller dataset to validate the proposed approach. The 100-million-record scale is a design target, not a scale directly benchmarked in this implementation.

The technical design document discusses how distributed processing, partitioning, blocking, and scalable candidate generation could support a larger deployment.

## Limitations

- Experiments are performed on a smaller dataset rather than 100 million records.
- Blocking strategies may generate false-positive candidates.
- Product attributes may be missing or inconsistent.
- The saved model artifact does not independently contain the entire candidate-generation and feature-extraction pipeline; the notebook documents the experimental workflow.

## Future Improvements

- Evaluate additional blocking strategies.
- Improve candidate ranking and matching quality.
- Introduce product-level or cluster-level validation to reduce data leakage risks.
- Explore distributed processing for large-scale candidate generation.
- Package preprocessing, candidate generation, and classification into a reproducible end-to-end pipeline.

## AI Collaboration

This project was developed through a combination of independent experimentation and AI-assisted technical discussion. The `ai_conversation/` directory contains the project discussion and supporting collaboration record.

## Author

**Siddhi Satav**

Computer Engineering Graduate
